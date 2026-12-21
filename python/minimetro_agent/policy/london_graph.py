import math
import platform
import sys
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .london_attention import D
from .london_relations import RELATION_DIM, rail_relations

_APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"


def _head_product(left, right):
    return torch.from_numpy(np.matmul(left.numpy(), right.numpy()))


class _HeadProduct(torch.autograd.Function):
    """Equal batch axes only. NumPy loops over small CPU matrices without per-slice ATen calls."""

    @staticmethod
    def forward(ctx, left, right):
        ctx.save_for_backward(left, right)
        return _head_product(left.detach(), right.detach())

    @staticmethod
    def backward(ctx, gradient):
        left, right = ctx.saved_tensors
        return (
            _HeadProduct.apply(gradient, right.mT) if ctx.needs_input_grad[0] else None,
            _HeadProduct.apply(left.mT, gradient) if ctx.needs_input_grad[1] else None,
        )


class EntityInputs(nn.Module):
    columns = (
        (*range(26, 34), 41, 42, *range(45, 51)),
        (*range(4, 41), *range(42, 50)),
        (*range(4, 33), *range(34, 41)),
        (*range(4, 10), *range(14, 52)),
    )

    def __init__(self, width):
        super().__init__()
        self.width = width
        self._fields = tuple(torch.tensor(fields, dtype=torch.long) for fields in self.columns)
        self.encoders = nn.ModuleList(
            nn.Sequential(
                nn.Linear(len(fields), width), nn.SiLU(), nn.Linear(width, width), nn.RMSNorm(width)
            )
            for fields in self.columns
        )

    def forward(self, x):
        flat = x.flatten(0, -2)
        indices, groups = [], []
        for kind, (fields, encoder) in enumerate(zip(self._fields, self.encoders)):
            ids = flat[:, kind].nonzero().flatten()
            if ids.numel():
                indices.append(ids)
                features = flat.index_select(0, ids).index_select(1, fields.to(flat.device))
                groups.append(encoder(features))
        result = x.new_zeros((len(flat), self.width))
        if groups:
            result.index_copy_(0, torch.cat(indices), torch.cat(groups))
        return result.view(*x.shape[:-1], self.width)


class RailAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.rank = min(8, self.head_dim)
        self.in_proj_weight = nn.Parameter(torch.empty(3 * width, width))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * width))
        self.out_proj = nn.Linear(width, width)
        self.edges = nn.Linear(RELATION_DIM, 2 * self.rank + heads, bias=False)
        self.key_basis = nn.Parameter(torch.empty(heads, self.head_dim, self.rank))
        self.value_basis = nn.Parameter(torch.empty(heads, self.rank, self.head_dim))
        for w in (self.in_proj_weight, self.key_basis, self.value_basis):
            nn.init.xavier_uniform_(w)

    @staticmethod
    def _project_heads(x, basis):
        if x.device.type == "cpu":
            if torch.is_grad_enabled():
                return torch.einsum("bhid,hdr->bhir", x, basis)
            if _APPLE_SILICON and x.dtype == torch.float32 and x.size(0) >= 4:
                # Group the minibatch by head only where Accelerate retains the same
                # reduction order as the broadcast product used to sample controls.
                batch, _, n, d = x.shape
                values = d == 8 and basis.size(-1) % 4 == 0
                queries = d == 48 and (n > 32 or (n <= 10 and n * batch > 32))
                if values or queries:
                    rows = x.transpose(0, 1).flatten(1, 2)
                    return rows.bmm(basis).unflatten(1, (batch, n)).transpose(0, 1)
        return x @ basis

    def forward(self, x, padding, relations):
        batch, n, width = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias).view(
            batch, n, 3, self.heads, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        keys = k.mT
        edge_k, edge_v, bias = self.edges(relations).split((self.rank, self.rank, self.heads), -1)
        product: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.matmul
        relation_product = message_product = product
        if _APPLE_SILICON and q.device.type == "cpu" and q.dtype == torch.float32:
            if torch.is_grad_enabled():
                if n >= 16 or batch >= 16:
                    product = relation_product = message_product = _HeadProduct.apply
            elif n >= 16:
                product = relation_product = message_product = _head_product
            elif self.head_dim == 48:
                if batch >= 4:
                    message_product = _head_product
                    if self.heads == 4 and 3 <= n <= 9:
                        keys = keys.contiguous()
                        product = _head_product
                # At 4 × 8 × 13 the relation product also switches to BLAS rounding.
                if self.heads == 4 and n >= 13:
                    relation_product = _head_product
        query = self._project_heads(q, self.key_basis).transpose(1, 2)
        score = product(q, keys) + relation_product(query, edge_k.mT).transpose(1, 2)
        score = (score + bias.permute(0, 3, 1, 2)) / math.sqrt(self.head_dim)
        weights = (score + padding[:, None, None, :]).softmax(-1)
        edges = message_product(weights.transpose(1, 2), edge_v).transpose(1, 2)
        message = self._project_heads(edges, self.value_basis)
        out = (message_product(weights, v) + message).transpose(1, 2).reshape(batch, n, width)
        return self.out_proj(out)


class RailBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.n1 = nn.RMSNorm(width)
        self.attention = RailAttention(width, heads)
        self.n2 = nn.RMSNorm(width)
        self.expand = nn.Linear(width, 4 * width)
        self.reduce = nn.Linear(2 * width, width)

    def forward(self, x, padding, relations):
        x = x + self.attention(self.n1(x), padding, relations)
        gate, values = self.expand(self.n2(x)).chunk(2, dim=-1)
        return x + self.reduce(F.silu(gate) * values)


def graph_batch(frames, *, retain=False):
    n = max(len(f.x) for f in frames)
    data = np.zeros((len(frames), n, D), np.float32)
    mask = np.full((len(frames), n), -np.inf, np.float32)
    for i, f in enumerate(frames):
        data[i, : len(f.x)] = f.x
        mask[i, : len(f.x)] = 0
    raw = torch.from_numpy(data)
    return raw, torch.from_numpy(mask), rail_relations(frames, raw, retain=retain)
