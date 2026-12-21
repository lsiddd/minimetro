"""Training-only offload for the London encoder. The optimizer and its state stay on CPU."""

import copy
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from minimetro_agent.policy.london_attention import D, LondonAttention
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_graph import graph_batch


class _SpatialStack(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.input = nn.Identity() if actor.config.get("control_version") else actor.input
        self.memory = getattr(actor, "memory", None)
        self.blocks = actor.blocks
        self.norm = actor.norm

    def forward(self, x, padding, *graph):
        relations: tuple[torch.Tensor, ...]
        if self.memory is None:
            z = self.input(x)
            relations = ()
        else:
            edges, signals, initial, active = graph
            hidden = self.memory.replay(x, signals, initial, active)
            z = (x[-1] + hidden).view(*padding.shape, -1)
            relations = (edges,)
        for block in self.blocks:
            z = block(z, padding, *relations)
        return self.norm(z)


class MpsPpoEncoder:
    """The shared CPU optimizer always owns its original Parameter objects and Adam moments."""

    def __init__(self, actor, *, batch_size=128):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("expected a positive PPO minibatch size")
        self.batch_size = batch_size
        if (
            type(actor) not in (LondonAttention, LondonControlAttention)
            or not torch.backends.mps.is_available()
        ):
            raise ValueError(
                "MPS PPO encoder requires the spatial London actor on a Mac with Metal"
            )
        if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in actor.parameters()):
            raise ValueError("expected float32 CPU master parameters")
        self.actor = actor
        source = _SpatialStack(actor)
        if any(True for _ in source.buffers()):
            raise ValueError("this encoder has not been checked with mutable module buffers")
        self.weights = list(source.named_parameters())
        self.sizes = [p.numel() for _, p in self.weights]
        # A separately owned stateless module prevents transient replacement of the public actor.
        self.prototype = copy.deepcopy(source).to("meta").train()

    def encode(self, fs):
        # A partial final minibatch stays on CPU to avoid compiling a one-off Metal graph.
        if len(fs) != self.batch_size or not (self.actor.training and torch.is_grad_enabled()):
            return self.actor.encode_cpu(fs)
        if self.actor.config.get("control_version"):
            raw, mask, edges = graph_batch(fs)
            tokens, signals, initial, active = self.actor.memory.prepare(fs, raw, self.actor.input)
            return self._encode(tokens, mask, edges, signals, initial, active), raw
        n = max(len(f.x) for f in fs)
        data = np.zeros((len(fs), n, D), np.float32)
        padding = np.full((len(fs), n), -np.inf, np.float32)
        for i, f in enumerate(fs):
            data[i, : len(f.x)] = f.x
            padding[i, : len(f.x)] = 0
        raw = torch.from_numpy(data)
        return self._encode(raw, torch.from_numpy(padding)), raw

    def _encode(self, *features):
        device_inputs = tuple(x.to("mps", non_blocking=True) for x in features)
        # One differentiable CPU → MPS copy of all current weights. Backward splits a single
        # return gradient among the original CPU Parameters, including in torch.autograd.grad.
        packed = torch.cat([p.reshape(-1) for _, p in self.weights]).to("mps", non_blocking=True)
        inputs = {
            name: part.view(p.shape)
            for (name, p), part in zip(self.weights, packed.split(self.sizes))
        }
        return functional_call(self.prototype, inputs, device_inputs, strict=True)

    @contextmanager
    def updates(self):
        # Install only in the synchronous PPO update. Frozen evaluation and no-grad sampling
        # still dispatch to the original encoder even if called inside this scope.
        previous = self.actor.update_encoder
        self.actor.update_encoder = self.encode
        try:
            yield
        finally:
            self.actor.update_encoder = previous
