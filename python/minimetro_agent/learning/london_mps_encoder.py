"""London rollout and training encoder offload with CPU policy heads and optimizer."""

import copy
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Lock

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from minimetro_agent.policy.london_attention import D, LondonAttention
from minimetro_agent.policy.london_controls import LondonControlAttention
from minimetro_agent.policy.london_graph import graph_batch


class _SpatialStack(nn.Module):
    def __init__(self, actor, bf16):
        super().__init__()
        self.bf16 = bf16
        self.input = nn.Identity() if actor.config.get("control_version") else actor.input
        self.memory = getattr(actor, "memory", None)
        self.blocks = actor.blocks
        self.norm = actor.norm

    def forward(self, x, padding, *graph):
        relations: tuple[torch.Tensor, ...]
        if self.memory is None:
            z = self.input(x)
            relations = ()
        elif len(graph) == 1:
            z, relations = x, graph
        else:
            edges, signals, initial, active = graph
            hidden = self.memory.replay(x, signals, initial, active)
            z = (x[-1] + hidden).view(*padding.shape, -1)
            relations = (edges,)
        # Recurrent replay and the policy heads stay in float32.
        precision = (
            torch.autocast(z.device.type, dtype=torch.bfloat16) if self.bf16 else nullcontext()
        )
        with precision:
            for block in self.blocks:
                z = block(z, padding, *relations)
            return self.norm(z).float()


class PpoEncoder:
    """The shared CPU optimizer always owns its original Parameter objects and Adam moments."""

    def __init__(self, actor, *, device="mps", batch_size=128, bf16=False, compile=False):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("expected a positive PPO minibatch size")
        self.batch_size = batch_size
        if type(actor) not in (LondonAttention, LondonControlAttention):
            raise ValueError("expected a spatial London actor")
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError("PPO encoder device must be cpu, cuda or mps")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable for the PPO encoder")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("Apple Metal (MPS) is unavailable for the PPO encoder")
        if (
            bf16
            and device == "cuda"
            and not torch.cuda.is_bf16_supported(including_emulation=False)
        ):
            raise ValueError("CUDA encoder requires native bfloat16 support for mixed precision")
        if bf16 and device == "mps" and not torch.backends.mps.is_macos_or_newer(14, 0):
            raise ValueError("Metal bfloat16 requires macOS 14 or newer")
        self.device = torch.device(device)
        if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in actor.parameters()):
            raise ValueError("expected float32 CPU master parameters")
        self.actor = actor
        source = _SpatialStack(actor, bf16)
        if any(True for _ in source.buffers()):
            raise ValueError("this encoder has not been checked with mutable module buffers")
        self.weights = list(source.named_parameters())
        self.sizes = [p.numel() for _, p in self.weights]
        # A separately owned stateless module prevents transient replacement of the public actor.
        self.prototype = copy.deepcopy(source).to("meta").train()
        self.compiled = compile
        if compile:
            self.prototype.compile(dynamic=True)

    def encode(self, fs, *, rollout=False):
        # Keep a partial final minibatch on CPU to avoid compiling a one-off graph.
        if not self.actor.training:
            return self.actor.encode_cpu(fs)
        if rollout:
            if len(fs) < 2 or torch.is_grad_enabled():
                return self.actor.encode_cpu(fs)
            if self.actor.config.get("control_version"):
                # Commit the CPU GRU state exactly once before offloading attention.
                tokens, mask, edges, raw = self.actor.graph_inputs(fs)
                return self._encode(None, tokens, mask, edges), raw
        elif len(fs) != self.batch_size or not torch.is_grad_enabled():
            return self.actor.encode_cpu(fs)

        if self.actor.config.get("control_version"):
            raw, mask, edges = graph_batch(fs)
            tokens, signals, initial, active = self.actor.memory.prepare(fs, raw, self.actor.input)
            return self._encode(
                self._parameters(), tokens, mask, edges, signals, initial, active
            ), raw
        n = max(len(f.x) for f in fs)
        data = np.zeros((len(fs), n, D), np.float32)
        padding = np.full((len(fs), n), -np.inf, np.float32)
        for i, f in enumerate(fs):
            data[i, : len(f.x)] = f.x
            padding[i, : len(f.x)] = 0
        raw = torch.from_numpy(data)
        weights = None if rollout else self._parameters()
        return self._encode(weights, raw, torch.from_numpy(padding)), raw

    def _parameters(self):
        if self.device.type == "cpu":
            return dict(self.weights)
        # One differentiable transfer per update keeps gradients on the CPU master weights.
        packed = torch.cat([p.reshape(-1) for _, p in self.weights]).to(
            self.device, non_blocking=True
        )
        return {
            name: part.view(p.shape)
            for (name, p), part in zip(self.weights, packed.split(self.sizes))
        }

    def _encode(self, weights, *features):
        device_inputs = tuple(x.to(self.device, non_blocking=True) for x in features)
        if weights is None:
            return self.prototype(*device_inputs)
        return functional_call(self.prototype, weights, device_inputs, strict=True)

    def _backward_context(self):
        if self.compiled:
            from torch._functorch import config

            # PPO probes QKV gradients with retain_graph=True before the loss backward.
            if hasattr(config, "donated_buffer"):
                return config.patch(donated_buffer=False)
        return nullcontext()

    @contextmanager
    def _install(self, encode):
        previous = self.actor.update_encoder
        self.actor.update_encoder = encode
        try:
            yield
        finally:
            self.actor.update_encoder = previous

    @contextmanager
    def updates(self):
        with self._install(self.encode), self._backward_context():
            yield

    @contextmanager
    def rollout(self):
        """Share one device copy while sampling batched cities from a fixed policy."""
        previous = self.prototype.state_dict(keep_vars=True)
        try:
            with torch.no_grad():
                weights = {k: v.detach() for k, v in self._parameters().items()}
                self.prototype.load_state_dict(weights, assign=True)
            with self._install(RolloutEncoder(self)):
                yield
        finally:
            self.prototype.load_state_dict(previous, assign=True)


class RolloutEncoder:
    """Share one attention stack between independent searches with local CPU histories."""

    def __init__(self, encoder):
        self.encoder = encoder
        self._lock = Lock()
        self.stats = dict(batches=0, rows=0, requests=0, seconds=0.0)
        self._pending: dict[int, list] = {}
        self._executor: ThreadPoolExecutor | None = None

    @contextmanager
    def parallel(self):
        # Each search prepares its own inputs. One queue owns the device
        # forward passes and hands back CPU results in the original row order.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="london-encoder") as executor:
            self._executor = executor
            try:
                yield
            finally:
                self._executor = None

    def __call__(self, frames):
        actor = self.encoder.actor
        executor = self._executor
        if (
            executor is None
            or (len(frames) < 2 and not actor.config.get("self_play"))
            or not actor.training
            or torch.is_grad_enabled()
        ):
            return self.encoder.encode(frames, rollout=True)
        tokens, mask, edges, raw = actor.graph_inputs(frames)
        result: Future = Future()
        # Bound padding overhead without holding up a lone city.
        width = mask.size(1)
        if actor.config.get("self_play"):
            width = (width + 7) // 8
        with self._lock:
            waiting = self._pending.setdefault(width, [])
            waiting.append((result, tokens, mask, edges))
            if len(waiting) == 1:
                executor.submit(self._run, width)
        return result.result(), raw

    @torch.inference_mode()
    def _run(self, width):
        with self._lock:
            batch = self._pending.pop(width)
        try:
            start = time.perf_counter()
            sizes = [r[2].size(1) for r in batch]
            n = max(sizes)
            if len(batch) == 1:
                inputs = batch[0][1:]
            elif min(sizes) == n:
                inputs = tuple(torch.cat(parts) for parts in zip(*(r[1:] for r in batch)))
            else:
                rows = sum(len(r[1]) for r in batch)
                tokens = batch[0][1].new_zeros((rows, n, batch[0][1].size(-1)))
                mask = tokens.new_full((rows, n), -torch.inf)
                edges = tokens.new_zeros((rows, n, n, batch[0][3].size(-1)))
                offset = 0
                for (_, x, m, e), size in zip(batch, sizes, strict=True):
                    slot = slice(offset, offset + len(x))
                    tokens[slot, :size], mask[slot, :size], edges[slot, :size, :size] = x, m, e
                    offset += len(x)
                inputs = tokens, mask, edges
            output = self.encoder._encode(None, *inputs).cpu()
            self.stats["batches"] += 1
            self.stats["requests"] += len(batch)
            self.stats["rows"] += len(output)
            self.stats["seconds"] += time.perf_counter() - start
            chunks = output.split([len(r[1]) for r in batch])
        except BaseException as exc:
            for result, *_ in batch:
                result.set_exception(exc)
        else:
            for (result, *_), chunk, size in zip(batch, chunks, sizes, strict=True):
                result.set_result(chunk[:, :size])


MpsPpoEncoder = PpoEncoder
