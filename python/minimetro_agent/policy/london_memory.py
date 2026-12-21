from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .london_attention import D

WINDOW = 8
COMMANDS = (
    "wait",
    "set_line",
    "deploy_train_at",
    "move_train_to",
    "attach_carriage_to",
    "move_carriage",
    "install_interchange",
    "choose_upgrade",
    "recall_train",
)
CONTEXT = len(COMMANDS) + 4


@dataclass
class EntityStep:
    rows: dict
    raw: np.ndarray
    feedback: np.ndarray
    hidden: np.ndarray | None = None

    def matching_rows(self, previous, start):
        if self.rows == previous.rows:
            return slice(None), slice(start, start + len(self.rows))
        src, dst = [], []
        for key, j in self.rows.items():
            if key in previous.rows:
                src.append(previous.rows[key])
                dst.append(start + j)
        return src, dst


def entity_step(f, generations, last, previous=None):
    o = f.public
    keys: list[tuple] = [(0, 0)]
    keys.extend((1, s["id"]) for s in o["stations"])
    keys.extend((2, line["index"], generations.get(line["index"], 0)) for line in o["lines"])
    keys.extend((3, t["id"]) for t in o["trains"])
    if previous is not None and list(previous.rows) == keys:
        rows = previous.rows
    else:
        rows = {k: i for i, k in enumerate(keys)}
    feedback = np.zeros((len(keys), CONTEXT), np.float32)
    if last is not None:
        tick, command, accepted = last
        kind = command["type"]
        if kind in COMMANDS:
            feedback[:, COMMANDS.index(kind)] = 1
        feedback[:, -4] = not accepted
        feedback[:, -3] = min(1.0, (o["tick"] - tick) / 200)

        def mark(key, column=-2):
            row = rows.get(key)
            if row is not None:
                feedback[row, column] = 1

        for station in command.get("stops", ()):
            mark((1, station))
        for field in ("station", "to", "from"):
            mark((1, command.get(field)))
        line = command.get("line")
        mark((2, line, generations.get(line, 0)))
        mark((3, command.get("train")))
        mark((3, command.get("target")))
        mark((1, command.get("to")), -1)
        mark((3, command.get("target")), -1)
    return EntityStep(rows, f.x, feedback)


class EntityMemory(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.cell = nn.GRUCell(width + CONTEXT, width)

    def prepare(self, frames, raw, project, live=None):
        replay = torch.is_grad_enabled() or any(
            len(f.memory) > 1 and f.memory[-2].hidden is None for f in frames
        )
        steps = min(WINDOW, max(1, max(len(f.memory) for f in frames))) if replay else 1
        latest = raw.flatten(0, 1)
        if live is not None:
            latest = latest.index_select(0, live)
        past = np.zeros((steps - 1, len(latest), D), np.float32)
        signals = np.zeros((steps, len(latest), CONTEXT), np.float32)
        initial = np.zeros((len(latest), self.width), np.float32)
        end = 0
        for f in frames:
            start = end
            end += len(f.x) if live is not None else raw.shape[1]
            if not f.memory:
                continue
            current = f.memory[-1]
            signals[-1, start : start + len(f.x)] = current.feedback
            for offset, row in enumerate(reversed(f.memory[:-1]), 1):
                src, dst = current.matching_rows(row, start)
                if offset == steps:
                    if row.hidden is not None:
                        initial[dst] = row.hidden[src]
                    break
                past[-offset, dst] = row.raw[src]
                signals[-1 - offset, dst] = row.feedback[src]
        inputs = latest.unsqueeze(0)
        if steps > 1:
            inputs = torch.cat((torch.from_numpy(past), inputs))
        tokens = project(inputs)
        active = inputs[..., :4].sum(-1, keepdim=True) > 0
        return tokens, torch.from_numpy(signals), torch.from_numpy(initial), active

    def replay(self, tokens, signals, initial, active):
        features = torch.cat((tokens, signals), dim=-1)
        hidden = initial
        for data, valid in zip(features, active):
            hidden = self.cell(data, hidden) * valid
        return hidden

    def forward(self, frames, raw, project):
        batch, count = raw.shape[:2]
        live = None
        if torch.is_grad_enabled() and any(len(f.x) < count for f in frames):
            lengths = torch.tensor([len(f.x) for f in frames])
            mask = torch.arange(count) < lengths[:, None]
            live = mask.flatten().nonzero().flatten()
        tokens, signals, initial, active = self.prepare(frames, raw, project, live)
        hidden = self.replay(tokens, signals, initial, active)
        if not torch.is_grad_enabled():
            states = hidden.view(batch, count, self.width).numpy()
            for i, f in enumerate(frames):
                if f.memory:
                    f.memory[-1].hidden = states[i, : len(f.x)].copy()
        result = tokens[-1] + hidden
        if live is not None:
            padded = result.new_zeros((batch * count, self.width))
            result = padded.index_copy_(0, live, result)
        return result.view(batch, count, self.width)
