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

    def matching_rows(self, previous):
        if self.rows == previous.rows:
            return slice(None), slice(len(self.rows))
        src, dst = [], []
        for key, j in self.rows.items():
            if key in previous.rows:
                src.append(previous.rows[key])
                dst.append(j)
        return src, dst


def entity_step(f, generations, last):
    o = f.public
    keys: list[tuple] = [(0, 0)]
    keys.extend((1, s["id"]) for s in o["stations"])
    keys.extend((2, line["index"], generations.get(line["index"], 0)) for line in o["lines"])
    keys.extend((3, t["id"]) for t in o["trains"])
    rows = {k: i for i, k in enumerate(keys)}
    feedback = np.zeros((len(keys), CONTEXT), np.float32)
    if last is not None:
        tick, command, accepted = last
        kind = command["type"]
        if kind in COMMANDS:
            feedback[:, COMMANDS.index(kind)] = 1
        feedback[:, -4] = not accepted
        feedback[:, -3] = min(1.0, (o["tick"] - tick) / 200)
        targets = set(command.get("stops", ()))
        targets.update(command.get(k) for k in ("station", "to", "from"))
        for i, (typ, key, *_) in enumerate(keys):
            feedback[i, -2] = (
                (typ == 1 and key in targets)
                or (typ == 2 and key == command.get("line"))
                or (typ == 3 and key in (command.get("train"), command.get("target")))
            )
            feedback[i, -1] = (typ == 1 and key == command.get("to")) or (
                typ == 3 and key == command.get("target")
            )
    return EntityStep(rows, f.x, feedback)


class EntityMemory(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.cell = nn.GRUCell(width + CONTEXT, width)

    def prepare(self, frames, raw, project):
        batch, count = raw.shape[:2]
        replay = torch.is_grad_enabled() or any(
            len(f.memory) > 1 and f.memory[-2].hidden is None for f in frames
        )
        steps = min(WINDOW, max(1, max(len(f.memory) for f in frames))) if replay else 1
        past = np.zeros((steps - 1, batch, count, D), np.float32)
        signals = np.zeros((steps, batch, count, CONTEXT), np.float32)
        initial = np.zeros((batch, count, self.width), np.float32)
        for i, f in enumerate(frames):
            if not f.memory:
                continue
            current = f.memory[-1]
            signals[-1, i, : len(f.x)] = current.feedback
            for offset, row in enumerate(reversed(f.memory[:-1]), 1):
                if offset > steps:
                    break
                src, dst = current.matching_rows(row)
                if offset == steps:
                    if row.hidden is not None:
                        initial[i, dst] = row.hidden[src]
                    break
                past[-offset, i, dst] = row.raw[src]
                signals[-1 - offset, i, dst] = row.feedback[src]
        inputs = (
            torch.cat((torch.from_numpy(past), raw.unsqueeze(0))) if steps > 1 else raw.unsqueeze(0)
        )
        inputs = inputs.flatten(1, 2)
        tokens = project(inputs)
        active = inputs[..., :4].sum(-1, keepdim=True) > 0
        return (
            tokens,
            torch.from_numpy(signals).flatten(1, 2),
            torch.from_numpy(initial).flatten(0, 1),
            active,
        )

    def replay(self, tokens, signals, initial, active):
        features = torch.cat((tokens, signals), dim=-1)
        hidden = initial
        for data, valid in zip(features, active):
            hidden = self.cell(data, hidden) * valid
        return hidden

    def forward(self, frames, raw, project):
        tokens, signals, initial, active = self.prepare(frames, raw, project)
        hidden = self.replay(tokens, signals, initial, active).view(*raw.shape[:2], self.width)
        if not torch.is_grad_enabled():
            for i, f in enumerate(frames):
                if f.memory:
                    f.memory[-1].hidden = hidden[i, : len(f.x)].numpy().copy()
        return tokens[-1].view_as(hidden) + hidden
