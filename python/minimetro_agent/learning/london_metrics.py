"""Measure the London control objectives from acknowledged player commands."""

from collections import Counter
from dataclasses import dataclass, field
from statistics import median


@dataclass
class ControlMetrics:
    moves: int = 0
    refused: int = 0
    weekly: Counter = field(default_factory=Counter)
    trunks: dict = field(default_factory=dict)
    pairs: dict = field(default_factory=dict)
    lifetimes: list = field(default_factory=list)
    intervals: list = field(default_factory=list)
    rings: dict = field(default_factory=dict)
    elapsed_ticks: int = 0
    ring_ticks: int = 0
    ring_with_pairs_ticks: int = 0
    longest_ring_ticks: int = 0

    def record(self, before, plan, accepted, after):
        tick = before["tick"]
        elapsed = after["tick"] - tick
        if elapsed > 0:
            self.elapsed_ticks += elapsed
            rings = {}
            pairs = 0
            for line in before["lines"]:
                size = len(line["stops"])
                if size == 2:
                    pairs += 1
                elif size >= 3 and line["closed"]:
                    key = line["index"]
                    rings[key] = self.rings.get(key, tick)
            self.rings = rings
            if rings:
                self.ring_ticks += elapsed
                self.longest_ring_ticks = max(
                    self.longest_ring_ticks, after["tick"] - min(rings.values())
                )
                if pairs in (1, 2):
                    self.ring_with_pairs_ticks += elapsed
        for cmd in plan["actions"]:
            if cmd["type"] == "move_train_to":
                self.moves += 1
                self.refused += int(not accepted)
            if not accepted:
                continue
            if cmd["type"] == "choose_upgrade":
                self.weekly[before["upgrade_offers"][cmd["index"]].lower()] += 1
            if cmd["type"] != "set_line":
                continue
            line = cmd["line"]
            size = len(cmd["stops"])
            # A trunk persists through extensions, insertions and ring toggles.
            if size >= 3:
                self.trunks.setdefault(line, tick)
            elif line in self.trunks:
                self.lifetimes.append(tick - self.trunks.pop(line))
            if line in self.pairs:
                self.intervals.append(tick - self.pairs.pop(line))
            if size == 2:
                self.pairs[line] = tick
        if after["terminal"]:
            self.lifetimes.extend(after["tick"] - start for start in self.trunks.values())

    def report(self):
        return dict(
            moves=self.moves,
            move_refusals=self.refused,
            upgrades=dict(self.weekly),
            trunk_ticks=self.lifetimes,
            two_stop_edit_ticks=self.intervals,
            elapsed_ticks=self.elapsed_ticks,
            ring_ticks=self.ring_ticks,
            ring_with_one_or_two_pairs_ticks=self.ring_with_pairs_ticks,
            longest_ring_ticks=self.longest_ring_ticks,
        )


def control_summary(rows):
    samples = [row["controls"] for row in rows if "controls" in row]
    if not samples:
        return {}

    def median_seconds(key):
        ticks = [n for s in samples for n in s[key]]
        return median(ticks) / 60 if ticks else None

    elapsed = sum(s.get("elapsed_ticks", 0) for s in samples)
    rings = sum(s.get("ring_ticks", 0) for s in samples)
    combined = sum(s.get("ring_with_one_or_two_pairs_ticks", 0) for s in samples)
    longest = [s["longest_ring_ticks"] for s in samples if "longest_ring_ticks" in s]
    attempts = sum(s["moves"] for s in samples)
    refusals = sum(s["move_refusals"] for s in samples)
    upgrades: Counter[str] = Counter()
    for sample in samples:
        upgrades.update(sample["upgrades"])
    return dict(
        moves=attempts,
        move_refusals=refusals,
        move_refusal_rate=refusals / attempts if attempts else None,
        median_trunk_seconds=median_seconds("trunk_ticks"),
        median_two_stop_edit_seconds=median_seconds("two_stop_edit_ticks"),
        weekly_choices=dict(upgrades),
        ring_time_fraction=rings / elapsed if elapsed else None,
        ring_with_one_or_two_pairs_time_fraction=combined / elapsed if elapsed else None,
        median_longest_ring_seconds=median(longest) / 60 if longest else None,
    )
