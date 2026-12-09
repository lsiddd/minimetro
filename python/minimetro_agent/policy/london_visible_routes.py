"""Map the ordered public stop IDs to visible station tokens without closing gaps."""

from dataclasses import dataclass


@dataclass(slots=True)
class VisibleRoute:
    positions: list[int | None]
    visible: list[int]
    ends: list[int]

    @classmethod
    def from_ids(cls, ids, index):
        positions = [index.get(station) for station in ids]
        visible = [station for station in positions if station is not None]
        ends = [station for station in (positions[:1] + positions[-1:]) if station is not None]
        return cls(positions, visible, ends)

    @property
    def complete(self):
        return len(self.visible) == len(self.positions)

    def segments(self, closed):
        """Yield original edge indices and their two visible endpoints."""
        n = len(self.positions)
        if n >= 2:
            for k in range(n if closed else n - 1):
                a, b = self.positions[k], self.positions[(k + 1) % n]
                if a is not None and b is not None:
                    yield k, a, b
