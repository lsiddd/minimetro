"""Explicit native scenarios; paired processes share only their own configuration."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    example: str
    arguments: tuple[str, ...] = ()
    directory: str | None = None
    fail_exports: bool = False


def cases(profile):
    selected = [Case("smoke", "smoke"), Case("agent", "agent_smoke"), Case("vehicle_drag", "vehicle_drag_smoke"),
                Case("weekly", "weekly_smoke"),
                Case("resume-write", "resume_smoke", ("write",), "resume"),
                Case("resume-read", "resume_smoke", ("read",), "resume")]
    if profile == "nightly":
        selected += [Case(name, name + "_smoke") for name in (
            "allocation", "audio", "bypass", "convoy_journey", "creative", "direction",
            "edit", "endless", "extreme", "focus", "growth", "guide", "insert",
            "interchange", "island", "journey", "lifecycle", "maps", "night", "palette",
            "parallel", "partial", "passenger", "photo", "pressure", "queue", "reverse",
            "river", "statistics", "terminal", "timelapse", "traffic", "train", "view")]
        selected += [
            Case("preferences-write", "preferences_smoke", ("write",), "preferences"),
            Case("preferences-read", "preferences_smoke", ("read",), "preferences"),
            Case("bypass-curve", "bypass_smoke", ("--curve",)),
            Case("growth-replacement", "growth_smoke", ("--replacement",)),
            Case("journey-overflow", "journey_smoke", ("--overflow",)),
            Case("lifecycle-small", "lifecycle_smoke", ("--small",)),
            Case("maps-compact", "maps_smoke", ("--compact",)),
            Case("maps-catalogue", "maps_smoke", ("--catalogue",)),
            Case("palette-paris", "palette_smoke", ("--paris",)),
            Case("palette-london", "palette_smoke", ("--london",)),
            Case("statistics-small", "statistics_smoke", ("--small",)),
            Case("timelapse-keyboard", "timelapse_smoke", ("--keyboard",)),
            Case("photo-write-failure", "photo_smoke", ("--expect-failure",), fail_exports=True),
            Case("timelapse-write-failure", "timelapse_smoke", ("--expect-failure",), fail_exports=True),
            Case("timelapse-keyboard-write-failure", "timelapse_smoke",
                 ("--keyboard", "--expect-failure"), fail_exports=True),
        ]
    return selected
