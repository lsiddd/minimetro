"""Small, versioned contracts shared by the CLI, planners and realtime service."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

SCHEMA_VERSION = 1
Observation = dict[str, Any]
Action = dict[str, Any]


def plan(actions: list[Action] | None = None) -> dict[str, Any]:
    return {"actions": actions or [{"type": "wait"}]}


def normalize_plan(value: Any) -> dict[str, Any]:
    if isinstance(value, list):
        value = {"actions": value}
    if not isinstance(value, dict) or not isinstance(value.get("actions"), list):
        raise ValueError("a plan must contain an actions array")
    if not all(
        isinstance(action, dict) and isinstance(action.get("type"), str)
        for action in value["actions"]
    ):
        raise ValueError("every action must have a type")
    return {"actions": value["actions"] or [{"type": "wait"}]}


@dataclass
class Decision:
    plan: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict, repr=False)


class Policy(Protocol):
    name: str

    def reset(self) -> None: ...

    def act(self, observation: Observation, *, deterministic: bool = False) -> Decision: ...


class Engine(Protocol):
    def observe(self) -> list[Observation]: ...

    def step(self, plans: list[dict[str, Any]], n_ticks: int) -> dict[str, Any]: ...


class ValueModel(Protocol):
    def value(self, observation: Observation, memory: Any = None) -> float: ...


class BeliefModel(Protocol):
    diagnostics: dict[str, Any]

    def reset(self) -> None: ...

    def update(self, observation: Observation, previous_plan: Any = None) -> None: ...

    def scenario_seeds(self, count: int) -> list[int]: ...


class Planner(Protocol):
    def reset(self) -> None: ...

    def act(self, observation: Observation, *, deterministic: bool = False) -> Decision: ...


# This allowlist is intentional: a future native checkpoint field must never become
# an accidental policy feature. Collector seeds only belong in run manifests.
PUBLIC_FIELDS = frozenset(
    {
        "schema_version",
        "rules_version",
        "tick",
        "elapsed_seconds",
        "score",
        "terminal",
        "upgrade_offers",
        "stations",
        "lines",
        "trains",
        "stock",
        "revision",
        "map",
        "mode",
    }
)


def public_observation(value: Observation, *, copy=True) -> Observation:
    from copy import deepcopy

    result = {key: item for key, item in value.items() if key in PUBLIC_FIELDS}
    nested = {
        "stations": {
            "id",
            "x",
            "y",
            "shape",
            "queue",
            "queue_visible_count",
            "pressure",
            "interchange",
        },
        "lines": {"index", "stops", "closed"},
        "trains": {"id", "line", "x", "y", "angle", "carriages", "passengers", "shinkansen"},
    }
    for name, allowed in nested.items():
        result[name] = [
            {key: item for key, item in row.items() if key in allowed}
            for row in result.get(name, [])
        ]
    if "stock" in result:
        allowed = {
            "locomotives",
            "carriages",
            "tunnels",
            "interchanges",
            "unlocked_lines",
            "shinkansens",
        }
        result["stock"] = {key: item for key, item in result["stock"].items() if key in allowed}
    # Internal readers can share immutable leaf arrays. External snapshots retain
    # the historical ownership guarantee, after stripping every private field.
    return deepcopy(result) if copy else result


def rejected(outcomes):
    if isinstance(outcomes, dict):
        return outcomes.get("accepted") is False
    if isinstance(outcomes, list):
        return any(rejected(value) for value in outcomes)
    return False
