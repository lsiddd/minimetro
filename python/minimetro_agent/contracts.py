"""Small, versioned contracts shared by the CLI, planners and realtime service."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

CITIES = ("London", "Procedural", "Paris", "NewYork", "Lisbon", "Osaka", "Shanghai", "Lagos")
SCHEMA_VERSION = 1
RULES_VERSION = 6
MAX_STEP_TICKS = 1_000_000
Observation = dict[str, Any]
Action = dict[str, Any]


def validate_episode_horizon(decision_ticks: int, max_ticks: int) -> None:
    for name, value in (("decision_ticks", decision_ticks), ("max_ticks", max_ticks)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if min(decision_ticks, max_ticks) > MAX_STEP_TICKS:
        raise ValueError(f"a single simulator step cannot exceed {MAX_STEP_TICKS} ticks")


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


def reset_episode_policy(policy, decision_ticks):
    """Start the policy on the host's decision interval, including option holds."""
    reset_with_interval = getattr(policy, "reset_for_interval", None)
    if reset_with_interval is None:
        policy.reset()
    else:
        reset_with_interval(decision_ticks)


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


# Only public observations may reach the policy. Collector seeds belong in run manifests.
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
        "lines": {"index", "stops", "closed", "room"},
        "trains": {"id", "line", "x", "y", "angle", "carriages", "passengers", "shinkansen"},
    }
    for name, allowed in nested.items():
        result[name] = [
            {key: item for key, item in row.items() if key in allowed}
            for row in result.get(name, [])
        ]
    service_fields = {
        "speed",
        "placement_pending",
        "passenger_service",
        "retired_track",
        "holds_tunnel",
        "active",
        "transferable",
        "from",
        "to",
        "progress",
        "eta",
        "excluded",
    }
    for raw, train in zip(value.get("trains", []), result["trains"], strict=True):
        if isinstance(raw.get("service"), dict):
            train["service"] = {k: v for k, v in raw["service"].items() if k in service_fields}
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
    # External snapshots own their nested values. Internal readers may share them.
    return deepcopy(result) if copy else result


def rejection_context(observation):
    """Public resources/topology, excluding clocks and sensor-coordinate jitter.

    Public positions are quantized under changing map zoom; normal gameplay
    does not relocate existing stations. A short TTL also bounds reuse in
    editable scenarios where positions can change without new station IDs.
    """
    return (
        observation.get("map"),
        observation.get("mode"),
        tuple(observation.get("upgrade_offers") or ()),
        tuple(sorted(observation.get("stock", {}).items())),
        tuple(
            sorted(
                (row["index"], tuple(row.get("stops", [])), bool(row.get("closed")))
                for row in observation.get("lines", [])
            )
        ),
        tuple(
            sorted(
                (row["id"], row.get("shape"), bool(row.get("interchange")))
                for row in observation.get("stations", [])
            )
        ),
        tuple(
            sorted(
                (row["id"], row.get("line"), row.get("carriages", 0), bool(row.get("shinkansen")))
                for row in observation.get("trains", [])
            )
        ),
    )


def rejected(outcomes):
    if isinstance(outcomes, dict):
        return outcomes.get("accepted") is False
    if isinstance(outcomes, list):
        return any(rejected(value) for value in outcomes)
    return False
