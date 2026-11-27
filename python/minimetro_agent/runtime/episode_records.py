"""Records written to accelerated episode JSONL files and their metrics log."""

from minimetro_agent.contracts import SCHEMA_VERSION, Decision, Observation


def episode_header(seed: int, observation: Observation) -> dict[str, object]:
    return {
        "type": "episode",
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "map": observation.get("map", "London"),
        "mode": observation.get("mode", "Normal"),
    }


def recorded_behavior(decision: Decision) -> dict[str, object] | None:
    """Record the likelihood context used to sample the action."""
    if "grammar_version" not in decision.diagnostics or not decision.training:
        return None
    training = decision.training
    result = {
        "schema_version": 1,
        "catalog": training["catalog"],
        "catalog_hash": decision.diagnostics["catalog_hash"],
        "action_index": training["action_index"],
        "log_probability": training["log_probability"],
        "value": training["value"],
        "exploration": training["exploration"],
        "context": training["context"],
        "hidden": training["hidden"].detach().cpu().tolist(),
    }
    return result


def decision_record(
    decision: Decision,
    *,
    tick: int,
    observation: Observation,
    outcomes: object,
    executed_ticks: int,
    reward_segments: list[dict[str, float]],
    decision_ms: float | None = None,
    include_behavior: bool = False,
) -> dict[str, object]:
    record = {
        "type": "decision",
        "tick": tick,
        "plan": decision.plan,
        "observation": observation,
        "diagnostics": decision.diagnostics,
        "outcomes": outcomes,
        "executed_ticks": executed_ticks,
        "reward_segments": reward_segments,
        "behavior": recorded_behavior(decision) if include_behavior else None,
    }
    if decision_ms is not None:
        record["decision_ms"] = decision_ms
    return record


def append_result(store, filename, metrics):
    store.append(filename, {"type": "result", **metrics})
    store.append("metrics.jsonl", metrics)
