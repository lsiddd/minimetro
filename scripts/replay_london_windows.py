"""Replay the frozen seed-42 experiment from a fresh London Normal map."""

import argparse
import json
from pathlib import Path

from minimetro_agent.engine.native import RULES_VERSION, NativeBatch, native_module


def replay(policy_path: Path) -> dict:
    policy = json.loads(policy_path.read_text())
    if policy["rules_version"] != RULES_VERSION or policy["mode"] != "Normal":
        raise ValueError("the published experiment requires matching London Normal rules")
    seed = policy["training_seed"]
    interval = policy["decision_ticks"]
    windows = policy["windows"]
    weights = [policy["base_weights"], *(window["weights"] for window in windows)]
    sessions = [
        native_module().DispatchSession(
            values, interval, occupied_tunnels=policy["occupied_tunnels"]
        )
        for values in weights
    ]
    decisions = rejected = 0
    with NativeBatch([seed], city=policy["city"]) as engine:
        observation = engine.observe()[0]
        while not observation["terminal"]:
            tick = observation["tick"]
            # A later accepted change overrides earlier changes during the overlap.
            active = 0
            for index, window in enumerate(windows, 1):
                if window["start"] <= tick < window["end"]:
                    active = index
            proposals = [session.choose(observation) for session in sessions]
            plan = proposals[active]
            step = engine.step([plan], interval)
            accepted = step["outcomes"][0]["accepted"]
            for session in sessions:
                session.feedback(tick, plan, accepted)
            decisions += 1
            rejected += not accepted
            observation = step["observations"][0]
    return dict(
        seed=seed,
        score=observation["score"],
        ticks=observation["tick"],
        actions=decisions,
        rejected=rejected,
        terminal=observation["terminal"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    print(json.dumps(replay(parser.parse_args().policy), indent=2))
