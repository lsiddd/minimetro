"""Public service reachability, fitting, and checkpoint behavior in both training phases."""

from dataclasses import replace

import numpy as np
import torch
from minimetro_agent.artifacts.checkpoints import CheckpointStore
from minimetro_agent.engine.native import NativeBatch, native_module
from minimetro_agent.features.service_plans import service_plans
from minimetro_agent.learning.afterstate import AfterstateTrainConfig
from minimetro_agent.policy.afterstate import (
    AfterstateConfig,
    AfterstateModel,
    AfterstatePolicy,
    afterstate_features,
)
from minimetro_agent.policy.loading import export_policy, load_policy
from minimetro_agent.runtime.configuration import resolve_config
from minimetro_agent.runtime.training import train


def test_descriptors_charge_boarding_wait_and_transfer_wait():
    with NativeBatch([30]) as engine:
        obs = engine.observe()[0]
    stations = [
        {**obs["stations"][0], "id": n, "x": 100.0 * n, "y": 0.0, "shape": s, "queue": []}
        for n, s in enumerate(("Circle", "Square", "Triangle"))
    ]
    obs = {
        **obs,
        "stations": stations,
        "trains": [],
        "lines": [
            {"index": 0, "stops": [0, 1], "closed": False},
            {"index": 1, "stops": [1, 2], "closed": False},
        ],
    }

    def candidate(*actions):
        return {"type": "plan", "family": "route_fleet", "actions": list(actions)}

    train0 = {"type": "deploy_train", "line": 0}
    train1 = {"type": "deploy_train", "line": 1}
    features = afterstate_features(
        obs,
        [
            candidate({"type": "wait"}),
            candidate(train0),
            candidate(train0, train1),
            candidate({"type": "set_line", "line": 0, "stops": [0, 1, 2], "closed": False}, train0),
        ],
    )
    assert np.array_equal(features[0, :45], np.zeros(45))
    assert features[:, 1].tolist() == [0, 2, 3, 3]
    assert features[:, 2].tolist() == [0, 0, 1, 0]
    assert features[:, 19].tolist() == [0, 2, 6, 6]
    # From Circle, one direct ride has cost 1.25 travel + 1.25 wait.
    # The transfer to Triangle pays for each of these rides.
    assert np.isclose(features[2, 32], 1 / (1 + 2.5) + 1 / (1 + 5.0) - 2 / (1 + 1e8))
    assert np.isclose(features[3, 32], 1 / (1 + 3.75) + 1 / (1 + 5.0) - 2 / (1 + 1e8))


def test_resume_carries_counterfactual_data_through_an_actor_generation(tmp_path):
    cfg = AfterstateTrainConfig(
        bootstrap_episodes=2,
        bootstrap_catalog=24,
        branch_ticks=2400,
        branch_width=12,
        episodes=4,
        population_size=2,
        scenarios_per_candidate=1,
        decision_ticks=300,
        max_ticks=1,
        workers=2,
        simulation_workers=1,
        catalog_limit=32,
        validation_every=0,
    )
    assert isinstance(resolve_config({"algorithm": "afterstate"}), AfterstateTrainConfig)
    full = train(cfg, directory=tmp_path / "full")
    run = train(replace(cfg, episodes=1), directory=tmp_path / "resume")
    partial, _ = CheckpointStore(run).read()
    assert partial["cem_learner"]["bootstrap_games"] == 1
    assert partial["model_state"]["critic"].count_nonzero()
    assert partial["cem_learner"]["scores"] == []
    train(cfg, resume=run)
    left, _ = CheckpointStore(full).read()
    right, _ = CheckpointStore(run).read()
    for name in ("weights", "critic"):
        assert torch.equal(left["model_state"][name], right["model_state"][name])
    for name in ("precision", "target", "population", "spread"):
        assert torch.equal(left["cem_learner"][name], right["cem_learner"][name])
    assert right["cem_learner"]["generations"] == 1
    assert right["cem_learner"]["bootstrap_games"] == 2
    assert right["cem_learner"]["seeds"] == left["cem_learner"]["seeds"]
    exported = export_policy(run, tmp_path / "policy.pt")
    policy, payload = load_policy(exported)
    assert isinstance(policy, AfterstatePolicy) and policy.decision_ticks == 300
    assert "cem_learner" not in payload
    with NativeBatch([14]) as engine:
        observation = engine.observe()[0]
    decision = policy.act(observation)
    policy.reset()
    assert decision.plan == policy.act({**observation, "private_rng": object()}).plan
    assert (
        decision.training["catalog"][decision.training["action_index"]]["actions"]
        == decision.plan["actions"]
    )
    replayed = service_plans(observation, limit=32, seed=13)
    assert len(replayed) <= 32 and any(c["family"] == "wait" for c in replayed)


def test_public_rail_preview_matches_independent_zero_tick_commands():
    with NativeBatch([22]) as city:
        obs = city.observe()[0]
        ids = [s["id"] for s in obs["stations"]]

        def route(stops):
            return {"actions": [{"type": "set_line", "line": 0, "stops": stops, "closed": False}]}

        plans = [route([ids[0], ids[0]]), route(ids[:2]), {"actions": [{"type": "wait"}]}]
        with NativeBatch.scenarios(obs, [285747] * len(plans)) as scenarios:
            result = scenarios.step(plans, 0)
        expected = [i for i, outcome in enumerate(result["outcomes"]) if outcome["accepted"]]
        assert expected[0] == 1
        assert native_module().public_scenario_choice(obs, plans, 285747) == expected[0]
        assert native_module().public_scenario_choice(obs, plans[:1], 285747) is None
        assert city.observe()[0] == obs


def test_complete_occupancy_search_reaches_a_valid_edit_beyond_the_shortlist():
    with NativeBatch([23]) as engine:
        obs = engine.observe()[0]
    ids = [station["id"] for station in obs["stations"]]
    edit = {"type": "set_line", "line": 0, "stops": ids[:2], "closed": False}
    candidates = [
        {
            "type": "plan",
            "family": "recall_train",
            "actions": [{"type": "recall_train", "line": i}],
            "duration": 1,
        }
        for i in range(4)
    ] + [
        {"type": "plan", "family": "extend", "actions": [edit], "duration": 1},
        {"type": "plan", "family": "wait", "actions": [{"type": "wait"}], "duration": 1},
    ]

    class FixedRanking(AfterstatePolicy):
        def candidates(self, observation):
            return candidates

        def ranked(self, observation, options):
            return list(range(len(options))), {}

    restricted = FixedRanking(AfterstateModel(AfterstateConfig(verify_occupied_tracks=True)))
    complete = FixedRanking(
        AfterstateModel(AfterstateConfig(verify_occupied_tracks=True, occupancy_shortlist=0))
    )
    assert restricted.act(obs).plan["actions"] == [{"type": "wait"}]
    assert complete.act(obs).plan["actions"] == [edit]
