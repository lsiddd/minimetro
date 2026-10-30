"""One toy minibatch per arm; no frozen-data benchmark, native call or rollout."""
from copy import deepcopy
from dataclasses import replace
import importlib
from pathlib import Path

import pytest
import torch

from minimetro_agent import native
from minimetro_agent.contracts import Decision
from minimetro_agent.plans import as_plan, family
from minimetro_agent.training import TrainConfig
from minimetro_agent.transport_model import TransportPolicyValue

from test_selected_group_probabilities import catalog, history, network, scene


@pytest.fixture
def benchmark(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    monkeypatch.setattr(native, "native_module", lambda: pytest.fail("toy checks must not access native"))
    monkeypatch.setattr(TransportPolicyValue, "_plan_features",
                        staticmethod(TransportPolicyValue._reference_plan_features))
    return importlib.import_module("benchmark_selected_group_ppo")


def frozen_batch(model, epsilon, *, all_wait=False, include_routes=True):
    traces, metrics = [], []
    with torch.no_grad():
        for episode in range(2):
            trace, hidden, previous = [], model.initial_state(), None
            current = scene(0)
            for index in range(3):
                before = current
                context = (history(previous[0], previous[1]) if model.config.architecture_version == 5 and previous
                           else [0.] * 32)
                actions = catalog() if episode == 0 else catalog()[1:10]
                if not include_routes:
                    actions = [action for action in actions if family(action) == "wait"]
                selected = (next(index for index, action in enumerate(actions) if family(action) == "wait")
                            if all_wait else min(index * 2 + 1, len(actions) - 1))
                encoded = model.encode_batch([before], contexts=[context])
                memory = model.memory(encoded[2], hidden)
                logits, values = model.score_batch([before], [actions], encoded, memory)
                mixture = (1 - epsilon) * logits[0].softmax(0) + epsilon * model.exploration_prior(actions)
                duration = actions[selected]["duration"] * 60
                following = scene(before["tick"] + duration)
                following["score"] = before["score"] + index + episode
                following["terminal"] = episode == 0 and index == 2
                decision = Decision(as_plan(actions[selected]), {"duration": actions[selected]["duration"]},
                                    {"catalog": actions, "action_index": selected, "hidden": hidden.clone(),
                                     "context": context, "value": float(values[0]), "exploration": epsilon,
                                     "log_probability": float(mixture[selected].clamp_min(1e-12).log())})
                trace.append({"observation": before, "next_observation": following, "decision": decision,
                              "reward": float(index + episode), "executed_ticks": duration, "teacher": None,
                              "reward_segments": [{"offset_ticks": 0, "reward": float(index + episode)}]})
                hidden, previous, current = memory, (before, actions[selected]), following
            traces.append(trace)
            metrics.append({"terminal": episode == 0, "bootstrap_value": 0. if episode == 0 else 2.})
    return traces, metrics


class RecordingAdamW(torch.optim.AdamW):
    def __init__(self, model):
        self.names = list(model.named_parameters())
        super().__init__(model.parameters(), lr=.0003)
        # Nonzero existing moments verify both Adam resume and critic rescaling.
        for _, parameter in self.names:
            self.state[parameter] = {"step": torch.tensor(7.), "exp_avg": torch.full_like(parameter, .002),
                                     "exp_avg_sq": torch.full_like(parameter, .003)}
        self.recorded_gradients = None

    def step(self, closure=None):
        self.recorded_gradients = {name: parameter.grad.detach().clone() if parameter.grad is not None else None
                                   for name, parameter in self.names}
        return super().step(closure)


@pytest.mark.parametrize("version", [4, 5])
@pytest.mark.parametrize("epsilon", [0., .005, .2, 1.])
def test_one_minibatch_matches_loss_clipped_gradients_parameters_adam_and_rng(benchmark, version, epsilon):
    full = network(version)
    full.return_scale.fill_(37.)
    partial = deepcopy(full)
    full_optimizer, partial_optimizer = RecordingAdamW(full), RecordingAdamW(partial)
    traces, metrics = frozen_batch(full, epsilon)
    untouched = deepcopy(traces)
    config = TrainConfig(algorithm="hybrid", architecture_version=version, width=8, graph_layers=1,
                         gamma=1., shaping_coefficient=0., entropy_coefficient=0., teacher_coefficient=0.,
                         auxiliary_updates=0, search=False, ppo_epochs=1, sequence_length=2, minibatch_size=16)
    torch_rng = torch.get_rng_state().clone()
    initial_scale = float(full.return_scale)
    reference = benchmark.fit_trial("full", full, full_optimizer, traces, metrics, config)
    after_full_rng = benchmark.rng_hash()
    torch.set_rng_state(torch_rng)
    actual = benchmark.fit_trial("selected", partial, partial_optimizer, traces, metrics, config)
    assert benchmark.rng_hash() == after_full_rng
    assert reference["optimizer_steps"] == actual["optimizer_steps"] == 1
    assert not reference["kl_early_stop"] and not actual["kl_early_stop"]
    for key in ("loss", "approx_kl", "clip_fraction", "advantage_std", "return_target_mean",
                "shaped_value_target_mean", "return_scale"):
        assert actual[key] == pytest.approx(reference[key], abs=5e-7, rel=2e-6), key
    assert float(full.return_scale) != initial_scale
    for name, parameter in full.state_dict().items():
        torch.testing.assert_close(parameter, partial.state_dict()[name], atol=2e-7, rtol=2e-6, msg=name)
    for name, gradient in full_optimizer.recorded_gradients.items():
        candidate = partial_optimizer.recorded_gradients[name]
        assert (gradient is None) == (candidate is None), name
        if gradient is not None:
            torch.testing.assert_close(gradient, candidate, atol=2e-6, rtol=5e-5, msg=name)
    first, second = full_optimizer.state_dict(), partial_optimizer.state_dict()
    assert first["param_groups"] == second["param_groups"]
    for parameter, state in first["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, second["state"][parameter][name], atol=2e-7, rtol=2e-6,
                                       msg=f"Adam[{parameter}].{name}")
    # Inputs, including frozen memory/logp, are never overwritten by the learner.
    for trace, original in zip(traces, untouched):
        for item, old in zip(trace, original):
            assert item["observation"] == old["observation"]
            assert item["next_observation"] == old["next_observation"]
            assert item["decision"].training["catalog"] == old["decision"].training["catalog"]
            assert item["decision"].training["context"] == old["decision"].training["context"]
            torch.testing.assert_close(item["decision"].training["hidden"], old["decision"].training["hidden"])
            assert item["decision"].training["log_probability"] == old["decision"].training["log_probability"]
    assert full._feature_caches is partial._feature_caches is None


@pytest.mark.parametrize("version", [4, 5])
@pytest.mark.parametrize("epsilon", [0., 1.])
@pytest.mark.parametrize("include_routes", [True, False])
def test_all_selected_wait_preserves_adam_present_zero_only_when_full_uses_routes(
        benchmark, version, epsilon, include_routes):
    full = network(version)
    partial = deepcopy(full)
    first, second = RecordingAdamW(full), RecordingAdamW(partial)
    traces, metrics = frozen_batch(full, epsilon, all_wait=True, include_routes=include_routes)
    config = TrainConfig(algorithm="hybrid", architecture_version=version, shaping_coefficient=0.,
                         entropy_coefficient=0., teacher_coefficient=0., auxiliary_updates=0, search=False,
                         ppo_epochs=1, sequence_length=2, minibatch_size=16)
    rng = torch.get_rng_state().clone()
    a = benchmark.fit_trial("full", full, first, traces, metrics, config)
    after = benchmark.rng_hash()
    torch.set_rng_state(rng)
    b = benchmark.fit_trial("selected", partial, second, traces, metrics, config)
    assert benchmark.rng_hash() == after
    assert a["optimizer_steps"] == b["optimizer_steps"] == 1
    for (name, value), (_, candidate) in zip(full.named_parameters(), partial.named_parameters()):
        torch.testing.assert_close(value, candidate, atol=2e-7, rtol=2e-6, msg=name)
        left, right = first.recorded_gradients[name], second.recorded_gradients[name]
        assert (left is None) == (right is None), name
        if left is not None:
            torch.testing.assert_close(left, right, atol=2e-6, rtol=5e-5, msg=name)
    route = "route_segments.0.weight"
    assert (second.recorded_gradients[route] is not None) == include_routes
    if include_routes:
        assert second.recorded_gradients[route].count_nonzero() == 0
    # Auxiliary heads are absent from both graphs and must keep None, not zero.
    assert second.recorded_gradients["q_heads.0.0.weight"] is None
    assert first.state_dict()["param_groups"] == second.state_dict()["param_groups"]
    for key, values in first.state_dict()["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(value, second.state_dict()["state"][key][name], atol=2e-7, rtol=2e-6)


def test_kl_guard_stops_both_paths_before_adam_step_without_retuning(benchmark):
    full = network(4)
    full.return_scale.fill_(37.)
    partial = deepcopy(full)
    first, second = RecordingAdamW(full), RecordingAdamW(partial)
    traces, metrics = frozen_batch(full, .005)
    for trace in traces:
        for item in trace:
            item["decision"].training["log_probability"] += 1.
    config = TrainConfig(algorithm="hybrid", architecture_version=4, shaping_coefficient=0.,
                         entropy_coefficient=0., teacher_coefficient=0., auxiliary_updates=0, search=False,
                         ppo_epochs=1, sequence_length=2, minibatch_size=16)
    rng = torch.get_rng_state().clone()
    a = benchmark.fit_trial("full", full, first, traces, metrics, config)
    after = benchmark.rng_hash()
    torch.set_rng_state(rng)
    b = benchmark.fit_trial("selected", partial, second, traces, metrics, config)
    assert benchmark.rng_hash() == after
    assert a["optimizer_steps"] == b["optimizer_steps"] == 0
    assert a["kl_early_stop"] and b["kl_early_stop"]
    assert first.recorded_gradients is second.recorded_gradients is None
    assert benchmark.state_hash(full.state_dict()) == benchmark.state_hash(partial.state_dict())
    assert benchmark.tree_hash(first.state_dict()) == benchmark.tree_hash(second.state_dict())


@pytest.mark.parametrize("mismatch", ["optimizer_steps", "final_rng_sha256", "initial_optimizer_sha256", "numeric_parity"])
def test_update_or_rng_mismatch_is_incomparable_even_when_fake_timing_is_fast(benchmark, mismatch):
    states = [{"weight": torch.tensor([1.])} for _ in benchmark.ORDER]
    rows = [{"mode": mode, "learner_seconds": 2. if mode == "full" else 1.,
             "update": {"optimizer_steps": 1, "epochs_completed": 1, "kl_early_stop": False},
             "initial_rng_sha256": "same", "final_rng_sha256": "same", "initial_optimizer_sha256": "same",
             "distance_from_trial1": benchmark.state_distance(states[0], states[index])}
            for index, mode in enumerate(benchmark.ORDER)]
    if mismatch == "optimizer_steps":
        rows[1]["update"][mismatch] = 2
    elif mismatch == "numeric_parity":
        rows[1]["distance_from_trial1"]["relative_l2"] = .1
    else:
        rows[1][mismatch] = "different"
    result = benchmark.summarize(rows, states, ["same"] * 4)
    assert not result["comparable"] and not result["speed_gate_1_5x"]
    assert mismatch in result["incomparable_reasons"]


def test_beta_zero_guard_and_explicit_execute_before_reading_real_inputs(benchmark, tmp_path):
    model = network(4)
    config = TrainConfig(algorithm="hybrid", architecture_version=4, shaping_coefficient=0.,
                         entropy_coefficient=0., teacher_coefficient=0., auxiliary_updates=0, search=False)
    with pytest.raises(ValueError, match="entropy/teacher/auxiliary/search0"):
        benchmark.validate_config(model, replace(config, entropy_coefficient=.005), [])
    with pytest.raises(SystemExit):
        benchmark.main(["--output", str(tmp_path / "never-executed.json")])
    assert not (tmp_path / "never-executed.json").exists()
