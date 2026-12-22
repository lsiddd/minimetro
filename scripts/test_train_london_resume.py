import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from minimetro_agent.artifacts.atomic import atomic_writer
from minimetro_agent.artifacts.london_resume import (
    check_resume_settings,
    read_training_state,
    restore_training_state,
    write_training_state,
)


def test_interrupted_checkpoint_keeps_last_complete_state(tmp_path):
    path = tmp_path / "training.pt"
    path.write_bytes(b"last complete state")
    with pytest.raises(OSError, match="interrupted"), atomic_writer(path, replace=True) as stream:
        stream.write(b"partial")
        raise OSError("interrupted")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"last complete state"


def test_atomic_state_restores_optimizer_streams_and_guarded_training_settings(tmp_path):
    rng = np.random.default_rng(137)
    settings = SimpleNamespace(iterations=10, seed=137, lr=0.001, ppo_mps_encoder=False)
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / "best.pt").write_bytes(b"best policy bytes")
    parameter = torch.nn.Parameter(torch.tensor(3.0))
    optimizer = torch.optim.AdamW([parameter], lr=settings.lr)
    parameter.square().backward()
    optimizer.step()
    policy = {"iteration": 2, "model": {"example": parameter.detach()}}
    totals = dict(decisions=1823, simulations=368, simulated_ticks=441600)
    write_training_state(
        src,
        settings,
        policy,
        optimizer,
        rng,
        123,
        None,
        {"rules": 6},
        main_decisions=23,
        search_totals=totals,
    )
    state, digest = read_training_state(src / "training.pt")
    assert len(digest) == 64
    assert state["main_decisions"] == 23 and state["search_totals"] == totals
    expected = (rng.integers(1 << 32), random.random(), torch.rand(2))
    resumed_rng = np.random.default_rng(99)
    resumed_param = torch.nn.Parameter(state["policy"]["model"]["example"].clone())
    resumed_opt = torch.optim.AdamW([resumed_param])
    restore_training_state(dst, state, resumed_opt, resumed_rng)
    assert resumed_rng.integers(1 << 32) == expected[0]
    assert random.random() == expected[1]
    assert torch.equal(torch.rand(2), expected[2])
    assert (dst / "best.pt").read_bytes() == b"best policy bytes"
    for p, opt in ((parameter, optimizer), (resumed_param, resumed_opt)):
        opt.zero_grad()
        p.square().backward()
        opt.step()
    assert torch.equal(parameter, resumed_param)
    for name, value in optimizer.state[parameter].items():
        assert torch.equal(value, resumed_opt.state[resumed_param][name])
    check_resume_settings(settings, state)
    settings.iterations = 100
    check_resume_settings(settings, state)
    settings.lr = 0.1
    with pytest.raises(ValueError, match="lr"):
        check_resume_settings(settings, state)


def test_deployment_checkpoint_cannot_be_used_as_optimizer_state(tmp_path):
    p = tmp_path / "last.pt"
    torch.save(dict(architecture="london_attention_v1", iteration=3), p)
    with pytest.raises(ValueError, match="training.pt"):
        read_training_state(p)


def test_decision_budget_counts_only_main_actions_and_resumes_in_the_same_unit():
    config = SimpleNamespace(iterations=None, decisions=1000)
    state = dict(settings=vars(config).copy(), main_decisions=1050, branch_decisions=800)
    with pytest.raises(ValueError, match="--decisions"):
        check_resume_settings(config, state)
    config.decisions = 1500
    check_resume_settings(config, state)
    config.iterations, config.decisions = 5, None
    with pytest.raises(ValueError, match="iterations"):
        check_resume_settings(config, state)


def test_frozen_average_restores_online_parameters_and_continues_after_save(tmp_path):
    from minimetro_agent.learning.london_average import Average, learning_rate_factor

    model = torch.nn.Linear(3, 2)
    average = Average(model)
    for k in (2.0, 4.0):
        model.weight.data.fill_(k)
        average.update(model)
    path = tmp_path / "average.pt"
    torch.save(average.state_dict(), path)
    restored = Average(model, torch.load(path, weights_only=True))
    with pytest.raises(RuntimeError), restored.apply(model):
        assert (model.weight == 3).all()
        raise RuntimeError()
    assert (model.weight == 4).all()
    for a in (average, restored):
        a.update(model)
    torch.testing.assert_close(average.weights, restored.weights)
    factors = [learning_rate_factor(i, i - 1, 100) for i in range(1, 101)]
    assert factors[0] < factors[4] == 1
    assert factors[-1] == pytest.approx(0.1)
    assert factors[4:] == sorted(factors[4:], reverse=True)
