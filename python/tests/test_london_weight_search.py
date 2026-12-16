import numpy as np
import pytest
import torch
from minimetro_agent.learning.london_weight_search import (
    directions,
    install,
    sample_population,
    select_parents,
)
from minimetro_agent.policy.london_attention import LondonAttention


def test_terminal_search_changes_actual_attention_parameters_and_recovers_exact_parent():
    torch.manual_seed(972)
    model = LondonAttention(32, 4, 2)
    parent = {k: t.detach().clone() for k, t in model.state_dict().items()}
    basis = directions(model)
    assert len(basis) == 44
    vector = np.ones(len(basis))
    install(model, parent, basis, vector)
    for k in (0, 1):
        name = f"blocks.{k}.attention.in_proj_weight"
        difference = model.state_dict()[name] - parent[name]
        assert all(t.norm() > 0 for t in difference.chunk(3))
    install(model, parent, basis, np.zeros(len(basis)))
    assert all(torch.equal(v, parent[k]) for k, v in model.state_dict().items())


def test_antithetic_search_compares_candidates_on_shared_cities():
    center = np.array([0.2, 0.5])
    sigma = np.array([0.7, 0.3])
    rng = np.random.default_rng(11)
    pop = sample_population(rng, center, sigma, 6)
    np.testing.assert_allclose((pop[:3] + pop[3:]) / 2, np.broadcast_to(center, (3, 2)))
    with pytest.raises(ValueError):
        sample_population(rng, center, sigma, 5)
    scores = np.array([[100, 800], [165, 1010], [220, 1070], [20, 688], [60, 800], [23, 801]])
    ids, mean, spread = select_parents(scores, pop, center, sigma)
    assert list(ids) == [2, 1]
    _, other, _ = select_parents(scores + np.array([800, 23]), pop, center, sigma)
    np.testing.assert_allclose(mean, other)
    assert (spread >= 0.15).all()


def test_joint_trajectory_step_extrapolates_actual_ppo_weights_but_leaves_value_head_fixed():
    from minimetro_agent.learning.london_weight_search import trajectory_directions

    torch.manual_seed(309)
    net = LondonAttention(32, 4, 1)
    parent = {k: v.detach().clone() for k, v in net.state_dict().items()}
    ref = {k: v.clone() for k, v in parent.items()}
    for key, v in ref.items():
        if key.startswith(("q.2.", "k.2.", "ctx.2.", "value.")):
            v.add_(0.07)
    steps = trajectory_directions(parent, ref)
    assert len(steps) == 1 and steps[0][0] == "trajectory.pointer.2"
    install(net, parent, steps, [-1])
    for key, value in net.state_dict().items():
        torch.testing.assert_close(
            value, ref[key] if key.startswith(("q.2.", "k.2.", "ctx.2.")) else parent[key]
        )
