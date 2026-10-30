"""Finite categorical identities and a variance counterexample; no simulator."""
import math

import pytest
import torch

from minimetro_agent.entropy_estimators import conditional_importance_kl, naive_importance_kl


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


def metadata(theta, sizes, q_group, epsilon):
    """Enumerate one action per replicated graph, all sharing the same logits."""
    groups = len(sizes)
    parent = theta[:groups].log_softmax(0)
    locals_, offset = [], groups
    for size in sizes:
        locals_.append(theta[offset:offset + size].log_softmax(0))
        offset += size
    assert offset == theta.numel()
    choices = [(group, index) for group, size in enumerate(sizes) for index in range(size)]
    batch = len(choices)
    prior = theta.new_tensor(q_group).log()
    policy_logp = torch.stack([parent[group] + locals_[group][index] for group, index in choices])
    logq = torch.stack([prior[group] - math.log(sizes[group]) for group, _ in choices])
    eps = theta.new_tensor(epsilon)
    logmu = torch.logaddexp(torch.log1p(-eps) + policy_logp, eps.log() + logq)
    result = {"policy_log_probability": policy_logp, "log_prior": logq,
              "log_probability": logmu.clamp_min(math.log(1e-12)),
              "group_policy_log_probabilities": parent.repeat(batch),
              "group_log_priors": prior.repeat(batch),
              "group_graph_indices": torch.arange(batch).repeat_interleave(groups),
              "selected_group_indices": torch.tensor([group + graph * groups for graph, (group, _) in enumerate(choices)]),
              "group_sizes": torch.tensor(sizes).repeat(batch),
              "conditional_log_probabilities": tuple(locals_[group] for group, _ in choices),
              "selected_local_indices": torch.tensor([index for _, index in choices])}
    return result, logmu


def parameters(values):
    return torch.tensor(values, dtype=torch.float64, requires_grad=True)


@pytest.mark.parametrize("epsilon", [0., .005, .2, 1.])
@pytest.mark.parametrize("same_behavior", [False, True])
def test_exhaustive_values_and_all_gradients_equal_exact_kl(epsilon, same_behavior):
    theta = parameters([.7, -.4, .1, .8, -.3, -.1, .9, .2, .5])
    old = theta.detach() if same_behavior else theta.new_tensor([-.2, .6, .3, -.4, .2, .7, -.3, .1, -.2])
    data, logmu = metadata(theta, [2, 3, 1], [.25, .25, .5], epsilon)
    _, old_logmu = metadata(old, [2, 3, 1], [.25, .25, .5], epsilon)
    exact = (logmu.exp() * (logmu - data["log_prior"])).sum()
    exact_gradient, = torch.autograd.grad(exact, theta, retain_graph=True)
    for estimator in (naive_importance_kl, conditional_importance_kl):
        output = estimator(data, old_logmu, epsilon)
        expected = (old_logmu.exp() * output["estimate"]).sum()
        gradient, = torch.autograd.grad(expected, theta, retain_graph=True)
        torch.testing.assert_close(expected, exact, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(gradient, exact_gradient, rtol=1e-12, atol=1e-12)
        assert not output["nonfinite"].any()
        if epsilon == 1:
            torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0., atol=1e-14)
    conditional = conditional_importance_kl(data, old_logmu, epsilon)
    assert conditional["conditional_kl"][-1] == 0  # The last group is a singleton.


def test_conditional_estimator_can_have_higher_value_and_gradient_variance():
    # Rare group has16 plans and is nearly deterministic. Its conditional KL
    # anticorrelates with the parent log density ratio: smoothing is not monotone.
    theta = parameters([math.log(16), 0., 0., 25.] + [0.] * 15)
    data, logmu = metadata(theta, [1, 16], [.5, .5], .005)
    old_logmu, behavior = logmu.detach(), logmu.detach().exp()
    results = []
    for estimator in (naive_importance_kl, conditional_importance_kl):
        values = estimator(data, old_logmu, .005)["estimate"]
        expected = (behavior * values).sum()
        gradients = torch.stack([torch.autograd.grad(value, theta, retain_graph=True)[0] for value in values])
        mean_gradient = (behavior[:, None] * gradients).sum(0)
        value_variance = (behavior * (values - expected).square()).sum()
        gradient_variance = (behavior[:, None] * (gradients - mean_gradient).square()).sum()
        results.append((value_variance.detach(), gradient_variance.detach()))
    assert results[0][0].item() == pytest.approx(.08218279345776563)
    assert results[1][0].item() == pytest.approx(.35980531708707514)
    assert results[1][0] > results[0][0]
    assert results[1][1] > results[0][1]


def test_current_equals_old_removes_local_value_noise_but_not_gradient_noise():
    theta = parameters([.7, -.4, .1, .8, -.3, -.1, .9, .2, .5])
    data, logmu = metadata(theta, [2, 3, 1], [.25, .25, .5], .2)
    values = conditional_importance_kl(data, logmu.detach(), .2)["estimate"]
    torch.testing.assert_close(values[0], values[1], rtol=0., atol=1e-15)
    a, = torch.autograd.grad(values[0], theta, retain_graph=True)
    b, = torch.autograd.grad(values[1], theta, retain_graph=True)
    assert (a - b).abs().max() > .001


def test_kl_recomputes_unfloored_probability_instead_of_using_ppo_floor():
    theta = parameters([0., -80., 0.])
    data, logmu = metadata(theta, [2], [1.], 0.)
    assert data["log_probability"][0] > logmu[0]
    for estimator in (naive_importance_kl, conditional_importance_kl):
        result = estimator(data, logmu.detach(), 0.)
        torch.testing.assert_close(result["log_probability"], logmu, rtol=0., atol=0.)
        torch.testing.assert_close(result["importance_weights"], torch.ones(2, dtype=theta.dtype))


def test_large_and_nonfinite_weights_are_reported_without_clipping():
    theta = parameters([.1, .3, -.2])
    data, logmu = metadata(theta, [2], [1.], 0.)
    for estimator in (naive_importance_kl, conditional_importance_kl):
        result = estimator(data, logmu.detach() - math.log(1000), 0.)
        assert result["large_weights"].all()
        torch.testing.assert_close(result["importance_weights"], theta.new_full((2,), 1000.))
        assert not result["nonfinite"].any()
        overflow = estimator(data, logmu.detach() - 1000., 0.)
        assert overflow["nonfinite"].all() and torch.isinf(overflow["importance_weights"]).all()


@pytest.mark.parametrize("epsilon", [-.01, 1.01, float("nan"), float("inf")])
def test_invalid_epsilon_is_rejected(epsilon):
    theta = parameters([.1, .3, -.2])
    data, logmu = metadata(theta, [2], [1.], 0.)
    with pytest.raises(ValueError, match="epsilon must"):
        naive_importance_kl(data, logmu.detach(), epsilon)


def test_behavior_must_be_frozen_and_group_members_must_be_complete():
    theta = parameters([.1, .3, -.2])
    data, logmu = metadata(theta, [2], [1.], .2)
    with pytest.raises(ValueError, match="must be frozen"):
        naive_importance_kl(data, logmu, .2)
    invalid = {**data, "conditional_log_probabilities": (data["conditional_log_probabilities"][0][:1],) * 2}
    with pytest.raises(ValueError, match="every local plan"):
        conditional_importance_kl(invalid, logmu.detach(), .2)
    invalid = {**data, "selected_group_indices": torch.tensor([1, 0])}
    with pytest.raises(ValueError, match="belong to their graphs"):
        conditional_importance_kl(invalid, logmu.detach(), .2)
