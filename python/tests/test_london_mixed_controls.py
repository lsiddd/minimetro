import copy
import io
import math

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.loading import load_policy
from minimetro_agent.policy.london_attention import (
    STOCK,
    WAIT,
    History,
    LondonAttention,
    frame,
    frozen_decisions,
    to_plan,
)
from minimetro_agent.policy.london_control_actions import Control
from minimetro_agent.policy.london_mixed_controls import LondonMixedControlAttention


def cities():
    b = native_module().SimBatch([6501241], 1, "London")
    try:
        o = b.observe_objects()[0]
    finally:
        b.close()
    big = copy.deepcopy(o)
    big["stations"].append(dict(big["stations"][0], id=51, x=120, y=50))
    big["lines"][0].update(stops=[1, 2, 3], closed=False)
    return [frame(o, History()), frame(big, History())]


def models():
    torch.manual_seed(913)
    spatial = LondonAttention(16, 4, 1)
    mixed = LondonMixedControlAttention(16, 4, 1)
    mixed.transfer_parent(spatial.state_dict())
    return spatial, mixed


def test_forcing_the_incumbent_matches_its_exact_frozen_decoder():
    spatial, mixed = models()
    fs = cities()
    u = np.random.default_rng(43).random((2, 6))
    with torch.no_grad():
        mixed.control_gate.bias.fill_(-1000.0)
        mixed.control_gate.weight.zero_()
    for temp in (0.0, 0.3, 1.0):
        expected = frozen_decisions(spatial, fs, u, temp)
        result = frozen_decisions(mixed, fs, u, temp)
        fast = frozen_decisions(mixed, fs, u, temp, actions_only=True)
        assert torch.equal(fast[0], expected[0])
        for a, b in zip(expected, result):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_renormalized_uniform_reuses_old_and_new_family_draw_without_extra_randomness():
    spatial, mixed = models()
    f = cities()[0]
    with torch.no_grad():
        mixed.control_gate.bias.zero_()
    u = np.array([[0.49, 0.39, 0.19, 0.29, 0.79, 0.99], [0.55, 0.11, 0.12, 0.13, 0.14, 0.15]])
    old = u.copy()
    torch_state = torch.random.get_rng_state().clone()
    result = frozen_decisions(mixed, [f, f], u, 0.3)
    for i, policy in enumerate((spatial, mixed.controls)):
        conditional = u[[i]].copy()
        conditional[:, 0] = (conditional[:, 0] - 0.5 * i) / 0.5
        expected = frozen_decisions(policy, [f], conditional, 0.3)
        assert result[0][i].tolist() == expected[0][0].tolist()
        torch.testing.assert_close(result[1][i], expected[1][0] + math.log(0.5))
        torch.testing.assert_close(result[3][i], expected[3][0] + math.log(2))
    assert np.array_equal(u, old) and torch.equal(torch_state, torch.random.get_rng_state())


def test_online_rollout_consumes_exactly_the_same_six_draws_as_the_frozen_decoder():
    _, mixed = models()
    fs = cities()
    with torch.no_grad():
        mixed.control_gate.bias.zero_()
    torch.manual_seed(62)
    online = mixed.decide(fs)
    after = torch.random.get_rng_state().clone()
    torch.manual_seed(62)
    uniforms = torch.rand((len(fs), 6), dtype=torch.float64).numpy()
    assert torch.equal(torch.random.get_rng_state(), after)
    frozen = mixed.decide(fs, uniforms=uniforms)
    for a, b in zip(online, frozen):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_ppo_ratio_is_one_on_replay_and_tracks_the_exact_gate_probability_after_a_change():
    spatial, mixed = models()
    f, large = cities()
    fs = [f, large, large, f]
    behavior = 1.35
    # Exercise both branches, nonconstant global gate logits and different-sized maps.
    with torch.no_grad():
        mixed.control_gate.weight.normal_(std=0.07)
        mixed.control_gate.bias.fill_(-0.4)
    uniform = np.random.default_rng(54).random((len(fs), 6))
    uniform[:, 0] = [0.03, 0.99, 0.06, 0.83]
    sample, old_lp, v0, _ = mixed.decide(fs, uniforms=uniform, behavior_temperature=behavior)
    which = sample[:, 0] >= int(Control.ADVANCE)
    assert which.tolist() == [False, True, False, True]
    torch_state = torch.random.get_rng_state().clone()
    again, lp, v1, ent = mixed.decide(fs, sample, behavior_temperature=behavior)
    assert torch.equal(torch_state, torch.random.get_rng_state())
    assert torch.equal(sample, again)
    torch.testing.assert_close((lp - old_lp.detach()).exp(), torch.ones(len(fs)), atol=5e-7, rtol=0)
    # Collect cities separately and then shuffle them for an optimizer minibatch.
    singles = [
        mixed.decide([f], uniforms=uniform[i : i + 1], behavior_temperature=behavior)
        for i, f in enumerate(fs)
    ]
    order = [2, 0, 3, 1]
    picked = torch.cat([singles[i][0] for i in order])
    collected_lp = torch.cat([singles[i][1] for i in order]).detach()
    with torch.enable_grad():
        _, rebatched_lp, _, _ = mixed.decide(
            [fs[i] for i in order], picked, behavior_temperature=behavior
        )
    torch.testing.assert_close(
        (rebatched_lp - collected_lp).exp(), torch.ones(len(fs)), atol=2e-6, rtol=0
    )
    torch.testing.assert_close(v0, v1)
    torch.testing.assert_close(v1[0], v1[3])
    torch.testing.assert_close(v1[1], v1[2])
    assert ent.isfinite().all()
    with torch.no_grad():
        before_logits = mixed.control_gate(mixed.encode(fs)[0][:, 0]).squeeze(-1) / behavior
        mixed.control_gate.bias.add_(0.55)
        after_logits = before_logits + 0.55 / behavior
        old_gate_prob = torch.sigmoid(torch.where(which, before_logits, -before_logits))
        new_gate_prob = torch.sigmoid(torch.where(which, after_logits, -after_logits))
        expected_ratio = new_gate_prob / old_gate_prob
        old_lp = old_lp.detach().clone()
    _, logp_new, _, _ = mixed.decide(fs, sample, behavior_temperature=behavior)
    torch.testing.assert_close((logp_new - old_lp).exp(), expected_ratio, atol=9e-7, rtol=1e-6)
    with pytest.raises(ValueError, match="branch family"):
        mixed.decide([f], [[10, 0, 0, 0, 0, 0]])


def test_gradient_reaches_gate_and_both_actors_and_critic_depends_only_on_state():
    spatial, mixed = models()
    f = cities()[0]
    # Both wait codes decode to the same command, yet they are different sampled latent actions.
    a = [[WAIT, 0, 0, 0, 0, 0], [Control.ADVANCE, 0, 0, 0, 0, 0]]
    assert to_plan(f.public, a[0]) == mixed.to_plan(f.public, a[1])
    _, lp, val, entropy = mixed.decide([f, f], a)
    torch.testing.assert_close(val[0], val[1])
    expected_value = spatial.value(spatial.encode([f])[0][:, 0]).squeeze()
    torch.testing.assert_close(val[0], expected_value)
    # An explicit PPO-style surrogate with opposite signed advantages exercises both actors.
    old_lp = lp.detach()
    loss = -((lp - old_lp).exp() * torch.tensor([1.0, -1.0])).mean() - 0.01 * entropy.mean()
    loss.backward()
    for parameter in (
        mixed.control_gate.weight,
        mixed.family.weight,
        mixed.controls.family.weight,
        mixed.blocks[0].attention.in_proj_weight,
        mixed.controls.blocks[0].attention.in_proj_weight,
    ):
        assert parameter.grad.isfinite().all() and parameter.grad.norm() > 0
    assert all(p.grad is None for p in mixed.controls.value.parameters())
    assert not mixed.controls.value[0].weight.requires_grad


def test_gate_preserves_the_joint_probability_mass_of_both_complete_interfaces():
    _, mixed = models()
    f = cities()[0]
    # The initial city has three free colors, three stations, and no actionable train.
    old = [[WAIT, 0, 0, 0, 0, 0]] + [
        [STOCK, line, a, b, 0, 0] for line in range(3) for a in range(3) for b in range(3) if a != b
    ]
    independent = [[Control.ADVANCE, 0, 0, 0, 0, k] for k in range(3)] + [
        [Control.OPEN, line, a, b, 0, 0]
        for line in range(3)
        for a in range(3)
        for b in range(3)
        if a != b
    ]
    actions = old + independent
    _, lp, _, _ = mixed.decide([f] * len(actions), actions)
    torch.testing.assert_close(lp[: len(old)].exp().sum(), torch.tensor(0.9))
    torch.testing.assert_close(lp[len(old) :].exp().sum(), torch.tensor(0.1))
    torch.testing.assert_close(lp.exp().sum(), torch.tensor(1.0))
    assert len(to_plan(f.public, old[-1])["actions"]) == 2
    assert len(mixed.to_plan(f.public, independent[-1])["actions"]) == 1


def test_checkpoint_can_include_pretrained_independent_weights_and_reload_both_branches():
    spatial, mixed = models()
    _, independent = models()
    with torch.no_grad():
        independent.controls.family.bias.add_(0.73)
        independent.controls.carriage_query.weight.mul_(2.0)
    mixed.transfer_parent(spatial.state_dict(), independent.controls.state_dict())
    assert all(
        torch.equal(v, independent.controls.state_dict()[k])
        for k, v in mixed.controls.state_dict().items()
    )
    with torch.no_grad():
        mixed.control_gate.bias.zero_()
    archive = io.BytesIO()
    torch.save(
        dict(
            architecture="london_attention_v1",
            rules=6,
            interval=100,
            iteration=0,
            evaluation_temperature=0.3,
            evaluation_rng=129,
            config=mixed.config,
            model=mixed.state_dict(),
        ),
        archive,
    )
    archive.seek(0)
    session, _ = load_policy(archive)
    assert type(session.model) is LondonMixedControlAttention
    fs = cities()
    u = np.array([[0.25, 0.51, 0.32, 0.43, 0.67, 0.89], [0.75, 0.21, 0.61, 0.63, 0.77, 0.91]])
    expected = frozen_decisions(mixed, fs, u, 0.3)
    restored = frozen_decisions(session.model, fs, u, 0.3)
    assert expected[0][0, 0] < 8 and expected[0][1, 0] >= int(Control.ADVANCE)
    for a, b in zip(expected, restored):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
