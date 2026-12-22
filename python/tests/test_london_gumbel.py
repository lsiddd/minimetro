from contextlib import closing

import numpy as np
import pytest
import torch
from minimetro_agent.engine.native import native_module
from minimetro_agent.policy.london_attention import frame
from minimetro_agent.policy.london_control_actions import control_catalog
from minimetro_agent.policy.london_controls import LondonControlAttention


def initial():
    with closing(native_module().SimBatch([6_501_241], 1)) as batch:
        return batch.observe_objects(controls=True)[0]


def test_shared_encoding_preserves_distillation_probabilities_and_gradients(monkeypatch):
    torch.manual_seed(178)
    model = LondonControlAttention(16, 4, 1, legality=True)
    f = frame(initial(), model.new_history())
    actions = control_catalog(f, True).copy()
    frames = [f] * len(actions)
    expected = model.decide(frames, actions)[1]
    probe = model.blocks[0].attention.in_proj_weight
    target = torch.softmax(torch.arange(len(actions), dtype=torch.float), 0)
    grad = torch.autograd.grad(expected @ target, probe)[0]

    encoded = tuple(x.expand(len(actions), -1, -1) for x in model.encode([f]))
    monkeypatch.setattr(model, "encode", lambda *_: pytest.fail("repeated the root encoder"))
    actual = model.decide(frames, actions, encoded=encoded)[1]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual @ target, probe)[0], grad)
    assert grad.norm().item() > 0
    with pytest.raises(ValueError, match="replayed control"):
        model.decide([f], encoded=encoded)
    with pytest.raises(ValueError, match="replayed control"):
        model.decide([f], actions[:1], encoded=encoded)


def test_candidate_beam_encodes_once_and_matches_full_autoregressive_support(monkeypatch):
    torch.manual_seed(54)
    model = LondonControlAttention(16, 4, 1, legality=True)
    o = initial()
    o["lines"][0].update(stops=[1, 2], closed=False)
    o["trains"] = [
        dict(
            id=89 + k,
            line=0,
            x=2,
            y=3,
            angle=0,
            carriages=c,
            passengers=[[]] + [["Circle"]] * c,
            shinkansen=False,
        )
        for k, c in enumerate((2, 1, 0))
    ]
    o["stock"].update(carriages=2, interchanges=2)
    f = frame(o, model.new_history())
    catalog = control_catalog(f, True)
    calls = []
    encode = model.encode

    def traced(fs):
        calls.append(len(fs))
        return encode(fs)

    rng = torch.get_rng_state()
    with monkeypatch.context() as patch:
        patch.setattr(model, "encode", traced)
        patch.setattr(model.critic, "forward", lambda *_: pytest.fail("used the private critic"))
        actions, logp, scores = model.gumbel_candidates(
            f, 16, np.random.default_rng(63), temperature=0.47
        )
    assert calls == [1] and f.memory[-1].hidden is not None
    assert torch.equal(torch.get_rng_state(), rng)
    assert actions.shape == (16, 6) and actions.dtype == np.int64
    assert len(set(map(tuple, actions))) == len(actions)
    assert np.all(np.diff(scores) < 0)
    replay = model.decide([f] * len(actions), actions, behavior_temperature=0.47)
    np.testing.assert_allclose(logp, replay[1].detach().numpy(), atol=2e-6)
    compact = frame(o, model.new_history())
    saved = model.gumbel_candidates(
        compact, 16, np.random.default_rng(63), temperature=0.47, compact=True
    )
    np.testing.assert_array_equal(saved[0], actions)
    assert ("london-controls", True) not in compact.legal
    (lp,) = model.decide(
        [compact] * 16, actions[::-1].copy(), behavior_temperature=0.47, logp_only=True
    )
    torch.testing.assert_close(lp, replay[1].flip(0))

    full, logp, scores = model.gumbel_candidates(f, 100, np.random.default_rng(1))
    assert set(map(tuple, full)) == set(map(tuple, catalog))
    assert len(full) == len(catalog)
    assert np.exp(logp).sum() == pytest.approx(1.0)
    assert np.all(np.diff(scores) < 0)
    replay = model.decide([f] * len(full), full)
    np.testing.assert_allclose(logp, replay[1].detach().numpy(), atol=2e-6)
    compact = frame(o, model.new_history())
    saved = model.gumbel_candidates(compact, 100, np.random.default_rng(1), compact=True)
    np.testing.assert_array_equal(saved[0], full)
    assert ("london-controls", True) not in compact.legal
    (lp,) = model.decide([compact] * len(full), full[::-1].copy(), logp_only=True)
    torch.testing.assert_close(lp, replay[1].flip(0))


def test_gumbel_handles_forced_and_weekly_choices_and_reproduces_scores():
    model = LondonControlAttention(16, 4, 1, legality=True)
    obs = initial()
    for offers in (["Carriage", "Interchange"], ["Line"]):
        f = frame(dict(obs, upgrade_offers=offers), model.new_history())
        first = model.gumbel_candidates(f, 16, np.random.default_rng(156))
        again = model.gumbel_candidates(f, 16, np.random.default_rng(156))
        for actual, expected in zip(first, again, strict=True):
            np.testing.assert_array_equal(actual, expected)
        actions, logp, scores = first
        assert len(actions) == len(offers)
        assert np.exp(logp).sum() == pytest.approx(1.0)
        assert np.isfinite(scores).all()
        if len(actions) == 1:
            (lp,) = model.decide([f], actions, logp_only=True)
            (grad,) = torch.autograd.grad(lp.sum(), model.blocks[0].attention.in_proj_weight)
            assert lp.item() == 0 and grad.count_nonzero() == 0
    with pytest.raises(ValueError, match="candidate"):
        model.gumbel_candidates(f, 0, np.random.default_rng(0))
    with pytest.raises(ValueError, match="temperature"):
        model.gumbel_candidates(f, 1, np.random.default_rng(0), temperature=float("inf"))


def test_beam_conditions_on_prefix_maxima_before_pruning_competing_families():
    from minimetro_agent.policy.london_gumbel_beam import GumbelBeam

    class Draws:
        times = iter(([2, 5], [8, 7, 11, 2]))

        def gumbel(self, loc):
            return -np.log(next(self.times))

    beam = GumbelBeam(2, Draws())
    catalog = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    _, remaining, owners = beam.expand(
        torch.zeros(1, 2), np.ones((1, 2), bool), catalog, None, 0, 0
    )
    _, remaining, owners = beam.expand(
        torch.zeros(2, 2), np.ones((2, 2), bool), remaining, owners, 1, 0
    )
    # The conditioned arrival times are [3, 2, 14, 5], so both leaves of prefix 0 survive.
    np.testing.assert_array_equal(remaining[owners.argsort()], [[0, 1], [0, 0]])
    np.testing.assert_allclose(beam.scores, -np.log([2, 3]))
    np.testing.assert_allclose(beam.logp, np.log([0.25, 0.25]))


def test_indexed_search_candidates_match_expanded_inputs_and_gradients():
    torch.manual_seed(900)
    model = LondonControlAttention(16, 4, 1, legality=True)
    city = initial()
    other = dict(city, upgrade_offers=["Line", "Interchange"])
    roots = [frame(o, model.new_history()) for o in (city, other)]
    owner = torch.tensor([1, 0, 1, 0, 0] * 4)
    frames = [roots[i] for i in owner]
    actions = np.stack([control_catalog(f, True)[-1] for f in frames])
    z, raw = model.encode(roots)
    (full,) = model.decide(frames, actions, encoded=(z[owner], raw[owner]), logp_only=True)
    (indexed,) = model.decide(frames, actions, encoded=(z, raw), encoded_rows=owner, logp_only=True)
    torch.testing.assert_close(full, indexed)
    inputs = (z, model.k[1].weight, model.k[2].weight)
    expected = torch.autograd.grad(full.mean(), inputs)
    actual = torch.autograd.grad(indexed.mean(), inputs)
    for original, shared in zip(expected, actual, strict=True):
        torch.testing.assert_close(original, shared)
    with pytest.raises(ValueError, match="root index"):
        model.decide(frames, actions, encoded=(z, raw), encoded_rows=owner - 1, logp_only=True)


@pytest.mark.parametrize("k", [4, 16])
def test_rare_advance_durations_survive_with_full_joint_likelihood(k):
    from minimetro_agent.policy.london_control_actions import Control

    model = LondonControlAttention(16, 4, 1, True)
    with torch.no_grad():
        model.family.bias[0] = -40
    f = frame(initial(), model.new_history())
    actions, lp, scores = model.gumbel_candidates(f, k, np.random.default_rng(3), compact=True)
    assert len(actions) == k and np.all(np.diff(scores) < 0)
    assert sorted(actions[actions[:, 0] == Control.ADVANCE, 5]) == [0, 1, 2]
    (joint,) = model.decide([f] * k, actions, logp_only=True)
    np.testing.assert_allclose(lp, joint.detach().numpy(), atol=1e-5)
