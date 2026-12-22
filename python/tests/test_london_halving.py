from itertools import permutations

import numpy as np
import pytest
from minimetro_agent.policy.london_halving import sequential_halving


def test_full_search_concentrates_its_budget_on_the_highest_returns():
    logp = np.full(16, -np.log(16))
    batches = []

    def evaluate(indices):
        batches.append(indices.tolist())
        return np.column_stack((indices, indices * 2))

    result = sequential_halving(logp, logp, 32, evaluate)
    assert batches == [list(range(16)), list(range(15, 7, -1)), [15, 14, 13, 12], [15, 14] * 2]
    np.testing.assert_array_equal(result.visits, [1] * 8 + [2] * 4 + [3] * 2 + [5] * 2)
    assert result.selected == result.policy.argmax() == 15
    assert result.policy.sum() == pytest.approx(1)
    np.testing.assert_allclose(result.value, result.policy @ result.q)
    assert result.value[0] > np.arange(16).mean()
    assert result.value[1] == pytest.approx(2 * result.value[0])


@pytest.mark.parametrize("n", [1, 2, 3, 5, 9, 16])
def test_even_the_smallest_budget_visits_every_action_and_spends_exactly_the_requested_total(n):
    prior = np.log(np.arange(1, n + 1) / sum(range(1, n + 1)))
    priority = -np.arange(n)
    for budget in {n, n + 1, 16, 23, 31, 32}:
        result = sequential_halving(prior, priority, budget, lambda ids: np.ones((len(ids), 2)))
        assert (result.visits >= 1).all()
        assert result.visits.sum() == budget
        assert result.selected == 0
        np.testing.assert_allclose(result.policy, np.exp(prior))


def test_mean_rollout_values_can_change_the_winner_without_reviving_eliminated_candidates():
    observations = iter(
        [
            ([0, 1, 2, 3], [[9, 0], [8, 2], [7, 3], [6, 4]]),
            ([0, 1, 0, 1], [[0, 1], [3, 2], [0, 2], [4, 2]]),
        ]
    )

    def evaluate(ids):
        expected, returns = next(observations)
        assert ids.tolist() == expected
        return returns

    prior = np.full(4, -np.log(4))
    result = sequential_halving(prior, prior, 8, evaluate, short_weight=1)
    assert result.selected == 1
    np.testing.assert_allclose(result.q, [[3, 1], [5, 2], [7, 3], [6, 4]])
    assert (result.policy > 0).all()


def test_both_horizons_affect_ranking_and_only_the_tree_policy_weights_the_value():
    prior = np.full(2, -np.log(2))

    def evaluate(ids):
        return np.array([[2, 0], [0, 2]])[ids]

    short = sequential_halving(prior, prior, 2, evaluate, short_weight=1)
    long = sequential_halving(prior, prior, 2, evaluate, short_weight=0)
    assert short.selected == 0 and long.selected == 1
    np.testing.assert_allclose(short.policy, long.policy[::-1])
    np.testing.assert_allclose(short.value, long.value[::-1])
    assert short.value[0] > short.value[1]


def test_distillation_corrects_for_the_probability_of_sampling_the_candidate_set():
    # Sum all draw orders for this unordered subset, leaving 9% outside it.
    p = np.array([0.62, 0.18, 0.1, 0.01])
    first = np.zeros(4)
    for order in permutations(range(4)):
        mass = 1
        probability = 1
        for i in order:
            probability *= p[i] / mass
            mass -= p[i]
        first[order[0]] += probability
    for priority in (np.arange(4), -np.arange(4)):
        result = sequential_halving(np.log(p), priority, 4, lambda ids: np.zeros((len(ids), 2)))
        assert result.selected == priority.argmax()
        np.testing.assert_allclose(result.policy, first / first.sum(), atol=1e-10)


def test_distillation_stays_finite_when_the_policy_assigns_negligible_mass_to_every_draw():
    logp = np.linspace(-1000, -80, 16)
    result = sequential_halving(logp, logp, 16, lambda ids: np.zeros((len(ids), 2)))
    np.testing.assert_allclose(result.policy, np.full(16, 1 / 16))


def test_bad_inputs_fail_before_rolling_out_and_invalid_returns_are_rejected():
    prior = [-1.0, -1.0]
    for scores, budget, weight in ((prior, 1, 0.5), ([1], 2, 0.5), (prior, 2, 1.1)):
        with pytest.raises(ValueError):
            sequential_halving(prior, scores, budget, None, short_weight=weight)
    for values in ([1.0, 2.0], [[1, 2], [3, np.nan]]):
        with pytest.raises(ValueError, match="returns"):
            sequential_halving(prior, prior, 2, lambda _: values)


@pytest.mark.parametrize("p", [0.01, 0.55, 0.999999])
def test_equal_returns_preserve_original_advance_mass_across_strata(p):
    for edits in (1, 13):
        logp = np.log([p * 0.1, p * 0.6, p * 0.3] + [(1 - p) * 0.01] * edits)
        result = sequential_halving(
            logp, logp, 32, lambda ids: np.zeros((len(ids), 2)), advance=np.arange(len(logp)) < 3
        )
        np.testing.assert_allclose(result.policy[:3], np.exp(logp[:3]), atol=1e-10)
        assert sum(result.policy[3:]) == pytest.approx(1 - p)


def test_visit_shrinkage_and_scale_keep_a_single_noisy_win_smaller():
    from minimetro_agent.policy.london_halving import q_improvement

    q = np.array([[1.0, 1.0], [1.0, 1.0], [-1.0, -1.0]])
    visits = np.array([1, 5, 6])
    score = q_improvement(q, visits, baseline=np.zeros(2))
    assert 0 < score[0] < score[1] and score[2] < 0
    np.testing.assert_allclose(score / 2, q_improvement(q, visits, q_std=2))
