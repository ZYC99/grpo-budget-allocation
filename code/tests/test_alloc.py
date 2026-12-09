"""Unit tests for the pure parts: posterior, allocation rules, weight control. `python -m pytest tests -q`"""
import numpy as np
import pytest

from alloc.posterior import BetaPosterior
from alloc.rules import (allocate_extra, fisher_allocation, hit_allocation, integer_allocation, same_outcome_prob, scores,
                         select_prompts)
from alloc.weighting import prompt_weights, sample_scale


# ---------------------------------------------------------------- posterior
def test_posterior_prior_and_pilot():
    post = BetaPosterior(discount=0.5)
    assert np.allclose(post.mean([1, 2]), 0.5)  # Beta(1,1)
    assert np.allclose(post.mean([1], [3], [4]), (1 + 3) / (2 + 4))  # pilot not committed
    assert len(post) == 0


def test_posterior_informative_prior_separates_all_wrong_pilot():
    post = BetaPosterior(prior_a=0.81, prior_b=5.29)
    p_wrong, p_half = post.mean([1, 2], [0, 2], [4, 4])
    flat_wrong, flat_half = BetaPosterior().mean([1, 2], [0, 2], [4, 4])
    ratio = lambda a, b: (a * (1 - a)) / (b * (1 - b))  # noqa: E731
    assert ratio(p_wrong, p_half) < ratio(flat_wrong, flat_half) < 1


def test_posterior_discount():
    post = BetaPosterior(discount=0.5)
    post.update([7], [8], [8])  # 8/8 right
    post.update([7], [0], [8])  # then 0/8: old evidence halves
    a, b = post.params([7])
    assert a[0] == pytest.approx(1 + 4) and b[0] == pytest.approx(1 + 8)


# ---------------------------------------------------------------- rules
def test_integer_allocation_sums_and_caps():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.integers(1, 50)
        score = rng.random(n) * (rng.random(n) > 0.3)
        cap = int(rng.integers(1, 13))
        budget = int(rng.integers(0, 4 * n + 1))
        out = integer_allocation(score, budget, cap)
        assert out.sum() == min(budget, cap * n)
        assert out.min() >= 0 and out.max() <= cap


def test_integer_allocation_proportional():
    out = integer_allocation([1, 1, 2], 8, cap=100)
    assert out.tolist() == [2, 2, 4]


def test_integer_allocation_spill_over_cap():
    out = integer_allocation([10, 1, 1], 12, cap=6)  # first item wants 10, capped at 6
    assert out.tolist() == [6, 3, 3]


def test_scores_shapes():
    p = np.array([0.0, 0.1, 0.5, 1.0])
    assert np.allclose(scores("p1p", p), p * (1 - p))
    assert np.allclose(scores("neyman", p), np.sqrt(p * (1 - p)))
    assert scores("neyman", p)[1] / scores("neyman", p)[2] > scores("p1p", p)[1] / scores("p1p", p)[2]


def test_budget_is_fixed_per_step():
    p = np.random.default_rng(1).random(128)
    for rule in ("uniform", "p1p", "neyman"):
        extra = allocate_extra(rule, p, budget=128 * 4, cap=12)
        assert extra.sum() == 128 * 4


def test_same_outcome_prob_matches_integral():
    rng = np.random.default_rng(3)
    p = rng.beta(2.0, 5.0, 2_000_000)
    wrong, right = same_outcome_prob(2.0, 5.0, 6)
    assert wrong == pytest.approx(((1 - p) ** 6).mean(), abs=2e-3)
    assert right == pytest.approx((p ** 6).mean(), abs=2e-3)


def test_hit_allocation_spends_exactly_and_respects_cap():
    rng = np.random.default_rng(4)
    for _ in range(100):
        n = int(rng.integers(1, 40))
        s = rng.integers(0, 5, n)
        a, b = 0.5 + s, 0.5 + 4 - s
        cap = int(rng.integers(1, 13))
        budget = int(rng.integers(0, 4 * n + 1))
        out = hit_allocation(a, b, s, 4, budget, cap)
        assert out.sum() == min(budget, cap * n) and out.min() >= 0 and out.max() <= cap


def test_hit_allocation_skips_mixed_pilots_until_gains_run_out():
    s = np.array([2, 0, 4])  # mixed, all wrong, all right
    a, b = 0.5 + s, 0.5 + 4 - s
    out = hit_allocation(a, b, s, 4, budget=6, cap=12)
    assert out[0] == 0 and out[1] > 0 and out[2] > 0


def test_hit_allocation_is_optimal_on_a_small_case():
    s = np.array([0, 0, 4, 0])
    a = np.array([0.5, 1.5, 4.5, 0.6])
    b = np.array([4.5, 6.0, 0.5, 9.0])

    def value(x):
        total = 0.0
        for i, m in enumerate(x):
            wrong, right = same_outcome_prob(a[i], b[i], int(m))
            total += 1 - (wrong if s[i] == 0 else right)
        return total

    best = max(value(x) for x in np.ndindex(7, 7, 7, 7) if sum(x) == 6)
    assert value(hit_allocation(a, b, s, 4, 6, 6)) == pytest.approx(best)


def test_fisher_allocation_spends_exactly_and_respects_cap():
    rng = np.random.default_rng(0)
    for _ in range(50):
        m = int(rng.integers(1, 40))
        a, b = rng.uniform(0.5, 5, m), rng.uniform(0.5, 5, m)
        budget, cap = int(rng.integers(0, 6 * m)), int(rng.integers(1, 13))
        extra = fisher_allocation(a, b, budget, cap)
        assert extra.sum() == min(budget, cap * m) and extra.max(initial=0) <= cap and extra.min(initial=0) >= 0
        assert ((extra > 0) & (extra < cap)).sum() <= 1  # bang-bang: at most one partly served prompt


def test_fisher_allocation_serves_the_most_uncertain_prompts_first():
    # posterior after a pilot of 4 under Jeffreys: 0/4, 1/4, 2/4, 3/4, 4/4 right
    s = np.array([0, 1, 2, 3, 4])
    extra = fisher_allocation(0.5 + s, 0.5 + 4 - s, budget=20, cap=12)
    assert extra.tolist() == [0, 8, 12, 0, 0]  # 2/4 first, then the earlier of the tied 1/4 and 3/4


def test_fisher_allocation_maximises_expected_information():
    rng = np.random.default_rng(1)
    a, b = rng.uniform(0.5, 4, 5), rng.uniform(0.5, 4, 5)
    gain = a * b / ((a + b) * (a + b + 1))
    budget, cap, best = 7, 4, -1.0
    for cand in np.ndindex(*(cap + 1,) * 5):  # every split of the budget
        if sum(cand) == budget:
            best = max(best, float(np.dot(cand, gain)))
    assert np.dot(fisher_allocation(a, b, budget, cap), gain) == pytest.approx(best)


def test_select_prompts_prefers_uncertain_and_keeps_order_on_ties():
    a = np.array([0.5, 0.5, 4.5, 8.5, 0.5])  # no history, all wrong, mixed, all right, no history
    b = np.array([0.5, 8.5, 4.5, 0.5, 0.5])
    assert select_prompts(a, b, 8, 3).tolist() == [2, 0, 4]


# ---------------------------------------------------------------- weighting
def _toy_batch():
    # prompt a: 2 responses of 10 tokens; prompt b: 6 responses of 30 tokens
    uid = np.array(["a"] * 2 + ["b"] * 6)
    tok = np.array([10] * 2 + [30] * 6)
    return uid, tok


def test_implicit_weights_follow_tokens():
    uid, tok = _toy_batch()
    pw = prompt_weights(sample_scale("implicit", tok), uid, tok)
    assert np.allclose(pw, [20 / 200, 180 / 200])  # n_q x mean length: 2x10 vs 6x30


def test_corrected_removes_only_the_count_factor():
    uid, tok = _toy_batch()
    n = np.array([2] * 2 + [6] * 6)
    s = sample_scale("corrected", tok, counts=n)
    assert np.allclose(prompt_weights(s, uid, tok), [0.25, 0.75])  # mean length 10 vs 30, as uniform
    assert (s * tok).sum() == pytest.approx(tok.sum())  # token-weighted mean scale is 1


def test_corrected_equals_uniform_sampling_weights():
    # same prompts sampled 4+4 uniformly: implicit weights there must equal corrected weights here
    uid_u, tok_u = np.array(["a"] * 4 + ["b"] * 4), np.array([10] * 4 + [30] * 4)
    uniform = prompt_weights(sample_scale("implicit", tok_u), uid_u, tok_u)
    uid, tok = _toy_batch()
    corrected = prompt_weights(sample_scale("corrected", tok, counts=np.array([2] * 2 + [6] * 6)), uid, tok)
    assert np.allclose(uniform, corrected)


def test_reweight_matches_target_counts():
    # uniform sampling (4 each, equal lengths) but weights from a rule that would have given 2 and 6
    uid = np.array(["a"] * 4 + ["b"] * 4)
    tok = np.full(8, 20)
    w = np.array([2 / 4] * 4 + [6 / 4] * 4)
    s = sample_scale("reweight", tok, group_weight=w)
    assert np.allclose(prompt_weights(s, uid, tok), [0.25, 0.75])
    assert (s * tok).sum() == pytest.approx(tok.sum())


def test_clipped_loss_is_homogeneous_in_positive_advantage_scale():
    # the property weight control relies on: verl's dual-clip PPO token loss scales with A
    rng = np.random.default_rng(2)
    ratio, adv = np.exp(rng.normal(0, 0.3, 1000)), rng.normal(0, 1, 1000)

    def loss(a, lo=0.2, hi=0.28, c=3.0):
        l1, l2 = -a * ratio, -a * np.clip(ratio, 1 - lo, 1 + hi)
        clipped = np.maximum(l1, l2)
        return np.where(a < 0, np.minimum(-a * c, clipped), clipped)

    for w in (0.3, 1.0, 2.7):
        assert np.allclose(loss(w * adv), w * loss(adv))
