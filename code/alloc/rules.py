"""Allocation rules: how many extra rollouts each prompt gets after the pilot.

All rules spend exactly `budget` extra rollouts in total, so every experiment group generates the same
number of responses per step (B * G). Scores:

  p1p     n_q ∝ p(1-p)            -- the "frontier of learnability" heuristic used by existing allocators
  neyman  n_q ∝ w_q * sigma_q     -- variance-optimal (Neyman) allocation, sigma_q = sqrt(p(1-p))

`hit` is not a score: it maximises the number of groups that stop being all-right or all-wrong, the same
idea as HORA (arXiv:2605.07114) and Knapsack RL (arXiv:2509.25849). See hit_allocation.

`fisher` is not a score either: it maximises the information sum_q (n_q - 1) p_q (1 - p_q) that the batch
carries about a gradient direction shared by all prompts (research/EVAL_20261110.md, section 3.1). See
fisher_allocation.
"""
import heapq

import numpy as np

RULES = ("uniform", "p1p", "neyman")


def scores(rule, p, weights=None):
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    if rule == "uniform":
        return np.ones_like(p)
    if rule == "p1p":
        return p * (1.0 - p)
    if rule == "neyman":
        w = np.ones_like(p) if weights is None else np.asarray(weights, dtype=float)
        return w * np.sqrt(p * (1.0 - p))
    raise ValueError(f"unknown allocation rule {rule!r}; expected one of {RULES}")


def integer_allocation(score, budget, cap):
    """Split `budget` integer units in proportion to `score`, each item at most `cap`.

    Largest-remainder rounding; units that a capped item cannot take go to the others in proportion to
    their scores. Returns an int array summing to min(budget, cap * len(score)).
    """
    score = np.clip(np.asarray(score, dtype=float), 0.0, None)
    n = len(score)
    budget = int(min(budget, cap * n))
    out = np.zeros(n, dtype=int)
    if budget == 0 or n == 0:
        return out
    if score.sum() <= 0:
        score = np.ones(n)
    free = np.ones(n, dtype=bool)
    while budget > 0 and free.any():
        s = np.where(free, score, 0.0)
        if s.sum() <= 0:  # remaining free items all score 0: spread evenly
            s = free.astype(float)
        share = s / s.sum() * budget
        take = np.minimum(np.floor(share).astype(int), cap - out)
        rem = budget - take.sum()
        if rem > 0:  # hand out leftovers by largest fractional part among items with room
            frac = np.where((out + take < cap) & free, share - np.floor(share), -1.0)
            for i in np.argsort(-frac, kind="stable")[:rem]:
                if frac[i] < 0:
                    break
                take[i] += 1
        out += take
        budget -= int(take.sum())
        free = out < cap
        if take.sum() == 0:  # no progress possible
            break
    return out


def same_outcome_prob(a, b, n):
    """P(n further rollouts all fail) and P(all succeed) under p ~ Beta(a, b), elementwise.

    E[(1-p)^n] = prod_{j<n} (b+j)/(a+b+j), and symmetrically for p^n.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    wrong, right = np.ones_like(a), np.ones_like(a)
    for j in range(int(n)):
        wrong = wrong * (b + j) / (a + b + j)
        right = right * (a + j) / (a + b + j)
    return wrong, right


def hit_allocation(a, b, succ, n0, budget, cap):
    """Extra rollouts maximising the expected number of groups that become informative.

    a, b are each prompt's posterior after its n0 pilot rollouts, of which `succ` succeeded. A mixed pilot is
    already informative and gets nothing. An all-wrong pilot is rescued by one success: after m extra rollouts
    with none yet, the next one succeeds with probability a/(a+b+m), so the gain Q_m * a/(a+b+m) falls with m
    and greedy is optimal; all-right pilots are the mirror image. Whatever is left once every gain is spent
    (or every candidate is capped) is spread evenly, so the budget is always used in full.
    """
    a, b, succ = np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(succ)
    extra = np.zeros(len(a), dtype=int)
    budget = int(min(budget, cap * len(a)))
    # hit = the outcome that would end the streak, miss = the one that continues it
    hit = np.where(succ == 0, a, b)
    miss = np.where(succ == 0, b, a)
    streak = np.where((succ == 0) | (succ == n0))[0]
    q = dict.fromkeys(streak.tolist(), 1.0)  # chance the streak has lasted this far
    heap = [(-hit[i] / (hit[i] + miss[i]), i) for i in q]
    heapq.heapify(heap)
    while heap and budget > 0:
        _, i = heapq.heappop(heap)
        extra[i] += 1
        budget -= 1
        m = extra[i]
        if m < cap:
            q[i] *= (miss[i] + m - 1) / (hit[i] + miss[i] + m - 1)
            heapq.heappush(heap, (-q[i] * hit[i] / (hit[i] + miss[i] + m), i))
    while budget > 0:
        i = int(np.argmin(np.where(extra < cap, extra, np.iinfo(int).max)))
        extra[i] += 1
        budget -= 1
    return extra


def fisher_allocation(a, b, budget, cap):
    """Extra rollouts maximising the expected information sum_q (n_q - 1) p_q (1 - p_q).

    With std-normalised advantages a group of n rollouts, k of them right, has signal sqrt(k(n-k)) and noise
    variance n along a shared direction, so under the best group weights its information is k(n-k)/n, with
    mean (n-1) p (1-p). That is linear in n, so the optimum has no interior: prompts get `cap` extras in
    decreasing order of the posterior mean of p(1-p) = ab / ((a+b)(a+b+1)) until the budget is spent. a, b are
    each prompt's posterior after its pilot. Ties keep the input order; the last prompt served may get fewer.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    extra = np.zeros(len(a), dtype=int)
    budget = int(min(budget, cap * len(a)))
    gain = a * b / ((a + b) * (a + b + 1.0))
    for i in np.argsort(-gain, kind="stable"):
        if budget <= 0:
            break
        extra[i] = min(cap, budget)
        budget -= extra[i]
    return extra


def select_prompts(a, b, n, keep):
    """Indices of the `keep` prompts least likely to give n identical outcomes; ties keep the input order."""
    wrong, right = same_outcome_prob(a, b, n)
    return np.argsort(wrong + right, kind="stable")[:keep]


def allocate_extra(rule, p, budget, cap, weights=None):
    """Extra rollouts per prompt after the pilot. `cap` = n_max - pilot."""
    return integer_allocation(scores(rule, p, weights), budget, cap)
