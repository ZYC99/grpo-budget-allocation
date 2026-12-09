"""Offline headroom of allocation rules: how many zero-advantage groups can a fixed budget remove?

Draws prompt success rates p from a Beta fitted to G0's late-training group outcomes, then replays one
step of each rule: pilot of 4, posterior from the prior + one discounted earlier visit, top-up to a mean
of 8 per prompt. No model involved. First check that it reproduces what G2 did in the real runs.
"""
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln

sys.path.insert(0, ".")
from alloc.rules import allocate_extra, hit_allocation, same_outcome_prob  # noqa: E402

B, G, PILOT, DISCOUNT = 128, 8, 4, 0.5
PRIOR = (0.81, 5.29)  # what G2 used
JEFFREYS = (0.5, 0.5)


def p_all(a, b, n):
    """P(all n wrong), P(all n right) under p ~ Beta(a, b)."""
    return np.exp(betaln(a, b + n) - betaln(a, b)), np.exp(betaln(a + n, b) - betaln(a, b))


def fit(acc, wrong, right):
    def loss(x):
        a, b = np.exp(x)
        w, r = p_all(a, b, G)
        return (a / (a + b) - acc) ** 2 + (w - wrong) ** 2 + (r - right) ** 2
    return np.exp(minimize(loss, [-1.0, -0.5], method="Nelder-Mead").x)


def step(rule, late, rng, n_max, pool=1, prior=PRIOR):
    p = rng.beta(*late, B * pool)
    hist = rng.binomial(G, p)  # previous visit, as the posterior sees it after discounting
    a = prior[0] + DISCOUNT * hist
    b = prior[1] + DISCOUNT * (G - hist)
    if pool > 1:  # choose prompts before generating anything: keep those most likely to be informative
        wrong, right = same_outcome_prob(a, b, G)
        keep = np.argsort(wrong + right, kind="stable")[:B]
        p, a, b = p[keep], a[keep], b[keep]
    s = rng.binomial(PILOT, p)
    if rule == "uniform":
        extra = np.full(B, G - PILOT)
    elif rule in ("p1p", "neyman"):
        extra = allocate_extra(rule, (a + s) / (a + b + PILOT), B * (G - PILOT), n_max - PILOT)
    elif rule == "hit":
        extra = hit_allocation(a + s, b + PILOT - s, s, PILOT, B * (G - PILOT), n_max - PILOT)
    elif rule == "hit_oracle":  # true p known: the ceiling of any pilot-based rule
        extra = hit_allocation(p * 1e4 + 1e-3, (1 - p) * 1e4 + 1e-3, s, PILOT, B * (G - PILOT), n_max - PILOT)
    total = s + rng.binomial(extra, p)
    n = PILOT + extra
    return (total == 0).mean(), (total == n).mean(), n.min(), n.max()


def main():
    late = fit(0.38, 0.36, 0.137)
    print("late Beta", late.round(3), "check", np.round(p_all(*late, G), 3))
    rng = np.random.default_rng(0)
    print(f"{'rule':12}{'cap':>4}{'pool':>5}{'prior':>10}{'wrong':>8}{'right':>8}{'zero':>8}{'n range':>10}")
    for rule, cap, pool, prior in (("uniform", 8, 1, PRIOR), ("p1p", 16, 1, PRIOR), ("neyman", 16, 1, PRIOR),
                                   ("hit", 16, 1, PRIOR), ("hit", 16, 1, JEFFREYS), ("hit", 32, 1, JEFFREYS),
                                   ("hit_oracle", 32, 1, PRIOR), ("uniform", 8, 2, PRIOR), ("uniform", 8, 4, PRIOR),
                                   ("uniform", 8, 2, JEFFREYS), ("uniform", 8, 4, JEFFREYS), ("hit", 16, 2, JEFFREYS)):
        r = np.array([step(rule, late, rng, cap, pool, prior) for _ in range(300)])
        w, ri = r[:, 0].mean(), r[:, 1].mean()
        print(f"{rule:12}{cap:4d}{pool:5d}{str(prior):>12}{w:8.3f}{ri:8.3f}{w + ri:8.3f}{r[:, 2].mean():6.1f}-{r[:, 3].mean():.1f}")


if __name__ == "__main__":
    main()
