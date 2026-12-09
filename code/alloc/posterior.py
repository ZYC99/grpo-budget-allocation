"""Per-prompt Beta posterior over the success rate p_q.

Each prompt starts at Beta(prior_a, prior_b). Beta(1, 1) is uninformative; the experiments use an
empirical-Bayes prior fitted by moments to the base model's pass@8 on 1,000 training prompts, Beta(0.81, 5.29)
(mean 0.13). A prompt is revisited about once per epoch while the policy keeps changing, so on every update
the evidence collected so far is discounted by `discount` before the new outcomes are added
(discount=1 keeps everything, discount=0 keeps only the latest visit).
"""
import numpy as np


class BetaPosterior:
    def __init__(self, discount: float = 0.5, prior_a: float = 1.0, prior_b: float = 1.0):
        self.discount = discount
        self.prior_a, self.prior_b = prior_a, prior_b
        self._succ = {}  # key -> discounted successes
        self._fail = {}  # key -> discounted failures

    def params(self, keys):
        """Return (alpha, beta) arrays for `keys` without changing state."""
        a = np.array([self.prior_a + self._succ.get(k, 0.0) for k in keys])
        b = np.array([self.prior_b + self._fail.get(k, 0.0) for k in keys])
        return a, b

    def mean(self, keys, extra_succ=None, extra_n=None):
        """Posterior mean of p, optionally including not-yet-committed outcomes (e.g. a pilot)."""
        a, b = self.params(keys)
        if extra_succ is not None:
            extra_succ = np.asarray(extra_succ, dtype=float)
            a = a + extra_succ
            b = b + np.asarray(extra_n, dtype=float) - extra_succ
        return a / (a + b)

    def update(self, keys, succ, n):
        for k, s, m in zip(keys, succ, n):
            self._succ[k] = self.discount * self._succ.get(k, 0.0) + float(s)
            self._fail[k] = self.discount * self._fail.get(k, 0.0) + float(m - s)

    def __len__(self):
        return len(self._succ)
