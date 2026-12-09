"""Loss-weight control by per-sample advantage scaling.

verl's PPO loss (clipped, with dual-clip) is positively homogeneous in the advantage:
min(w*x, w*y) = w*min(x, y) for w > 0, so multiplying every token advantage of a response by s > 0
multiplies its loss contribution by s. With one mini-batch per step and token-mean aggregation
(L = sum of token losses / T over the whole batch), prompt q weighs sum_i s_i |o_i| / T. Modes:

  implicit   s = 1         weight ∝ n_q x mean length -- what any allocation does by default
  corrected  s_q ∝ 1/n_q   weight ∝ mean length       -- undoes only the n_q factor, so prompts weigh
                                                         exactly as under uniform sampling (G0)
  reweight   s_q ∝ w_q     weight ∝ w_q x mean length -- uniform sampling, w_q = n_q^rule / G puts
                                                         back only the n_q factor a rule would add

Each mode is normalised so the token-weighted mean scale is 1 (sum_i s_i |o_i| = T): the overall
gradient scale, and therefore grad clipping, stays comparable across modes.
"""
import numpy as np

MODES = ("implicit", "corrected", "reweight")


def _normalised(w, tokens):
    w = np.asarray(w, dtype=float)
    return w * tokens.sum() / float((w * tokens).sum())


def sample_scale(mode, tokens, counts=None, group_weight=None):
    """Per-sample advantage scale.

    counts        n_q of the sample's prompt (for `corrected`)
    group_weight  w_q of the sample's prompt (for `reweight`)
    """
    tokens = np.asarray(tokens, dtype=float)
    if mode == "implicit":
        return np.ones_like(tokens)
    if mode == "corrected":
        return _normalised(1.0 / np.asarray(counts, dtype=float), tokens)
    if mode == "reweight":
        return _normalised(group_weight, tokens)
    raise ValueError(f"unknown weight mode {mode!r}; expected one of {MODES}")


def prompt_weights(scale, uid, tokens):
    """Effective weight of each prompt in the loss (sums to 1): sum over its tokens of scale / T."""
    tokens = np.asarray(tokens, dtype=float)
    _, inv = np.unique(np.asarray(uid), return_inverse=True)
    return np.bincount(inv, weights=np.asarray(scale) * tokens) / tokens.sum()
