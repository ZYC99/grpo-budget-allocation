"""Reward for all splits: verl's math_dapo ("Answer:" line + normalised string match),
with a math_verify symbolic-equivalence fallback so that e.g. 7/2 == \\frac{7}{2}.

Timeouts are disabled (None) because math_verify implements them with SIGALRM, which only
works in the main thread; reward workers may call this from other threads.
"""
from math_verify import parse, verify
from verl.utils.reward_score import math_dapo


MAX_SYMBOLIC_LEN = 120  # longer strings skip the sympy path, which has no timeout here


def symbolic_equal(pred, gt):
    if len(pred) > MAX_SYMBOLIC_LEN or len(gt) > MAX_SYMBOLIC_LEN:
        return False
    try:
        g = parse(f"${gt}$", parsing_timeout=None)
        p = parse(f"${pred}$", parsing_timeout=None)
        return bool(g) and bool(p) and verify(g, p, timeout_seconds=None)
    except Exception:
        return False


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    res = math_dapo.compute_score(solution_str, ground_truth)
    pred = res.get("pred")
    if not res["acc"] and pred and pred != "[INVALID]" and symbolic_equal(pred, ground_truth):
        res = {**res, "score": 1.0, "acc": True}
    return res
