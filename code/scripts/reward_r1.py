"""R1 reward: verl's math_dapo string match, then math_verify equivalence with a hard timeout (alloc.symcheck).

Pass with reward.custom_reward_function.path=... (verl 0.9.1 ignores the top-level custom_reward_function key).
"""
from verl.utils.reward_score import math_dapo

from alloc import symcheck


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    res = math_dapo.compute_score(solution_str, ground_truth)
    pred = res.get("pred")
    if not res["acc"] and pred and pred != "[INVALID]" and symcheck.equal(pred, ground_truth):
        res = {**res, "score": 1.0, "acc": True}
    return res
