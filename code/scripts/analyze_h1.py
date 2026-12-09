"""Summarise finished runs from their train.log. Usage: python scripts/analyze_h1.py exps/G?_s?/train.log

Prints JSON: per run the validation curve (step, cumulative generated tokens, accuracy) and means of
the training metrics over the last 40 steps. Validation only; the test sets are evaluated separately.
"""
import json
import re
import sys

KEYS = ("alloc/zero_adv_frac", "alloc/all_wrong_frac", "alloc/acc", "alloc/n_max", "alloc/n_min",
        "response_length/mean", "timing_s/step", "timing_s/gen", "grad_share/dapo", "grad_share/math_l3",
        "grad_share/math_l4", "grad_share/math_l5", "weight/prompt_weight_max", "actor/entropy", "actor/grad_norm")
VAL = re.compile(r"val-core/math_dapo/acc/mean@1:np\.float64\(([0-9.]+)\)")


def num(line, key):
    m = re.search(re.escape(key) + r":(?:np\.float64\()?([-0-9.e]+)", line)
    return float(m.group(1)) if m else None


def parse(path):
    steps, val = {}, []
    for line in open(path, errors="ignore"):
        s = re.search(r"step:(\d+) - ", line)
        if not s:
            continue
        step = int(s.group(1))
        v = VAL.search(line)
        if v:
            val.append((step, float(v.group(1))))
        if "alloc/gen_tokens_cum" in line:
            steps[step] = {k: num(line, k) for k in KEYS + ("alloc/gen_tokens_cum", "alloc/coverage")}
    last = max(steps)
    tail = [steps[s] for s in steps if s > last - 40]
    means = {k: sum(r[k] for r in tail if r[k] is not None) / max(1, sum(r[k] is not None for r in tail)) for k in KEYS}
    curve = [(s, steps.get(s, {}).get("alloc/gen_tokens_cum", 0.0), a) for s, a in val]
    return {"last": last, "tokens": steps[last]["alloc/gen_tokens_cum"], "coverage": steps[last]["alloc/coverage"],
            "means": means, "val": curve}


print(json.dumps({p.split("/")[-2]: parse(p) for p in sys.argv[1:]}))
