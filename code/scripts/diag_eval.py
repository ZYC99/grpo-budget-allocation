"""Frozen-model evaluation on the validation set; never reads the test sets.

Usage: CUDA_VISIBLE_DEVICES=0 python code/scripts/diag_eval.py --model <dir> --out <file.parquet> [--n 32] [--data <parquet>]
Per problem: two greedy passes (different batch order), n samples at T=1, majority answer, format errors, length.
"""
import argparse
import collections
import os
import pickle
import signal
import sys
import time

import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams

ROOT = "/home/tione/notebook/rlvr_alloc"
sys.path.insert(0, f"{ROOT}/code/scripts")
from reward import compute_score  # noqa: E402
from verl.utils.reward_score import math_dapo  # noqa: E402

class _Timeout(BaseException):  # not caught by the except Exception in reward.py
    pass


def _alarm(*_):
    raise _Timeout


N_TIMEOUT = 0


def score(text, gt):
    """Training reward, with a 5 s cap: a few sampled answers such as huge nested powers make sympy run for hours.
    On timeout only the symbolic fallback is lost; the string match of math_dapo still decides."""
    global N_TIMEOUT
    signal.alarm(5)
    try:
        r = compute_score("math_dapo", text, gt)
    except _Timeout:
        N_TIMEOUT += 1
        r = math_dapo.compute_score(text, gt)
    finally:
        signal.alarm(0)
    return bool(r["acc"]), r.get("pred")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--data", default=f"{ROOT}/data/val.parquet")  # diag_train_subset.py writes a training-prompt file
    args = ap.parse_args()

    val = pd.read_parquet(args.data)
    llm = LLM(model=args.model, tokenizer=f"{ROOT}/models/Qwen2.5-Math-1.5B", dtype="bfloat16",
              gpu_memory_utilization=0.85, max_model_len=4096, seed=0, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(list(p), tokenize=False, add_generation_prompt=True) for p in val["prompt"]]
    gts = [r["ground_truth"] for r in val["reward_model"]]

    signal.signal(signal.SIGALRM, _alarm)

    T0 = time.time()
    greedy = SamplingParams(temperature=0, max_tokens=3072)
    o1 = llm.generate(prompts, greedy)
    order = np.random.default_rng(0).permutation(len(prompts))
    o2r = llm.generate([prompts[i] for i in order], greedy)
    o2 = [None] * len(prompts)
    for j, i in enumerate(order):
        o2[i] = o2r[j]
    os_ = llm.generate(prompts, SamplingParams(n=args.n, temperature=1.0, top_p=1.0, max_tokens=3072, seed=0))
    t_gen = time.time() - T0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out.replace(".parquet", ".gen.pkl"), "wb") as f:  # keep generations if scoring fails
        pickle.dump(dict(o1=[o.outputs[0].text for o in o1], o2=[o.outputs[0].text for o in o2],
                         s=[[(o.text, len(o.token_ids), o.finish_reason) for o in r.outputs] for r in os_]), f)

    rows = []
    for i, gt in enumerate(gts):
        g1, p1 = score(o1[i].outputs[0].text, gt)
        g2, _ = score(o2[i].outputs[0].text, gt)
        res = [score(o.text, gt) for o in os_[i].outputs]
        preds = [p for _, p in res if p and p != "[INVALID]"]
        maj = False
        if preds:
            top = collections.Counter(preds).most_common(1)[0][0]
            maj = next(ok for ok, p in res if p == top)
        rows.append(dict(i=i, source=val["extra_info"][i].get("source"), greedy=g1, greedy2=g2,
                         same_text=o1[i].outputs[0].text == o2[i].outputs[0].text,
                         greedy_invalid=not p1 or p1 == "[INVALID]",
                         k=sum(ok for ok, _ in res), n=len(res), invalid=len(res) - len(preds), maj=bool(maj),
                         mean_len=float(np.mean([len(o.token_ids) for o in os_[i].outputs])),
                         trunc=float(np.mean([o.finish_reason == "length" for o in os_[i].outputs]))))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_parquet(args.out)
    print(args.model, "gen %.0fs score %.0fs timeouts %d" % (t_gen, time.time() - T0 - t_gen, N_TIMEOUT), "greedy %.3f greedy2 %.3f same %.3f avg %.3f maj %.3f pass %.3f invalid %.3f" % (
        d.greedy.mean(), d.greedy2.mean(), d.same_text.mean(), (d.k / d.n).mean(), d.maj.mean(), (d.k > 0).mean(),
        (d.invalid / d.n).mean()))


if __name__ == "__main__":
    main()
