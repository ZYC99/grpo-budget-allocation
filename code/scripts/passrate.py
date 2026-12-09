"""Base-model pass-rate distribution on a stratified train sample (motivation evidence).

Usage: CUDA_VISIBLE_DEVICES=6 python passrate.py --n_per_source 500 --k 8
Writes per-problem successes to exps/passrate/passrate.parquet and prints the summary.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams

ROOT = "/home/tione/notebook/rlvr_alloc"
sys.path.insert(0, f"{ROOT}/scripts")
from reward import compute_score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n_per_source", type=int, default=500)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--max_tokens", type=int, default=3072)
args = ap.parse_args()

train = pd.read_parquet(f"{ROOT}/data/train.parquet")
train["source"] = [e["source"] for e in train.extra_info]
train["level"] = [e["level"] for e in train.extra_info]
sample = train.groupby("source", group_keys=False).apply(
    lambda d: d.sample(min(len(d), args.n_per_source), random_state=0)).reset_index(drop=True)
# newer pandas drops the grouping column inside apply; restore it from extra_info
sample["source"] = [e["source"] for e in sample.extra_info]
sample["level"] = [e["level"] for e in sample.extra_info]

llm = LLM(model=f"{ROOT}/models/Qwen2.5-Math-1.5B", gpu_memory_utilization=0.85, max_model_len=4096, seed=0)
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template(p.tolist() if hasattr(p, "tolist") else p, tokenize=False, add_generation_prompt=True)
           for p in sample["prompt"]]
outs = llm.generate(prompts, SamplingParams(n=args.k, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, seed=0))

succ, trunc, lens = [], [], []
for out, rm in zip(outs, sample["reward_model"]):
    s = [compute_score("math_dapo", o.text, rm["ground_truth"])["acc"] for o in out.outputs]
    succ.append(int(np.sum(s)))
    trunc.append(np.mean([o.finish_reason == "length" for o in out.outputs]))
    lens.append(np.mean([len(o.token_ids) for o in out.outputs]))
sample["succ"], sample["trunc"], sample["len"] = succ, trunc, lens

os.makedirs(f"{ROOT}/exps/passrate", exist_ok=True)
sample.drop(columns=["prompt"]).to_parquet(f"{ROOT}/exps/passrate/passrate.parquet")

k = args.k
for name, d in [("ALL", sample)] + list(sample.groupby("source")) + \
        [(f"math L{l}", g) for l, g in sample[sample.source == "math"].groupby("level")]:
    hist = np.bincount(d["succ"], minlength=k + 1)
    zero_adv = ((d["succ"] == 0) | (d["succ"] == k)).mean()
    print(f"{name:10s} n={len(d):4d} mean_p={d['succ'].mean() / k:.3f} all_wrong={(d['succ'] == 0).mean():.3f} "
          f"all_right={(d['succ'] == k).mean():.3f} zero_adv={zero_adv:.3f} trunc={d['trunc'].mean():.3f} "
          f"len={d['len'].mean():.0f} hist={hist.tolist()}")
