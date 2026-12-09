"""D1: source/base-difficulty standardization using existing frozen-model scores.

Primary strata reproduce the November 10 analysis: source x base lenient k
in {0,1-2,3-6,7-32}. All outcomes are computed on the same question samples.
This is a descriptive, single-training-seed comparison, not a memory experiment.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("base", "G0_s0_200", "G0lr5cos_s0_200", "G1lr5cos_s0_200", "G0b256lr5cos_s0_200")
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path)
ap.add_argument("--bootstrap", type=int, default=4000)
args = ap.parse_args()
clean = np.ones(500, bool)
clean[json.loads((ROOT / "data/val_twins.json").read_text())["val_twin_pos"]] = False
frames = {}
for domain, folder in (("train", "diag_scores_train"), ("val", "diag_scores")):
    for model in MODELS:
        d = pd.read_parquet(ROOT / "data" / folder / f"{model}.parquet").sort_values("i").reset_index(drop=True)
        assert len(d) == 500 and (d.n == 32).all() and np.array_equal(d.i, np.arange(500))
        frames[domain, model] = d if domain == "train" else d.loc[clean].reset_index(drop=True)
    assert all(np.array_equal(frames[domain, m].source, frames[domain, "base"].source) for m in MODELS)


def evaluate(scheme, difficulty_col, edges):
    strata, values = {}, {}
    for domain in ("train", "val"):
        b = frames[domain, "base"]
        # Source/difficulty depend only on the base model, before RL training.
        strata[domain] = b.source.map({"dapo": 0, "math": 1}).to_numpy() * len(edges)
        strata[domain] += np.digitize(b[difficulty_col].to_numpy(), edges, right=True)
        values[domain] = np.column_stack([frames[domain, m][c].to_numpy() / 32
                                         for c in ("k_strict", "k_fixed") for m in MODELS])
    common = sorted(set(strata["train"]) & set(strata["val"]))
    n_columns = len(MODELS) * 2

    def estimate(it, iv):
        total, train_sum, val_sum = 0, np.zeros(n_columns), np.zeros(n_columns)
        for h in common:
            ti, vi = it[strata["train"][it] == h], iv[strata["val"][iv] == h]
            if len(ti) == 0 or len(vi) == 0:
                continue
            # Standardize validation to the training sample's stratum frequencies.
            total += len(ti)
            train_sum += values["train"][ti].sum(axis=0)
            val_sum += len(ti) * values["val"][vi].mean(axis=0)
        return train_sum / total, val_sum / total

    nt, nv = len(strata["train"]), len(strata["val"])
    tr, va = estimate(np.arange(nt), np.arange(nv))
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(args.bootstrap):
        bt, bv = estimate(rng.integers(0, nt, nt), rng.integers(0, nv, nv))
        bs.append((bt - bv) * 100)
    bs = np.array(bs)
    table = []
    for h in common:
        ti, vi = np.flatnonzero(strata["train"] == h), np.flatnonzero(strata["val"] == h)
        table.append(dict(stratum=int(h), train_n=len(ti), val_n=len(vi),
                          base_difficulty_train=float(frames["train", "base"].iloc[ti][difficulty_col].mean() / 32),
                          base_difficulty_val=float(frames["val", "base"].iloc[vi][difficulty_col].mean() / 32)))
    out = dict(difficulty_col=difficulty_col, upper_k_edges=edges, strata=table,
               matched_train_n=sum(x["train_n"] for x in table),
               matched_val_n=sum(x["val_n"] for x in table), outcomes={})
    for s, col in enumerate(("strict", "fixed")):
        out["outcomes"][col] = {}
        for i, model in enumerate(MODELS):
            j = s * len(MODELS) + i
            gap = (tr[j] - va[j]) * 100
            entry = dict(raw_train=float(values["train"][:, j].mean() * 100),
                         raw_val=float(values["val"][:, j].mean() * 100),
                         matched_train=float(tr[j] * 100), matched_val=float(va[j] * 100),
                         gap=float(gap), problem_bootstrap_se=float(bs[:, j].std()),
                         problem_bootstrap_ci95=np.percentile(bs[:, j], [2.5, 97.5]).tolist())
            if model in MODELS[3:]:
                base_j = s * len(MODELS) + 2
                inc = gap - (tr[base_j] - va[base_j]) * 100
                increments = bs[:, j] - bs[:, base_j]
                entry.update(gap_increase_over_G0cos=float(inc),
                             increase_se=float(increments.std()),
                             increase_ci95=np.percentile(increments, [2.5, 97.5]).tolist())
            out["outcomes"][col][model] = entry
    return out


result = dict(method="standardize clean validation to training source/base-k strata; independently resample train and validation questions, paired across models",
              limitations="single training seed; noisy base difficulty, residual within-bin imbalance and unmeasured confounding; no causal attribution to memory",
              bootstrap_replicates=args.bootstrap, schemes={})
for name, column, edges in (("original_4bins", "k_fixed", [0, 2, 6, 32]),
                            ("finer_8bins", "k_fixed", [0, 1, 2, 4, 8, 12, 16, 32]),
                            ("strict_base_4bins", "k_strict", [0, 2, 6, 32])):
    result["schemes"][name] = evaluate(name, column, edges)
if args.out:
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
for scheme, v in result["schemes"].items():
    print(scheme, "support", v["matched_train_n"], v["matched_val_n"])
    for model, d in v["outcomes"]["strict"].items():
        print(model, f"matched {d['matched_train']:.3f} vs {d['matched_val']:.3f}; gap {d['gap']:.3f} +/- {d['problem_bootstrap_se']:.3f}",
              f"gap increase {d['gap_increase_over_G0cos']:.3f} +/- {d['increase_se']:.3f}; CI {d['increase_ci95']}" if "increase_se" in d else "")
