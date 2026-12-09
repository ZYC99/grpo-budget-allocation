"""Validate and summarize the fixed test list and D5; never evaluates a model.

Test averages are avg@16 despite the historical CSV name avg32_*.
Problem bootstrap conditions on the trained seeds; seed uncertainty is separate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("G0lr5cos", "G1lr5cos", "G10lr5cos", "G0b256lr5cos", "G11lr5cos", "G0", "G7", "G11")
SOURCES = {"math500": 500, "aime24": 30, "aime25": 30, "amc23": 40}
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path)
args = ap.parse_args()


def paired(delta):
    """delta: seed x problem, probabilities; output in percentage points."""
    means = delta.mean(axis=0) * 100
    per_seed = delta.mean(axis=1) * 100
    sd = per_seed.std(ddof=1)
    rng = np.random.default_rng(0)
    bs = [means[rng.integers(0, len(means), len(means))].mean() for _ in range(4000)]
    return dict(difference=float(means.mean()), problem_bootstrap_se=float(np.std(bs)),
                seed_differences=per_seed.tolist(), seed_sd=float(sd),
                seed_t95_ci=list(t.interval(.95, len(per_seed) - 1,
                                           loc=per_seed.mean(), scale=sd / np.sqrt(len(per_seed)))))


expected = {"base"} | {f"{g}_s{s}_200" for g in GROUPS for s in range(3)}
test_path = ROOT / "data/diag_scores_test"
assert {p.stem for p in test_path.glob("*.parquet")} == expected
frames = {}
for m in sorted(expected):
    d = pd.read_parquet(test_path / f"{m}.parquet").sort_values("i")
    assert len(d) == 600 and np.array_equal(d.i, np.arange(600))
    assert (d.n == 16).all() and d.source.value_counts().to_dict() == SOURCES
    for column in ("k_strict", "k_fixed", "invalid"):
        assert d[column].between(0, d.n).all() and not d[column].isna().any()
    frames[m] = d
source = frames["base"].source.to_numpy()
assert all(np.array_equal(d.source, source) for d in frames.values())

result = dict(metric="strict/fixed avg@16 on test; avg@32 on validation",
              n_test_models=25, source_counts=SOURCES, test={}, test_comparisons={}, d5={})
arrays = {}
for group in ("base", *GROUPS):
    models = ["base"] if group == "base" else [f"{group}_s{s}_200" for s in range(3)]
    data = [frames[m] for m in models]
    out = {}
    for src in SOURCES:
        mask = source == src
        by_metric = {}
        for scoring in ("strict", "fixed"):
            a = np.array([(d[f"k_{scoring}"] / d.n).to_numpy() for d in data])[:, mask]
            arrays[group, src, scoring] = a
            means = a.mean(axis=1) * 100
            by_metric[scoring] = dict(mean=float(means.mean()), seeds=means.tolist(),
                                     seed_range=[float(means.min()), float(means.max())])
            for key in ("greedy", "greedy2", "maj"):
                by_metric[scoring][key] = [float(d.loc[mask, f"{key}_{scoring}"].mean() * 100) for d in data]
            by_metric[scoring]["pass_at_16"] = [float((d.loc[mask, f"k_{scoring}"] > 0).mean() * 100) for d in data]
        out[src] = by_metric
    result["test"][group] = out

for b, a in (("G11", "G0"), ("G0", "G7"), ("G11", "G7"),
             ("G1lr5cos", "G0lr5cos"), ("G0b256lr5cos", "G0lr5cos"),
             ("G11lr5cos", "G0lr5cos"), ("G10lr5cos", "G0lr5cos"),
             ("G0b256lr5cos", "G1lr5cos")):
    # Only MATH500 receives a problem SE; small sets retain means and seed ranges above.
    result["test_comparisons"][f"{b} - {a}"] = {
        scoring: paired(arrays[b, "math500", scoring] - arrays[a, "math500", scoring])
        for scoring in ("strict", "fixed")}

clean = np.ones(500, dtype=bool)
clean[json.loads((ROOT / "data/val_twins.json").read_text())["val_twin_pos"]] = False
assert clean.sum() == 458
val_arrays = {}
for group in ("G0lr5cos", "G10lr5cos"):
    data = [pd.read_parquet(ROOT / "data/diag_scores" / f"{group}_s{s}_200.parquet").sort_values("i") for s in range(5)]
    assert all(len(d) == 500 and np.array_equal(d.i, np.arange(500)) and (d.n == 32).all() for d in data)
    for scoring in ("strict", "fixed"):
        val_arrays[group, scoring] = np.array([(d[f"k_{scoring}"] / d.n).to_numpy() for d in data])
for scoring in ("strict", "fixed"):
    result["d5"][scoring] = {}
    for label, mask in (("all500", np.ones(500, bool)), ("clean458", clean)):
        a = val_arrays["G0lr5cos", scoring][:, mask]
        b = val_arrays["G10lr5cos", scoring][:, mask]
        result["d5"][scoring][label] = dict(
            G0_mean=float(a.mean() * 100), G10_mean=float(b.mean() * 100),
            G0_seeds=(a.mean(axis=1) * 100).tolist(), G10_seeds=(b.mean(axis=1) * 100).tolist(),
            paired=paired(b - a))

if args.out:
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print("Validated 25 test models x 600 questions x 16 samples; D5 has 5 seeds x 500 questions x 32 samples.")
print("D5 clean458 strict:", json.dumps(result["d5"]["strict"]["clean458"]))
print("TEST strict avg@16: group | math500 | aime24 | aime25 | amc23")
for g, v in result["test"].items():
    print(g, " | ".join(f"{s}: {v[s]['strict']['mean']:.3f} ({v[s]['strict']['seed_range'][0]:.2f}-{v[s]['strict']['seed_range'][1]:.2f})" for s in SOURCES))
print("MATH500 contrasts: mean, problem SE, seed differences, seed 95% t interval")
for key, v in result["test_comparisons"].items():
    for scoring, x in v.items():
        print(key, scoring, f"{x['difference']:+.3f} +/- {x['problem_bootstrap_se']:.3f}",
              [round(z, 3) for z in x["seed_differences"]], [round(z, 3) for z in x["seed_t95_ci"]])
