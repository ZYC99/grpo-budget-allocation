"""Summarize completed stage-4 groups, retaining every seed including collapsed runs.

Run with the local torch Python; --out optionally saves the reproducible JSON summary.
Reads validation scores and the read-only server log snapshot, never test-set data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--logs", type=Path, default=ROOT / "data/stage4_logs_20261114.json")
ap.add_argument("--out", type=Path)
args = ap.parse_args()
logs = json.loads(args.logs.read_text())
clean = np.ones(500, dtype=bool)
clean[json.loads((ROOT / "data/val_twins.json").read_text())["val_twin_pos"]] = False
assert clean.sum() == 458
arrays = {}
result = {"captured_at": logs["captured_at"], "metric": "avg@32 strict, percentage points",
          "uncertainty": "4000 problem-bootstrap replicates, RNG seed 0 for each contrast/subset; seed SD reported separately",
          "groups": {}, "comparisons": {}, "training_diagnostics": {}}

for group, step in (("G0lr5cos", 200), ("G0b256lr5cos", 200), ("G11lr5cos", 200),
                    ("G0lr5cos400", 400), ("G0lr2p5cos400", 400)):
    models = [f"{group}_s{s}_{step}" for s in range(3)]
    frames = [pd.read_parquet(ROOT / "data/diag_scores" / f"{m}.parquet").sort_values("i") for m in models]
    for d in frames:
        assert len(d) == 500 and np.array_equal(d.i, np.arange(500)) and (d.n == 32).all()
    a = np.array([(d.k_strict / d.n).to_numpy() for d in frames])
    arrays[group] = a
    seeds = []
    for s, d in enumerate(frames):
        run = logs["runs"][f"{group}_s{s}"]
        rows = {int(k): v for k, v in run["rows"].items()}
        assert step in rows and run["checkpoint"] == str(step)
        tail = [v for k, v in rows.items() if step - 40 < k <= step]
        seeds.append({"seed": s, "model": models[s], "all500": float(a[s].mean() * 100),
                      "clean458": float(a[s, clean].mean() * 100),
                      "generated_tokens": rows[step]["alloc/gen_tokens_cum"],
                      "zero_adv_last40_pct": float(np.mean([v["alloc/zero_adv_frac"] for v in tail]) * 100),
                      "invalid_all500_pct": float((d.invalid / d.n).mean() * 100),
                      "step_time_hours": sum(v["timing_s/step"] for v in rows.values()) / 3600})
    result["groups"][group] = {"step": step, "seeds": seeds,
        "all500": float(a.mean() * 100), "clean458": float(a[:, clean].mean() * 100),
        "clean458_seed_sd": float((a[:, clean].mean(axis=1) * 100).std(ddof=1)),
        "generated_tokens": float(np.mean([s["generated_tokens"] for s in seeds])),
        "zero_adv_last40_pct": float(np.mean([s["zero_adv_last40_pct"] for s in seeds]))}

for b, a in (("G11lr5cos", "G0lr5cos"), ("G0lr5cos400", "G0b256lr5cos"),
             ("G0lr2p5cos400", "G0lr5cos"), ("G0lr2p5cos400", "G0b256lr5cos")):
    delta = arrays[b] - arrays[a]
    comp = {}
    for subset, mask in (("all500", np.ones(500, bool)), ("clean458", clean)):
        x = delta[:, mask].mean(axis=0)
        rng = np.random.default_rng(0)
        bootstrap = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)]) * 100
        per_seed = delta[:, mask].mean(axis=1) * 100
        sd = per_seed.std(ddof=1)
        comp[subset] = {"difference": float(x.mean() * 100), "problem_bootstrap_se": float(bootstrap.std()),
                        "seed_differences": per_seed.tolist(), "seed_sd": float(sd),
                        "seed_t95_ci": list(t.interval(.95, 2, loc=per_seed.mean(), scale=sd / np.sqrt(3)))}
    result["comparisons"][f"{b} - {a}"] = comp

for model in ("G0lr5cos_s0_200", "G1lr5cos_s0_200", "G0b256lr5cos_s0_200"):
    train = pd.read_parquet(ROOT / "data/diag_scores_train" / f"{model}.parquet")
    val = pd.read_parquet(ROOT / "data/diag_scores" / f"{model}.parquet").sort_values("i")
    assert len(train) == 500 and (train.n == 32).all()
    result["training_diagnostics"][model] = {
        "train500": float((train.k_strict / train.n).mean() * 100),
        "val_clean458": float((val.k_strict / val.n).to_numpy()[clean].mean() * 100)}

text = json.dumps(result, ensure_ascii=False, indent=2)
if args.out:
    args.out.write_text(text + "\n")
print(text)
