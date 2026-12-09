"""Describe the 400-step failure without removing it from group summaries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path)
ap.add_argument("--figure", type=Path)
args = ap.parse_args()
logs = json.loads((ROOT / "data/collapse_logs_20261115.json").read_text())
groups = ("G0lr5cos400", "G0lr2p5cos400")
keys = ["alloc/acc", "actor/entropy", "actor/grad_norm", "actor/lr", "response_length/mean",
        "response_length/clip_ratio", "rollout_corr/kl", "actor/pg_clipfrac", "response/aborted_ratio"]
result = {"captured_at": logs["captured_at"], "interpretation": "descriptive temporal evidence; no causal intervention", "runs": {}}
frames = {}
for group in groups:
    for seed in range(3):
        name = f"{group}_s{seed}"
        r = logs["runs"][name]
        d = pd.DataFrame.from_dict(r["rows"], orient="index")
        d.index = d.index.astype(int)
        d = d.sort_index()
        assert np.array_equal(d.index, np.arange(1, 401)) and np.isfinite(d[keys].to_numpy()).all()
        frames[name] = d
        windows = {}
        for end in range(20, 401, 20):
            windows[end] = {k: float(v) for k, v in d.loc[end-19:end, keys].mean().items()}
            windows[end]["val_greedy"] = r["val"][str(end)]
        scores = pd.read_parquet(ROOT / "data/diag_scores" / f"{name}_400.parquet")
        result["runs"][name] = dict(windows=windows,
            last40={k: float(v) for k, v in d.loc[361:400, keys].mean().items()},
            maximum={k: dict(step=int(d[k].idxmax()), value=float(d[k].max())) for k in keys},
            minimum={k: dict(step=int(d[k].idxmin()), value=float(d[k].min())) for k in keys},
            diagnostic_invalid_pct=float((scores.invalid / scores.n).mean() * 100),
            latest_checkpoint=r["latest_checkpoint"], checkpoints=r["checkpoints"])
if args.out:
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")

if args.figure:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 6.5), sharex=True)
    panels = [("val", "Greedy validation accuracy (%)", False, 100),
              ("actor/grad_norm", "Reported gradient norm (log scale)", True, 1),
              ("rollout_corr/kl", "Rollout/training KL diagnostic (log)", True, 1),
              ("actor/entropy", "Token entropy (log scale)", True, 1),
              ("response_length/mean", "Mean response length (tokens)", False, 1),
              ("response_length/clip_ratio", "Responses reaching token limit (%)", False, 100)]
    palette = {"high_other": "#3366a6", "low": "#278268", "collapsed": "#c43c39"}
    for ax, (key, label, logscale, scale) in zip(axes.flat, panels):
        for name, d in frames.items():
            failed = name == "G0lr5cos400_s1"
            low = name.startswith("G0lr2p5")
            category = "collapsed" if failed else "low" if low else "high_other"
            color = palette[category]
            if key == "val":
                points = logs["runs"][name]["val"]
                x = np.array(sorted(map(int, points)))
                y = np.array([points[str(i)] for i in x]) * scale
            else:
                x = np.arange(20, 401, 20)
                y = np.array([result["runs"][name]["windows"][int(i)][key] for i in x]) * scale
            ax.plot(x, y, color=color, alpha=1 if failed else .62, linewidth=1.8 if failed else .9,
                    marker="o" if failed else None, markersize=2.4, zorder=4 if failed else 2)
        if logscale:
            ax.set_yscale("log")
        ax.set_title(label, loc="left", fontsize=8.5)
        ax.grid(True, alpha=.18)
        ax.set_xlim(0, 405)
        ax.axvline(200, color="0.55", linestyle=":", linewidth=.8)
    for ax in axes[-1]:
        ax.set_xlabel("Training step")
    handles = [plt.Line2D([0], [0], color=palette[k], lw=1.6) for k in ("collapsed", "high_other", "low")]
    fig.legend(handles, ["Peak 5e-6: seed 1 (collapsed)", "Peak 5e-6: seeds 0, 2", "Peak 2.5e-6: all 3 seeds"],
               loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.5, 1.0))
    fig.text(.5, .005, "Accuracy: individual evaluations. Other panels: non-overlapping 20-step means. All six runs shown.",
             ha="center", fontsize=7.5, color="0.3")
    fig.tight_layout(rect=(0, .025, 1, .96), h_pad=1.7, w_pad=1.8)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=220, bbox_inches="tight")
    plt.close(fig)
for name, r in result["runs"].items():
    print(name, "last40", {k: round(v, 4) for k, v in r["last40"].items()},
          "invalid_pct", round(r["diagnostic_invalid_pct"], 2))
