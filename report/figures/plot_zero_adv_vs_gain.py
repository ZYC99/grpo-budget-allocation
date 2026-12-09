"""Draw zero_adv_vs_gain.png: zero-advantage share of each allocation rule against its avg@32 gain over G0.

Reads research/data/diag_scores/*.parquet (frozen-model diagnostics, strict scorer) and research/data/val_twins.json.
Gains are paired by problem on the 458 validation problems that do not occur in the training set; bars are +-1 SE
from resampling problems. Zero-advantage shares are the last-40-step means in the training logs (tables 2 and 4).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "research", "data")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SAMPLING, WEIGHT = "#2a78d6", "#eb6834"
N = 32
# group: (zero-advantage share %, label, changes sampling?, label offset in points)
GROUPS = {"G7": (42.8, "G7 命中效用", True, (6, 6)), "G8": (42.5, "G8 命中效用-校正", True, (6, -11)),
          "G2": (51.0, "G2 $p(1-p)$", True, (7, -4)), "G3": (50.7, "G3 $p(1-p)$-校正", True, (6, 6)),
          "G11": (57.2, "G11 信息最优", True, (-6, 7)), "G4": (49.8, "G4 只重加权", False, (-6, 7)),
          "G9": (49.4, "G9 只重加权", False, (7, -13))}

clean = np.ones(500, bool)
clean[json.load(open(os.path.join(DATA, "val_twins.json")))["val_twin_pos"]] = False


def rate(group):
    return np.mean([pd.read_parquet(os.path.join(DATA, "diag_scores", f"{group}_s{s}_200.parquet"))
                    .sort_values("i").k_strict.values / N for s in range(3)], axis=0)


rng = np.random.default_rng(0)
base = rate("G0")
plt.rcParams.update({"font.family": "Hiragino Sans GB", "font.size": 8, "mathtext.fontset": "stix", "axes.unicode_minus": False})
fig, ax = plt.subplots(figsize=(4.2, 2.6))
ax.axhline(0, color=MUTED, linewidth=0.8)
ax.axvline(49.5, color=GRID, linewidth=0.8)
ax.text(49.5, 0.96, "G0 均匀采样", ha="center", va="bottom", color=MUTED, fontsize=7)
for group, (zero, label, sampling, off) in GROUPS.items():
    d = (rate(group) - base)[clean]
    se = np.std([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
    color = SAMPLING if sampling else WEIGHT
    ax.errorbar([zero], [100 * d.mean()], yerr=[100 * se], color=color, linewidth=1.2, capsize=2.5, zorder=2)
    ax.plot([zero], [100 * d.mean()], marker="o" if sampling else "s", markersize=6, color=color,
            markeredgecolor="white", markeredgewidth=1, linestyle="none", zorder=3)
    ax.annotate(label, (zero, 100 * d.mean()), xytext=off, textcoords="offset points", color=INK, fontsize=7,
                ha="left" if off[0] > 0 else "right", va="center")
    print(f"{group:4s} zero {zero:5.1f}  gain {100 * d.mean():+.2f} +- {100 * se:.2f}")
handles = [plt.Line2D([], [], marker="o", color=SAMPLING, linestyle="none", markersize=6, markeredgecolor="white",
                      label="改变每题采样数"),
           plt.Line2D([], [], marker="s", color=WEIGHT, linestyle="none", markersize=6, markeredgecolor="white",
                      label="采样不变，只改损失权重")]
ax.legend(handles=handles, loc="lower right", frameon=False, labelcolor=MUTED, handletextpad=0.3, borderaxespad=0.2)
ax.set_xlim(39.5, 61)
ax.set_xticks(range(40, 61, 5))
ax.set_xticklabels([f"{x}%" for x in range(40, 61, 5)])
ax.set_ylim(-0.95, 0.95)
ax.set_yticks([-0.8, -0.4, 0, 0.4, 0.8])
ax.set_yticklabels(["-0.8", "-0.4", "0", "+0.4", "+0.8"])
ax.set_xlabel("训练末段的零优势组比例", color=MUTED)
ax.set_ylabel("avg@32 相对 G0 的差（百分点）", color=MUTED)
ax.grid(axis="y", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(HERE, "zero_adv_vs_gain.png"), dpi=300)
