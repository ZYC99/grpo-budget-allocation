"""Draw h1_val_curves.png from h1_val_curves.csv (validation curves parsed by code/scripts/analyze_h1.py)."""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = (("G0", "G0 GRPO", "#2a78d6", "o", "-"), ("G2", "G2 分配", "#eb6834", "s", "-"),
          ("G3", "G3 分配-校正", "#1baf7a", "^", "-"), ("G4", "G4 只重加权", "#eda100", "D", "--"))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SE = 2.2  # one evaluation on 500 prompts at p ≈ 0.38

acc = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(os.path.join(HERE, "h1_val_curves.csv"))):
    acc[r["group"]][int(r["step"])].append(100 * float(r["val_acc"]))

plt.rcParams.update({"font.family": "Hiragino Sans GB", "font.size": 8})
fig, ax = plt.subplots(figsize=(5.2, 2.7))
for group, label, color, marker, style in SERIES:
    steps = sorted(acc[group])
    ax.plot(steps, [sum(acc[group][s]) / len(acc[group][s]) for s in steps], color=color, linestyle=style,
            linewidth=1.5, marker=marker, markersize=3.5, markeredgecolor="white", markeredgewidth=0.5, label=label)
ax.errorbar([212], [33], yerr=[SE], color=MUTED, capsize=3, linewidth=1, clip_on=False)
ax.text(212, 33 - SE - 0.4, "单次评测\n标准误 ±2.2", ha="center", va="top", color=MUTED, fontsize=7)
ax.set_xlim(0, 222)
ax.set_xticks(range(0, 201, 40))
ax.set_ylim(24, 41)
ax.set_yticks(range(24, 41, 4))
ax.set_yticklabels([f"{y}%" for y in range(24, 41, 4)])
ax.set_xlabel("训练步数", color=MUTED)
ax.set_ylabel("验证集准确率", color=MUTED)
ax.grid(axis="y", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(loc="lower center", ncol=4, frameon=False, labelcolor=INK, bbox_to_anchor=(0.48, 1.0), handlelength=2.2)
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(HERE, "h1_val_curves.png"), dpi=300)
