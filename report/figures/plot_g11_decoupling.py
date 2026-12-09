"""Draw g11_decoupling_mechanism (PDF vector + 300 DPI PNG + grayscale preview)
following scipilot-figure-skill publication standards:
- Okabe-Ito colorblind-safe palette + redundant marker/linestyle encoding
- Small-sample (n=3) dot-and-interval plot (no bare mean bars masking n=3)
- Auto-aligned panel labels via layout_tools + automated visual_qa & check_figure audit
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SKILL_SCRIPTS = "/Users/zyc/.gemini/config/skills/scipilot-figure-skill/scripts"
sys.path.insert(0, SKILL_SCRIPTS)
from check_figure import check_figure, print_report as print_check_report
from export_figure import export_figure
from layout_tools import add_panel_labels, finalize_figure
from setup_style import setup_style
from visual_qa import audit_layout, print_report as print_qa_report

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(ROOT, "report_neurips", "research", "data")
EXPS = os.path.join(ROOT, "server_archive_pro5k", "exps")

# Okabe-Ito colorblind-safe palette
INK, MUTED, GRID = "#111111", "#555555", "#E2E2DE"
OI_BLUE = "#0072B2"
OI_GREEN = "#009E73"
OI_VERMIL = "#D55E00"
OI_GRAY = "#666666"

clean = np.ones(500, bool)
clean[json.load(open(os.path.join(DATA, "val_twins.json")))["val_twin_idx"]] = False


def load_val(group):
    arr = []
    for s in range(3):
        df = pd.read_parquet(os.path.join(DATA, "diag_scores", f"{group}_s{s}_200.parquet")).sort_values("i")
        arr.append((df["k_strict"].to_numpy(float) / df["n"].to_numpy(float)) * 100.0)
    return np.stack(arr, axis=0)[:, clean]


def load_math500(group):
    arr = []
    for s in range(3):
        p5 = os.path.join(DATA, "diag_scores_test_stage5", f"{group}_s{s}_200.parquet")
        p1 = os.path.join(DATA, "diag_scores_test", f"{group}_s{s}_200.parquet")
        df = pd.read_parquet(p5 if os.path.exists(p5) else p1).sort_values("i")
        df = df[df["source"] == "math500"]
        arr.append((df["k_strict"].to_numpy(float) / df["n"].to_numpy(float)) * 100.0)
    return np.stack(arr, axis=0)


def paired(A, B, rng):
    diff = A - B
    ps = diff.mean(axis=1)
    pq = diff.mean(axis=0)
    se = float(pq[rng.integers(0, len(pq), size=(4000, len(pq)))].mean(axis=1).std(ddof=1))
    return float(pq.mean()), se, ps


def log_stats(group):
    pat = re.compile(r"step:(\d+) - (.*)")
    kv = re.compile(r"([a-zA-Z0-9_./@-]+):(?:np\.float\d+\(|np\.int\d+\()?([-+0-9.eE]+)\)?")
    pw_max, ent = [], []
    for s in range(3):
        txt = open(os.path.join(EXPS, f"{group}_s{s}", "train.log"), errors="ignore").read()
        steps = {int(m.group(1)): {k: float(v) for k, v in kv.findall(m.group(2))} for m in pat.finditer(txt)}
        ks = sorted(steps)[-40:]
        pw_max.append(np.mean([steps[t]["weight/prompt_weight_max"] for t in ks]))
        ent.append(np.mean([steps[t]["actor/entropy"] for t in ks]))
    return np.array(pw_max), np.array(ent)


setup_style(journal="general", lang="zh", use_sciplots=False)
plt.rcParams.update({
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

rng = np.random.default_rng(0)
val_g0, m5_g0 = load_val("G0"), load_math500("G0")
groups = ["G11", "G12", "G13"]
labels = ["G11\n(分配+隐式权重)", "G12\n(仅采样·去权重)", "G13\n(仅重加权)"]
val_res = [paired(load_val(g), val_g0, rng) for g in groups]
m5_res = [paired(load_math500(g), m5_g0, rng) for g in groups]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.18, 1.0]})

# --- Panel (a): Dot-and-interval plot (no bars for n=3; redundant marker + color) ---
x = np.arange(len(groups))
dx = 0.19
ax1.axhline(0, color=MUTED, linewidth=0.9, ls="--", zorder=1)
for res, offset, col, mk, name in [
    (val_res, -dx, OI_BLUE, "o", "干净验证 458 (avg@32)"),
    (m5_res, +dx, OI_GREEN, "D", "MATH500 测试 (avg@16)"),
]:
    for i, (mean, se, seeds) in enumerate(res):
        xi = x[i] + offset
        # Light vertical stem from 0 for instant sign readability (without bar-area distortion)
        ax1.plot([xi, xi], [0, mean], color=col, lw=1.4, alpha=0.35, zorder=2)
        # ±1 SE error bar + bold mean marker
        ax1.errorbar([xi], [mean], yerr=[se], fmt=mk, color=col, markersize=6.2,
                     markeredgecolor="white", markeredgewidth=0.8, ecolor=col,
                     elinewidth=1.4, capsize=3.0, zorder=4, label=name if i == 0 else None)
        # Individual 3 seeds shown directly (n=3 transparency)
        jitter = np.array([-0.055, 0.0, 0.055])
        ax1.scatter(np.full(3, xi) + jitter, seeds, s=18, marker=mk,
                    facecolor="white", edgecolor=col, linewidth=0.9, alpha=0.92, zorder=5)
        va = "bottom" if mean >= 0 else "top"
        y_txt = (max(mean + se, seeds.max()) + 0.11) if mean >= 0 else (min(mean - se, seeds.min()) - 0.11)
        ax1.text(xi, y_txt, f"{mean:+.2f}", ha="center", va=va, fontsize=7.2, color=INK, fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(labels, color=INK)
ax1.set_ylabel("相对 G0 准确率差（百分点，±1 题目 SE）", color=MUTED)
ax1.set_xlim(-0.55, 2.55)
ax1.set_ylim(-1.42, 1.92)
ax1.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
ax1.legend(loc="upper right", frameon=False, handletextpad=0.3)
ax1.set_title("验证集与 MATH500 双基准解耦结果（n=3 种子）", color=INK, pad=8)
ax1.text(0.02, 0.04, "G12 保留 G11 收益 80% / 82%\nG13 仅重加权双双低于 G0 (ρ < 0)",
         transform=ax1.transAxes, fontsize=6.9, color=MUTED,
         bbox=dict(boxstyle="round,pad=0.28", facecolor="#F7F7F5", edgecolor=GRID, linewidth=0.7))

# --- Panel (b): Mechanism parallelogram (weight concentration vs convergence entropy) ---
coords = {}
style = {
    "G0": (OI_GRAY, "o", "G0 均匀基线", (10, -2)),
    "G11": (OI_BLUE, "D", "G11 信息分配\n(采样+权重)", (-8, -19)),
    "G12": (OI_GREEN, "^", "G12 去权重\n(仅采样)", (10, -18)),
    "G13": (OI_VERMIL, "s", "G13 仅重加权\n(高方差拖慢)", (-10, -14)),
}
for g in ("G0", "G11", "G12", "G13"):
    pw, ent = log_stats(g)
    coords[g] = (float(pw.mean()), float(ent.mean()))
    col, mk, lbl, off = style[g]
    ax2.scatter(pw, ent, s=20, marker=mk, facecolor="white", edgecolor=col, linewidth=0.9, alpha=0.65, zorder=2)
    ax2.scatter([pw.mean()], [ent.mean()], s=62, marker=mk, color=col, edgecolor="white", linewidth=0.9, zorder=5)
    ax2.annotate(lbl, coords[g], xytext=off, textcoords="offset points", fontsize=7.2, color=INK,
                 ha="left" if off[0] > 0 else "right", va="center")

for src, dst, col, ls, rad in [
    ("G0", "G12", OI_GREEN, "-", -0.14),
    ("G0", "G13", OI_VERMIL, "--", 0.14),
    ("G12", "G11", OI_BLUE, "-", -0.14),
]:
    ax2.annotate("", xy=coords[dst], xytext=coords[src],
                 arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.32", color=col, lw=1.3,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=7, shrinkB=7), zorder=3)

ax2.invert_yaxis()
ax2.set_xlim(2.45, 4.38)
ax2.set_ylim(0.203, 0.168)
ax2.set_xlabel("批内最大单题权重倍数（相对均权）", color=MUTED)
ax2.set_ylabel("训练末段策略熵（越低收敛越快）", color=MUTED)
ax2.set_title("机制拆解：权重集中 vs 收敛速度", color=INK, pad=8)

for ax in (ax1, ax2):
    ax.grid(True, color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=2.5, width=0.6)

finalize_figure(fig)
add_panel_labels(fig, axes=[ax1, ax2], style="ieee", fontsize=9.5, x_offset_pt=-22, y_offset_pt=4)

qa = audit_layout(fig)
print("=== VISUAL QA: g11_decoupling_mechanism ===")
print_qa_report(qa)

base = os.path.join(HERE, "g11_decoupling_mechanism")
files = export_figure(fig, basename=base, formats=["pdf", "png"], size_inches=(7.2, 3.05),
                      dpi=300, grayscale_preview=True)
print("Exported:", files)
for f in files:
    if f.endswith((".pdf", ".png")) and "_gray" not in f:
        issues, info = check_figure(f, min_dpi=300, target_inches=(7.2, 3.05))
        print_check_report(f, issues, info)
