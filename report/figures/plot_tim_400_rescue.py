"""Draw tim_400_rescue (PDF vector + 300 DPI PNG + grayscale preview)
following scipilot-figure-skill publication standards:
- Okabe-Ito colorblind-safe palette + redundant linestyle/marker encoding
- Panel (d) uses a Cleveland dot plot (eliminating truncated bar axis pitfall!)
- Auto-aligned (a)-(d) labels via layout_tools + automated visual_qa & check_figure audit
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SKILL_SCRIPTS = "/Users/zyc/.gemini/config/skills/scipilot-figure-skill/scripts"
sys.path.insert(0, SKILL_SCRIPTS)
from check_figure import check_figure, print_report as print_check_report
from export_figure import export_figure
from layout_tools import add_panel_labels, finalize_figure
from setup_style import setup_style
from visual_qa import audit_layout, print_report as print_qa_report

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXPS = os.path.join(ROOT, "server_archive_pro5k", "exps")
DATA = os.path.join(ROOT, "report_neurips", "research", "data")

# Okabe-Ito colorblind-safe palette
INK, MUTED, GRID = "#111111", "#555555", "#E2E2DE"
OI_VERMIL = "#D55E00"  # collapsed seed 1
OI_GREEN = "#009E73"   # k3tis rescued seeds
OI_BLUE = "#0072B2"    # large-budget baselines
OI_ORANGE = "#E69F00"  # K3 threshold
OI_GRAY = "#7A7A75"    # uncollapsed baseline seeds

PAT = re.compile(r"step:(\d+) - (.*)")
KV = re.compile(r"([a-zA-Z0-9_./@-]+):(?:np\.float\d+\(|np\.int\d+\()?([-+0-9.eE]+)\)?")


def parse_series(run, keys):
    txt = open(os.path.join(EXPS, run, "train.log"), errors="ignore").read()
    out = {k: ([], []) for k in keys}
    for m in PAT.finditer(txt):
        st = int(m.group(1))
        d = {k: float(v) for k, v in KV.findall(m.group(2))}
        for k in keys:
            if k in d:
                out[k][0].append(st)
                out[k][1].append(d[k])
    return {k: (np.array(xs), np.array(ys)) for k, (xs, ys) in out.items()}


def smooth(y, win=7):
    if len(y) < win:
        return y
    kernel = np.ones(win) / win
    return np.convolve(np.pad(y, (win // 2, win - 1 - win // 2), mode="edge"), kernel, mode="valid")


setup_style(journal="general", lang="zh", use_sciplots=False)
plt.rcParams.update({
    "font.size": 7.8,
    "axes.titlesize": 8.4,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

keys = ["rollout_corr/kl", "val-core/math_dapo/acc/mean@1", "actor/entropy"]
no_tim = [parse_series(f"G0lr5cos400_s{s}", keys) for s in (0, 1, 2)]
with_tim = [parse_series(f"G0lr5cos400tis_s{s}", keys) for s in (0, 1, 2)]

fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.95))
ax_kl, ax_val, ax_ent, ax_dot = axes.ravel()

# --- (a) rollout_corr/kl (log scale, decimal ticks) ---
for s in (0, 2):
    xs, ys = no_tim[s]["rollout_corr/kl"]
    ax_kl.plot(xs, np.maximum(smooth(ys, 5), 1e-4), color=OI_GRAY, lw=1.0, ls="--", alpha=0.85,
               label="原版 400 步 s0/s2（未崩溃）" if s == 0 else None)
xs1, ys1 = no_tim[1]["rollout_corr/kl"]
ax_kl.plot(xs1, np.maximum(smooth(ys1, 5), 1e-4), color=OI_VERMIL, lw=1.9, ls="-", label="原版 400 步 s1（崩溃）")
for s in (0, 1, 2):
    xs, ys = with_tim[s]["rollout_corr/kl"]
    ax_kl.plot(xs, np.maximum(smooth(ys, 5), 1e-4), color=OI_GREEN, lw=1.35 if s == 1 else 0.9,
               ls="-", alpha=0.95 if s == 1 else 0.65, label="400 步 + k3tis（s0/s1/s2）" if s == 1 else None)
ax_kl.axhline(0.01, color=OI_ORANGE, lw=1.0, ls=":", label="K3 拒绝掩码阈值 (0.01)")
ax_kl.set_yscale("log")
ax_kl.set_ylim(1.2e-4, 0.38)
ax_kl.set_yticks([2e-4, 1e-3, 1e-2, 1e-1])
ax_kl.set_yticklabels(["0.0002", "0.001", "0.01", "0.1"])
ax_kl.minorticks_off()
ax_kl.set_xlim(0, 405)
ax_kl.set_ylabel("推理–训练概率差 KL（对数）", color=MUTED)
ax_kl.set_xlabel("训练步数", color=MUTED)
ax_kl.set_title("推理–训练概率差：k3tis 锁死 KL ≤ 0.00064", color=INK, pad=6)
ax_kl.legend(loc="upper left", frameon=False, handlelength=1.5)

# --- (b) Validation greedy accuracy ---
for s in (0, 2):
    xs, ys = no_tim[s]["val-core/math_dapo/acc/mean@1"]
    ax_val.plot(xs, ys * 100, color=OI_GRAY, lw=1.0, ls="--", alpha=0.85)
xs1, ys1 = no_tim[1]["val-core/math_dapo/acc/mean@1"]
ax_val.plot(xs1, ys1 * 100, color=OI_VERMIL, lw=1.9, marker="o", markersize=2.6, markevery=2)
for s in (0, 1, 2):
    xs, ys = with_tim[s]["val-core/math_dapo/acc/mean@1"]
    ax_val.plot(xs, ys * 100, color=OI_GREEN, lw=1.35 if s == 1 else 0.95,
                marker="D" if s == 1 else None, markersize=2.4, markevery=3, alpha=0.95 if s == 1 else 0.7)
ax_val.annotate("s1 崩溃至 7.8%\n(83.3% 不可解析)", xy=(320, 7.82), xytext=(110, 13.5),
                fontsize=6.9, color=OI_VERMIL,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=OI_VERMIL, lw=0.9))
ax_val.annotate("k3tis 救活 s1\n终点 avg@32 39.64%", xy=(380, 43.2), xytext=(246, 30.8),
                fontsize=6.9, color=OI_GREEN,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=OI_GREEN, lw=0.9))
ax_val.set_ylim(4, 47.5)
ax_val.set_xlim(0, 405)
ax_val.set_ylabel("训练期验证贪心准确率 (%)", color=MUTED)
ax_val.set_xlabel("训练步数", color=MUTED)
ax_val.set_title("验证准确率轨迹：仅屏蔽 0.006% 序列防崩溃", color=INK, pad=6)

# --- (c) Policy entropy ---
for s in (0, 2):
    xs, ys = no_tim[s]["actor/entropy"]
    ax_ent.plot(xs, np.maximum(smooth(ys, 5), 0.015), color=OI_GRAY, lw=1.0, ls="--", alpha=0.85)
xs1, ys1 = no_tim[1]["actor/entropy"]
ax_ent.plot(xs1, np.maximum(smooth(ys1, 5), 0.015), color=OI_VERMIL, lw=1.9)
for s in (0, 1, 2):
    xs, ys = with_tim[s]["actor/entropy"]
    ax_ent.plot(xs, np.maximum(smooth(ys, 5), 0.015), color=OI_GREEN, lw=1.35 if s == 1 else 0.9,
                alpha=0.95 if s == 1 else 0.65)
ax_ent.set_yscale("log")
ax_ent.set_ylim(0.025, 10.0)
ax_ent.set_yticks([0.05, 0.2, 1.0, 5.0])
ax_ent.set_yticklabels(["0.05", "0.2", "1.0", "5.0"])
ax_ent.minorticks_off()
ax_ent.set_xlim(0, 405)
ax_ent.set_ylabel("Token 策略熵（对数）", color=MUTED)
ax_ent.set_xlabel("训练步数", color=MUTED)
ax_ent.set_title("策略熵：s1 末段爆炸至 6.4 vs k3tis 平稳收敛", color=INK, pad=6)

# --- (d) Cleveland Dot Plot (no truncated bars! shows mean diamond + 3 seed circles) ---
s5 = json.load(open(os.path.join(DATA, "stage5_results_20261121.json")))["groups"]["strict"]
t5 = json.load(open(os.path.join(DATA, "stage5_test_results_20261122.json")))["benchmarks"]["strict"]

items = [
    ("G0 (256×4) · 1.67亿", s5["G0b256g4lr5cos"]["clean458_mean"], s5["G0b256g4lr5cos"]["clean458_seeds"], t5["G0b256g4lr5cos"]["math500"]["mean"], OI_GRAY, "o"),
    ("G0 余弦 · 1.70亿", s5["G0lr5cos"]["clean458_mean"], s5["G0lr5cos"]["clean458_seeds"], t5["G0lr5cos"]["math500"]["mean"], OI_GRAY, "o"),
    ("G11 余弦 · 1.69亿", s5["G11lr5cos"]["clean458_mean"], s5["G11lr5cos"]["clean458_seeds"], t5["G11lr5cos"]["math500"]["mean"], OI_BLUE, "s"),
    ("G1 动态采样 · 4.77亿", s5["G1lr5cos"]["clean458_mean"], s5["G1lr5cos"]["clean458_seeds"], t5["G1lr5cos"]["math500"]["mean"], OI_BLUE, "s"),
    ("G0 批量256 · 3.29亿", s5["G0b256lr5cos"]["clean458_mean"], s5["G0b256lr5cos"]["clean458_seeds"], t5["G0b256lr5cos"]["math500"]["mean"], OI_BLUE, "s"),
    ("400步+k3tis · 3.26亿", s5["G0lr5cos400tis"]["clean458_mean"], s5["G0lr5cos400tis"]["clean458_seeds"], t5["G0lr5cos400tis"]["math500"]["mean"], OI_GREEN, "D"),
]
y = np.arange(len(items))
ax_dot.axvline(s5["G0lr5cos"]["clean458_mean"], color=GRID, lw=1.0, ls=":", zorder=1)
for i, (lbl, val_m, seeds, m500, col, mk) in enumerate(items):
    # Thin range line connecting min to max seed (shows spread directly)
    ax_dot.plot([min(seeds), max(seeds)], [i, i], color=col, lw=1.8, alpha=0.45, zorder=2)
    # Individual 3 seeds
    ax_dot.scatter(seeds, np.full(3, i), s=22, marker="o", facecolor="white", edgecolor=col, linewidth=1.0, zorder=4)
    # Group mean marker
    ax_dot.scatter([val_m], [i], s=54, marker=mk, color=col, edgecolor="white", linewidth=0.8, zorder=5)
    x_txt = max(val_m, max(seeds)) + 0.28
    ax_dot.text(x_txt, i, f"{val_m:.2f}% (M500 {m500:.2f}%)", va="center", ha="left",
                fontsize=6.5, color=INK, fontweight="bold" if col == OI_GREEN else "normal")

ax_dot.set_yticks(y)
ax_dot.set_yticklabels([b[0] for b in items], fontsize=6.9, color=INK)
ax_dot.set_ylim(-0.6, len(items) - 0.4)
ax_dot.set_xlim(35.0, 46.2)
ax_dot.set_xlabel("干净验证 avg@32 (%)；括号为 MATH500", color=MUTED, fontsize=7.3)
ax_dot.set_title("等预算终点点图（实心=均值，空心=3 种子）", color=INK, pad=6)

for ax in axes.ravel():
    ax.grid(True, color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=2.5, width=0.6)

finalize_figure(fig)
add_panel_labels(fig, axes=axes.ravel().tolist(), style="ieee", fontsize=9.2, x_offset_pt=-22, y_offset_pt=4)

qa = audit_layout(fig)
print("=== VISUAL QA: tim_400_rescue ===")
print_qa_report(qa)

base = os.path.join(HERE, "tim_400_rescue")
files = export_figure(fig, basename=base, formats=["pdf", "png"], size_inches=(7.2, 4.95),
                      dpi=300, grayscale_preview=True)
print("Exported:", files)
for f in files:
    if f.endswith((".pdf", ".png")) and "_gray" not in f:
        issues, info = check_figure(f, min_dpi=300, target_inches=(7.2, 4.95))
        print_check_report(f, issues, info)
