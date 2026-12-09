"""Check the predictions written down on 2026-11-10 (research/PLAN.md) against the frozen-model diagnostics.

Usage (from report_neurips/research):  python scripts/eval_1110/compare_predictions.py
Reads data/diag_scores/<model>.parquet (validation, both scorers) and data/diag_scores_train/<model>.parquet.
Models that are not there yet are reported as missing and their rows are skipped. Validation set only.
Main metric: avg@32 under the strict scorer, paired by problem; SE from resampling the problems.
42 validation problems also occur in the training set (data/val_twins.json, found 2026-11-10), so every
difference is given twice: on all 500 problems and on the 458 that the model never trained on.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.optimize import brentq

N = 32
D = {os.path.basename(f)[:-8]: pd.read_parquet(f).sort_values("i").reset_index(drop=True)
     for f in glob.glob("data/diag_scores/*.parquet")}
DT = {os.path.basename(f)[:-8]: pd.read_parquet(f).sort_values("i").reset_index(drop=True)
      for f in glob.glob("data/diag_scores_train/*.parquet")}
rng = np.random.default_rng(0)
CLEAN = np.ones(500, bool)
CLEAN[json.load(open("data/val_twins.json"))["val_twin_pos"]] = False


def pm(d):
    """mean +- bootstrap SE of a per-problem difference, on all problems and on the clean ones."""
    out = []
    for m in (np.ones(len(d), bool), CLEAN):
        x = d[m]
        se = np.std([x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)])
        out.append(f"{100 * x.mean():+.2f} +- {100 * se:.2f} (z={x.mean() / se:+.1f})")
    return f"all {out[0]} | clean {out[1]}"


def runs(group, step=200, seeds=(0, 1, 2)):
    return [f"{group}_s{s}_{step}" for s in seeds]


def have(names):
    return [n for n in names if n in D]


def p(names, col="k_strict"):
    return np.mean([D[n][col].values / N for n in names], axis=0)


def stat(names, f):
    return float(np.mean([f(D[n]) for n in names]))


def summary(label, names):
    ok = have(names)
    if not ok:
        print(f"  {label:26s} missing")
        return
    avg = stat(ok, lambda d: 100 * d.k_strict.mean() / N)
    cl = stat(ok, lambda d: 100 * d.k_strict[CLEAN].mean() / N)
    gr = stat(ok, lambda d: 50 * (d.greedy_strict.mean() + d.greedy2_strict.mean()))
    mj = stat(ok, lambda d: 100 * d.maj_strict.mean())
    ps = stat(ok, lambda d: 100 * (d.k_strict > 0).mean())
    lav = stat(ok, lambda d: 100 * d.k_fixed.mean() / N)
    per = " ".join(f"{100 * D[n].k_strict.mean() / N:.2f}" for n in ok)
    print(f"  {label:26s} n={len(ok)}  avg@32 {avg:5.2f} [{per}]  clean {cl:5.2f}  greedy {gr:5.1f}  maj {mj:5.1f}"
          f"  pass {ps:5.1f}  lenient avg {lav:5.2f}")


def diff(label, a, b, pred=None):
    """b - a on avg@32 (strict), paired by problem."""
    a, b = have(a), have(b)
    # A partly finished training group must be compared with the same baseline seeds.
    # Soup/member comparisons have no seed on one side and retain their original meaning.
    matched = ""
    if a and b and all(re.search(r"_s\d+_\d+$", n) for n in a + b):
        by_seed_a = {int(re.search(r"_s(\d+)_\d+$", n).group(1)): n for n in a}
        by_seed_b = {int(re.search(r"_s(\d+)_\d+$", n).group(1)): n for n in b}
        common = sorted(by_seed_a.keys() & by_seed_b.keys())
        matched = "  matched seeds " + ",".join(map(str, common))
        a, b = [by_seed_a[s] for s in common], [by_seed_b[s] for s in common]
    if not a or not b:
        print(f"  {label:34s} missing ({len(a)} vs {len(b)} models)")
        return None
    d = p(b) - p(a)
    seeds = ""
    if len(a) == len(b) > 1:
        seeds = "  per seed " + " ".join(f"{100 * (D[y].k_strict.mean() - D[x].k_strict.mean()) / N:+.2f}"
                                         for x, y in zip(a, b))
    note = "" if pred is None else f"   predicted {pred}"
    print(f"  {label:34s} {pm(d)}{seeds}{matched}{note}")
    return d


def contrast(label, plus, minus, pred):
    plus, minus = [have(x) for x in plus], [have(x) for x in minus]
    if not all(plus) or not all(minus):
        print(f"  {label:34s} missing")
        return
    d = np.mean([p(x) for x in plus], axis=0) - np.mean([p(x) for x in minus], axis=0)
    print(f"  {label:34s} {pm(d)}   predicted {pred}")


def shift(names, ref):
    """Common logit shift of every solvable problem that takes the reference models to this avg@32."""
    names, ref = have(names), have(ref)
    if not names or not ref:
        return None
    p0 = p(ref)
    solv = p0 > 0
    z0 = np.log(np.clip(p0, 1 / 192, 1 - 1 / 192) / (1 - np.clip(p0, 1 / 192, 1 - 1 / 192)))
    target = p(names).mean()
    return brentq(lambda x: (solv / (1 + np.exp(-(z0 + x)))).mean() - target, -4, 6)


G0 = runs("G0")
print(f"models with scores: {len(D)} validation, {len(DT)} training-prompt\n")

print("== A1. lr 1e-6, step 200: six groups against G0 (avg@32 strict) ==")
for g in ("G0", "G1", "G10", "G2", "G3", "G4", "G7", "G8", "G9"):
    summary(g, runs(g))
for g, pred in (("G2", "+0.2"), ("G3", "+0.1"), ("G4", "0"), ("G7", "-0.3"), ("G8", "-0.4"), ("G9", "-0.4")):
    diff(f"{g} - G0", G0, runs(g), pred)
contrast("{G7,G8,G9} - {G2,G3}", [runs("G7"), runs("G8"), runs("G9")], [runs("G2"), runs("G3")], "-0.5 (SE 0.18)")
contrast("{G7,G8} - {G2,G3}  (sampling only)", [runs("G7"), runs("G8")], [runs("G2"), runs("G3")], "-0.5")

print("\n== A2. cosine schedule (peak 5e-6), step 200 ==")
for g in ("G0lr5cos", "G1lr5cos", "G10lr5cos"):
    summary(g, runs(g))
    s = shift(runs(g), G0)
    if s is not None:
        print(f"  {'':26s} logit shift vs G0 lr 1e-6: {s:+.3f}")
diff("G1cos - G0cos", runs("G0lr5cos"), runs("G1lr5cos"), "within +-0.5")
diff("G10cos - G0cos", runs("G0lr5cos"), runs("G10lr5cos"), "none (watch pass@32)")
print("  step 100:")
for g in ("G0lr5cos", "G1lr5cos", "G10lr5cos"):
    summary(g + " @100", runs(g, 100))
diff("G1cos - G0cos @100", runs("G0lr5cos", 100), runs("G1lr5cos", 100))
diff("G10cos - G0cos @100", runs("G0lr5cos", 100), runs("G10lr5cos", 100))

print("\n== A3. weight average over seeds against the seeds themselves ==")
for soup, members in (("soup_G0lr5cos_200", runs("G0lr5cos")), ("soup_G0lr5_200", runs("G0lr5")),
                      ("soup_G0lr5_100", runs("G0lr5", 100))):
    summary(soup, [soup])
    diff(f"{soup} - seed mean", members, [soup], "> +0.5 means noise-limited")

print("\n== A4. training prompts through the diagnostic path (500 prompts, avg@32 strict) ==")
for m in ("base", "G0_s0_200", "G0lr5cos_s0_200"):
    if m in DT and m in D:
        t, v = DT[m], D[m]
        src = t.source.values
        by = "  ".join(f"{s}: train {100 * t.k_strict[src == s].mean() / N:.1f} / val "
                       f"{100 * v.k_strict[v.source.values == s].mean() / N:.1f}" for s in sorted(set(src)))
        print(f"  {m:20s} train prompts {100 * t.k_strict.mean() / N:5.2f}   validation {100 * v.k_strict.mean() / N:5.2f}"
              f"   | {by}")
    else:
        print(f"  {m:20s} missing")
print("  train.log accuracy for reference: base 11.3, G0 lr 1e-6 step 181-200 38.4, G0 cosine s0 46.6")

print("\n== B1. G0 with 256 prompts per step, lr 1e-6 ==")
summary("G0b256", runs("G0b256"))
diff("G0b256 - G0", G0, runs("G0b256"), "about +1.0")
diff("G0b256 - G1", runs("G1"), runs("G0b256"), "within +-0.5")

print("\n== B2. G11 information-optimal allocation, lr 1e-6 ==")
summary("G11", runs("G11"))
diff("G11 - G0", G0, runs("G11"), "about +0.6")
diff("G11 - G7", runs("G7"), runs("G11"), "about +0.9")

print("\n== C. G0 with 256 prompts per step under the cosine schedule (control for G1lr5cos) ==")
summary("G0b256lr5cos", runs("G0b256lr5cos"))
s = shift(runs("G0b256lr5cos"), G0)
if s is not None:
    print(f"  {'':26s} logit shift vs G0 lr 1e-6: {s:+.3f}")
diff("G0b256cos - G1cos", runs("G1lr5cos"), runs("G0b256lr5cos"), "within +-0.5")
diff("G0b256cos - G0cos", runs("G0lr5cos"), runs("G0b256lr5cos"), "about +1.3 (clean)")
diff("G0b256cos - G10cos", runs("G10lr5cos"), runs("G0b256lr5cos"))
