"""Reproducible summary for Stage-5 validation diagnostics (2026-11-21)."""
import argparse, json, pathlib
import numpy as np, pandas as pd
from scipy import stats


def load_avg(sdir, model, col):
    df = pd.read_parquet(sdir / f"{model}.parquet").sort_values("i")
    assert len(df) == 500 and (df["n"] == 32).all()
    return (df[f"k_{col}"].to_numpy(float) / df["n"].to_numpy(float)) * 100.0


def load_group(sdir, prefix, step, col, seeds=(0, 1, 2)):
    return np.stack([load_avg(sdir, f"{prefix}_s{s}_{step}", col) for s in seeds], axis=0)


def paired(A, B, mask, rng):
    if mask is not None:
        A, B = A[:, mask], B[:, mask]
    d = A - B
    ps, pq = d.mean(1), d.mean(0)
    m = float(pq.mean())
    idx = rng.integers(0, len(pq), size=(4000, len(pq)))
    qse = float(pq[idx].mean(1).std(ddof=1))
    ssd = float(ps.std(ddof=1))
    half = float(stats.t.ppf(0.975, df=len(ps) - 1)) * ssd / np.sqrt(len(ps))
    return {"mean_diff": round(m, 4), "question_se": round(qse, 4),
            "seed_diffs": [round(float(x), 4) for x in ps], "seed_sd": round(ssd, 4),
            "seed_t_ci95": [round(m - half, 4), round(m + half, 4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=pathlib.Path, default=pathlib.Path("."))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/stage5_results_20261121.json"))
    args = ap.parse_args()
    sdir = args.base / "data/diag_scores"
    twins = set(json.loads((args.base / "data/val_twins.json").read_text())["val_twin_idx"])
    cm = np.array([i not in twins for i in range(500)], dtype=bool)
    assert len(twins) == 42 and cm.sum() == 458
    logs = json.loads((args.base / "data/stage5_logs_20261121.json").read_text())
    specs = {
        "G0": ("G0", 200), "G11": ("G11", 200), "G12": ("G12", 200), "G13": ("G13", 200),
        "G0lr5cos": ("G0lr5cos", 200), "G11lr5cos": ("G11lr5cos", 200),
        "G1lr5cos": ("G1lr5cos", 200), "G0b256lr5cos": ("G0b256lr5cos", 200),
        "G0b256g4lr5cos": ("G0b256g4lr5cos", 200),
        "G0lr5cos400": ("G0lr5cos400", 400), "G0lr5cos400tis": ("G0lr5cos400tis", 400),
    }
    comps = [
        ("G11_minus_G0", "G11", "G0"), ("G12_minus_G0", "G12", "G0"),
        ("G13_minus_G0", "G13", "G0"), ("G12_minus_G11", "G12", "G11"),
        ("G12_minus_G13", "G12", "G13"), ("G11_minus_G13", "G11", "G13"),
        ("G0cos400tis_minus_G0cos400", "G0lr5cos400tis", "G0lr5cos400"),
        ("G0cos400tis_minus_G0b256cos", "G0lr5cos400tis", "G0b256lr5cos"),
        ("G0cos400tis_minus_G1cos", "G0lr5cos400tis", "G1lr5cos"),
        ("G0cos400tis_minus_G0cos", "G0lr5cos400tis", "G0lr5cos"),
        ("G0b256g4cos_minus_G0cos", "G0b256g4lr5cos", "G0lr5cos"),
        ("G0b256g4cos_minus_G11cos", "G0b256g4lr5cos", "G11lr5cos"),
    ]
    out = {"clean_count": 458, "all_count": 500, "groups": {}, "comparisons": {}, "logs": logs}
    for col in ("strict", "fixed"):
        arrs = {k: load_group(sdir, p, st, col) for k, (p, st) in specs.items()}
        out["groups"][col] = {
            k: {"all500_mean": round(float(a.mean()), 4), "all500_seeds": [round(float(x), 4) for x in a.mean(1)],
                "clean458_mean": round(float(a[:, cm].mean()), 4), "clean458_seeds": [round(float(x), 4) for x in a[:, cm].mean(1)]}
            for k, a in arrs.items()
        }
        rng = np.random.default_rng(0)
        out["comparisons"][col] = {
            n: {"clean458": paired(arrs[a], arrs[b], cm, rng), "all500": paired(arrs[a], arrs[b], None, rng)}
            for n, a, b in comps
        }
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
