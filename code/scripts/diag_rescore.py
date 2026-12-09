"""Rescore every cached diagnostic generation with the strict (math_dapo, used in training) and fixed (R1) scorers.
Writes diag/scores/<model>.parquet (per problem) and diag/scores_both.csv (per model). Validation set only.

A model whose scores file is newer than its generations is not rescored. For the training-prompt check set
DIAG_EVAL=diag/eval_train DIAG_DATA=data/diag_train500.parquet DIAG_SCORES=diag/scores_train DIAG_CSV=diag/scores_train.csv."""
import collections
import glob
import importlib.util
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

# Pure-CPU scoring: hide GPU/DCU devices before anything runs so spawned symcheck workers never init HIP/CUDA/amd_comgr.
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = "/home/tione/notebook/rlvr_alloc"


def _load_math_dapo():
    """Load verl's pure-Python math_dapo.py directly by file path without importing verl/__init__.py (which imports torch)."""
    verl_spec = importlib.util.find_spec("verl")
    if verl_spec is None or not verl_spec.submodule_search_locations:
        raise RuntimeError("verl package not found")
    path = os.path.join(verl_spec.submodule_search_locations[0], "utils", "reward_score", "math_dapo.py")
    spec = importlib.util.spec_from_file_location("_math_dapo_standalone", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def maj(res):  # res: list of (ok, pred); majority over parsable answers, ties broken by first occurrence
    preds = [p for _, p in res if p and p != "[INVALID]"]
    if not preds:
        return False
    top = collections.Counter(preds).most_common(1)[0][0]
    return next(ok for ok, p in res if p == top)


def main():
    import pandas as pd

    sys.path.insert(0, f"{ROOT}/code")
    from alloc import symcheck

    math_dapo = _load_math_dapo()
    assert "torch" not in sys.modules, "diag_rescore.py must stay pure-CPU without importing torch"

    def both(x):
        t, gt = x
        s = math_dapo.compute_score(t, gt)
        acc_s = bool(s["acc"])
        pred = s.get("pred")
        acc_f = acc_s or (bool(pred) and pred != "[INVALID]" and symcheck.equal(pred, gt))
        return acc_s, acc_f, pred

    EVAL = os.path.join(ROOT, os.environ.get("DIAG_EVAL", "diag/eval"))
    SCORES = os.path.join(ROOT, os.environ.get("DIAG_SCORES", "diag/scores"))
    val = pd.read_parquet(os.path.join(ROOT, os.environ.get("DIAG_DATA", "data/val.parquet")))
    gts = [r["ground_truth"] for r in val["reward_model"]]
    os.makedirs(SCORES, exist_ok=True)
    rows = []
    ex = ThreadPoolExecutor(32)

    def summary(m, d):
        n = int(d.n.iloc[0])
        row = dict(model=m)
        for sfx in ["strict", "fixed"]:
            row[f"greedy_{sfx}"] = 100 * d[f"greedy_{sfx}"].mean()
            row[f"greedy2_{sfx}"] = 100 * d[f"greedy2_{sfx}"].mean()
            row[f"avg32_{sfx}"] = 100 * (d[f"k_{sfx}"] / n).mean()
            row[f"maj32_{sfx}"] = 100 * d[f"maj_{sfx}"].mean()
            row[f"pass32_{sfx}"] = 100 * (d[f"k_{sfx}"] > 0).mean()
        row["invalid"] = 100 * (d.invalid / n).mean()
        return row

    for f in sorted(glob.glob(f"{EVAL}/*.gen.pkl")):
        m = os.path.basename(f)[:-8]
        done = f"{SCORES}/{m}.parquet"
        if os.path.exists(done) and os.path.getmtime(done) >= os.path.getmtime(f):
            rows.append(summary(m, pd.read_parquet(done)))
            continue
        g = pickle.load(open(f, "rb"))
        g1 = list(ex.map(both, zip(g["o1"], gts)))
        g2 = list(ex.map(both, zip(g["o2"], gts)))
        flat = [(t, gts[i]) for i, s in enumerate(g["s"]) for t, _, _ in s]
        sc = list(ex.map(both, flat))
        n = len(g["s"][0])
        per = []
        for i in range(len(gts)):
            r = sc[i * n:(i + 1) * n]
            per.append(dict(i=i, source=val["extra_info"][i].get("source"),
                            greedy_strict=g1[i][0], greedy_fixed=g1[i][1], greedy2_strict=g2[i][0], greedy2_fixed=g2[i][1],
                            k_strict=sum(a for a, _, _ in r), k_fixed=sum(b for _, b, _ in r), n=n,
                            maj_strict=maj([(a, p) for a, _, p in r]), maj_fixed=maj([(b, p) for _, b, p in r]),
                            invalid=sum(p in (None, "[INVALID]") for _, _, p in r)))
        d = pd.DataFrame(per); d.to_parquet(done)
        row = summary(m, d)
        rows.append(row)
        print(m, {k: round(v, 1) for k, v in row.items() if k != "model"}, flush=True)
    out = pd.DataFrame(rows).round(2)
    out.to_csv(os.path.join(ROOT, os.environ.get("DIAG_CSV", "diag/scores_both.csv")), index=False)
    print(out.to_string(index=False)); print("symcheck", symcheck.stats)


if __name__ == "__main__":
    main()
