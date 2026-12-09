"""Write data/test_all.parquet: the four test sets back to back, same columns as val.parquet, source = set name.

Usage: python code/scripts/diag_test_set.py   (CPU only; prints row counts, never the problems)
Order: math500 (500), aime24 (30), aime25 (30), amc23 (40). One file lets diag_eval.py load each model once.
The test sets are evaluated once, by queue_test.sh, on the checkpoints fixed in research/PLAN.md (2026-11-12).
"""
import os

import pandas as pd

ROOT = "/home/tione/notebook/rlvr_alloc"
out = f"{ROOT}/data/test_all.parquet"
if not os.path.exists(out):
    parts = []
    for name in ("math500", "aime24", "aime25", "amc23"):
        d = pd.read_parquet(f"{ROOT}/data/{name}.parquet")
        d["extra_info"] = [dict(e, source=name) for e in d["extra_info"]]
        parts.append(d)
    pd.concat(parts, ignore_index=True).to_parquet(out)
d = pd.read_parquet(out)
print(out, len(d), pd.Series([e["source"] for e in d["extra_info"]]).value_counts(sort=False).to_dict())
