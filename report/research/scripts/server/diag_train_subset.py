"""Write data/diag_train500.parquet: 250 DAPO + 250 MATH training prompts, fixed seed, same columns as val.parquet.

Usage: python code/scripts/diag_train_subset.py   (CPU only)
Evaluating a frozen model on it with diag_eval.py --data tells whether the gap between the training accuracy in
train.log and the validation avg@32 comes from the prompts or from the two evaluation paths
(research/EVAL_20261110.md, section 4, A4). Training prompts only; the test sets are not read.
"""
import os

import numpy as np
import pandas as pd

ROOT = "/home/tione/notebook/rlvr_alloc"
out = f"{ROOT}/data/diag_train500.parquet"
if not os.path.exists(out):
    train = pd.read_parquet(f"{ROOT}/data/train.parquet")
    src = np.array([e["source"] for e in train["extra_info"]])
    rng = np.random.default_rng(0)
    names = sorted(set(src))
    assert len(names) == 2, names
    idx = np.concatenate([rng.choice(np.where(src == s)[0], 250, replace=False) for s in names])
    train.iloc[np.sort(idx)].reset_index(drop=True).to_parquet(out)
d = pd.read_parquet(out)
print(out, len(d), pd.Series([e["source"] for e in d["extra_info"]]).value_counts().to_dict())
