"""Average the fp32 weights of several merged models (same lineage, different seeds) into diag/merged/<name>.

Usage: python code/scripts/diag_soup.py NAME MODEL1 MODEL2 ...   (CPU only; models are names under diag/merged)
Seed noise in the weights is independent across seeds and the shared drift is not, so the average keeps the
drift and divides the noise energy by the number of seeds (research/EVAL_20261110.md, section 4, A3).
"""
import os
import shutil
import sys

from safetensors.torch import load_file, save_file

ROOT = "/home/tione/notebook/rlvr_alloc"
BASE = f"{ROOT}/models/Qwen2.5-Math-1.5B"
name, models = sys.argv[1], sys.argv[2:]
assert len(models) >= 2, "need at least two models"
path = f"{ROOT}/diag/merged/{name}"
if os.path.exists(f"{path}/model.safetensors"):
    print("exists", name)
    sys.exit(0)
acc = None
for m in models:
    sd = load_file(f"{ROOT}/diag/merged/{m}/model.safetensors")
    if acc is None:
        acc = {k: v.double() for k, v in sd.items()}
    else:
        assert sd.keys() == acc.keys(), f"{m}: different tensors"
        for k, v in sd.items():
            acc[k] += v.double()
os.makedirs(path, exist_ok=True)
save_file({k: (v / len(models)).float().contiguous() for k, v in acc.items()}, f"{path}/model.safetensors.tmp",
          metadata={"format": "pt"})
os.replace(f"{path}/model.safetensors.tmp", f"{path}/model.safetensors")
for f in os.listdir(BASE):
    if f.endswith((".json", ".txt", ".model")) and "index" not in f:
        shutil.copy(f"{BASE}/{f}", path)
print("soup", name, "<-", " ".join(models))
