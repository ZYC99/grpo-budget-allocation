"""Merge one run's FSDP checkpoint to diag/merged/<run>_<step> in fp32. Usage: python diag_merge_one.py RUN STEP"""
import glob
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

ROOT = "/home/tione/notebook/rlvr_alloc"
BASE = f"{ROOT}/models/Qwen2.5-Math-1.5B"
run, step = sys.argv[1:3]
base = set()
for f in glob.glob(f"{BASE}/*.safetensors"):
    base |= set(load_file(f))
d = f"{ROOT}/exps/{run}/ckpt/global_step_{step}/actor"
parts = [torch.load(f"{d}/model_world_size_2_rank_{r}.pt", map_location="cpu", weights_only=False) for r in (0, 1)]
sd = {}
for k in parts[0]:
    ts = [p[k].to_local() if hasattr(p[k], "to_local") else p[k] for p in parts]
    if k in base:
        sd[k] = (torch.cat(ts, 0) if ts[0].dim() else ts[0]).float().contiguous()
path = f"{ROOT}/diag/merged/{run}_{step}"
os.makedirs(path, exist_ok=True)
save_file(sd, f"{path}/model.safetensors", metadata={"format": "pt"})
for f in os.listdir(BASE):
    if f.endswith((".json", ".txt", ".model")) and "index" not in f:
        shutil.copy(f"{BASE}/{f}", path)
print("merged", run, step)
