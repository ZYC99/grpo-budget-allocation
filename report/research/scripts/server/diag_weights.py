"""Merge FSDP shards in fp32, measure run-to-run weight deltas, and write extrapolated models.

Usage: python code/scripts/diag_weights.py   (CPU only). Writes diag/merged/<name>/ and diag/delta.json.
"""
import glob
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

ROOT = "/home/tione/notebook/rlvr_alloc"
BASE = f"{ROOT}/models/Qwen2.5-Math-1.5B"
OUT = f"{ROOT}/diag/merged"


def base_state():
    sd = {}
    for f in glob.glob(f"{BASE}/*.safetensors"):
        sd.update(load_file(f))
    return {k: v.float() for k, v in sd.items()}


def ckpt_state(run, step):
    d = f"{ROOT}/exps/{run}/ckpt/global_step_{step}/actor"
    parts = [torch.load(f"{d}/model_world_size_2_rank_{r}.pt", map_location="cpu", weights_only=False) for r in (0, 1)]
    sd = {}
    for k in parts[0]:
        ts = [p[k].to_local() if hasattr(p[k], "to_local") else p[k] for p in parts]
        sd[k] = torch.cat(ts, 0).float() if ts[0].dim() else ts[0].float()
    return sd


def save(name, sd, base):
    path = f"{OUT}/{name}"
    os.makedirs(path, exist_ok=True)
    keep = {k: v.contiguous() for k, v in sd.items() if k in base}
    save_file(keep, f"{path}/model.safetensors", metadata={"format": "pt"})
    for f in os.listdir(BASE):
        if f.endswith((".json", ".txt", ".model")) and "index" not in f:
            shutil.copy(f"{BASE}/{f}", path)


base = base_state()
keys = [k for k in base if k != "lm_head.weight"]
runs = [f"{g}_s{s}" for g in ("G0", "G1", "G10") for s in range(3)]
delta, sd0 = {}, None
for r in runs:
    sd = ckpt_state(r, 200)
    miss = [k for k in keys if k not in sd]
    assert not miss, miss[:3]
    delta[r] = {k: sd[k] - base[k] for k in keys}
    save(f"{r}_200", sd, base)
    print("merged", r, flush=True)
save("G0_s0_100", ckpt_state("G0_s0", 100), base)


def dot(a, b):
    return sum(float((a[k].double() * b[k].double()).sum()) for k in keys)


norm = {r: dot(delta[r], delta[r]) ** .5 for r in runs}
cos = {f"{a}|{b}": dot(delta[a], delta[b]) / norm[a] / norm[b] for i, a in enumerate(runs) for b in runs[i + 1:]}
nparam = sum(base[k].numel() for k in keys)
json.dump({"nparam": nparam, "norm": norm, "rms": {r: norm[r] / nparam ** .5 for r in runs}, "cos": cos},
          open(f"{ROOT}/diag/delta.json", "w"), indent=1)
print("cos written", flush=True)


def mix(names, beta, name):
    sd = {k: base[k] + beta * sum(delta[r][k] for r in names) / len(names) for k in keys}
    save(name, sd, base)
    print("wrote", name, flush=True)


G0 = [f"G0_s{s}" for s in range(3)]
for beta in (1.5, 2, 3):
    mix(["G0_s0"], beta, f"x_G0s0_b{beta}")
for beta in (1, 1.5, 2, 3):
    mix(G0, beta, f"x_G0mean_b{beta}")
for beta in (1, 2, 3):
    mix(runs, beta, f"x_all9_b{beta}")
