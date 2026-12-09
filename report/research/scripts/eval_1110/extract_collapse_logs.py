"""Read-only extraction of training diagnostics; run in the server project root."""
import datetime
import json
import re
from pathlib import Path

keys = ["actor/entropy", "actor/grad_norm", "actor/lr", "actor/pg_loss", "actor/pg_clipfrac", "actor/ppo_kl",
        "alloc/acc", "alloc/zero_adv_frac", "alloc/all_wrong_frac", "alloc/gen_tokens_cum",
        "response_length/mean", "response_length/clip_ratio", "response/aborted_ratio", "training/epoch",
        "training/rollout_probs_diff_mean", "rollout_corr/kl", "rollout_corr/log_ppl_diff",
        "rollout_corr/chi2_token", "rollout_corr/chi2_seq", "timing_s/step"]
number = r"(?:np\.(?:float64|float32|int64|int32)\()?([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|inf)"
out = {"captured_at": datetime.datetime.now().astimezone().isoformat(), "runs": {}}
for group in ("G0lr5cos400", "G0lr2p5cos400", "G0lr5cos", "G0b256lr5cos", "G1lr5cos"):
    for seed in range(3):
        name = f"{group}_s{seed}"
        directory = Path("exps") / name
        rows, val = {}, {}
        for line in (directory / "train.log").open(errors="replace"):
            match = re.search(r"step:(\d+) - ", line)
            if not match:
                continue
            step = int(match.group(1))
            v = re.search(re.escape("val-core/math_dapo/acc/mean@1:") + number, line)
            if v:
                val[step] = float(v.group(1))
            if "actor/grad_norm:" in line:
                row = {}
                for key in keys:
                    value = re.search(re.escape(key + ":") + number, line)
                    if value:
                        row[key] = float(value.group(1))
                rows[step] = row
        out["runs"][name] = {"rows": rows, "val": val,
            "checkpoints": sorted(p.name for p in (directory / "ckpt").glob("global_step_*")),
            "latest_checkpoint": (directory / "ckpt/latest_checkpointed_iteration.txt").read_text().strip()}
print(json.dumps(out))
