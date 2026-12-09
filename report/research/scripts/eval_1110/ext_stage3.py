"""Run on pro5k (read-only): ssh pro5k 'cd /home/tione/notebook/rlvr_alloc && python3 -' < ext_stage3.py > data/stage3_logs.json"""
import glob, json, re
KEYS = ["actor/grad_norm", "actor/entropy", "alloc/acc", "alloc/zero_adv_frac", "alloc/all_wrong_frac", "alloc/n_max",
        "alloc/n_min", "alloc/coverage", "response_length/mean", "alloc/gen_tokens", "timing_s/step", "timing_s/gen"]
out = {}
pats = ["G11_s*", "G0b256*_s*", "G*lr5cos_s*", "G7_s*", "G0_s*", "G1_s*"]
for p in sorted({f for q in pats for f in glob.glob(f"exps/{q}/train.log")}):
    r = p.split("/")[1]; rows = {}; val = {}
    for l in open(p, errors="ignore"):
        m = re.search(r"step:(\d+) - ", l)
        if not m:
            continue
        st = int(m.group(1))
        v = re.search(r"val-core/math_dapo/acc/mean@1:np\.float64\(([0-9.]+)\)", l)
        if v:
            val[st] = float(v.group(1))
        if "actor/grad_norm" in l:
            d = {}
            for k in KEYS:
                q = re.search(re.escape(k) + r":(?:np\.float64\()?([-0-9.e]+)", l)
                if q:
                    d[k] = float(q.group(1))
            rows[st] = d
    out[r] = {"rows": rows, "val": val}
print(json.dumps(out))
