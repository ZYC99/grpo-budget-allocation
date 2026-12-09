import re,json,glob,os
KEYS=["actor/grad_norm","actor/entropy","actor/pg_clipfrac","actor/ppo_kl","alloc/acc","alloc/zero_adv_frac","alloc/all_wrong_frac","response_length/mean","response_length/clip_ratio","critic/score/mean","training/epoch","alloc/gen_tokens"]
out={}
for g in ["G0","G1","G2","G3","G4","G7","G8","G9","G10"]:
    for s in range(3):
        r=f"{g}_s{s}"; p=f"exps/{r}/train.log"
        rows={};val={}
        for l in open(p,errors="ignore"):
            m=re.search(r"step:(\d+) - ",l)
            if not m: continue
            st=int(m.group(1))
            v=re.search(r"val-core/math_dapo/acc/mean@1:np\.float64\(([0-9.]+)\)",l)
            if v: val[st]=float(v.group(1))
            if "actor/grad_norm" in l:
                d={}
                for k in KEYS:
                    q=re.search(re.escape(k)+r":(?:np\.float64\()?([-0-9.e]+)",l)
                    if q: d[k]=float(q.group(1))
                rows[st]=d
        out[r]={"rows":rows,"val":val}
print(json.dumps(out))
