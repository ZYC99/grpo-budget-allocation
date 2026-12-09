import re,json,glob,os
KEYS=["actor/grad_norm","actor/entropy","actor/lr","actor/pg_clipfrac","alloc/acc","alloc/zero_adv_frac","alloc/all_wrong_frac","response_length/mean","critic/score/mean","alloc/gen_tokens","timing_s/step"]
out={}
for p in sorted(glob.glob("exps/*cos*/train.log")):
    r=p.split("/")[1]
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
