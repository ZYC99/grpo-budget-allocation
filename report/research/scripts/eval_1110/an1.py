import json,sys,numpy as np
SP=sys.argv[1]
cos=json.load(open('data/cos_20261110.json'))
lr=json.load(open('data/lr.json')); lr2=json.load(open('data/lr2.json')); diag=json.load(open('data/diag.json'))
def seg(rows,k,a,b):
    v=[rows[str(s)][k] for s in range(a,b+1) if str(s) in rows and k in rows[str(s)]]
    return np.mean(v) if v else float('nan')
def show(name,r):
    rows={str(k):v for k,v in r['rows'].items()}; val={int(k):v for k,v in r['val'].items()}
    n=max(map(int,rows)) if rows else 0
    vs=' '.join(f"{100*val[s]:.1f}" for s in sorted(val))
    last3=np.mean([100*val[s] for s in sorted(val)[-3:]]) if len(val)>=3 else float('nan')
    print(f"{name:16s} steps={n:3d} val[{vs}] last3={last3:.2f}")
    for a,b in [(1,20),(81,100),(121,140),(141,160),(161,180),(181,200)]:
        if n>=a:
            print(f"    {a:3d}-{b:3d} acc={100*seg(rows,'alloc/acc',a,b):5.1f} ent={seg(rows,'actor/entropy',a,b):.3f} zero={100*seg(rows,'alloc/zero_adv_frac',a,b):5.1f} allwrong={100*seg(rows,'alloc/all_wrong_frac',a,b):5.1f} len={seg(rows,'response_length/mean',a,b):6.0f} gnorm={seg(rows,'actor/grad_norm',a,b):.4f} lr={seg(rows,'actor/lr',a,b):.2e} tok={seg(rows,'alloc/gen_tokens',a,b)/1e6:.2f}M t={seg(rows,'timing_s/step',a,b):.0f}s")
print("===== COS runs (peak 5e-6 -> 5e-7) =====")
for k in sorted(cos): show(k,cos[k])
print("===== constant lr runs =====")
for k in ['G0lr3_s0','G0lr5_s0']: show(k,lr[k])
for k in ['G0lr5_s1','G0lr5_s2','G0lr5r1_s0','G1lr5_s0','G10lr5_s1']: show(k,lr2[k])
print("===== lr1e-6 reference =====")
for k in ['G0_s0','G1_s0','G10_s0']: show(k,diag[k])
