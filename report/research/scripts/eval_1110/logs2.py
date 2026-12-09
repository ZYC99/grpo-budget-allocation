import json,sys,numpy as np
SP=sys.argv[1]
cos=json.load(open('data/cos_20261110.json')); lr=json.load(open('data/lr.json')); lr2=json.load(open('data/lr2.json')); diag=json.load(open('data/diag.json'))
R={}
for d in (diag,lr,lr2,cos):
    for k,v in d.items(): R[k]={int(s):x for s,x in v['rows'].items()}
def ser(run,key):
    r=R[run]; return np.array([r[s].get(key,np.nan) if s in r else np.nan for s in range(1,201)])
print("keys:",sorted(R['G0_s0'][5].keys()))
print("epoch at steps 82..86:",[R['G0_s0'][s].get('training/epoch') for s in range(82,87)], " 165..169:",[R['G0_s0'][s].get('training/epoch') for s in range(165,170)])
# ---------- 1. base train accuracy vs val
first=[ser(k,'alloc/acc')[0] for k in R if k.startswith(('G0','G4','G9')) ]
print(f"\n== 1. train vs val gap ==\n base: train acc at step 1 over {len(first)} uniform-sampling runs = {100*np.mean(first):.1f} (se {100*np.std(first,ddof=1)/np.sqrt(len(first)):.1f})  vs val avg@32 strict 9.9")
for g,val in [(['G0_s0','G0_s1','G0_s2'],32.8),(['G0lr3_s0'],38.4),(['G0lr5_s0','G0lr5_s2'],38.6)]:
    tr=np.mean([np.nanmean(ser(k,'alloc/acc')[180:200]) for k in g]); print(f" {g}: train acc(181-200)={100*tr:.1f}  val avg@32={val}  ratio={100*tr/val:.2f}")
# ---------- 2. epoch boundary jump
print("\n== 2. epoch-boundary test (epoch = 83 steps): jump in train acc at step 84 and 167, local-linear fit 25 steps each side ==")
def jump(y,b,w=25):
    xl=np.arange(b-w,b); xr=np.arange(b,b+w)
    yl=y[xl-1]; yr=y[xr-1]
    pl=np.polyfit(xl,yl,1); pr=np.polyfit(xr,yr,1)
    return np.polyval(pr,b-0.5)-np.polyval(pl,b-0.5)
fam={'lr1e-6 uniform (G0,G4,G9; 9 runs)':[k for k in diag if k.split('_')[0] in('G0','G4','G9')],'lr3e-6/5e-6 const (4 runs)':['G0lr3_s0','G0lr5_s0','G0lr5_s1','G0lr5_s2'],'cos (G0, 2 runs)':['G0lr5cos_s0','G0lr5cos_s1']}
for name,runs in fam.items():
    for b in (84,167):
        js=[100*jump(ser(k,'alloc/acc'),b) for k in runs]
        # placebo boundaries
        pl=[100*jump(ser(k,'alloc/acc'),bb) for k in runs for bb in (50,60,110,120,130,140)]
        print(f" {name:36s} boundary {b}: jump={np.mean(js):+.2f} pt (se {np.std(js,ddof=1)/np.sqrt(len(js)):.2f}, n={len(js)})   placebo boundaries: mean {np.mean(pl):+.2f}, sd of single-run jump {np.std(pl,ddof=1):.2f}")
# ---------- 3. entropy - accuracy collapse
print("\n== 3. train accuracy vs token entropy, 20-step windows (uniform prompt distribution only) ==")
pts=[]
def win(run,lab):
    a=ser(run,'alloc/acc'); h=ser(run,'actor/entropy')
    for s in range(20,200,20):
        if not np.isnan(a[s:s+20]).all(): pts.append((lab,run,s+10,np.nanmean(h[s:s+20]),100*np.nanmean(a[s:s+20])))
for k in ['G0_s0','G0_s1','G0_s2']: win(k,'G0 1e-6')
for k in ['G0lr3_s0']: win(k,'G0 3e-6')
for k in ['G0lr5_s0','G0lr5_s1','G0lr5_s2']: win(k,'G0 5e-6')
for k in ['G0lr5cos_s0','G0lr5cos_s1']: win(k,'G0 cos')
for k in ['G1_s0','G1_s1','G1_s2']: win(k,'G1 1e-6')
for k in ['G1lr5cos_s0','G1lr5cos_s1']: win(k,'G1 cos')
P=np.array([(p[3],p[4]) for p in pts]); lab=np.array([p[0] for p in pts])
base=np.isin(lab,['G0 1e-6','G0 3e-6','G0 5e-6','G0 cos'])
X=np.c_[np.ones(base.sum()),np.exp(P[base,0])]; coef=np.linalg.lstsq(X,P[base,1],rcond=None)[0]
pred=coef[0]+coef[1]*np.exp(P[:,0]); res=P[:,1]-pred
print(f" fit on G0 family: acc = {coef[0]+coef[1]:.1f} - {-coef[1]:.1f}*(exp(H)-1)   R^2={1-res[base].var()/P[base,1].var():.3f}  -> acc at H=0: {coef[0]+coef[1]:.1f}")
for l in ['G0 1e-6','G0 3e-6','G0 5e-6','G0 cos','G1 1e-6','G1 cos']:
    m=lab==l; print(f"   {l:9s} n={m.sum():3d}  H range {P[m,0].min():.3f}-{P[m,0].max():.3f}  acc range {P[m,1].min():.1f}-{P[m,1].max():.1f}  mean residual {res[m].mean():+.2f} (sd {res[m].std():.2f})")
# ---------- 4. zero-adv composition at end
print("\n== 4. end-of-run (181-200) composition ==")
for k in ['G0_s0','G0lr3_s0','G0lr5_s0','G0lr5cos_s0','G0lr5cos_s1','G1lr5cos_s0','G1lr5cos_s1','G10_s0','G10lr5cos_s0','G10lr5cos_s1']:
    z=np.nanmean(ser(k,'alloc/zero_adv_frac')[180:200]); w=np.nanmean(ser(k,'alloc/all_wrong_frac')[180:200]); a=np.nanmean(ser(k,'alloc/acc')[180:200]); t=np.nansum(ser(k,'alloc/gen_tokens'))/1e8
    print(f" {k:14s} acc {100*a:5.1f}  zero-adv {100*z:5.1f} = all-wrong {100*w:5.1f} + all-right {100*(z-w):5.1f}   tokens {t:.2f}e8")
# ---------- 5. cos summary on greedy val
print("\n== 5. cos-schedule runs, greedy val (strict): mean of evals at 160/180/200 and mean over 100..200 ==")
def val(d,k): return {int(s):100*v for s,v in d[k]['val'].items()}
for g in ['G0','G10','G1']:
    rows=[]
    for s in range(3):
        k=f'{g}lr5cos_s{s}'
        if k in cos:
            v=val(cos,k)
            if 200 in v: rows.append((s,np.mean([v[160],v[180],v[200]]),np.mean([v[x] for x in range(100,201,20)]),np.mean([v[x] for x in range(20,201,20)])))
    print(f" {g}: "+ ' | '.join(f"s{r[0]} last3 {r[1]:.2f} avg100-200 {r[2]:.2f} auc20-200 {r[3]:.2f}" for r in rows)+f"  => mean last3 {np.mean([r[1] for r in rows]):.2f}, avg100-200 {np.mean([r[2] for r in rows]):.2f}, auc {np.mean([r[3] for r in rows]):.2f}")
