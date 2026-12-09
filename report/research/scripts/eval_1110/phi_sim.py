"""Signal efficiency per rollout (Phi) of every sampling / weighting rule, in the noise-dominated shared-direction model.
Group with k of n correct, std-normalised advantage: gradient = sqrt(k(n-k)) * (mean score right - mean score wrong)
 -> signal m = w*sqrt(k(n-k)), noise variance v = w^2 * n  (zero for k in {0,n}).  Batch SNR = sum m / sqrt(sum v).
"""
import sys, numpy as np
from scipy.special import betaln
from scipy.stats import binom, beta as betad
from scipy.optimize import minimize
sys.path.insert(0, ".")
from alloc.rules import allocate_extra, hit_allocation, same_outcome_prob
B,G,PILOT,DISC=128,8,4,0.5
def h(p,n):
    k=np.arange(n+1); return (binom.pmf(k,n,p)*np.sqrt(k*(n-k))).sum()/n
def pi(p,n): return 1-p**n-(1-p)**n
print("h table  p:", [0.02,0.05,0.1,0.2,0.5])
print(" h(p,8)", [round(h(p,8),3) for p in [0.02,0.05,0.1,0.2,0.5]], " h(p,16)", [round(h(p,16),3) for p in [0.02,0.05,0.1,0.2,0.5]])
def p_all(a,b,n): return np.exp(betaln(a,b+n)-betaln(a,b)), np.exp(betaln(a+n,b)-betaln(a,b))
def fit(acc,wrong,right):
    def loss(x):
        a,b=np.exp(x); w,r=p_all(a,b,G); return (a/(a+b)-acc)**2+(w-wrong)**2+(r-right)**2
    return np.exp(minimize(loss,[-1.,-.5],method="Nelder-Mead").x)
grid=np.linspace(1e-4,1-1e-4,20001)
def closed(ab,n=8):
    w=betad.pdf(grid,*ab); w/=w.sum()
    Eh=(w*np.array([h(p,n) for p in grid[::50]]).repeat(50)[:len(grid)]).sum() if False else None
    hs=np.interp(grid,grid[::40],[h(p,n) for p in grid[::40]])
    Eh=(w*hs).sum(); Epi=(w*pi(grid,n)).sum(); Epq=(w*grid*(1-grid)).sum()
    return Eh,Epi,Epq
DIST={"base  Beta(0.81,5.29)":(0.81,5.29),"late lr1e-6 (acc38,aw36,ar13.7)":tuple(fit(0.38,0.36,0.137)),"late tuned lr (acc47,aw33,ar26)":tuple(fit(0.47,0.33,0.26))}
print("\n== closed form, uniform n=8 ==")
for name,ab in DIST.items():
    Eh,Epi,Epq=closed(ab)
    phi=Eh**2/Epi; opt=(G-1)/G*Epq
    print(f"{name:34s} Beta({ab[0]:.3f},{ab[1]:.3f})  E[h]={Eh:.4f} E[pi]={Epi:.3f} E[p(1-p)]={Epq:.4f} | Phi_GRPO={phi:.4f}  Phi_matched(DrGRPO)={opt:.4f} (x{opt/phi:.3f})  oracle bound 0.25 -> info x{0.25/phi:.2f}, speed x{np.sqrt(0.25/phi):.2f}")
def step(rule,weight,late,rng,n_max=16,pool=1,prior=(0.5,0.5),std=True,oracle_sel=False):
    p=rng.beta(*late,B*pool)
    hist=rng.binomial(G,p); a=prior[0]+DISC*hist; b=prior[1]+DISC*(G-hist)
    gen=0
    if pool>1:
        if oracle_sel: keep=np.argsort(np.abs(p-0.5),kind="stable")[:B]
        else:
            wr,ri=same_outcome_prob(a,b,G); keep=np.argsort(wr+ri,kind="stable")[:B]
        p,a,b=p[keep],a[keep],b[keep]
    if rule=="ds":   # oversample then keep mixed groups until B kept
        ks=[];
        while len(ks)<B:
            pp=rng.beta(*late,B); k=rng.binomial(G,pp); gen+=B*G
            ks+=list(k[(k>0)&(k<G)])
        k=np.array(ks[:B]); n=np.full(B,G); w=np.ones(B)
    else:
        s=rng.binomial(PILOT,p)
        if rule=="uniform": extra=np.full(B,G-PILOT)
        elif rule in("p1p","neyman"): extra=allocate_extra(rule,(a+s)/(a+b+PILOT),B*(G-PILOT),n_max-PILOT)
        elif rule=="hit": extra=hit_allocation(a+s,b+PILOT-s,s,PILOT,B*(G-PILOT),n_max-PILOT)
        n_rule=PILOT+extra
        if weight=="reweight":   # uniform sampling, weights from the rule
            n=np.full(B,G); k=s+rng.binomial(G-PILOT,p); w=n_rule/G
        else:
            n=n_rule; k=s+rng.binomial(extra,p); w=np.ones(B) if weight=="implicit" else 1.0/n
        gen=n.sum()
    x=np.sqrt(k*(n-k)); mixed=(k>0)&(k<n)
    if std: m=w*x; v=w**2*n*mixed
    else:   m=w*2*x**2/n; v=w**2*4*x**2/n
    return m.sum(), v.sum(), gen, mixed.mean()
def run(label,late,**kw):
    rng=np.random.default_rng(0); r=np.array([step(late=late,rng=rng,**kw) for _ in range(400)])
    snr=(r[:,0]/np.sqrt(r[:,1])).mean(); return snr, r[:,2].mean(), r[:,3].mean()
RULES=[("G0 uniform GRPO",dict(rule="uniform",weight="implicit")),
 ("Dr.GRPO uniform (no std)",dict(rule="uniform",weight="implicit",std=False)),
 ("G2 p(1-p) implicit",dict(rule="p1p",weight="implicit",prior=(0.81,5.29))),
 ("G3 p(1-p) corrected",dict(rule="p1p",weight="corrected",prior=(0.81,5.29))),
 ("G4 reweight-only p(1-p)",dict(rule="p1p",weight="reweight",prior=(0.81,5.29))),
 ("G5 neyman corrected",dict(rule="neyman",weight="corrected",prior=(0.81,5.29))),
 ("G7 hit implicit",dict(rule="hit",weight="implicit")),
 ("G8 hit corrected",dict(rule="hit",weight="corrected")),
 ("G9 reweight-only hit",dict(rule="hit",weight="reweight")),
 ("G10 select 2x pool",dict(rule="uniform",weight="implicit",pool=2)),
 ("select 4x pool",dict(rule="uniform",weight="implicit",pool=4)),
 ("oracle select 2x (true p)",dict(rule="uniform",weight="implicit",pool=2,oracle_sel=True)),
 ("oracle select 4x (true p)",dict(rule="uniform",weight="implicit",pool=4,oracle_sel=True)),
 ("G1 dynamic sampling",dict(rule="ds",weight="implicit"))]
for name,ab in DIST.items():
    print(f"\n== simulated one step, {name} ==")
    base=None
    print(f"{'rule':28s}{'mixed%':>8s}{'gen/step':>10s}{'speed/step':>12s}{'info/rollout':>14s}{'speed/token@fixed lr':>22s}")
    for lab,kw in RULES:
        snr,gen,mix=run(lab,ab,**kw)
        if base is None: base=(snr,gen)
        sp=snr/base[0]; info=(snr**2/gen)/(base[0]**2/base[1])
        print(f"{lab:28s}{100*mix:8.1f}{gen:10.0f}{sp:12.3f}{info:14.3f}{sp/(gen/base[1]):22.3f}")
