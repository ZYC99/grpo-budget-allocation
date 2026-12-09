import sys, numpy as np
sys.path.insert(0,"."); sys.path.insert(0,sys.argv[1])
from alloc.rules import same_outcome_prob, integer_allocation
B,G,PILOT,DISC=128,8,4,0.5
def one(late,rng,mode,pool=1,cap=16,prior=(0.5,0.5),weight="std"):
    p=rng.beta(*late,B*pool); hist=rng.binomial(G,p); a=prior[0]+DISC*hist; b=prior[1]+DISC*(G-hist)
    epq=a*b/((a+b)*(a+b+1))            # posterior mean of p(1-p)
    if pool>1:
        if mode=="sel_fisher": keep=np.argsort(-epq,kind="stable")[:B]
        else:
            wr,ri=same_outcome_prob(a,b,G); keep=np.argsort(wr+ri,kind="stable")[:B]
        p,a,b,epq=p[keep],a[keep],b[keep],epq[keep]
    if mode=="pilot_fisher":            # pilot 4, then extras by posterior E[p(1-p)], bang-bang up to cap
        s=rng.binomial(PILOT,p); a2=a+s; b2=b+PILOT-s; sc=a2*b2/((a2+b2)*(a2+b2+1))
        extra=np.zeros(B,int); budget=B*(G-PILOT)
        for i in np.argsort(-sc):
            t=min(cap-PILOT,budget); extra[i]=t; budget-=t
            if budget<=0: break
        n=PILOT+extra; k=s+rng.binomial(extra,p)
    else:
        n=np.full(B,G); k=rng.binomial(G,p)
    x=np.sqrt(k*(n-k)); mixed=(k>0)&(k<n)
    if weight=="std": w=np.ones(B)
    elif weight=="matched": w=x/n                      # Dr.GRPO-like
    elif weight=="maxrl": w=np.where(mixed,np.sqrt((n-k)/np.maximum(k,1)),0)   # group gradient k(n-k)/k = (n-k): weight on x is sqrt((n-k)/k)
    m=w*x; v=w**2*n*mixed
    return m.sum()/np.sqrt(max(v.sum(),1e-9)), mixed.mean(), (p*(1-p)).mean(), ((p>0.02)&(p<0.2)).mean()
late=(0.288,0.481)
def run(**kw):
    rng=np.random.default_rng(1); r=np.array([one(late,rng,**kw) for _ in range(400)]); return r.mean(0)
base=run(mode="uniform")
print(f"{'rule':44s}{'speed/step (SNR)':>17s}{'info/rollout':>13s}{'mixed%':>8s}{'E[p(1-p)] of batch':>20s}{'share of p in (.02,.2)':>24s}")
for lab,kw in [("uniform GRPO",dict(mode="uniform")),("uniform + matched weights (Dr.GRPO)",dict(mode="uniform",weight="matched")),
  ("uniform + MaxRL-type weights (1/p)",dict(mode="uniform",weight="maxrl")),
  ("pilot4 + Fisher bang-bang, cap16",dict(mode="pilot_fisher")),("pilot4 + Fisher bang-bang, cap16, matched w",dict(mode="pilot_fisher",weight="matched")),
  ("select 2x by P(mixed)  [= G10]",dict(mode="sel_mixed",pool=2)),("select 2x by E[p(1-p)]",dict(mode="sel_fisher",pool=2)),
  ("select 4x by E[p(1-p)]",dict(mode="sel_fisher",pool=4)),("select 4x by E[p(1-p)] + matched w",dict(mode="sel_fisher",pool=4,weight="matched"))]:
    r=run(**kw); print(f"{lab:44s}{r[0]/base[0]:17.3f}{(r[0]/base[0])**2:13.3f}{100*r[1]:8.1f}{r[2]:20.3f}{100*r[3]:24.1f}")
