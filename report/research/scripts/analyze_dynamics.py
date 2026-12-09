import json,statistics as st,math
import numpy as np
d=json.load(open("data/diag.json"))
G=["G0","G1","G2","G3","G4","G7","G8","G9","G10"]
def series(g,k):
    A=[]
    for s in range(3):
        r=d[f"{g}_s{s}"]["rows"]; A.append([r[str(t)].get(k,np.nan) for t in range(1,201)])
    return np.nanmean(np.array(A),axis=0)
def sm(x,w=9):
    k=np.ones(w)/w; pad=np.pad(x,(w//2,w//2),mode="edge"); return np.convolve(pad,k,"valid")
# A. time dilation vs G0
print("A. time dilation lambda: acc_g(t) ~ acc_G0(lambda t)")
t=np.arange(1,201)
for k,sign in [("alloc/acc",1),("actor/entropy",1),("response_length/mean",1)]:
    base=sm(series("G0",k))
    for g in ["G1","G4","G9","G2","G3","G7","G8","G10"]:
        y=sm(series(g,k)); best=None
        for lam in np.arange(.6,2.01,.01):
            tt=t*lam; m=tt<=200
            e=np.mean((y[m]-np.interp(tt[m],t,base))[10:]**2)/np.var(base)
            if best is None or e<best[0]: best=(e,lam)
        print(f"  {k:24s} {g:4s} lam={best[1]:.2f} nmse={best[0]:.4f}")
# seed-level CI for G1 vs G0 on acc: per-seed pairing
def lam_of(a,b):
    a=sm(a);b=sm(b);best=None
    for lam in np.arange(.6,2.51,.01):
        tt=t*lam;m=tt<=200
        e=np.mean((b[m]-np.interp(tt[m],t,a))[10:]**2)
        if best is None or e<best[0]:best=(e,lam)
    return best[1]
R=lambda g,s,k:np.array([d[f"{g}_s{s}"]["rows"][str(u)].get(k,np.nan) for u in t])
for g in ["G1","G9","G4"]:
    print(" per-seed-pair lambda (acc)",g,[round(float(lam_of(R("G0",a,"alloc/acc"),R(g,b,"alloc/acc"))),2) for a in range(3) for b in range(3)])
print(" control G0 seed vs seed",[round(float(lam_of(R("G0",a,"alloc/acc"),R("G0",b,"alloc/acc"))),2) for a in range(3) for b in range(3) if a!=b])
# B. gradient-noise regression
print("B. grad norm vs N_inf")
rows=[]
for g in ["G0","G1","G10","G9"]:
    for s in range(3):
        for u in range(100,201):
            r=d[f"{g}_s{s}"]["rows"][str(u)]
            T=1024*r["response_length/mean"]
            N=128 if g=="G1" else 128*(1-r["alloc/zero_adv_frac"])
            rows.append((g,N,r["actor/grad_norm"],T))
for g in ["G0","G1","G10","G9"]:
    x=[r for r in rows if r[0]==g]
    print(" ",g,"N %.1f gnorm %.5f T %.3e  gT %.1f  (gT)^2/N %.0f"%(np.mean([r[1] for r in x]),np.mean([r[2] for r in x]),np.mean([r[3] for r in x]),np.mean([r[2]*r[3] for r in x]),np.mean([(r[2]*r[3])**2/r[1] for r in x])))
X=np.array([[r[1],r[1]**2] for r in rows if r[0]!="G9"]);y=np.array([(r[2]*r[3])**2 for r in rows if r[0]!="G9"])
c,*_=np.linalg.lstsq(X,y,rcond=None);print("  fit y=aN+bN^2 a=%.3e b=%.3e  signal frac at N=65: %.3f, at N=128: %.3f"%(c[0],c[1],c[1]*65/(c[0]+c[1]*65),c[1]*128/(c[0]+c[1]*128)))
# within-run: G0 regression
for g in ["G0","G9"]:
    x=[r for r in rows if r[0]==g];A=np.array([[1,r[1]] for r in x]);yy=np.log([r[2]*r[3] for r in x]);lx=np.log([r[1] for r in x])
    print("  within",g,"elasticity dlog(gT)/dlogN = %.3f (0.5=noise,1=signal)"%np.polyfit(lx,yy,1)[0])
# C. ANOVA & power
acc={g:[100*np.mean([d[f"{g}_s{s}"]["val"][str(u)] for u in (160,180,200)]) for s in range(3)] for g in G}
allv=np.array([acc[g] for g in G]);gm=allv.mean();ssb=3*((allv.mean(1)-gm)**2).sum();ssw=((allv-allv.mean(1,keepdims=True))**2).sum()
F=(ssb/8)/(ssw/18);sd=math.sqrt(ssw/18)
from math import lgamma
print("C. grand mean %.2f pooled seed SD %.3f F(8,18)=%.2f"%(gm,sd,F))
# seed effect (same seeds across groups)?
print("  seed means",allv.mean(0).round(2))
for delta in (0.5,1,2):
    n=2*(2.8*sd/delta)**2;print("  seeds per group to detect %.1f pt (80%%, a=.05, normal approx): %.0f"%(delta,n))
print("  MDE with 3 seeds (t df=4): %.2f"%((2.776+0.941)*sd*math.sqrt(2/3)))
# D. slope and prediction
Gs=sorted(int(k) for k in d["G0_s0"]["val"])
mv=np.array([np.mean([100*d[f"{g}_s{s}"]["val"][str(u)] for g in G for s in range(3)]) for u in Gs])
print("D. val mean",dict(zip(Gs,mv.round(2))))
sl=np.polyfit(Gs[5:],mv[5:],1)[0];print("  slope steps100-200 %.4f pt/step"%sl)
m0=np.mean([1-d[f"G0_s{s}"]["rows"][str(u)]["alloc/zero_adv_frac"] for s in range(3) for u in range(100,201)])
for g,N in [("G1",1.0),("G7",None),("G8",None),("G10",None),("G9",None)]:
    if N is None: N=np.mean([1-d[f"{g}_s{s}"]["rows"][str(u)]["alloc/zero_adv_frac"] for s in range(3) for u in range(100,201)])
    lam=math.sqrt(N/m0);print("  %s N ratio %.3f lam %.3f predicted gain %.2f observed %.2f"%(g,N/m0,lam,sl*200*(lam-1),np.mean(acc[g])-np.mean(acc["G0"])))
# E. early vals
print("E. val per step by group")
for g in ["G0","G1","G7","G9","G10"]:
    print(" ",g,[round(np.mean([100*d[f"{g}_s{s}"]["val"][str(u)] for s in range(3)]),1) for u in Gs])
print("  G10 seeds",{s:[round(100*d[f"G10_s{s}"]["val"][str(u)],1) for u in Gs[-5:]] for s in range(3)})
