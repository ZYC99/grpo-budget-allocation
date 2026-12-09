import json,math,itertools
import numpy as np
from math import comb
d=json.load(open("data/diag.json"))
G=["G0","G1","G2","G3","G4","G7","G8","G9","G10"]
Gs=[20,40,60,80,100,120,140,160,180,200]
print("1. val AUC (mean of evals 20..200) per seed")
A={g:[100*np.mean([d[f"{g}_s{s}"]["val"][str(u)] for u in Gs]) for s in range(3)] for g in G}
for g in G: print(" ",g,np.round(A[g],2),"mean %.2f"%np.mean(A[g]))
allv=np.array([A[g] for g in G]);sd=math.sqrt(((allv-allv.mean(1,keepdims=True))**2).sum()/18);print("  pooled SD %.3f, SE diff %.3f"%(sd,sd*math.sqrt(2/3)))
for g in ["G1","G10"]:
    print("  ",g,"-G0 AUC %.2f  z=%.2f"%(np.mean(A[g])-np.mean(A["G0"]),(np.mean(A[g])-np.mean(A["G0"]))/(sd*math.sqrt(2/3))))
print("2. bootstrap (over runs) of signal fraction")
rng=np.random.default_rng(0)
def rows(g,s):
    o=[]
    for u in range(100,201):
        r=d[f"{g}_s{s}"]["rows"][str(u)];T=1024*r["response_length/mean"];N=128 if g=="G1" else 128*(1-r["alloc/zero_adv_frac"]);o.append((N,(r["actor/grad_norm"]*T)**2))
    return np.array(o)
R={(g,s):rows(g,s) for g in ["G0","G1","G10"] for s in range(3)}
bs=[]
for _ in range(2000):
    X=[]
    for g in ["G0","G1","G10"]:
        for s in rng.integers(0,3,3): X.append(R[(g,int(s))])
    X=np.vstack(X);c,*_=np.linalg.lstsq(np.c_[X[:,0],X[:,0]**2],X[:,1],rcond=None);bs.append(c[1]*65/(c[0]+c[1]*65))
print("  signal frac at N=65: mean %.4f  95%% [%.4f, %.4f]"%(np.mean(bs),*np.percentile(bs,[2.5,97.5])))
print("3. log vs saturating fit of pooled val curve")
t=np.array([20]+Gs[1:],float);y=np.array([np.mean([100*d[f"{g}_s{s}"]["val"][str(int(u))] for g in G for s in range(3)]) for u in t])
b,a=np.polyfit(np.log(t),y,1);print("  log: %.2f+%.3f ln t  rmse %.3f"%(a,b,np.sqrt(np.mean((y-a-b*np.log(t))**2))))
best=None
for tau in np.arange(20,400,1):
    Xm=np.c_[np.ones_like(t),np.exp(-t/tau)];c,*_=np.linalg.lstsq(Xm,y,rcond=None);e=np.sqrt(np.mean((y-Xm@c)**2))
    if best is None or e<best[0]:best=(e,tau,c)
print("  exp: A=%.2f tau=%d rmse %.3f"%(best[2][0],best[1],best[0]))
best2=None
for c_ in np.arange(.1,2.01,.02):
    Xm=np.c_[np.ones_like(t),t**(-c_)];cc,*_=np.linalg.lstsq(Xm,y,rcond=None);e=np.sqrt(np.mean((y-Xm@cc)**2))
    if best2 is None or e<best2[0]:best2=(e,c_,cc)
print("  power: A=%.2f c=%.2f rmse %.3f"%(best2[2][0],best2[1],best2[0]))
for lam in (1.4,2,4,8):
    T=200*lam
    print("  lam",lam,"log %.1f  exp %.1f  power %.1f"%(a+b*math.log(T),best[2][0]+best[2][1]*math.exp(-T/best[1]),best2[2][0]+best2[2][1]*T**(-best2[1])))
print("4. h(p,n)=E[sqrt(k(n-k))]/n and ratio to sqrt(p(1-p)); P(nonzero)")
def h(p,n): return sum(comb(n,k)*p**k*(1-p)**(n-k)*math.sqrt(k*(n-k))/n for k in range(n+1))
for p in (.01,.02,.05,.1,.2,.5,.8,.95):
    print("  p=%.2f"%p,"h8 %.3f h16 %.3f  ratio8 %.2f  ratio16 %.2f  Pnz8 %.3f  true-grad p(1-p) %.3f  sqrt %.3f"%(h(p,8),h(p,16),h(p,8)/math.sqrt(p*(1-p)),h(p,16)/math.sqrt(p*(1-p)),1-p**8-(1-p)**8,p*(1-p),math.sqrt(p*(1-p))))
print("5. G1 tokens to reach train-acc targets vs G0")
def ser(g,k):
    return np.nanmean([[d[f"{g}_s{s}"]["rows"][str(u)].get(k,np.nan) for u in range(1,201)] for s in range(3)],axis=0)
def sm(x,w=9):
    return np.convolve(np.pad(x,(4,4),mode="edge"),np.ones(w)/w,"valid")
for g in ["G0","G1"]:
    acc=sm(ser(g,"alloc/acc"));tok=np.cumsum(ser(g,"alloc/gen_tokens"))
    print(" ",g,[(a,int(np.argmax(acc>=a))+1,round(tok[np.argmax(acc>=a)]/1e8,2)) for a in (.25,.30,.35)])
print("6. sampled vs greedy")
print("  sampled acc G0 first 5 steps %.3f; last 20 %.3f; greedy val step0 %.1f, step200 %.1f"%(ser("G0","alloc/acc")[:5].mean(),ser("G0","alloc/acc")[-20:].mean(),25.8,38.5))
