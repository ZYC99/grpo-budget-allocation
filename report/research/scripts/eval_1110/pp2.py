import pandas as pd, numpy as np, glob, os, json, sys
from scipy.optimize import brentq
SP=sys.argv[1]
D={os.path.basename(f)[:-8]:pd.read_parquet(f).sort_values('i').reset_index(drop=True) for f in glob.glob('data/diag_scores/*.parquet')}
N=32
def P(names,col='k_strict'): return np.mean([D[n][col].values/N for n in names],axis=0)
G0=['G0_s0_200','G0_s1_200','G0_s2_200']; L5=['G0lr5_s0_100','G0lr5_s1_100','G0lr5_s2_100']
print("== A. is the change a uniform logit shift, or sharpening toward the greedy path? ==")
# independent binning variables from G0_s1,G0_s2 ; outcome measured from G0_s0 -> targets
ref=(D['G0_s1_200'].k_strict.values+D['G0_s2_200'].k_strict.values)/64
gref=(D['G0_s1_200'].greedy_strict.values.astype(int)+D['G0_s1_200'].greedy2_strict.values+D['G0_s2_200'].greedy_strict.values+D['G0_s2_200'].greedy2_strict.values)
A=D['G0_s0_200'].k_strict.values/N; B=P(L5); B2=P(['G0lr5_s0_200','G0lr5_s2_200']); B3=P(['G10lr5_s1_200'])
print(f"{'p_ref bin':12s}{'greedy(ref)':>12s}{'n':>5s}{'p_A':>7s}{'->lr5@100':>10s}{'dlogit':>8s}{'->lr5@200':>10s}{'dlogit':>8s}{'->G10lr5':>10s}{'dlogit':>8s}")
def dl(a,b):
    a=np.clip(a,1e-3,1-1e-3); b=np.clip(b,1e-3,1-1e-3); return np.log(b/(1-b))-np.log(a/(1-a))
for lo,hi in [(0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,1.0)]:
    for lab,gm in [('wrong(0/4)',gref==0),('mixed',(gref>0)&(gref<4)),('right(4/4)',gref==4)]:
        m=(ref>lo)&(ref<=hi)&gm
        if m.sum()<8: continue
        a=A[m].mean()
        print(f"({lo:.1f},{hi:.1f}]".ljust(12)+f"{lab:>12s}{m.sum():5d}{100*a:7.1f}{100*B[m].mean():10.1f}{dl(a,B[m].mean()):+8.2f}{100*B2[m].mean():10.1f}{dl(a,B2[m].mean()):+8.2f}{100*B3[m].mean():10.1f}{dl(a,B3[m].mean()):+8.2f}")
m0=(ref==0); print(f"p_ref=0     n={m0.sum()}  p_A={100*A[m0].mean():.2f} -> {100*B[m0].mean():.2f} / {100*B2[m0].mean():.2f} / {100*B3[m0].mean():.2f}")
print("\n== B. one-parameter model: every solvable prompt gets the same logit shift. Fit shift that reproduces avg@32 ==")
p0=np.clip((D['G0_s0_200'].k_strict.values+D['G0_s1_200'].k_strict.values+D['G0_s2_200'].k_strict.values)/96,0,1)
solv=p0>0; z0=np.log(np.clip(p0,1/192,1-1/192)/(1-np.clip(p0,1/192,1-1/192)))
def avg(d): return (solv/(1+np.exp(-(z0+d)))).mean()
tau={'G0 1e-6@100':(100,['G0_s0_100']),'G0 1e-6@200':(200,G0),'G1 1e-6@200':(200,['G1_s0_200','G1_s1_200','G1_s2_200']),'G10 1e-6@200':(200,['G10_s0_200','G10_s1_200','G10_s2_200']),'lr3@100':(300,['G0lr3_s0_100']),'lr5@100':(500,L5),'lr3@200':(600,['G0lr3_s0_200']),'lr5@200 s0,s2':(1000,['G0lr5_s0_200','G0lr5_s2_200']),'lr5@200 s1':(1000,['G0lr5_s1_200']),'G10lr5@200 s1':(1000,['G10lr5_s1_200']),'G1lr5@100 s0':(500,['G1lr5_s0_100']),'extrap G0mean x1.5':(300,['x_G0mean_b1.5']),'extrap G0mean x2':(400,['x_G0mean_b2']),'extrap G0mean x3':(600,['x_G0mean_b3'])}
print(f" model avg at shift 0 = {100*avg(0):.2f}; ceiling of this mechanism (shift->inf) = pass rate = {100*solv.mean():.1f}")
print(f"{'model':22s}{'sum lr (1e-6*steps)':>20s}{'avg@32':>8s}{'logit shift':>12s}{'greedy':>8s}{'maj':>6s}{'pass':>6s}{'invalid%':>9s}")
for k,(t,ns) in tau.items():
    a=np.mean([D[n].k_strict.mean()/N for n in ns]); 
    d=brentq(lambda x:avg(x)-a,-3,5)
    gr=np.mean([(D[n].greedy_strict.mean()+D[n].greedy2_strict.mean())/2 for n in ns]); mj=np.mean([D[n].maj_strict.mean() for n in ns]); ps=np.mean([(D[n].k_strict>0).mean() for n in ns]); iv=np.mean([D[n].invalid.mean()/N for n in ns])
    print(f"{k:22s}{t:20d}{100*a:8.2f}{d:+12.3f}{100*gr:8.1f}{100*mj:6.1f}{100*ps:6.1f}{100*iv:9.1f}")
print("\n== C. what would more shift buy? avg@32 under the one-parameter model ==")
for d in [0,0.3,0.6,1.0,1.5,2,3]: print(f"  shift {d:+.1f}: avg {100*avg(d):.1f}", end='')
print()
print("\n== D. greedy accuracy decomposition (lr5@100, 3 seeds): where are the greedy-wrong prompts? ==")
for nm in [G0,L5]:
    p=P(nm); g=np.mean([ (D[n].greedy_strict.values.astype(float)+D[n].greedy2_strict.values)/2 for n in nm],axis=0)
    for lo,hi,lab in [(-1,0,'p=0'),(0,.2,'(0,.2]'),(.2,.5,'(.2,.5]'),(.5,.8,'(.5,.8]'),(.8,1,'(.8,1]')]:
        m=(p>lo)&(p<=hi); print(f"   {lab:8s} share={100*m.mean():5.1f}%  greedy acc={100*g[m].mean():5.1f}%  -> greedy-wrong mass={100*(m*(1-g)).mean():5.1f}pt", end=' |')
    print()
