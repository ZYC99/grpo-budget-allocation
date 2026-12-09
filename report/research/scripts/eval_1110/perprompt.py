import pandas as pd, numpy as np, glob, os
D={os.path.basename(f)[:-8]:pd.read_parquet(f).sort_values('i').reset_index(drop=True) for f in glob.glob('data/diag_scores/*.parquet')}
N=32
def P(names,col='k_strict'): return np.mean([D[n][col].values/N for n in names],axis=0)
grp={'base':['base'],'G0 1e-6@200':['G0_s0_200','G0_s1_200','G0_s2_200'],'G1 1e-6@200':['G1_s0_200','G1_s1_200','G1_s2_200'],'G10 1e-6@200':['G10_s0_200','G10_s1_200','G10_s2_200'],
 'lr3e-6@100':['G0lr3_s0_100'],'lr3e-6@200':['G0lr3_s0_200'],'lr5e-6@100':['G0lr5_s0_100','G0lr5_s1_100','G0lr5_s2_100'],'lr5e-6@200 s0,s2':['G0lr5_s0_200','G0lr5_s2_200'],'lr5e-6@200 s1(drop)':['G0lr5_s1_200'],'G10 lr5@200 s1':['G10lr5_s1_200']}
print("== 1. per-prompt success-rate distribution on val (strict), per model then averaged ==")
print(f"{'model':22s}{'avg':>6s}{'greedy':>7s}{'maj':>6s}{'pass':>6s}{'p=0':>6s}{'(0,.25]':>8s}{'(.25,.5]':>9s}{'(.5,.75]':>9s}{'(.75,1)':>8s}{'p=1':>6s}{'P(p>.5)':>8s}{'E[p(1-p)]':>10s}{'mixed@8':>8s}")
for g,ns in grp.items():
    rows=[]
    for n in ns:
        d=D[n]; k=d.k_strict.values; p=k/N
        bins=[(k==0).mean(),((k>0)&(k<=8)).mean(),((k>8)&(k<=16)).mean(),((k>16)&(k<=24)).mean(),((k>24)&(k<32)).mean(),(k==32).mean()]
        pq=(k*(N-k)/(N*(N-1))).mean()
        # P(mixed group of 8) unbiased-ish via hypergeometric: 1 - C(k,8)/C(32,8) - C(32-k,8)/C(32,8)
        from scipy.special import comb
        mix=1-(comb(k,8)+comb(N-k,8))/comb(N,8)
        rows.append([p.mean(),(d.greedy_strict.mean()+d.greedy2_strict.mean())/2,d.maj_strict.mean(),(k>0).mean()]+bins+[(p>0.5).mean(),pq,mix.mean()])
    r=100*np.mean(rows,axis=0)
    print(f"{g:22s}{r[0]:6.1f}{r[1]:7.1f}{r[2]:6.1f}{r[3]:6.1f}{r[4]:6.1f}{r[5]:8.1f}{r[6]:9.1f}{r[7]:9.1f}{r[8]:8.1f}{r[9]:6.1f}{r[10]:8.1f}{r[11]/100:10.4f}{r[12]:8.1f}")
print("\n== 2. sharpening test: bin prompts by an INDEPENDENT estimate (G0_s1+G0_s2, 64 samples), then delta vs G0_s0@200 ==")
ref=(D['G0_s1_200'].k_strict.values+D['G0_s2_200'].k_strict.values)/64
A=D['G0_s0_200'].k_strict.values/N
tg={'lr3e-6@200 (1 seed)':P(['G0lr3_s0_200']),'lr5e-6@100 (3 seeds)':P(grp['lr5e-6@100']),'lr5e-6@200 s0,s2':P(grp['lr5e-6@200 s0,s2']),'G10 lr5@200 s1':P(['G10lr5_s1_200']),'G1 1e-6@200':P(grp['G1 1e-6@200']),'base (reverse)':P(['base'])}
edges=[(-1,0),(0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,.9999),(.9999,1)]
print(f"{'bin of p_ref':14s}{'n':>5s}{'p_A':>7s}"+''.join(f"{k[:20]:>22s}" for k in tg))
tot={k:0 for k in tg}
for lo,hi in edges:
    m=(ref>lo)&(ref<=hi)
    s=f"({max(lo,0):.1f},{hi:.1f}]".ljust(14)+f"{m.sum():5d}{100*A[m].mean():7.1f}"
    for k,v in tg.items():
        dlt=(v[m]-A[m]); s+=f"{100*dlt.mean():+12.1f} ({100*dlt.sum()/500:+5.2f})"; tot[k]+=100*dlt.sum()/500
    print(s)
print(' '*26+''.join(f"{'total '+format(v,'+.2f'):>22s}" for v in tot.values()))
print("  (first number: mean change in p within bin, points; in brackets: contribution to avg@32 change)")
print("\n== 3. greedy vs majority vs p; greedy test-retest ==")
for g in ['base','G0 1e-6@200','lr5e-6@100','lr5e-6@200 s0,s2']:
    out=[]
    for n in grp[g]:
        d=D[n]; p=d.k_strict.values/N; g1=d.greedy_strict.values; g2=d.greedy2_strict.values
        dis=(g1!=g2).mean()
        out.append([dis, g1[p>0.5].mean(), g1[(p>0)&(p<=0.5)].mean(), g1[p==0].mean(), (g1&~d.maj_strict.values).mean(), (~g1&d.maj_strict.values).mean(), np.corrcoef(g1,p)[0,1]])
    r=np.mean(out,axis=0)
    print(f"{g:20s} greedy retest disagreement={100*r[0]:.1f}% -> sd of one greedy eval from decoding noise={100*np.sqrt(r[0]/2/500):.2f}pt | P(greedy ok|p>.5)={100*r[1]:.0f}%  P(greedy ok|0<p<=.5)={100*r[2]:.0f}%  P(greedy ok|p=0)={100*r[3]:.1f}% | greedy ok & maj wrong={100*r[4]:.1f}%  greedy wrong & maj ok={100*r[5]:.1f}%")
print("\n== 4. paired comparisons on avg@32 (strict), pooled 3 seeds x 32 samples per prompt ==")
rng=np.random.default_rng(0)
def cmp(a,b,label):
    pa,pb=P(a),P(b); d=pb-pa
    bs=[d[rng.integers(0,500,500)].mean() for _ in range(4000)]
    # fixed-prompt binomial SE
    va=sum((D[n].k_strict.values/N*(1-D[n].k_strict.values/N)/(N-1)) for n in a)/len(a)**2; vb=sum((D[n].k_strict.values/N*(1-D[n].k_strict.values/N)/(N-1)) for n in b)/len(b)**2
    se_fix=np.sqrt((va+vb).sum())/500
    seeds=[100*(D[y].k_strict.mean()-D[x].k_strict.mean())/N for x,y in zip(a,b)] if len(a)==len(b) else []
    print(f"{label:34s} diff={100*d.mean():+.2f}  SE(sampling only, fixed prompts+fixed weights)={100*se_fix:.2f}  SE(prompt bootstrap)={100*np.std(bs):.2f}  per-seed={np.round(seeds,2)}")
cmp(grp['G0 1e-6@200'],grp['G1 1e-6@200'],'G1 - G0 (lr1e-6, step200)')
cmp(grp['G0 1e-6@200'],grp['G10 1e-6@200'],'G10 - G0 (lr1e-6, step200)')
cmp(grp['G0 1e-6@200'],grp['lr5e-6@100'],'lr5e-6@100 - lr1e-6@200')
cmp(['G0lr5_s0_100'],['G1lr5_s0_100'],'G1lr5@100 - G0lr5@100 (seed0)')
cmp(['G0lr5_s0_200'],['G0lr5r1_s0_200'],'R1 fixed reward - strict (lr5 s0 @200)')
print(" seed-to-seed sd of avg@32: G0", np.round(np.std([100*D[n].k_strict.mean()/N for n in grp['G0 1e-6@200']],ddof=1),2),' lr5@100', np.round(np.std([100*D[n].k_strict.mean()/N for n in grp['lr5e-6@100']],ddof=1),2), ' expected from 32-sample binomial alone:', np.round(100*np.sqrt((P(grp['G0 1e-6@200'])*(1-P(grp['G0 1e-6@200']))/N).sum())/500,2))
print("\n== 5. by source ==")
src=D['base'].source.values
for g in ['base','G0 1e-6@200','lr5e-6@100','lr5e-6@200 s0,s2','G10 lr5@200 s1']:
    p=P(grp[g]); gr=np.mean([D[n].greedy_strict.values for n in grp[g]],axis=0); pl=P(grp[g],'k_fixed')
    print(f"{g:20s}"+'  '.join(f"{s}: avg {100*p[src==s].mean():5.1f} greedy {100*gr[src==s].mean():5.1f} pass {100*np.mean([ (D[n].k_strict.values[src==s]>0).mean() for n in grp[g]]):5.1f} p=0 {100*np.mean([(D[n].k_strict.values[src==s]==0).mean() for n in grp[g]]):5.1f} | lenient avg {100*pl[src==s].mean():5.1f}" for s in sorted(set(src))))
print("\n== 6. stability of 'unsolved' label & flips: G0@200 seeds ==")
k0,k1,k2=[D[n].k_strict.values for n in grp['G0 1e-6@200']]
print(" p=0 in all 3 seeds (96 samples):",100*((k0+k1+k2)==0).mean(),"%;  p=0 in s0:",100*(k0==0).mean(),"%; of those, solved in s1 or s2:",100*(((k1+k2)>0)&(k0==0)).sum()/max((k0==0).sum(),1),"%")
b=D['base'].k_strict.values; l5=sum(D[n].k_strict.values for n in grp['lr5e-6@100'])
print(" base p=0 (strict):",100*(b==0).mean(),"% -> still 0/96 after lr5@100:",100*((b==0)&(l5==0)).mean(),"% ; newly solvable:",100*((b==0)&(l5>0)).mean(),"% ; base solvable -> 0/96:",100*((b>0)&(l5==0)).mean(),"%")
bl=D['base'].k_fixed.values; l5l=sum(D[n].k_fixed.values for n in grp['lr5e-6@100'])
print(" lenient: base p=0:",100*(bl==0).mean(),"% -> still 0:",100*((bl==0)&(l5l==0)).mean(),"% ; newly solvable:",100*((bl==0)&(l5l>0)).mean(),"% ; lost:",100*((bl>0)&(l5l==0)).mean(),"%")
