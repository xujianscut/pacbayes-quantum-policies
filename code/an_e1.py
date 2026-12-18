import json,numpy as np,collections,sys
from scipy.stats import spearmanr
R=[json.loads(l) for l in open("rb_e1.jsonl")]
assert len(R)>0
G=collections.defaultdict(list)
for r in R: G[(r["circ"],r["N"])].append(r)
order=["std_none_local","std_linear_local","std_full_local","std_none_global","std_linear_global","std_full_global","reup1q","reup_none_global","reup_linear_global","reup_full_global"]
for N in [16,32,64]:
  print("N=",N)
  for c in order:
    S=G[(c,N)]
    if not S: continue
    f=lambda k: np.mean([s[k] for s in S]); se=np.std([s["gap"] for s in S],ddof=1)/np.sqrt(len(S))
    print(f"  {c:20s} n={len(S)} gap={f('gap'):+.3f}±{se:.3f} train={f('train'):.3f} test={f('test'):.3f} deff={f('deff'):5.1f} live={f('live'):4.1f} mw={f('mw'):.2f}")
# partial Spearman of MW given deff (rank-based residualization), per N and pooled
def rk(a): return np.argsort(np.argsort(a)).astype(float)
def partial(x,y,z):
    x,y,z=rk(x),rk(y),rk(z)
    rx=x-np.polyval(np.polyfit(z,x,1),z); ry=y-np.polyval(np.polyfit(z,y,1),z)
    return np.corrcoef(rx,ry)[0,1]
for N in [16,32,64,None]:
    S=[r for r in R if N is None or r["N"]==N]
    g=np.array([r["gap"] for r in S]); de=np.array([r["deff"] for r in S]); m=np.array([r["mw"] for r in S]); ent=np.array([0. if ("none" in r["circ"] or r["circ"]=="reup1q") else 1. for r in S])
    print(f"N={N}: rho(deff,gap)={spearmanr(de,g).correlation:.2f} rho(mw,gap)={spearmanr(m,g).correlation:.2f} partial(mw,gap|deff)={partial(m,g,de):+.2f} partial(ent,gap|deff)={partial(ent,g,de):+.2f} partial(deff,gap|mw)={partial(de,g,m):+.2f}")
