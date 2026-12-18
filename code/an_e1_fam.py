import json,numpy as np
R=[json.loads(l) for l in open("rb_e1.jsonl")]; assert len(R)==240
D={(r["circ"],r["N"],r["seed"]):r for r in R}
for fam in ["std_%s_local","std_%s_global","reup_%s_global"]:
  for N in [16,32,64]:
    out=[]
    for k in ["linear","full"]:
      d=np.array([D[(fam%k,N,s)]["gap"]-D[(fam%"none",N,s)]["gap"] for s in range(8)])
      se=d.std(ddof=1)/np.sqrt(8); out.append(f"{k}-none {d.mean():+.3f}±{se:.3f} ({d.mean()/se:.1f}se)")
    print(f"{fam.replace('%s','*'):16s} N={N:2d} "+" | ".join(out))
