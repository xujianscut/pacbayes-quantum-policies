import json, collections, numpy as np
from scipy.stats import spearmanr, rankdata
def pcor(x, y, z):
    x, y, z = rankdata(x), rankdata(y), rankdata(z)
    rx = x - np.polyval(np.polyfit(z, x, 1), z); ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return np.corrcoef(rx, ry)[0, 1]
FAM = {"bandit2": [("std", "local"), ("std", "global"), ("reup", "global")], "value": [("std", "local"), ("std", "global"), ("reup", "global")],
       "bandit4": [("std", None), ("reup2", None)]}
for task in ["bandit2", "bandit4", "value"]:
    R = [json.loads(l) for l in open(f"rb_e11_{task}.jsonl")]
    D = {(r["circ"], r["N"], r["seed"]): r for r in R}
    Ns = sorted({r["N"] for r in R})
    print(f"=== {task} {len(R)}")
    for N in Ns:
        xs = [r for r in R if r["N"] == N]
        g = [r["gap"] for r in xs]; de = [r["deff"] for r in xs]; m = [r["mw"] for r in xs]
        print(f" N={N}: rho(deff,gap)={spearmanr(de,g)[0]:.2f} rho(mw,gap)={spearmanr(m,g)[0]:.2f} pcor(mw,gap|deff)={pcor(m,g,de):.2f}")
        for fam, ro in FAM[task]:
            nm = lambda k: f"{fam}_{k}" + (f"_{ro}" if ro else "")
            for k in ["linear", "full"]:
                d = [D[(nm(k), N, s)]["gap"] - D[(nm("none"), N, s)]["gap"] for s in range(16) if (nm(k), N, s) in D and (nm("none"), N, s) in D]
                d = np.array(d); se = d.std(ddof=1)/np.sqrt(len(d))
                print(f"    {nm(k):20s}-none: {d.mean():+.3f} ({d.mean()/se:.1f} se, n={len(d)})")
