import json, collections, sys, numpy as np
from scipy.stats import spearmanr
for task in ["bandit2", "bandit4", "value"]:
    try: R = [json.loads(l) for l in open(f"rb_e11_{task}.jsonl")]
    except FileNotFoundError: continue
    D = collections.defaultdict(list)
    for r in R: D[(r["circ"], r["N"])].append(r)
    Ns = sorted({r["N"] for r in R}); circs = sorted({r["circ"] for r in R}, key=lambda c: (c.split("_")[0], c))
    print(f"=== {task}  ({len(R)} runs)")
    for N in Ns:
        print(f" N={N}")
        for c in circs:
            x = D[(c, N)]
            if not x: continue
            g = np.array([r["gap"] for r in x]); te = np.mean([r["test"] for r in x]); tr = np.mean([r["train"] for r in x])
            print(f"   {c:20s} n={len(x):2d} gap {g.mean():.3f}±{g.std(ddof=1)/np.sqrt(len(g)) if len(g)>1 else 0:.3f}  train {tr:.3f} test {te:.3f}  deff {np.mean([r['deff'] for r in x]):5.1f}  mw {np.mean([r['mw'] for r in x]):.2f}")
        xs = [r for r in R if r["N"] == N]
        if len(xs) > 10:
            rd = spearmanr([r["deff"] for r in xs], [r["gap"] for r in xs])[0]
            rm = spearmanr([r["mw"] for r in xs], [r["gap"] for r in xs])[0]
            print(f"   rho(deff,gap)={rd:.2f}  rho(mw,gap)={rm:.2f}")
