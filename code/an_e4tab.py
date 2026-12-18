import json,numpy as np
B=[json.loads(l) for l in open("rb_e4.jsonl")]; assert len(B)==36
for nq in [10,12,16]:
    g={k:np.array([r["gap"] for r in B if r["nq"]==nq and r["kind"]==k]) for k in ["none","linear","full"]}
    assert all(len(v)==4 for v in g.values())
    se=lambda v: v.std(ddof=1)/np.sqrt(len(v))
    diff=g["full"].mean()-g["none"].mean(); s=np.sqrt(se(g["full"])**2+se(g["none"])**2)
    te={k:np.mean([r["test"] for r in B if r["nq"]==nq and r["kind"]==k]) for k in g}
    L={k:(np.mean([r["live_M40"] for r in B if r["nq"]==nq and r["kind"]==k]),np.mean([r["live_M160"] for r in B if r["nq"]==nq and r["kind"]==k]),np.mean([r["deff_M40"] for r in B if r["nq"]==nq and r["kind"]==k]),np.mean([r["deff_M160"] for r in B if r["nq"]==nq and r["kind"]==k])) for k in g}
    print(nq, {k:round(v.mean(),3) for k,v in g.items()}, f"full-none={diff:+.3f} ({diff/s:.1f}σ)", "test",{k:round(v,3) for k,v in te.items()})
    for k in g: print("   ",k,"live40/160 deff40/160", [round(x,1) for x in L[k]])
