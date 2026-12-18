import json,statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
COL={"none":"#4C78A8","linear":"#F58518","full":"#54A24B"}
# Fisher spectrum
spec=json.load(open("fisher_spectrum.json"))
plt.figure(figsize=(4.3,3.2))
for k in ["none","linear","full"]:
    ev=[e for e in spec[k] if e>1e-6]; plt.plot(range(1,len(ev)+1),sorted(ev,reverse=True),marker="o",color=COL[k],label=f"{k} (rank {len(ev)})")
plt.yscale("log"); plt.xlabel("eigenvalue index"); plt.ylabel(r"Fisher eigenvalue $\lambda_i$")
plt.legend(title="entanglement"); plt.title("Entanglement spreads the Fisher spectrum")
plt.tight_layout(); plt.savefig("fig_spectrum.pdf"); print("fig_spectrum saved")
# robustness bars
R=[json.loads(l) for l in open("robustness.jsonl")]
ctrls=["match","readoutZ1","sgd"]; labels=["matched\ntrain acc","readout\n$Z_1$","SGD\noptimizer"]
x=np.arange(len(ctrls)); wd=0.25
plt.figure(figsize=(4.6,3.2))
for i,k in enumerate(["none","linear","full"]):
    ys=[st.mean([r["gap"] for r in R if r["ctrl"]==c and r["kind"]==k]) for c in ctrls]
    es=[st.pstdev([r["gap"] for r in R if r["ctrl"]==c and r["kind"]==k])/8**.5 for c in ctrls]
    plt.bar(x+(i-1)*wd,ys,wd,yerr=es,capsize=2,color=COL[k],label=k)
plt.xticks(x,labels); plt.ylabel("generalization gap"); plt.legend(title="entanglement")
plt.title("Entangled $>$ none across controls"); plt.tight_layout(); plt.savefig("fig_robustness.pdf"); print("fig_robustness saved")
