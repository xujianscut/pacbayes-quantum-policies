"""Figure 3 (right): multi-step value-function generalization gap vs N, from value_gen.jsonl."""
import json,statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
COL={"none":"#4C78A8","linear":"#F58518","full":"#54A24B"}
# value-function generalization gap vs N
R=[json.loads(l) for l in open("value_gen.jsonl")]
plt.figure(figsize=(4.3,3.2)); Ns=[16,32,64]
for k in ["none","linear","full"]:
    ys=[st.mean([r["gap"] for r in R if r["kind"]==k and r["N"]==N]) for N in Ns]
    es=[st.pstdev([r["gap"] for r in R if r["kind"]==k and r["N"]==N])/8**.5 for N in Ns]
    plt.errorbar(Ns,ys,yerr=es,marker="o",capsize=3,color=COL[k],label=k)
plt.xscale("log"); plt.xlabel("training states $N$"); plt.ylabel(r"value-function gap ($R^2$)")
plt.legend(title="entanglement"); plt.title("Multi-step RL: value-function generalization")
plt.tight_layout(); plt.savefig("fig_valuegen.pdf"); print("fig_valuegen saved")
