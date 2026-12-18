import json,statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=[json.loads(l) for l in open("bandit_clean.jsonl")]
COL={"none":"#4C78A8","linear":"#F58518","full":"#54A24B"}
plt.figure(figsize=(4.3,3.2)); Ns=sorted(set(r["N"] for r in R))
for k in ["none","linear","full"]:
    ys=[st.mean([r["gap"] for r in R if r["kind"]==k and r["N"]==N]) for N in Ns]
    es=[st.pstdev([r["gap"] for r in R if r["kind"]==k and r["N"]==N])/len([r for r in R if r["kind"]==k and r["N"]==N])**.5 for N in Ns]
    plt.errorbar(Ns,ys,yerr=es,marker="o",capsize=3,color=COL[k],label=k)
plt.xscale("log"); plt.xlabel("training contexts $N$"); plt.ylabel("reward gap (regret)")
plt.legend(title="entanglement"); plt.title("One-step RL: entanglement raises the gap")
plt.tight_layout(); plt.savefig("fig3_bandit.pdf"); print("fig3 saved")
