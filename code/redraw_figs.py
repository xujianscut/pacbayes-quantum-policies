"""Redraw Fig1 (now the STOCHASTIC pi_Q gap, the object the bound certifies) and Fig2
(axis relabelled: log-determinant complexity, not a dimension)."""
import json, statistics as st, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
COL={"none":"#4C78A8","linear":"#F58518","full":"#54A24B","ring":"#B279A2","alt":"#E45756"}
XLAB=r"Fisher log-determinant complexity $d_{\mathrm{eff}}=\log\det(I+\gamma\hat{\mathcal{F}})$"

# ---- Fig 1: pi_Q empirical gap vs PAC-Bayes bound for pi_Q ----
R=[json.loads(l) for l in open("mc_sweep.jsonl")]
Ns=sorted(set(r["N"] for r in R))
plt.figure(figsize=(4.4,3.2))
assert R and Ns, "mc_sweep.jsonl is empty"
DODGE={"none":10**-0.03,"linear":1.0,"full":10**0.03}  # multiplicative x-offset on the log axis
for k in ["none","linear","full"]:
    g=[st.mean([r["st_gap"] for r in R if r["kind"]==k and r["N"]==N]) for N in Ns]
    e=[st.pstdev([r["st_gap"] for r in R if r["kind"]==k and r["N"]==N])/max(1,len([r for r in R if r["kind"]==k and r["N"]==N]))**.5 for N in Ns]
    b=[st.mean([r["bound"] for r in R if r["kind"]==k and r["N"]==N]) for N in Ns]
    plt.errorbar([N*DODGE[k] for N in Ns],g,yerr=e,marker="o",capsize=3,color=COL[k],label=k)
    plt.plot(Ns,b,ls="--",color=COL[k],alpha=.75)
plt.xscale("log"); plt.xlabel(r"training set size $N$")
plt.xticks(Ns,[str(N) for N in Ns]); plt.minorticks_off()
plt.ylabel(r"$\pi_Q$ generalization gap")
h=[plt.Line2D([],[],color="k",ls="-",marker="o"),plt.Line2D([],[],color="k",ls="--")]
l1=plt.legend(h,[r"empirical gap of $\pi_Q$",r"PAC-Bayes bound for $\pi_Q$"],loc="upper right",fontsize=7,frameon=False)
plt.legend([plt.Line2D([],[],color=COL[k],lw=2) for k in ["none","linear","full"]],
           ["none","linear","full"],title="entanglement",loc="center right",fontsize=7,title_fontsize=7,frameon=False)
plt.gca().add_artist(l1)
plt.tight_layout(); plt.savefig("fig1_gap_vs_n.pdf"); print("fig1 redrawn (stochastic)")

# ---- Fig 2: relabel axis only ----
D=[json.loads(l) for l in open("dcomp_big.jsonl")]
xs=[d["dld50"] for d in D]; ys=[d["gap"] for d in D]
rho=spearmanr(xs,ys).correlation
plt.figure(figsize=(4.4,3.2))
for d in D: plt.scatter(d["dld50"],d["gap"],color=COL.get(d["conn"],"#888"),s=22,alpha=.75)
for k in ["none","linear","ring","alt","full"]:
    if any(d["conn"]==k for d in D): plt.scatter([],[],color=COL[k],label=k)
plt.xlabel(XLAB,fontsize=8); plt.ylabel("generalization gap")
plt.legend(title="entanglement",fontsize=7,title_fontsize=7,frameon=False)
plt.tight_layout(); plt.savefig("fig2_gap_vs_fisher.pdf"); print(f"fig2 redrawn rho={rho:.2f}")

# ---- Fig tradeoff: train/test accuracy vs deff, corrected axis name ----
import os
if os.path.exists("tradeoff_data.jsonl"):
    T=[json.loads(l) for l in open("tradeoff_data.jsonl")]
    plt.figure(figsize=(4.4,3.2))
    xs=[];tr=[];te=[]
    for k in ["none","linear","full"]:
        sub=[t for t in T if t["kind"]==k]
        x=st.mean([t["deff"] for t in sub]); a=st.mean([t["train_acc"] for t in sub]); b=st.mean([t["test_acc"] for t in sub])
        ea=st.pstdev([t["train_acc"] for t in sub])/len(sub)**.5; eb=st.pstdev([t["test_acc"] for t in sub])/len(sub)**.5
        xs.append(x); tr.append(a); te.append(b)
        plt.errorbar([x],[a],yerr=[ea],marker="o",color=COL[k],capsize=3)
        plt.errorbar([x],[b],yerr=[eb],marker="s",mfc="white",color=COL[k],capsize=3)
    o=np.argsort(xs); xs=np.array(xs)[o]; tr=np.array(tr)[o]; te=np.array(te)[o]
    plt.plot(xs,tr,color="0.4",lw=1); plt.plot(xs,te,color="0.4",lw=1,ls="--")
    plt.axhline(0.5,color="0.7",lw=.8,ls=":")
    plt.text(xs[-1],0.505,"chance",fontsize=7,color="0.5",ha="right")
    plt.xscale("log"); plt.xlabel(XLAB,fontsize=8); plt.ylabel("accuracy")
    h=[plt.Line2D([],[],color="0.4",marker="o",lw=1),plt.Line2D([],[],color="0.4",marker="s",mfc="white",lw=1,ls="--")]
    l1=plt.legend(h,["train","test"],loc="center left",fontsize=7,frameon=False)
    plt.legend([plt.Line2D([],[],color=COL[k],lw=2) for k in ["none","linear","full"]],
               ["none","linear","full"],title="entanglement",loc="lower left",fontsize=7,title_fontsize=7,frameon=False)
    plt.gca().add_artist(l1)
    plt.tight_layout(); plt.savefig("fig_tradeoff.pdf"); print("fig_tradeoff redrawn")
