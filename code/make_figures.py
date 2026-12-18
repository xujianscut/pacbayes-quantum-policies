"""Draw every figure in the paper from the shipped data, in one consistent style.

Run from inside data/:   cd data && python ../code/make_figures.py

Figure 2 left   fig1_gap_vs_n.pdf       mc_sweep.jsonl
Figure 2 right  fig2_gap_vs_fisher.pdf  dcomp_big.jsonl
Figure 3 left   fig3_bandit.pdf         bandit_clean.jsonl
Figure 3 right  fig_valuegen.pdf        value_gen.jsonl
Figure 4        fig_tradeoff.pdf        tradeoff_data.jsonl
Figure 5 left   fig_robustness.pdf      robustness.jsonl
Figure 5 right  fig_ibm.pdf             rb_e6.json
Figure 6        fig_spectrum.pdf        fisher_spectrum.json

Error bars are one standard error, s.d. (ddof=0) / sqrt(#seeds), as in the paper's tables.
"""
import json, os, statistics as st
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "legend.title_fontsize": 7.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.6,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "lines.linewidth": 1.6, "lines.markersize": 5, "errorbar.capsize": 2.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL = {"none": "#4C78A8", "linear": "#F58518", "full": "#54A24B", "ring": "#B279A2", "alt": "#E45756"}
KINDS = ["none", "linear", "full"]
# figure sizes chosen so each panel keeps (at most) the aspect ratio of its slot in the paper
FS = {"fig1": (4.0, 2.36), "fig2": (4.0, 2.36), "bandit": (4.0, 2.1), "valuegen": (4.0, 2.44),
      "tradeoff": (4.0, 2.36), "robustness": (4.0, 2.0), "ibm": (4.0, 1.92), "spectrum": (4.0, 2.5)}
XLAB = r"Fisher log-det complexity $d_{\mathrm{eff}}=\log\det(I+\gamma\hat{\mathcal{F}})$"


def jl(path):
    rows = [json.loads(l) for l in open(path)]
    assert rows, f"{path} is empty"
    return rows


def mse(v):
    assert v, "empty cell"
    return st.mean(v), st.pstdev(v) / len(v) ** .5


def conn_legend(ax, kinds=KINDS, title="entanglement", patches=False):
    h = [Patch(color=COL[k]) if patches else Line2D([], [], color=COL[k], marker="o", lw=1.6) for k in kinds]
    return ax.legend(h, kinds, title=title, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                     ncol=len(kinds), handlelength=1.6, columnspacing=1.2, borderaxespad=0.2)


def log_ticks(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


DODGE = {"none": 10 ** -0.025, "linear": 1.0, "full": 10 ** 0.025}

# ---- Figure 2 left: pi_Q gap and its PAC-Bayes bound vs N ----
R = jl("mc_sweep.jsonl"); Ns = sorted({r["N"] for r in R})
fig, ax = plt.subplots(figsize=FS["fig1"])
for k in KINDS:
    ge = [mse([r["st_gap"] for r in R if r["kind"] == k and r["N"] == N]) for N in Ns]
    b = [st.mean([r["bound"] for r in R if r["kind"] == k and r["N"] == N]) for N in Ns]
    ax.plot(Ns, b, ls="--", color=COL[k], lw=1.3, alpha=.8)
    ax.errorbar([N * DODGE[k] for N in Ns], [g for g, _ in ge], yerr=[e for _, e in ge],
                marker="o", color=COL[k])
log_ticks(ax, Ns); ax.set_xlabel(r"training set size $N$"); ax.set_ylabel(r"$\pi_Q$ generalization gap")
ax.set_ylim(bottom=min(ax.get_ylim()[0], -0.03))
l1 = ax.legend([Line2D([], [], color="0.3", marker="o"), Line2D([], [], color="0.3", ls="--")],
               [r"empirical gap of $\pi_Q$", "PAC-Bayes bound"], loc="upper right")
ax.add_artist(l1); conn_legend(ax)
fig.savefig("fig1_gap_vs_n.pdf"); plt.close(fig)

# ---- Figure 2 right: gap vs d_eff over 300 configurations ----
D = jl("dcomp_big.jsonl"); assert len(D) == 300, len(D)
rho = spearmanr([d["dld50"] for d in D], [d["gap"] for d in D]).correlation
fig, ax = plt.subplots(figsize=FS["fig2"])
order = ["none", "linear", "ring", "alt", "full"]
present = [k for k in order if any(d["conn"] == k for d in D)]
for k in present:
    sub = [d for d in D if d["conn"] == k]
    ax.scatter([d["dld50"] for d in sub], [d["gap"] for d in sub], s=14, color=COL[k], alpha=.7, lw=0)
ax.set_xlabel(XLAB); ax.set_ylabel("generalization gap")
ax.text(0.98, 0.04, rf"Spearman $\rho={rho:.2f}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
ax.legend([Line2D([], [], color=COL[k], marker="o", lw=0, markersize=4) for k in present], present,
          title="entanglement", loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(present),
          handletextpad=0.2, columnspacing=0.9, borderaxespad=0.2)
fig.savefig("fig2_gap_vs_fisher.pdf"); plt.close(fig)
print(f"Figure 2 right: Spearman rho = {rho:.2f}")

# ---- Figure 3 left: contextual bandit train/test reward vs N ----
R = jl("bandit_clean.jsonl"); Ns = sorted({r["N"] for r in R})
fig, ax = plt.subplots(figsize=FS["bandit"])
for k in KINDS:
    for key, ls, mfc in [("train_rew", "-", COL[k]), ("test_rew", "--", "white")]:
        me = [mse([r[key] for r in R if r["kind"] == k and r["N"] == N]) for N in Ns]
        ax.errorbar([N * DODGE[k] for N in Ns], [m for m, _ in me], yerr=[e for _, e in me],
                    marker="o" if key == "train_rew" else "s", ls=ls, mfc=mfc, color=COL[k])
log_ticks(ax, Ns); ax.set_xlabel(r"training contexts $N$"); ax.set_ylabel("reward (accuracy)")
l1 = ax.legend([Line2D([], [], color="0.3", marker="o"), Line2D([], [], color="0.3", marker="s", mfc="white", ls="--")],
               ["train reward", "test reward"], loc="upper right")
ax.add_artist(l1); conn_legend(ax)
fig.savefig("fig3_bandit.pdf"); plt.close(fig)

# ---- Figure 3 right: multi-step value-function gap vs N ----
R = jl("value_gen.jsonl"); Ns = sorted({r["N"] for r in R})
fig, ax = plt.subplots(figsize=FS["valuegen"])
for k in KINDS:
    me = [mse([r["gap"] for r in R if r["kind"] == k and r["N"] == N]) for N in Ns]
    ax.errorbar([N * DODGE[k] for N in Ns], [m for m, _ in me], yerr=[e for _, e in me], marker="o", color=COL[k])
log_ticks(ax, Ns); ax.set_xlabel(r"training states $N$"); ax.set_ylabel(r"value-function gap ($R^2$)")
conn_legend(ax)
fig.savefig("fig_valuegen.pdf"); plt.close(fig)

# ---- Figure 4: accuracy-complexity trade-off ----
T = jl("tradeoff_data.jsonl")
fig, ax = plt.subplots(figsize=FS["tradeoff"])
pts = []
for k in KINDS:
    sub = [t for t in T if t["kind"] == k]
    x = st.mean([t["deff"] for t in sub]); a, ea = mse([t["train_acc"] for t in sub]); b, eb = mse([t["test_acc"] for t in sub])
    pts.append((x, a, b))
    ax.errorbar([x * 10 ** -0.012], [a], yerr=[ea], marker="o", color=COL[k], ms=6)
    ax.errorbar([x * 10 ** 0.012], [b], yerr=[eb], marker="s", mfc="white", mew=1.4, color=COL[k], ms=6)
pts.sort()
ax.plot([p[0] for p in pts], [p[1] for p in pts], color="0.45", lw=1, zorder=0)
ax.plot([p[0] for p in pts], [p[2] for p in pts], color="0.45", lw=1, ls="--", zorder=0)
ax.axhline(0.5, color="0.6", lw=.8, ls=":")
ax.text(pts[-1][0] * 1.05, 0.505, "chance", fontsize=7, color="0.45", ha="right", va="bottom")
log_ticks(ax, [2, 3, 5, 10]); ax.set_xlim(pts[0][0] / 1.25, pts[-1][0] * 1.2)
ax.set_xlabel(XLAB); ax.set_ylabel("accuracy")
l1 = ax.legend([Line2D([], [], color="0.45", marker="o", lw=1), Line2D([], [], color="0.45", marker="s", mfc="white", lw=1, ls="--")],
               ["train", "test"], loc="lower center", bbox_to_anchor=(0.5, 0.06), ncol=2)
ax.add_artist(l1); conn_legend(ax)
fig.savefig("fig_tradeoff.pdf"); plt.close(fig)

# ---- Figure 5 left: controls (bars) ----
R = jl("robustness.jsonl")
ctrls = ["match", "readoutZ1", "sgd"]; labels = ["matched\ntrain acc.", "readout $Z_1$", "SGD\noptimizer"]
x = np.arange(len(ctrls)); wd = 0.26
fig, ax = plt.subplots(figsize=FS["robustness"])
for i, k in enumerate(KINDS):
    me = [mse([r["gap"] for r in R if r["ctrl"] == c and r["kind"] == k]) for c in ctrls]
    ax.bar(x + (i - 1) * wd, [m for m, _ in me], wd, yerr=[e for _, e in me], color=COL[k],
           error_kw=dict(lw=0.9, capsize=2, ecolor="0.2"))
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("generalization gap")
ax.grid(axis="x", visible=False); conn_legend(ax, patches=True)
fig.savefig("fig_robustness.pdf"); plt.close(fig)

# ---- Figure 5 right: IBM hardware (bars) ----
o = json.load(open("rb_e6.json"))
modes = [("ideal", "noiseless\nsimulation"), ("noisy_sim", "noise-model\nsimulation"), ("hardware", f"{o['backend']}\nhardware")]
for m, _ in modes:
    for k in KINDS: assert len(o[f"{m}_{k}"]["gaps"]) == 8, (m, k)
fig, ax = plt.subplots(figsize=FS["ibm"])
for i, k in enumerate(KINDS):
    ax.bar(x + (i - 1) * wd, [o[f"{m}_{k}"]["gap"] for m, _ in modes], wd,
           yerr=[o[f"{m}_{k}"]["gap_sem"] for m, _ in modes], color=COL[k], error_kw=dict(lw=0.9, capsize=2, ecolor="0.2"))
ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in modes]); ax.set_ylabel("generalization gap")
ax.grid(axis="x", visible=False); conn_legend(ax, title="connectivity", patches=True)
fig.savefig("fig_ibm.pdf"); plt.close(fig)

# ---- Figure 6: Fisher spectrum ----
spec = json.load(open("fisher_spectrum.json"))
fig, ax = plt.subplots(figsize=FS["spectrum"])
ranks = {}
for k in KINDS:
    ev = sorted([e for e in spec[k] if e > 1e-6], reverse=True); ranks[k] = len(ev)
    ax.plot(range(1, len(ev) + 1), ev, marker="o", color=COL[k])
ax.set_yscale("log"); ax.set_xticks(range(1, max(ranks.values()) + 1))
ax.set_xlabel(r"eigenvalue index $i$"); ax.set_ylabel(r"Fisher eigenvalue $\lambda_i$")
ax.legend([Line2D([], [], color=COL[k], marker="o") for k in KINDS], [f"{k} (rank {ranks[k]})" for k in KINDS],
          title="entanglement", loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0, borderaxespad=0.2)
fig.savefig("fig_spectrum.pdf"); plt.close(fig)
print("ranks", ranks)
print("all 8 figures written")
