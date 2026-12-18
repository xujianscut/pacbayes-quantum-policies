"""Redraw fig_ibm.pdf from the 8-seed run (rb_e6.json): gap mean +- s.e. for noiseless,
noise-model and hardware evaluation of the same 1824 circuits."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
o = json.load(open("rb_e6.json"))
COL = {"none": "#4C78A8", "linear": "#F58518", "full": "#54A24B"}
modes = [("ideal", "noiseless\nsimulation"), ("noisy_sim", "noise-model\nsimulation"), ("hardware", f"IBM {o['backend']}\n(hardware)")]
for m, _ in modes:
    for k in COL: assert f"{m}_{k}" in o and len(o[f"{m}_{k}"]["gaps"]) == 8, (m, k)
x = np.arange(len(modes)); wd = 0.26
fig, ax = plt.subplots(figsize=(4.8, 3.0))
for i, k in enumerate(COL):
    ax.bar(x + (i-1)*wd, [o[f"{m}_{k}"]["gap"] for m, _ in modes], wd,
           yerr=[o[f"{m}_{k}"]["gap_sem"] for m, _ in modes], capsize=3, color=COL[k], label=k)
ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in modes], fontsize=8)
ax.set_ylabel("generalization gap (8 seeds)")
ax.legend(title="connectivity", loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, title_fontsize=8)
fig.tight_layout(); fig.savefig("fig_ibm.pdf", bbox_inches="tight"); print("fig_ibm saved")
