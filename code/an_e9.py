"""Table 4: Markov-context check of Corollary 1 (reads rb_e9.jsonl)."""
import json, numpy as np, collections
def ms(v): v=np.array(v,float); return v.mean(), v.std(ddof=1)/np.sqrt(len(v))
R=[json.loads(l) for l in open("rb_e9.jsonl")]; assert len(R)==144
print("===== E9 Markov contexts (gap = test err - train err of pi_Q)")
for N in [256,1024]:
  for p in [0.0,0.5,0.8]:
    for c in ["std_none_local","std_linear_local","std_full_local"]:
      S=[r for r in R if r["circ"]==c and r["N"]==N and r["p"]==p]; g=ms([s["stoch_gap"] for s in S]); dg=ms([s["det_gap"] for s in S])
      viol_m=sum(s["stoch_gap"]>s["bound_markov"] for s in S); viol_i=sum(s["stoch_gap"]>s["bound_iid"] for s in S); viol_id=sum(s["det_gap"]>s["bound_iid"] for s in S)
      print(f"N={N} p={p} {c:17s} tau_min={S[0]['tau_min']:.1f} distinct={np.mean([s['n_distinct'] for s in S]):.0f} stoch_gap={g[0]:+.3f}±{g[1]:.3f} det_gap={dg[0]:+.3f} Bmarkov={np.mean([s['bound_markov'] for s in S]):.3f} Biid={np.mean([s['bound_iid'] for s in S]):.3f} viol_markov={viol_m}/8 viol_iid(stoch)={viol_i}/8 viol_iid(det)={viol_id}/8 deff={np.mean([s['deff'] for s in S]):.1f}")
