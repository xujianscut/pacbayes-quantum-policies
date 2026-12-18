import json,numpy as np,collections,os
from scipy.stats import spearmanr
def load(f):
    R=[json.loads(l) for l in open(f)]; assert R, f; return R
def ms(v): v=np.array(v,float); return v.mean(), v.std(ddof=1)/np.sqrt(len(v))
print("===== E3 best certificate (test-error bound of pi_Q), 8 seeds")
R=load("rb_e3.jsonl"); G=collections.defaultdict(list)
for r in R: G[(r["circ"],r["N"])].append(r)
for N in [16,64,256,1024]:
  for c in ["std_none_local","std_linear_local","std_full_local","std_none_global","reup1q"]:
    S=G[(c,N)]
    if not S: continue
    b=ms([s["bound_test_err"] for s in S]); bp=ms([s["paper_choice_bound"] for s in S])
    print(f"N={N:4d} {c:18s} n={len(S)} stoch_tr={np.mean([s['stoch_train_err'] for s in S]):.3f} stoch_te={np.mean([s['stoch_test_err'] for s in S]):.3f} det_te={np.mean([s['det_test_err'] for s in S]):.3f} BEST={b[0]:.3f}±{b[1]:.3f} paper={bp[0]:.3f} KL={np.mean([s['KL'] for s in S]):.1f} fam={collections.Counter(s['best_family'] for s in S).most_common(1)[0][0]} tau2={collections.Counter(s['best_tau2'] for s in S).most_common(1)[0][0]} nonvac={sum(s['bound_test_err']<0.5 for s in S)}/{len(S)}")
  # paired ordering none<linear<full per seed
  try:
    nb={s["seed"]:s["bound_test_err"] for s in G[("std_none_local",N)]}
    for c in ["std_linear_local","std_full_local"]:
        d=[s["bound_test_err"]-nb[s["seed"]] for s in G[(c,N)]]; m,se=ms(d); print(f"     {c}-none bound diff {m:+.3f}±{se:.3f} ({sum(x>0 for x in d)}/{len(d)} >0)")
  except Exception as e: print(e)
if os.path.exists("rb_e4.jsonl"):
  print("===== E4 scale Fisher")
  R=load("rb_e4.jsonl"); G=collections.defaultdict(list)
  for r in R: G[(r["nq"],r["kind"])].append(r)
  for nq in [10,12,16]:
    for k in ["none","linear","full"]:
      S=G[(nq,k)]
      if S: print(f"n={nq} {k:6s} n={len(S)} d={S[0]['d']} gap={np.mean([s['gap'] for s in S]):.3f} live40={np.mean([s['live_M40'] for s in S]):.1f} live160={np.mean([s['live_M160'] for s in S]):.1f} deff40={np.mean([s['deff_M40'] for s in S]):.1f} deff160={np.mean([s['deff_M160'] for s in S]):.1f}")
print("===== E5 FQI vs MC D_eff")
R=load("rb_e5.jsonl"); G=collections.defaultdict(list)
for r in R: G[(r["task"],r["N"],r["kind"])].append(r)
for (t,N) in [("fqi",12),("fqi",30),("mc",16),("mc",32),("mc",64)]:
  row=[]
  for k in ["none","linear","full"]:
    S=G[(t,N,k)]
    if S: g=ms([s["gap"] for s in S]); row.append(f"{k}: gap={g[0]:.3f}±{g[1]:.3f} deff={np.mean([s['deff'] for s in S]):.1f} live={np.mean([s['live'] for s in S]):.1f} (n={len(S)})")
  print(t,N," | ".join(row))
for t in ["fqi","mc"]:
  S=[r for r in R if r["task"]==t]; print(t,"rho(deff,gap) pooled",round(spearmanr([s["deff"] for s in S],[s["gap"] for s in S]).correlation,2))
print("===== E7 K=4 bandit")
R=load("rb_e7.jsonl"); G=collections.defaultdict(list)
for r in R: G[(r["N"],r["kind"])].append(r)
for N in [16,40,100]:
  nb={s["seed"]:s["gap"] for s in G[(N,"none")]}
  for k in ["none","linear","full"]:
    S=G[(N,k)]; g=ms([s["gap"] for s in S])
    extra=""
    if k!="none":
        d=[s["gap"]-nb[s["seed"]] for s in S if s["seed"] in nb]; m,se=ms(d); extra=f" diff_vs_none={m:+.3f}±{se:.3f} ({m/se:.1f}se)"
    print(f"N={N:3d} {k:6s} n={len(S)} train={np.mean([s['train_rew'] for s in S]):.3f} test={np.mean([s['test_rew'] for s in S]):.3f} gap={g[0]:.3f}±{g[1]:.3f} deff={np.mean([s['deff'] for s in S]):.1f} live={np.mean([s['live'] for s in S]):.1f}{extra}")
print("class freq",R[0]["class_freq"])
