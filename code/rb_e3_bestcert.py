"""E3 (iGxn Q3 / Rm4e Q1): best PAC-Bayes certificate per circuit over a posterior family, on the
TEST ERROR of the stochastic predictor pi_Q (not the gap), so vacuity vs. chance (0.5) is explicit.
Prior  P_j = N(theta_0, tau_j^2 I), tau^2 grid of 6 values fixed in advance (union bound: delta/6).
         theta_0 is the random init, drawn independently of the data -> data-independent prior.
Posterior family (data-dependent, free choice; PAC-Bayes holds for all Q simultaneously):
   isotropic   Q = N(theta, s^2 I),               s^2 in 10 values
   Gauss-Newton Q = N(theta, s^2 (I+gF)^-1),       s^2 in 10 values x g in {1,10,50,200,1000}
Bound (Maurer/Seeger): kl( e_hat(Q) || e(Q) ) <= (KL(Q||P) + ln(2 sqrt(m)/delta')) / m.
e_hat(Q) for selection: K_sel=32 draws. Final: K=256 FRESH draws, made rigorous with the
Langford-Caruana sample-convergence bound e_hat <= kl^-1(e_K, ln(2/delta_mc)/K)  (Dziugaite & Roy).
delta = 0.05 total = 0.04 (PAC-Bayes, split over the 6 priors) + 0.01 (MC).
Run: python rb_e3_bestcert.py <circuit> <N> <seed>"""
import sys, json, math, numpy as np
from rb_common import train, acc_at, fisher

def kl_bern(q, p):
    q = min(max(q, 1e-12), 1-1e-12); p = min(max(p, 1e-12), 1-1e-12)
    return q*math.log(q/p) + (1-q)*math.log((1-q)/(1-p))
def kl_inv(q, c):
    lo, hi = q, 1.0
    for _ in range(60):
        mid = (lo+hi)/2
        if kl_bern(q, mid) > c: hi = mid
        else: lo = mid
    return hi

name, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
T = train(name, N, seed)
th = T["w"].numpy().reshape(-1).astype(np.float64); th0 = T["w0"].numpy().reshape(-1).astype(np.float64)
d = th.size; dth2 = float(((th-th0)**2).sum())
F = fisher(T); ev, U = np.linalg.eigh(F); ev = np.clip(ev, 0, None)
TAU2 = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]; DPB = 0.04/len(TAU2); DMC = 0.01
S2 = list(np.logspace(-4, 0, 10)); GS = [1, 10, 50, 200, 1000]
cands = [("iso", s2, 0.0) for s2 in S2] + [("gn", s2, g) for s2 in S2 for g in GS]
rng = np.random.default_rng(4242 + seed)
def var_of(c):
    kind, s2, g = c
    return s2*np.ones(d) if kind == "iso" else s2/(1.0+g*ev)
def kl_gauss(var, tau2):   # KL(N(th, U diag(var) U^T) || N(th0, tau2 I))
    return 0.5*(var.sum()/tau2 + dth2/tau2 - d + d*math.log(tau2) - np.log(var).sum())
def mc_err(var, X, y, K):
    errs = []
    for _ in range(K):
        wv = th + U @ (np.sqrt(var)*rng.standard_normal(d))
        errs.append(1.0 - acc_at(T, wv, X, y))
    return float(np.mean(errs))
best = None
for c in cands:
    var = var_of(c); eh = mc_err(var, T["Xtr"], T["ytr"], 32)
    for tau2 in TAU2:
        B = kl_inv(eh, (kl_gauss(var, tau2) + math.log(2*math.sqrt(N)/DPB))/N)
        if best is None or B < best[0]: best = (B, c, tau2)
_, c, tau2 = best; var = var_of(c)
eK = mc_err(var, T["Xtr"], T["ytr"], 256)
eh_up = kl_inv(eK, math.log(2/DMC)/256)
KL = kl_gauss(var, tau2)
bound = kl_inv(eh_up, (KL + math.log(2*math.sqrt(N)/DPB))/N)
test_err = mc_err(var, T["Xte"], T["yte"], 64)
# the paper's fixed choice (tau2=1, GN g=50, s2=tau2) for comparison, same estimator
var_p = 1.0/(1.0+50.0*ev); eKp = mc_err(var_p, T["Xtr"], T["ytr"], 256)
bound_paper = kl_inv(kl_inv(eKp, math.log(2/DMC)/256), (kl_gauss(var_p, 1.0) + math.log(2*math.sqrt(N)/DPB))/N)
wv = th
res = dict(circ=name, N=N, seed=seed, det_train_err=1-acc_at(T, wv, T["Xtr"], T["ytr"]),
           det_test_err=1-acc_at(T, wv, T["Xte"], T["yte"]),
           best_family=c[0], best_s2=float(c[1]), best_g=float(c[2]), best_tau2=tau2, KL=float(KL),
           stoch_train_err=eK, stoch_test_err=test_err, bound_test_err=bound,
           paper_choice_train_err=eKp, paper_choice_bound=bound_paper)
print("E3 " + json.dumps(res), flush=True)
open("rb_e3.jsonl", "a").write(json.dumps(res) + "\n")
