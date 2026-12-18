"""E9 (Rm4e: MDP-level / non-i.i.d.): PAC-Bayes certificate under Markov-dependent contexts.
Contexts follow the lazy-resampling chain x_{t+1} = x_t w.p. p, else ~ U[-1,1]^4 (stationary
law U, started from U). For this chain dbar(t) = p^t, so Paulin's tau(eps) = ceil(ln eps/ln p)
and tau_min = inf_eps tau(eps) ((2-eps)/(1-eps))^2 is computed exactly (p=0: tau_min=4).
Bound (Paulin 2015, Thm 2.9 + Prop 2.4 MGF + Donsker-Varadhan, lambda grid with union bound):
   E_Q L - E_Q Lhat <= min_k (KL + ln(K/delta))/lam_k + lam_k tau_min/(8N).
Also reported: the i.i.d. McAllester value sqrt((KL+ln(2 sqrt N/delta))/2N), which is NOT valid
for p>0. Posterior/prior/KL exactly as in Theorem 2 (tau^2=1, gamma=50, dropped term).
Loss = 0/1 error; risk = stationary (uniform) error estimated on 2000 test inputs.
Run: python rb_e9_markov.py <circuit> <N> <p> <seed>"""
import sys, json, math, numpy as np, torch
from rb_common import make, teacher, acc_at, fisher
torch.set_num_threads(1)
name, N, p, seed = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
TAU2, GAMMA, DELTA, K = 1.0, 50.0, 0.05, 64
def tau_min(p):
    if p == 0: return 4.0
    best = float("inf")
    for eps in np.linspace(1e-4, 0.99, 20000):
        t = max(1, math.ceil(math.log(eps)/math.log(p)))
        best = min(best, t*((2-eps)/(1-eps))**2)
    return best
torch.manual_seed(seed); np.random.seed(seed)
X = np.empty((N, 4), np.float32); X[0] = np.random.uniform(-1, 1, 4)
for t in range(1, N):
    X[t] = X[t-1] if np.random.rand() < p else np.random.uniform(-1, 1, 4)
ytr = teacher(X)
Xte = np.random.uniform(-1, 1, (2000, 4)).astype(np.float32); yte = teacher(Xte)
qn, qst, ws, nw = make(name)
w0 = 0.1*torch.randn(ws); w = torch.nn.Parameter(w0.clone()); sc = torch.nn.Parameter(torch.tensor(2.0))
opt = torch.optim.Adam([w, sc], lr=0.08)
Xt = torch.tensor((X*np.pi).astype(np.float32)); yt = torch.tensor(((ytr+1)/2).astype(np.float32))
for it in range(600):
    pr = torch.sigmoid(sc*qn(Xt, w)); loss = torch.nn.functional.binary_cross_entropy(pr, yt.to(pr.dtype))
    opt.zero_grad(); loss.backward(); opt.step()
Xs = (np.random.uniform(-1, 1, (40, 4)).astype(np.float32)*np.pi)
T = dict(qn=qn, ws=ws, w=w.detach().clone(), sc=float(sc), Xs=Xs)
F = fisher(T); ev, U = np.linalg.eigh(F); ev = np.clip(ev, 0, None)
deff = float(np.sum(np.log(1+GAMMA*ev))); th = T["w"].numpy().reshape(-1)
C = float(((T["w"]-w0)**2).sum())/(2*TAU2) + 0.5*deff
rng = np.random.default_rng(5150 + seed); sd = math.sqrt(TAU2)/np.sqrt(1+GAMMA*ev); tr = []; te = []
for _ in range(K):
    wv = th + U @ (sd*rng.standard_normal(len(ev)))
    tr.append(1-acc_at(T, wv, X, ytr)); te.append(1-acc_at(T, wv, Xte, yte))
tm = tau_min(p)
lams = [math.sqrt(8*N/tm)*2**(k/2) for k in range(-8, 13)]; Kl = len(lams)
bound_markov = min((C + math.log(Kl/DELTA))/l + l*tm/(8*N) for l in lams)
bound_iid = math.sqrt((C + math.log(2*math.sqrt(N)/DELTA))/(2*N))
res = dict(circ=name, N=N, p=p, seed=seed, tau_min=tm, n_distinct=int(len(np.unique(X, axis=0))),
           deff=deff, C=C, stoch_gap=float(np.mean(te)-np.mean(tr)),
           det_gap=float((1-acc_at(T, th, Xte, yte)) - (1-acc_at(T, th, X, ytr))),
           bound_markov=bound_markov, bound_iid=bound_iid)
print("E9 " + json.dumps(res), flush=True)
open("rb_e9.jsonl", "a").write(json.dumps(res) + "\n")
