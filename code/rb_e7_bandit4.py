"""E7 (reviewer iGxn Q5): contextual bandit with K=4 actions, so a zero reward rules out only one
of four actions and does not reveal the optimal one. Policy = Born distribution of wires (0,1)
sharpened by a learned inverse temperature: pi(a|x) ∝ p_a(x)^beta. Optimal action
a* = 2*1[r1(x)>0] + 1[r2(x)>0] (two interaction rules); reward 1[a = a*]. REINFORCE with a
running baseline, 600 epochs, d=16 rotation angles (L=2), same CNOT patterns as the paper.
Also reports D_eff of the categorical policy Fisher E_x[J^T (diag pi - pi pi^T) J], J = dlogits/dw.
Run: python rb_e7_bandit4.py <kind> <N> <seed>"""
import sys, json, numpy as np, torch, pennylane as qml
torch.set_num_threads(1)
kind = sys.argv[1]; N = int(sys.argv[2]); seed = int(sys.argv[3]); depth = 2; NQ = 4
torch.manual_seed(seed); np.random.seed(seed)
dev = qml.device("default.qubit", wires=NQ)
def cn(k): return {"none": [], "linear": [(i, i+1) for i in range(NQ-1)],
                   "full": [(i, j) for i in range(NQ) for j in range(i+1, NQ)]}[k]
@qml.qnode(dev, interface="torch", diff_method="backprop")
def qn(x, w):
    for i in range(NQ): qml.RY(x[..., i], wires=i)
    for l in range(depth):
        for q in range(NQ): qml.RY(w[l, q, 0], wires=q); qml.RZ(w[l, q, 1], wires=q)
        for (a, b) in cn(kind): qml.CNOT(wires=[a, b])
    return qml.probs(wires=[0, 1])
def astar(X):
    r1 = X[:, 0]*X[:, 1] - X[:, 2]*X[:, 3] + 0.5*X[:, 0]
    r2 = X[:, 0]*X[:, 2] + X[:, 1]*X[:, 3] - 0.5*X[:, 1]
    return (2*(r1 > 0) + (r2 > 0)).astype(np.int64)
Xtr = np.random.uniform(-1, 1, (N, 4)).astype(np.float32); atr = astar(Xtr)
Xte = np.random.uniform(-1, 1, (2000, 4)).astype(np.float32); ate = astar(Xte)
w = torch.nn.Parameter(0.1*torch.randn((depth, NQ, 2))); beta = torch.nn.Parameter(torch.tensor(2.0))
opt = torch.optim.Adam([w, beta], lr=0.08)
def logits(X, ww=None):
    pr = qn(torch.tensor((X*np.pi).astype(np.float32)), w if ww is None else ww)
    return beta*torch.log(pr + 1e-6)
base = 0.25
for ep in range(600):
    lg = logits(Xtr); dist = torch.distributions.Categorical(logits=lg)
    a = dist.sample(); r = torch.tensor((a.numpy() == atr).astype(np.float32))
    base = 0.95*base + 0.05*float(r.mean())
    loss = -((r - base)*dist.log_prob(a)).mean()
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([w, beta], 5.0); opt.step()
def rew(X, ast):
    with torch.no_grad(): a = logits(X).argmax(-1).numpy()
    return float(np.mean(a == ast))
tr = rew(Xtr, atr); te = rew(Xte, ate)
# categorical policy Fisher
Xs = np.random.uniform(-1, 1, (40, 4)).astype(np.float32); d = w.numel(); F = np.zeros((d, d))
for i in range(40):
    f = lambda ww: logits(Xs[i:i+1], ww.reshape(depth, NQ, 2)).reshape(-1)
    J = torch.autograd.functional.jacobian(f, w.detach().reshape(-1)).numpy()       # (4, d)
    with torch.no_grad(): pi = torch.softmax(logits(Xs[i:i+1]), -1).numpy().reshape(-1)
    F += J.T @ (np.diag(pi) - np.outer(pi, pi)) @ J
F /= 40; ev = np.clip(np.linalg.eigvalsh(F), 0, None)
res = dict(kind=kind, N=N, seed=seed, train_rew=round(tr, 4), test_rew=round(te, 4), gap=round(tr-te, 4),
           deff=round(float(np.sum(np.log(1+50.0*ev))), 3), live=int(np.sum(ev > 1e-6*(ev.max()+1e-12))),
           class_freq=np.bincount(ate, minlength=4).tolist())
print("E7 " + json.dumps(res), flush=True)
open("rb_e7.jsonl", "a").write(json.dumps(res) + "\n")
