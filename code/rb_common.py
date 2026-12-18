"""Shared circuit family for the ICLR rebuttal experiments (same training pipeline as pb_final /
mc_sweep: Adam lr 0.08, 600 steps, logit = sc*<O>, Fisher on 40 held-out inputs, gamma=50).

Families (all d=16 trainable angles at n=4 unless noted):
  std_{none,linear,full}_{local,global}: product RY(x_i) encoding, L=2 layers of RY,RZ + CNOTs,
        readout <Z0> (local) or (1/n) sum_i <Z_i> (global).  std_none_local sees only x0.
  reup1q: ONE qubit, 8 blocks [RY(x_{l mod 4}) RY(w) RZ(w)]; sees all four features, no
        entanglement is possible (single wire).
  reup_{none,linear,full}_global: 4 wires, initial RY(x_q), then per layer l: RY,RZ trainable,
        CNOTs, then re-encode RY(x_{(q+l+1) mod 4}) on wire q (not after the last layer);
        global readout. Each wire sees 2 features; the product version sees all four collectively.
"""
import numpy as np, torch, pennylane as qml, math
torch.set_num_threads(1)
GAMMA = 50.0

def teacher(X):
    return np.sign(X[:, 0]*X[:, 1] - X[:, 2]*X[:, 3] + 0.5*X[:, 0]).astype(np.float32)

def cnots(k, n):
    return {"none": [], "linear": [(i, i+1) for i in range(n-1)],
            "full": [(i, j) for i in range(n) for j in range(i+1, n)]}[k]

def spec(name, n=4):
    """returns (n_wires, wshape, body(x,w), readout_obs())"""
    if name == "reup1q":
        nw, ws = 1, (8, 1, 2)
        def body(x, w):
            for l in range(8):
                qml.RY(x[..., l % 4], wires=0); qml.RY(w[l, 0, 0], wires=0); qml.RZ(w[l, 0, 1], wires=0)
        return nw, ws, body, (lambda: qml.expval(qml.PauliZ(0)))
    fam, k, ro = name.split("_")
    nw, ws = n, (2, n, 2)
    def body(x, w):
        for i in range(n): qml.RY(x[..., i], wires=i)
        for l in range(2):
            for q in range(n): qml.RY(w[l, q, 0], wires=q); qml.RZ(w[l, q, 1], wires=q)
            for (a, b) in cnots(k, n): qml.CNOT(wires=[a, b])
            if fam == "reup" and l < 1:
                for q in range(n): qml.RY(x[..., (q+l+1) % n], wires=q)
    if ro == "local":
        obs = lambda: qml.expval(qml.PauliZ(0))
    else:
        H = qml.Hamiltonian([1.0/n]*n, [qml.PauliZ(i) for i in range(n)])
        obs = lambda: qml.expval(H)
    return nw, ws, body, obs

def make(name, n=4):
    nw, ws, body, obs = spec(name, n)
    dev = qml.device("default.qubit", wires=nw)
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def qn(x, w):
        body(x, w); return obs()
    @qml.qnode(qml.device("default.qubit", wires=nw), interface="torch")
    def qst(x, w):
        body(x, w); return qml.state()
    return qn, qst, ws, nw

def mw(psi, nw):
    if nw == 1: return 0.0
    p = psi.reshape([2]*nw); t = 0
    for kk in range(nw):
        ax = [i for i in range(nw) if i != kk]
        rho = np.tensordot(p, p.conj(), axes=(ax, ax)); t += np.real(np.trace(rho @ rho))
    return float(2*(1 - t/nw))

def train(name, Ntr, seed, n=4, steps=600, ntest=400):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr = np.random.uniform(-1, 1, (Ntr, n)).astype(np.float32); ytr = teacher(Xtr)
    Xte = np.random.uniform(-1, 1, (ntest, n)).astype(np.float32); yte = teacher(Xte)
    qn, qst, ws, nw = make(name, n)
    w0 = 0.1*torch.randn(ws); w = torch.nn.Parameter(w0.clone()); sc = torch.nn.Parameter(torch.tensor(2.0))
    opt = torch.optim.Adam([w, sc], lr=0.08)
    Xt = torch.tensor((Xtr*np.pi).astype(np.float32)); yt = torch.tensor(((ytr+1)/2).astype(np.float32))
    for it in range(steps):
        p = torch.sigmoid(sc*qn(Xt, w)); loss = torch.nn.functional.binary_cross_entropy(p, yt.to(p.dtype))
        opt.zero_grad(); loss.backward(); opt.step()
    Xs = (np.random.uniform(-1, 1, (40, n)).astype(np.float32)*np.pi)
    return dict(qn=qn, qst=qst, ws=ws, nw=nw, w=w.detach().clone(), w0=w0, sc=float(sc),
                Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, Xs=Xs)

def acc_at(T, wvec, X, y):
    ww = torch.tensor(np.asarray(wvec).reshape(T["ws"]).astype(np.float32))
    with torch.no_grad(): z = T["qn"](torch.tensor((X*np.pi).astype(np.float32)), ww).numpy()
    pr = np.sign(z*T["sc"]); pr[pr == 0] = 1; return float(np.mean(pr == y))

def fisher(T, Xs=None):
    Xs = T["Xs"] if Xs is None else Xs
    d = T["w"].numel(); F = np.zeros((d, d)); sc = T["sc"]
    for i in range(len(Xs)):
        w2 = T["w"].clone().requires_grad_(True)
        f = T["qn"](torch.tensor(Xs[i]), w2); f.backward()
        g = w2.grad.reshape(-1).numpy(); fv = float(f.detach())
        p = 1/(1+math.exp(-sc*fv)); F += (sc**2)*p*(1-p)*np.outer(g, g)
    return F/len(Xs)

def summarize(F):
    ev = np.clip(np.linalg.eigvalsh(F), 0, None)
    return dict(deff=float(np.sum(np.log(1+GAMMA*ev))),
                live=int(np.sum(ev > 1e-6*(ev.max()+1e-12))))
