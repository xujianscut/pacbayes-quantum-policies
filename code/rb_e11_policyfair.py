"""E11 (iGxn round 2): feature-complete unentangled baselines in the POLICY and VALUE settings.
Same training protocols as the paper's bandit_clean.py (2-action), rb_e7_bandit4.py (4-action)
and value_gen.py (Monte-Carlo value regression); only the circuit family changes.

task bandit2 / value: circuit families of rb_common (E1): std_{none,linear,full}_{local,global},
    reup_{none,linear,full}_global, reup1q. All d=16. Policy pi(a=1|x)=sigmoid(sc*<O>);
    value head sc*<O>+b.
task bandit4: Born policy on wires (0,1), pi(a|x) ∝ p_a(x)^beta, d=16:
    std_{none,linear,full}: RY(x_q) encoding, L=2 layers RY,RZ + CNOTs (as in E7; std_none's
        readout wires see only x0,x1).
    reup2_{none,linear,full}: as std, plus re-encoding RY(x_{(q+2) mod 4}) on wire q between the
        two layers; wire 0 sees x0,x2 and wire 1 sees x1,x3, so the product readout sees all four.
    reup2q: the two readout wires only, each with 4 blocks [RY(x_l) RY(w) RZ(w)], l=0..3 (wire 1
        uses x_{(l+1) mod 4}); a product circuit in which EACH readout wire sees all four features.
D_eff = sum log(1+50 ev) of the policy (Bernoulli / categorical) or Gaussian-output Fisher on
40 held-out inputs.
Run: python rb_e11_policyfair.py <task> <circuit> <N> <seed>"""
import sys, json, math, numpy as np, torch, pennylane as qml
from rb_common import make, mw
torch.set_num_threads(1)
task, name, N, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); NQ = 4
torch.manual_seed(seed); np.random.seed(seed)

def deff_of(F):
    ev = np.clip(np.linalg.eigvalsh(F), 0, None)
    return float(np.sum(np.log(1+50.0*ev))), int(np.sum(ev > 1e-6*(ev.max()+1e-12)))

if task in ("bandit2", "value"):
    qn, qst, ws, nw = make(name)
    if task == "bandit2":
        def astar(X): return (X[:, 0]*X[:, 1]-X[:, 2]*X[:, 3]+0.5*X[:, 0] > 0).astype(np.int64)
        Xtr = np.random.uniform(-1, 1, (N, 4)).astype(np.float32); atr = astar(Xtr)
        Xte = np.random.uniform(-1, 1, (2000, 4)).astype(np.float32); ate = astar(Xte)
        w = torch.nn.Parameter(0.1*torch.randn(ws)); sc = torch.nn.Parameter(torch.tensor(2.0))
        opt = torch.optim.Adam([w, sc], lr=0.08)
        def p1(X): return torch.sigmoid(sc*qn(torch.tensor((X*np.pi).astype(np.float32)), w))
        base = 0.5
        for ep in range(600):
            p = p1(Xtr); a = torch.bernoulli(p).detach(); r = torch.tensor((a.numpy() == atr).astype(np.float32))
            logpa = torch.log(torch.where(a > 0.5, p, 1-p)+1e-8)
            base = 0.95*base+0.05*float(r.mean())
            loss = -((r-base)*logpa).mean(); opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_([w, sc], 5.0); opt.step()
        def score(X, ast):
            with torch.no_grad(): a = (p1(X).numpy() > 0.5).astype(int)
            return float(np.mean(a == ast))
        tr, te = score(Xtr, atr), score(Xte, ate)
    else:
        T, G = 6, 0.9
        def r1(x): return 1.0 if (x[0]*x[1]-x[2]*x[3]+0.5*x[0] > 0) else 0.0
        def trans(x): return np.tanh(1.3*np.roll(x, 1)+0.2*x)
        def Vstar(X):
            out = []
            for x0 in X:
                x = x0.copy(); v = 0.0
                for t in range(T): v += (G**t)*r1(x); x = trans(x)
                out.append(v)
            return np.array(out, dtype=np.float32)
        Xtr = np.random.uniform(-1, 1, (N, 4)).astype(np.float32); Vtr = Vstar(Xtr)
        Xte = np.random.uniform(-1, 1, (1000, 4)).astype(np.float32); Vte = Vstar(Xte)
        mu, sd = Vtr.mean(), Vtr.std()+1e-6; ytr = (Vtr-mu)/sd; yte = (Vte-mu)/sd
        w = torch.nn.Parameter(0.1*torch.randn(ws)); sc = torch.nn.Parameter(torch.tensor(1.0)); b = torch.nn.Parameter(torch.tensor(0.0))
        opt = torch.optim.Adam([w, sc, b], lr=0.05)
        Xt = torch.tensor(Xtr*np.pi).float(); yt = torch.tensor(ytr)
        for it in range(800):
            pred = sc*qn(Xt, w)+b; loss = ((pred-yt)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        def score(X, y):
            with torch.no_grad(): p = (sc*qn(torch.tensor(X*np.pi).float(), w)+b).numpy()
            return float(1-((p-y)**2).sum()/((y-y.mean())**2).sum())
        tr, te = score(Xtr, ytr), score(Xte, yte)
    # Fisher at the trained parameters on 40 held-out inputs
    Xs = (np.random.uniform(-1, 1, (40, 4)).astype(np.float32)*np.pi)
    d = w.numel(); F = np.zeros((d, d)); s = float(sc)
    for i in range(40):
        w2 = w.detach().clone().requires_grad_(True)
        f = qn(torch.tensor(Xs[i]), w2); f.backward(); g = w2.grad.reshape(-1).numpy()
        if task == "bandit2":
            p = 1/(1+math.exp(-s*float(f.detach()))); F += (s**2)*p*(1-p)*np.outer(g, g)
        else:
            F += (s**2)*np.outer(g, g)
    deff, live = deff_of(F/40)
    with torch.no_grad(): ent = float(np.mean([mw(qst(torch.tensor(Xs[i]), w.detach()).numpy(), nw) for i in range(8)]))
else:  # bandit4
    def body(x, w):
        if name == "reup2q":
            for l in range(4):
                for q in range(2):
                    qml.RY(x[..., (l+q) % 4], wires=q); qml.RY(w[l, q, 0], wires=q); qml.RZ(w[l, q, 1], wires=q)
            return
        fam, k = name.split("_")
        cn = {"none": [], "linear": [(i, i+1) for i in range(NQ-1)],
              "full": [(i, j) for i in range(NQ) for j in range(i+1, NQ)]}[k]
        for i in range(NQ): qml.RY(x[..., i], wires=i)
        for l in range(2):
            for q in range(NQ): qml.RY(w[l, q, 0], wires=q); qml.RZ(w[l, q, 1], wires=q)
            for (a, b_) in cn: qml.CNOT(wires=[a, b_])
            if fam == "reup2" and l == 0:
                for q in range(NQ): qml.RY(x[..., (q+2) % NQ], wires=q)
    nw = 2 if name == "reup2q" else NQ; ws = (4, 2, 2) if name == "reup2q" else (2, NQ, 2)
    dev = qml.device("default.qubit", wires=nw)
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def qn(x, w):
        body(x, w); return qml.probs(wires=[0, 1])
    @qml.qnode(qml.device("default.qubit", wires=nw), interface="torch")
    def qst(x, w):
        body(x, w); return qml.state()
    def astar(X):
        r1 = X[:, 0]*X[:, 1] - X[:, 2]*X[:, 3] + 0.5*X[:, 0]
        r2 = X[:, 0]*X[:, 2] + X[:, 1]*X[:, 3] - 0.5*X[:, 1]
        return (2*(r1 > 0) + (r2 > 0)).astype(np.int64)
    Xtr = np.random.uniform(-1, 1, (N, 4)).astype(np.float32); atr = astar(Xtr)
    Xte = np.random.uniform(-1, 1, (2000, 4)).astype(np.float32); ate = astar(Xte)
    w = torch.nn.Parameter(0.1*torch.randn(ws)); beta = torch.nn.Parameter(torch.tensor(2.0))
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
    def score(X, ast):
        with torch.no_grad(): a = logits(X).argmax(-1).numpy()
        return float(np.mean(a == ast))
    tr, te = score(Xtr, atr), score(Xte, ate)
    Xs = np.random.uniform(-1, 1, (40, 4)).astype(np.float32); d = w.numel(); F = np.zeros((d, d))
    for i in range(40):
        f = lambda ww: logits(Xs[i:i+1], ww.reshape(ws)).reshape(-1)
        J = torch.autograd.functional.jacobian(f, w.detach().reshape(-1)).numpy()
        with torch.no_grad(): pi = torch.softmax(logits(Xs[i:i+1]), -1).numpy().reshape(-1)
        F += J.T @ (np.diag(pi) - np.outer(pi, pi)) @ J
    deff, live = deff_of(F/40)
    with torch.no_grad(): ent = float(np.mean([mw(qst(torch.tensor(Xs[i]*np.pi), w.detach()).numpy(), nw) for i in range(8)]))
res = dict(task=task, circ=name, N=N, seed=seed, d=int(w.numel()), train=tr, test=te, gap=tr-te,
           deff=deff, live=live, mw=ent)
print("E11 " + json.dumps(res), flush=True)
open(f"rb_e11_{task}.jsonl", "a").write(json.dumps(res) + "\n")
