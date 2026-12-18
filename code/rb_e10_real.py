"""E10 (iGxn remark on PCA datasets): fair-baseline circuit families of E1 on Wine and Digits
(3 vs 8), same preprocessing and split as real_sweep.py (standardize, PCA to 4, scale to [-1,1],
seeded permutation, first N train / rest test), same training pipeline (600 Adam steps).
D_eff from the first 40 held-out inputs, gamma=50.
Run: python rb_e10_real.py <circuit> <ds> <N> <seed>"""
import sys, json, math, numpy as np, torch
from sklearn import datasets as skd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from rb_common import make, fisher, summarize
torch.set_num_threads(1)
name, ds, N, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); NQ = 4
torch.manual_seed(seed); np.random.seed(seed)
def load(ds):
    if ds == "wine": d = skd.load_wine(); X, y = d.data, d.target; m = y < 2; X, y = X[m], y[m]
    elif ds == "digits": d = skd.load_digits(); X, y = d.data, d.target; m = (y == 3) | (y == 8); X, y = X[m], (y[m] == 8).astype(int)
    X = StandardScaler().fit_transform(X)
    if X.shape[1] > NQ: X = PCA(n_components=NQ, random_state=0).fit_transform(X)
    X = MinMaxScaler((-1, 1)).fit_transform(X); return X.astype(np.float32), (2*y-1).astype(np.float32)
X, Y = load(ds); idx = np.random.permutation(len(X)); X, Y = X[idx], Y[idx]
Xtr, ytr = X[:N], Y[:N]; Xte, yte = X[N:], Y[N:]
qn, qst, ws, nw = make(name)
w = torch.nn.Parameter(0.1*torch.randn(ws)); sc = torch.nn.Parameter(torch.tensor(2.0))
opt = torch.optim.Adam([w, sc], lr=0.08)
Xt = torch.tensor(Xtr*np.pi).float(); yt = torch.tensor((ytr+1)/2).float()
for it in range(600):
    p = torch.sigmoid(sc*qn(Xt, w)); loss = torch.nn.functional.binary_cross_entropy(p, yt.to(p.dtype))
    opt.zero_grad(); loss.backward(); opt.step()
def acc(X, y):
    with torch.no_grad(): z = qn(torch.tensor(X*np.pi).float(), w).numpy()
    pr = np.sign(z*float(sc)); pr[pr == 0] = 1; return float(np.mean(pr == y))
tr, te = acc(Xtr, ytr), acc(Xte, yte)
S = summarize(fisher(dict(qn=qn, w=w.detach().clone(), sc=float(sc), Xs=(Xte[:40]*np.pi).astype(np.float32))))
res = dict(circ=name, ds=ds, N=N, seed=seed, train=tr, test=te, gap=tr-te, deff=S["deff"], live=S["live"])
print("E10 " + json.dumps(res), flush=True)
open("rb_e10.jsonl", "a").write(json.dumps(res) + "\n")
