"""E4 (reviewer Rm4e Q2): report live-parameter count |L| (numerical Fisher rank) and D_eff for the
n>=10 rows of the scaling table, with M=40 (as in the paper) and M=160 held-out inputs, so readers
can see whether M=40 caps the Fisher rank. Re-executes the ORIGINAL training script verbatim
(same seeds -> same gaps), then adds the Fisher computation.
Run: python rb_e4_scale.py <kind> <nq> <seed>      (N=64 as in the table)"""
import sys, json, math, re, numpy as np, torch
torch.set_num_threads(1)
kind, nq, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); N = 64
src_file = "../scale_big16.py" if nq == 16 else "../scale_big.py"
src = open(src_file).read()
src = src.split("res=dict(")[0]                     # drop the original result/jsonl lines
argv = [src_file, kind, str(N), str(seed)] if nq == 16 else [src_file, kind, str(nq), str(N), str(seed)]
sys.argv = argv
g = {"__name__": "__orig__"}
exec(compile(src, src_file, "exec"), g)
qn, w, sc, tr, te = g["qn"], g["w"], float(g["sc"]), g["tr"], g["te"]
rng = np.random.default_rng(12345 + seed)
Xs = (rng.uniform(-1, 1, (160, nq)).astype(np.float32) * np.pi)
d = w.numel(); grads = []; ps = []
for i in range(160):
    w2 = w.detach().clone().requires_grad_(True)
    x = torch.tensor(Xs[i]).float()
    f = qn(x[None, :], w2) if nq != 16 else qn(x, w2)
    f = f.reshape(()) ; f.backward()
    grads.append(w2.grad.reshape(-1).numpy().copy()); ps.append(1/(1+math.exp(-sc*float(f.detach()))))
G = np.array(grads); P = np.array(ps)
out = dict(kind=kind, nq=nq, N=N, seed=seed, d=int(d), gap=round(tr-te, 3), train=round(tr, 3), test=round(te, 3))
for M in (40, 160):
    F = (sc**2) * (G[:M].T * (P[:M]*(1-P[:M]))) @ G[:M] / M
    ev = np.clip(np.linalg.eigvalsh(F), 0, None)
    out[f"live_M{M}"] = int(np.sum(ev > 1e-6*(ev.max()+1e-12)))
    out[f"deff_M{M}"] = round(float(np.sum(np.log(1+50.0*ev))), 3)
print("E4 " + json.dumps(out), flush=True)
open("rb_e4.jsonl", "a").write(json.dumps(out) + "\n")
