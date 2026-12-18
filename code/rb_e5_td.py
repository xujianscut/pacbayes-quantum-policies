"""E5 (reviewer Rm4e Q3): measured D_eff under bootstrapped Fitted-Q Iteration (multistep_v2.py,
where the gap contrast washes out) vs. Monte-Carlo value regression (value_gen.py, where it
does not). Re-executes the ORIGINAL scripts verbatim (same seeds -> same gaps), then computes the
Gaussian-head output Fisher F = mean_x sum_a sc^2 grad z_a grad z_a^T on 40 held-out states.
Run: python rb_e5_td.py <fqi|mc> <kind> <N> <seed>"""
import sys, json, numpy as np, torch
torch.set_num_threads(1)
task, kind, N, seed = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
src_file = "../multistep_v2.py" if task == "fqi" else "../value_gen.py"
src = open(src_file).read().split("res=dict(")[0]
sys.argv = [src_file, kind, N, seed]
g = {"__name__": "__orig__"}
exec(compile(src, src_file, "exec"), g)
w, sc = g["w"], float(g["sc"])
rng = np.random.default_rng(777 + int(seed))
Xs = rng.uniform(-1, 1, (40, 4)).astype(np.float32)
d = w.numel(); F = np.zeros((d, d))
for i in range(40):
    x = torch.tensor(Xs[i:i+1] * np.pi, dtype=torch.float32)
    for a in range(2 if task == "fqi" else 1):
        w2 = w.detach().clone().requires_grad_(True)
        z = g["circ"](x, w2)[a] if task == "fqi" else g["qn"](x, w2)
        z.reshape(()).backward()
        gv = w2.grad.reshape(-1).numpy(); F += sc**2 * np.outer(gv, gv)
F /= 40
ev = np.clip(np.linalg.eigvalsh(F), 0, None)
out = dict(task=task, kind=kind, N=int(N), seed=int(seed), gap=round(g["tr"]-g["te"], 3),
           deff=round(float(np.sum(np.log(1+50.0*ev))), 3),
           live=int(np.sum(ev > 1e-6*(ev.max()+1e-12))), sc=round(sc, 3))
print("E5 " + json.dumps(out), flush=True)
open("rb_e5.jsonl", "a").write(json.dumps(out) + "\n")
