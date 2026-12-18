"""E1 (reviewer iGxn Q1): unentangled baselines that see ALL input features at matched d=16.
Run: python rb_e1_fair.py <circuit> <N> <seed>   -> appends to rb_e1.jsonl"""
import sys, json, numpy as np, torch
from rb_common import train, acc_at, fisher, summarize, mw
name, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
T = train(name, N, seed)
wv = T["w"].numpy().reshape(-1)
tr = acc_at(T, wv, T["Xtr"], T["ytr"]); te = acc_at(T, wv, T["Xte"], T["yte"])
S = summarize(fisher(T))
with torch.no_grad():
    Q = float(np.mean([mw(T["qst"](torch.tensor(T["Xs"][i]), T["w"]).numpy(), T["nw"]) for i in range(15)]))
res = dict(circ=name, N=N, seed=seed, d=int(wv.size), train=tr, test=te, gap=tr-te,
           deff=S["deff"], live=S["live"], mw=Q, dth2=float(((T["w"]-T["w0"])**2).sum()))
print("E1 " + json.dumps(res), flush=True)
open("rb_e1.jsonl", "a").write(json.dumps(res) + "\n")
