import json,numpy as np
A=[json.loads(l) for l in open("scale_big.jsonl")]; B=[json.loads(l) for l in open("rb_e4.jsonl")]
assert A and B
a={(r["kind"],r["nq"],r["seed"]):r for r in A}; b={(r["kind"],r["nq"],r["seed"]):r for r in B}
print("dup keys in orig:",len(A)-len(a))
for k in sorted(b):
    ra=a.get(k); rb=b[k]
    print(k, "orig gap",ra and ra["gap"], "N",ra and ra["N"], "| rerun",rb["gap"], "train",ra and ra["train"],rb["train"])
for nq in [10,12,16]:
    for kind in ["none","linear","full"]:
        print(nq,kind,"orig mean",round(np.mean([r["gap"] for r in A if r["nq"]==nq and r["kind"]==kind]),3),"rerun",round(np.mean([r["gap"] for r in B if r["nq"]==nq and r["kind"]==kind]),3))
