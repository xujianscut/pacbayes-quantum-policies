"""E6 (iGxn Q4): multi-seed hardware run. 8 training seeds (same pipeline/seeds as Table 1, N=16),
3 connectivities, 16 train + first 60 test inputs per seed -> 8*3*76 = 1824 circuits, 4096 shots,
one EstimatorV2 job on an IBM Heron backend. Also evaluates the identical circuits noiselessly and
under the backend's Aer noise model. Token via env QGP_IBM_TOKEN (never written to disk).
Run: python rb_e6_hw.py submit   |   python rb_e6_hw.py collect"""
import sys, os, json, numpy as np, torch
from rb_common import train
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2
NQ = 4; PI = np.pi; SEEDS = range(8); NTE = 60; SHOTS = 4096
KINDS = ["none", "linear", "full"]
def cn(k): return {"none": [], "linear": [(i, i+1) for i in range(NQ-1)],
                   "full": [(i, j) for i in range(NQ) for j in range(i+1, NQ)]}[k]
def build(x, w, kind):
    qc = QuantumCircuit(NQ)
    for i in range(NQ): qc.ry(float(x[i])*PI, i)
    for l in range(2):
        for q in range(NQ): qc.ry(float(w[l, q, 0]), q); qc.rz(float(w[l, q, 1]), q)
        for (a, b) in cn(kind): qc.cx(a, b)
    return qc
svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["QGP_IBM_TOKEN"])
mode = sys.argv[1]
if mode == "submit":
    meta, circs, ys = [], [], []
    for s in SEEDS:
        for k in KINDS:
            T = train(f"std_{k}_local", 16, s); w = T["w"].numpy(); sgn = np.sign(T["sc"])
            for split, X, y in [("train", T["Xtr"], T["ytr"]), ("test", T["Xte"][:NTE], T["yte"][:NTE])]:
                for j in range(len(X)):
                    circs.append(build(X[j], w, k)); meta.append((s, k, split, j)); ys.append(float(y[j]*sgn))
    be = svc.least_busy(operational=True, simulator=False, min_num_qubits=NQ)
    isa = transpile(circs, backend=be, optimization_level=1, seed_transpiler=0)
    obs = [SparsePauliOp("IIIZ").apply_layout(c.layout) for c in isa]
    est = EstimatorV2(mode=be); est.options.default_shots = SHOTS
    job = est.run(list(zip(isa, obs)))
    json.dump(dict(job=job.job_id(), backend=be.name, meta=meta, ys=ys), open("rb_e6_job.json", "w"))
    import pickle; pickle.dump(circs, open("rb_e6_circs.pkl", "wb"))
    print("JOB", job.job_id(), be.name, len(circs), flush=True)
else:
    import pickle
    from qiskit.quantum_info import Statevector
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qiskit_aer.primitives import EstimatorV2 as AerEst
    J = json.load(open("rb_e6_job.json")); circs = pickle.load(open("rb_e6_circs.pkl", "rb"))
    meta, ys = J["meta"], np.array(J["ys"])
    job = svc.job(J["job"]); res = job.result()
    hw = np.array([float(res[i].data.evs) for i in range(len(circs))])
    Z0 = SparsePauliOp("IIIZ")
    ideal = np.array([float(np.real(Statevector(c).expectation_value(Z0))) for c in circs])
    be = svc.backend(J["backend"]); sim = AerSimulator(noise_model=NoiseModel.from_backend(be))
    isa = transpile(circs, sim, optimization_level=1, seed_transpiler=0)
    est = AerEst(); est.options.default_shots = SHOTS
    r = est.run([(c, Z0.apply_layout(c.layout)) for c in isa]).result()
    noisy = np.array([float(r[i].data.evs) for i in range(len(circs))])
    out = {"backend": J["backend"], "job": J["job"]}
    for name, z in [("ideal", ideal), ("noisy_sim", noisy), ("hardware", hw)]:
        correct = (np.where(z == 0, 1, np.sign(z)) == np.sign(ys)).astype(float)
        per = {}
        for (s, k, split, j), c in zip(meta, correct): per.setdefault((s, k, split), []).append(c)
        for k in KINDS:
            gaps = [np.mean(per[(s, k, "train")]) - np.mean(per[(s, k, "test")]) for s in SEEDS]
            tes = [np.mean(per[(s, k, "test")]) for s in SEEDS]
            out[f"{name}_{k}"] = dict(gap=float(np.mean(gaps)), gap_sem=float(np.std(gaps, ddof=1)/np.sqrt(len(gaps))),
                                     test=float(np.mean(tes)), test_sem=float(np.std(tes, ddof=1)/np.sqrt(len(tes))),
                                     gaps=[float(g) for g in gaps])
        dfn = [a-b for a, b in zip(out[f"{name}_full"]["gaps"], out[f"{name}_none"]["gaps"])]
        out[f"{name}_full_minus_none"] = dict(mean=float(np.mean(dfn)), sem=float(np.std(dfn, ddof=1)/np.sqrt(len(dfn))))
    json.dump(out, open("rb_e6.json", "w"), indent=1); print(json.dumps({k: v for k, v in out.items()}, indent=1))
