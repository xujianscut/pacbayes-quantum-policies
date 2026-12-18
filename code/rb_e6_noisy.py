"""Fix for rb_e6_hw.py collect: the Aer estimator there was created without the noise model.
Re-evaluate the same 1824 circuits under ibm_aachen's noise model: transpile exactly as for the
hardware job (backend target, optimization_level=1, seed_transpiler=0), then compute the exact
noisy <Z0> with a density-matrix simulator (Aer truncates to the active qubits). Patches rb_e6.json."""
import os, json, pickle, numpy as np
from qiskit import transpile
from qiskit.quantum_info import SparsePauliOp
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
J = json.load(open("rb_e6_job.json")); circs = pickle.load(open("rb_e6_circs.pkl", "rb"))
assert len(circs) == len(J["meta"]) == 1824
svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["QGP_IBM_TOKEN"])
be = svc.backend(J["backend"]); nm = NoiseModel.from_backend(be)
isa = transpile(circs, backend=be, optimization_level=1, seed_transpiler=0)
sim = AerSimulator(method="density_matrix", noise_model=nm)
runs = []
for c in isa:
    obs = SparsePauliOp("IIIZ").apply_layout(c.layout)
    cc = c.copy(); cc.save_expectation_value(obs, list(range(cc.num_qubits)), label="z")
    runs.append(cc)
z = []
for i in range(0, len(runs), 96):
    r = sim.run(runs[i:i+96], shots=1).result()
    z += [float(np.real(r.data(j)["z"])) for j in range(len(runs[i:i+96]))]
z = np.array(z); ys = np.array(J["ys"]); assert len(z) == 1824
correct = (np.where(z == 0, 1, np.sign(z)) == np.sign(ys)).astype(float)
per = {}
for (s, k, split, j), c in zip(J["meta"], correct): per.setdefault((s, k, split), []).append(c)
out = json.load(open("rb_e6.json"))
for k in ["none", "linear", "full"]:
    gaps = [float(np.mean(per[(s, k, "train")]) - np.mean(per[(s, k, "test")])) for s in range(8)]
    tes = [float(np.mean(per[(s, k, "test")])) for s in range(8)]
    out[f"noisy_sim_{k}"] = dict(gap=float(np.mean(gaps)), gap_sem=float(np.std(gaps, ddof=1)/np.sqrt(8)),
                                test=float(np.mean(tes)), test_sem=float(np.std(tes, ddof=1)/np.sqrt(8)), gaps=gaps)
d = [a-b for a, b in zip(out["noisy_sim_full"]["gaps"], out["noisy_sim_none"]["gaps"])]
out["noisy_sim_full_minus_none"] = dict(mean=float(np.mean(d)), sem=float(np.std(d, ddof=1)/np.sqrt(8)))
out["noisy_sim_method"] = "exact density-matrix <Z0> under NoiseModel.from_backend, hardware transpilation"
json.dump(out, open("rb_e6.json", "w"), indent=1)
for k in ["none", "linear", "full"]:
    print(k, {kk: round(v, 3) for kk, v in out[f"noisy_sim_{k}"].items() if kk != "gaps"})
print("full-none", out["noisy_sim_full_minus_none"])
print("mean |z| noisy", round(float(np.mean(np.abs(z))), 4))
