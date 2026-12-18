# Beyond Parameter Count: A PAC-Bayesian View of Fisher Complexity and Generalization in Quantum Policies and Value Functions

**Accepted at ICLR 2027.**

Jian Xu, Delu Zeng, John Paisley, Qibin Zhao

This repository contains the code and output data behind every table and figure in the paper,
including the 8-seed run on the IBM Heron `ibm_aachen` processor.

Requirements: Python 3.10, PennyLane 0.42, PyTorch 2.5, NumPy, SciPy, scikit-learn,
matplotlib. The hardware scripts additionally need `qiskit-ibm-runtime` and `qiskit-aer`.

## Layout and how to run

- `code/`: all scripts. `rb_common.py` is a shared circuit-family module imported by the
  `rb_e*` scripts; Python finds it automatically when a script is run as `python ../code/X.py`.
- `data/`: the outputs used in the paper (`.jsonl`/`.json` records, one per configuration and
  seed, or `.log` files for scripts that print their results), plus the stored hardware job.

Scripts read and write files in the **current working directory**.

- **Figures and analyses from the shipped data:** run from inside `data/`, e.g.
  ```
  cd data
  python ../code/redraw_figs.py     # Figure 2 (both panels) and Figure 4
  python ../code/plot_bandit2.py    # Figure 3 left
  python ../code/plot_valuegen.py   # Figure 3 right
  python ../code/plot_extra.py      # Figure 5 left and Figure 6
  python ../code/rb_plot_ibm.py     # Figure 5 right
  python ../code/an_e11.py          # Table 16 summary
  ```
- **Rerunning an experiment:** run from a fresh directory so the shipped data are not
  overwritten or appended to, e.g.
  ```
  mkdir run && cd run
  python ../code/rb_e1_fair.py std_none_local 64 0
  ```

## Which script produces which table or figure

| Paper item | Script(s) | Data in `data/` |
|---|---|---|
| Table 1 (fixed parameter count, none/linear/full): train/test/gap | `rb_e1_fair.py` (`std_*_local` rows), `pb_final.py` | `rb_e1.jsonl`, `pb_final.log` |
| Table 1: entangling power Q | `pb_final.py` | `pb_final.log` |
| Figure 2 right, Section 4 (300-configuration grid, rho(Deff,gap)=0.82, bootstrap CI) | `dcomp_big.py`; plot `redraw_figs.py` | `dcomp_big.jsonl` |
| Table 2 / Table 7 (best PAC-Bayes certificate per circuit) | `rb_e3_bestcert.py`; analysis `an_rest.py` | `rb_e3.jsonl` |
| Table 3 (unentangled baselines that see every feature) | `rb_e1_fair.py` | `rb_e1.jsonl` |
| Table 4 (Markov-dependent contexts, Corollary 1) | `rb_e9_markov.py`; analysis `an_e9.py` | `rb_e9.jsonl` |
| Table 5 (certificate evaluated per circuit) and Table 21 (per-configuration Fisher table) | `pb_final.py` (C = dth2/2 + Deff/2) | `pb_final.log` |
| Table 6, Figure 2 left (Monte-Carlo pi_Q, N sweep) | `mc_sweep.py` (`mc_posterior.py` is the single-N version); plot `redraw_figs.py` | `mc_sweep.jsonl` |
| Table 8 (local vs global readout) | `global_readout.py` | `global_readout.log` |
| Table 9 (matched gate-count control: none/disjoint/linear/star) | `matched_gates.py` | `matched_gates.jsonl` |
| Table 10 (paired gap differences within each encoding/readout family) | `an_e1.py`, `an_e1_fam.py` | `rb_e1.jsonl` |
| Table 11 (feature-complete baselines on Wine/Digits) | `rb_e10_real.py` | `rb_e10_merged.json` |
| Table 12 (6 to 16 qubits; n=6,8 at N in {64,128}; n=10,12,16 at N=64) | `scale_qubits.py` (n=6,8), `scale_big.py` (n=10,12), `scale_big16.py` (n=16) | `scale_qubits.jsonl`, `scale_big.jsonl` |
| Table 13 (live parameters and Deff at n>=10, M=40 vs M=160) | `rb_e4_scale.py`; analysis `an_e4tab.py`, `an_e4cmp.py` | `rb_e4.jsonl` |
| Table 14, Figure 3 left (contextual bandit, 2 actions) | `bandit_clean.py`; plot `plot_bandit2.py` | `bandit_clean.jsonl` |
| Table 15 (contextual bandit, 4 actions) | `rb_e7_bandit4.py`; analysis `an_rest.py` | `rb_e7.jsonl` |
| Table 16 (feature-complete baselines in the 2- and 4-action bandits) | `rb_e11_policyfair.py`; analysis `an_e11.py`, `an_e11b.py` | `rb_e11_bandit2.jsonl`, `rb_e11_bandit4.jsonl` (`rb_e11_value.jsonl`: value-regression variant, not reported in the paper) |
| Table 17 (Deff under bootstrapped fitted-Q iteration) | `rb_e5_td.py`; analysis `an_rest.py` | `rb_e5.jsonl` |
| Table 18 (alternative targets) | `multitarget.py` | `multitarget.jsonl` |
| Table 19 (real datasets) | `real_bench.py`, `real_sweep.py` | `real_bench.jsonl`, `real_sweep.jsonl` |
| Table 20 (barren plateaus) | `bp_nscan.py`, `bp_learnable.py` | `bp_nscan.log`, `bp_learnable.log` |
| Figure 3 right (multi-step value-function generalization) | `value_gen.py`; plot `plot_valuegen.py` | `value_gen.jsonl` |
| Figure 4 (accuracy-complexity trade-off) | `tradeoff_data.py`; plot `redraw_figs.py` | `tradeoff_data.jsonl` |
| Figure 5 left (optimization controls) | `robustness.py`; plot `plot_extra.py` | `robustness.jsonl` |
| Figure 5 right, Appendix C (IBM Heron, 8 seeds, noiseless / noise model / hardware) | `rb_e6_hw.py`, `rb_e6_noisy.py`; plot `rb_plot_ibm.py` | `rb_e6.json`, `rb_e6_job.json`, `rb_e6_circs.pkl` |
| Figure 6 (Fisher spectrum) | `fisher_spectrum.py`; plot `plot_extra.py` | `fisher_spectrum.json` |
| gamma robustness of rho(Deff, gap), gamma in {10,...,200} (Appendix C) | `gamma_check.py` | `gamma_check.log` |
| depth ablation (Appendix B) | `depth_ablation.py` | `depth_ablation.jsonl` |
| end-to-end multi-step policy gradient (Section 7) | `policy_mdp2.py` | `policy_mdp2.jsonl` |
| bootstrapped TD, negative result (Section 6) | `multistep_v2.py`, `offline_fqi.py` | `multistep_v2.jsonl`, `offline_fqi.jsonl` |
| earlier bandit variant (superseded by `bandit_clean.py`) | `quantum_bandit.py` | `quantum_bandit.jsonl` |

Figures 1 and 7 are drawn in TikZ inside the paper source.

## Hardware run

`rb_e6_hw.py submit` needs live IBM Quantum access and reads the credential from the
environment variable `QGP_IBM_TOKEN`; no credential is included. The completed job is stored
here: `rb_e6_job.json` (job id, backend, circuit metadata and labels) and `rb_e6_circs.pkl`
(the transpiled circuits). From these, `rb_e6_noisy.py` recomputes the noiseless and
noise-model columns by exact density-matrix simulation (run it inside `data/`; it rewrites
`rb_e6.json` with the recomputed columns), and `rb_e6_hw.py collect` re-reads
the hardware counts (this step needs IBM access to fetch the job result; the resulting numbers
are already in `rb_e6.json`).

## Conventions shared by all scripts

- Ansatz: `L` layers of RY,RZ per qubit (d = 2nL trainable angles), each followed by a fixed
  CNOT pattern; only the pattern (or, in the feature-access baselines, the encoding and
  readout) varies between conditions.
- Readout: the single local observable <Z0>, except in the readout and feature-access
  controls (`global_readout.py`, and the `*_global` / `reup*` families in `rb_common.py`).
- Fisher: empirical Gauss-Newton Fisher of the output head at the trained parameters on
  M = 40 held-out inputs (M = 160 cross-check in `rb_e4_scale.py`), eigenvalues unnormalized.
- Deff = log det(I + gamma F) with gamma = 50; prior scale tau^2 = 1; delta = 0.05.

## Reproducibility check

Rerunning with the original seed indices in a fresh directory reproduces Table 1 (all six
cells, train/test/gap), Table 6 (24 checked rows, stochastic and deterministic gaps to within
1e-9) and Table 9 (16 checked rows) exactly. The Table 12 rows for n=10, 12, 16 reproduce from
`scale_big.py` / `scale_big16.py`; `linear` at n=12 (mean 0.0985) and `none` at n=16 (mean
0.0665) lie on a three-decimal rounding boundary, so a rerun may print the last digit one
higher.

## Citation

```bibtex
@inproceedings{xu2027beyond,
  title={Beyond Parameter Count: A {PAC-Bayesian} View of Fisher Complexity and Generalization in Quantum Policies and Value Functions},
  author={Xu, Jian and Zeng, Delu and Paisley, John and Zhao, Qibin},
  booktitle={International Conference on Learning Representations},
  year={2027}
}
```

## License

MIT
