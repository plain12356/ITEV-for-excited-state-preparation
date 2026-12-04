# sidvite: dynamic VITE with a shift-invert flow for excited states

Code for the numerical experiments. The package `sidvite` implements dynamic VITE
(pool-free, residual-triggered ansatz growth for variational imaginary-time evolution, Chen & Wong):
the nested-commutator schedule with symmetry and U(1) classes, Algorithm 1 with the relative-residual
trigger, the pseudoinverse cutoff, energy-halving step control and the circuit ledger. It extends the
method to excited states by replacing the imaginary-time flow on H with the shift-invert (SI) flow
toward the eigenstate closest to a target energy delta (cf. Millar et al., PRR 8, L022042 (2026)),
and compares it with the folded-spectrum flow (FOLD), a fold-then-invert hybrid (HYB), per-step BFGS
and VQD.

## Installation

Python 3.10 or newer. After downloading and unzipping the repository:

```bash
cd si-dynamic-vite
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
python -m pytest -q tests                              # unit tests, a few seconds
```

No installation of the package itself is needed: every script adds the repository root to
`sys.path`, so run all commands from the repository root. Outputs go to `results/` and `figures/`.

## Quick start

```python
from sidvite import models as md
from sidvite.excited import run_excited

L = 8
H = md.heisenberg_chain(L, md.disorder_fields(L, W=10.0, seed=1))
out = run_excited(H, L, delta=0.0, eps=0.9, K=150, smax=1000, eta=1e-6)
r = out.result
print(r.converged, r.k, r.hist["var"][-1], out.ledger.total)
```

Ground states use dynamic VITE as in the original paper:

```python
from sidvite import models as md, pauli as pl
from sidvite.schedule import build_schedule
from sidvite.dynamic import run
from sidvite.cost import Ledger

N = 8
H, H0 = md.ising_ring(N, -1.0, 1.05, 0.5), md.x_field(N)
G = md.symmetry_group(H, H0, md.chain_permutations(N, periodic=True))
sched = build_schedule(H, H0, N, G, K=40)
r = run(pl.matrix(H, N), sched, md.ref_minus(N), N, "VITE",
        dtau=0.1, smax=100, eta=1e-12, ledger=Ledger(H))
```

## Layout

```
sidvite/
  pauli.py      symplectic Pauli algebra, sparse/local matrices, greedy QWC groups g(A)
  models.py     Ising/mixed-field rings, disordered Heisenberg chain, random-field Ising chain, H0,
                references, symmetry group G
  schedule.py   commutator schedule: levels, U(1) classes, G-orbits, ordering
  circuit.py    layered circuit; exact local layer exponentials; analytic tangent vectors
  flows.py      VITE / FOLD and SI normal equations; pseudoinverse (1e-6 cutoff); shot-noise model
  dynamic.py    Algorithm 1 for method in {VITE, SI, FOLD}; incremental growth
  cost.py       circuit ledger
  excited.py    SI pipeline: PT2 / resonant-pair warm start, H0, schedule, two-sign probe, Algorithm 1
experiments/    one script per numerical experiment (below)
tests/          unit tests (gates, Jacobian, Pauli algebra, ladder, S^z conservation, residual and
                harmonic-quotient identities)
jobs/, jobs_noise/, par_jobs.txt, rerun_tasks/, rerun_worker.py, run_*.sh, postprocess.py
                single-process job queues for running everything in parallel (see below)
```

## Experiments

Run times are for one core unless noted.

| script | what it does | output |
|---|---|---|
| `validate_paper.py` | reproduces the TFIM and mixed-field numbers of the original dynamic-VITE paper (validates the implementation) | `results/validation.json` |
| `theory_checks.py` | numerical checks of the theoretical statements (residual identities, monotone descent, ...) | `results/theory_checks.json` |
| `conditioning.py` | exact condition numbers of the SI and folded flows, L = 8 to 14 | `results/conditioning.json` |
| `excited_benchmark.py` | main benchmark: L = 12 disordered Heisenberg chain, SI / FOLD / HYB, W sweep | `results/excited/` |
| `excited_targets.py` | delta sweep, multi-start, second model (random-field Ising); `--warm pair` for the resonant-pair warm start | `results/<--out>/` |
| `accel_benchmark.py` | adaptive step and metric reuse (needs `results/excited/` first) | `results/accel/` |
| `hs_compare.py` | linear update vs per-step BFGS (Millar et al.) on the same circuits, L = 8 | `results/hs_compare.json` |
| `shot_noise.py` | finite-shot robustness of SI vs FOLD, optional shot allocation (`--boost`) | `results/<--out>` |
| `vqd_compare.py`, `vqd_deep.py` | comparison with variational quantum deflation | `results/vqd_*.json` |

Analysis and figure scripts, which read the results above:
`energies.py`, `resources.py`, `make_figures.py`, `targets_analysis.py`, `accel_analysis.py`,
`weak_analysis.py`, `fig_budget.py`, `fig_theory.py`, `fig_circuit.py`.

### Reproducing the results

```bash
python experiments/validate_paper.py
python experiments/theory_checks.py
python experiments/conditioning.py
python experiments/excited_benchmark.py --L 12 --procs 2          # about 1 h on 2 cores
python experiments/excited_benchmark.py --L 14 --W 10 8 --seeds 2 --methods SI FOLD HYB --out excited_L14
python experiments/excited_benchmark.py --W 4 --K 300 --max_level 5 --methods SI --out excited_W4_K300
bash experiments/run_targets.sh                                   # targeting study, about 1.5 h on 2 cores
python experiments/accel_benchmark.py
python experiments/hs_compare.py
python experiments/vqd_compare.py
python experiments/vqd_deep.py
python experiments/shot_noise.py --boost 1   --cases 10:1,8:1 --shots 1e8,1e10,1e12 --out shot_noise.json
python experiments/shot_noise.py --boost 100 --cases 10:1,8:1 --shots 1e8,1e10,1e12 --out shot_noise_alloc.json

# analysis and figures
python experiments/energies.py; python experiments/resources.py
python experiments/make_figures.py; python experiments/targets_analysis.py
python experiments/accel_analysis.py; python experiments/weak_analysis.py
python experiments/fig_budget.py; python experiments/fig_theory.py; python experiments/fig_circuit.py
```

Resonant-pair warm start (about 3.5 h on 8 cores):

```bash
python experiments/excited_targets.py --model heis --L 12 --W 6 8 10 --seeds 4 --fracs 0.1 0.25 0.75 0.9 --warm pair --out targets_heis_pair
python experiments/excited_targets.py --model heis --L 12 --W 6 8 10 --seeds 6 --abs0 --warm pair --out targets_heis_pair
```

### Running in parallel without multiprocessing

`multiprocessing.Pool` (used by the `--procs` option) hangs in some sandboxed environments. The
following scripts run each job as its own process with `xargs -P 8` instead, and are what the
published results were produced with:

```bash
bash run_all.sh      # excited, targets, accel, weak-disorder runs (rerun_tasks/*.json, 7 workers)
bash run_par.sh      # hs_compare, vqd_compare, vqd_deep, shot noise (par_jobs.txt) -> results/_parts/
                     # (run_par2.sh runs the same queue without hs_compare, as jobs/*.sh)
bash run_noise.sh    # shot noise for noise seeds 1-4 (jobs_noise/*.sh) -> results/_parts/
python postprocess.py   # merges results/_parts/ and runs the analysis and figure scripts
```

Edit `-P 8` in the `run_*.sh` scripts to match your number of cores.

## Notes

- Layer exponentials are applied by diagonalizing the local generator on its class support (up to
  10 qubits), with `expm_multiply` above that; both are exact to machine precision.
- Within a level, classes are ordered by support size ascending, then by coefficient magnitude
  descending.
- `growth guard` (`guard=0.01`, default in the excited-state experiments): appending stops for the
  current step once a new layer lowers rho by less than 1%. With `guard=None` the code is exactly
  Algorithm 1 of the original paper, which is what `validate_paper.py` uses.
- Step rejection: if all 8 backtracking trials fail, the step is rejected, the next schedule layer is
  appended at the next step, and the run stops as stalled once the schedule is exhausted.
