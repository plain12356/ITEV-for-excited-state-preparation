# Inverse-free shift-invert imaginary-time evolution for excited-state preparation

This repository contains the statevector implementation and benchmark inputs for the manuscript.
The code implements the linear weighted McLachlan update, residual-triggered circuit growth,
and the folded-spectrum and fold-then-invert comparisons. The circuit ledger estimates the
number of measurement circuits. The benchmarks use classical simulation.

## Installation and tests

Run these commands from the repository root with Python 3.10 or later.

```sh
python -m pip install numpy scipy matplotlib pytest
python -m pytest -q
```

## Small example

```python
from sidvite import models
from sidvite.excited import run_excited

length = 8
fields = models.disorder_fields(length, W=6.0, seed=1)
hamiltonian = models.heisenberg_chain(length, fields)
run = run_excited(
    hamiltonian, length, delta=0.0, K=40, guard=0.01, probe=5, smax=100
)
print(run.result.converged, run.result.hist["var"][-1], run.ledger.total)
```

The exact projected flow has a descent guarantee. In the benchmark implementation, if all
eight step trials fail, the next smaller step is used without another objective check.

## Reproducing the figures and tables

The saved inputs in `results/` let you regenerate the plots and manuscript tables without
rerunning the full state-preparation benchmarks. The analysis scripts write to `results/`
and `figures/`. The final command populates the LaTeX templates and copies the required
plots into `paper/figures/`.

```sh
python experiments/make_figures.py
python experiments/fig_theory.py
python experiments/targets_analysis.py
python experiments/fill_paper.py
```

The `experiments/` directory also includes the programs that generated the underlying data.

| Study | Entry point |
| --- | --- |
| Main Heisenberg comparison and layer-budget variants | `python experiments/excited_benchmark.py --help` |
| Exact conditioning and theory checks | `python experiments/conditioning.py`, `python experiments/theory_checks.py` |
| Target-energy sweep, multiple starts, and random-field Ising model | `bash experiments/run_targets.sh` |
| Linear versus nonlinear shift-invert | `python experiments/hs_compare.py` |
| Variational quantum deflation | `python experiments/vqd_compare.py`, `python experiments/vqd_deep.py` |
| Adaptive steps and metric reuse | `python experiments/accel_benchmark.py --help` |
| Gaussian shot-noise model | `python experiments/shot_noise.py --help` |

Some benchmark scripts skip cases already present in their output directory. Use a new
output location where the script supports it, or a separate copy of the repository, for
fresh calculations.
