"""Acceleration of shift-invert dynamic VITE: adaptive step (adapt) and lagged metric (metric_lag),
against the paper's settings, on the L = 12 delta = 0 benchmark realizations.
Results -> results/accel/<variant>_W<W>_s<seed>.json (baseline taken from results/excited)."""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import pauli as pl, models as md
from sidvite.excited import run_excited, sector_basis

VARIANTS = {"adapt": dict(adapt=True), "lag5": dict(metric_lag=5), "adapt_lag5": dict(adapt=True, metric_lag=5),
            "adapt_lag10": dict(adapt=True, metric_lag=10)}
OUT = os.path.join(ROOT, "results", "accel")


def job(spec):
    v, L, W, seed = spec
    path = os.path.join(OUT, f"{v}_W{W:g}_s{seed}.json")
    if os.path.exists(path):
        return path, "skip"
    t0 = time.time()
    from sidvite import dynamic as _dyn
    _rej0 = _dyn.REJECTS
    H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed))
    basis = sector_basis(L)
    ev, V = np.linalg.eigh(pl.matrix(H, L)[basis][:, basis].toarray())
    o = run_excited(H, L, 0.0, eps=0.9, K=150, max_level=4, probe=25, smax=1000, eta=1e-6, dtau=0.1, kappa=0.1,
                    guard=0.01, **VARIANTS[v])
    r = o.result
    psi = r.circuit.state()
    ov = (V.T @ psi[basis]) ** 2
    k = int(np.argmax(ov))
    E = float(r.hist["E"][-1])
    rec = dict(variant=v, L=L, W=W, seed=seed, converged=r.converged, steps=r.steps, layers=r.k, var=float(r.hist["var"][-1]),
               F=float(ov[k]), k=k, dE=abs(E - float(ev[k])), circuits=float(o.ledger.total),
               ledger={a: float(b) for a, b in o.ledger.by.items()}, s=o.s, b=o.b, wall=time.time() - t0, rejects=_dyn.REJECTS - _rej0)
    json.dump(rec, open(path, "w"))
    return path, f"{time.time() - t0:.0f}s conv={r.converged} steps={r.steps} layers={r.k} circ={o.ledger.total:.2e} F={ov[k]:.5f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--W", type=float, nargs="+", default=[10, 8, 6])
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--seed_list", default=None)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    seeds = [int(x) for x in a.seed_list.split(",")] if a.seed_list else range(a.seeds)
    jobs = [(v, 12, W, sd) for v in a.variants for W in a.W for sd in seeds]
    with Pool(a.procs) as p:
        for path, msg in p.imap_unordered(job, jobs):
            print(os.path.basename(path), msg, flush=True)
