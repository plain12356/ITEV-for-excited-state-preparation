"""Reproduce checkable numbers of the dynamic-VITE paper to validate this implementation.

(a) TFIM ring, J = hx = 1, N = 6..12 (Sec. IV A): schedule = free-fermion ladder G_r, trigger stops
    at exactly N/2 layers, relative error < 1.4e-11, growth steps ~ linear in r (Fig. 2).
(b) Mixed-field Ising ring (J, hx, hz) = (-1, 1.05, 0.5), N = 8, 12 (Sec. IV B, Table III):
    layers and circuits when the relative error first falls below 1e-3, 1e-4, 1e-5, 1e-6.
    Paper: 2, 3, 4, 7 layers; at N = 12, 7.9e3 circuits (1e-4) and 5.2e4 (1e-6).
"""
import json, os, sys
import numpy as np
import scipy.sparse.linalg as spla

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import pauli as pl, models as md
from sidvite.schedule import build_schedule
from sidvite.dynamic import run
from sidvite.cost import Ledger


def ground(Hm):
    return float(spla.eigsh(Hm, k=1, which="SA")[0][0])


def tfim(N):
    H = md.ising_ring(N, 1.0, 1.0); H0 = md.x_field(N)
    G = md.symmetry_group(H, H0, md.chain_permutations(N, True))
    sch = build_schedule(H, H0, N, G, K=N // 2 + 6)
    Hm = pl.matrix(H, N); E0 = ground(Hm)
    led = Ledger(H)
    r = run(Hm, sch, md.ref_minus(N), N, "VITE", dtau=0.1, smax=150, eta=1e-13, eps=0.9, ledger=led)
    return dict(N=N, group_order=len(G), layers=r.k, expected=N // 2,
                growth_steps=[s for s, _ in r.growth], rel_err=abs(r.hist["E"][-1] - E0) / abs(E0),
                ladder_strings=[L.n_strings for L in sch[: N // 2]], converged=r.converged)


def mixed(N):
    H = md.ising_ring(N, -1.0, 1.05, 0.5); H0 = md.x_field(N)
    G = md.symmetry_group(H, H0, md.chain_permutations(N, True))
    sch = build_schedule(H, H0, N, G, K=40)
    Hm = pl.matrix(H, N); E0 = ground(Hm)
    led = Ledger(H)
    r = run(Hm, sch, md.ref_minus(N), N, "VITE", dtau=0.1, smax=100, eta=1e-12, eps=0.9, ledger=led)
    rel = np.abs(np.array(r.hist["E"]) - E0) / abs(E0)
    out = dict(N=N, group_order=len(G))
    for t in (1e-3, 1e-4, 1e-5, 1e-6):
        i = int(np.argmax(rel < t)) if (rel < t).any() else None
        out[f"{t:g}"] = None if i is None else dict(layers=r.hist["k"][i], circuits=r.hist["circuits"][i])
    return out


if __name__ == "__main__":
    res = {"tfim": [], "mixed": []}
    for N in (6, 8, 10, 12):
        res["tfim"].append(tfim(N)); print(res["tfim"][-1], flush=True)
    for N in (8, 12):
        res["mixed"].append(mixed(N)); print(res["mixed"][-1], flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "validation.json"), "w"), indent=1)
