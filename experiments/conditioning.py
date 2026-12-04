"""Condition numbers of the exact shift-invert and folded flows at a mid-spectrum target.

Linearised about the target eigenstate t (epsilon_n = E_n - delta, s the side of t):
  SI   : rates  s(1/eps_n - 1/eps_t)   (all positive)  -> kappa_SI = max/min
  FOLD : rates  eps_n^2 - eps_t^2      (all positive)  -> kappa_F  = max/min
With explicit steps limited by the fastest rate, the number of steps scales as kappa ln(1/eta).
kappa_SI contains no bandwidth; kappa_F ~ (B/Delta)^2 grows with the Hilbert-space dimension.
Results -> results/conditioning.json
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import pauli as pl, models as md
from sidvite.excited import sector_basis


def kappas(ev, delta=0.0):
    eps = ev - delta
    t = int(np.argmin(np.abs(eps)))
    s = 1 if eps[t] < 0 else -1
    others = np.delete(eps, t)
    r_si = s * (1 / others - 1 / eps[t])
    r_f = others ** 2 - eps[t] ** 2
    return float(r_si.max() / r_si.min()), float(r_f.max() / r_f.min())


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [8, 10, 12, 14]
    path = os.path.join(ROOT, "results", "conditioning.json")
    out = json.load(open(path)) if os.path.exists(path) else []
    done = {(r["L"], r["W"], r["seed"]) for r in out}
    for L in sizes:
        basis = sector_basis(L)
        nseed = 20 if L <= 14 else 4
        for W in (2.0, 4.0, 6.0, 10.0):
            for seed in range(nseed):
                if (L, W, seed) in done:
                    continue
                H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed))
                Hs = pl.matrix(H, L)[basis][:, basis].toarray()
                ev = np.linalg.eigvalsh(Hs)
                ksi, kf = kappas(ev)
                out.append(dict(L=L, W=W, seed=seed, dim=len(basis), kappa_SI=ksi, kappa_F=kf,
                                bandwidth=float(ev[-1] - ev[0])))
            json.dump(out, open(path, "w"))
            sub = [r for r in out if r["L"] == L and r["W"] == W]
            print(L, W, "median kappa_SI %.2e  kappa_F %.2e" % (np.median([r["kappa_SI"] for r in sub]),
                                                              np.median([r["kappa_F"] for r in sub])), flush=True)
