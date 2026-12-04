"""Finite-shot robustness: SI vs FOLD dynamic VITE with Gaussian shot noise on every estimated
entry (std ||O||_1/sqrt(shots)); the stopping test uses the exact variance (oracle), so the
reported quantities are the true final variance and fidelity. Results -> results/shot_noise.json"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import pauli as pl, models as md
from sidvite.excited import run_excited, sector_basis, warm_start
from sidvite.schedule import build_schedule
from sidvite.dynamic import run
from sidvite.flows import ShotNoise

L, SMAX = 12, 400
CASES = [(10.0, 1), (10.0, 2), (8.0, 1)]
SHOTS = [None, 1e14, 1e12, 1e10, 1e8, 1e6, 1e4]


def norm1(op):
    return float(sum(abs(v) for k, v in op.items() if k != (0, 0)))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--boost", type=float, default=1.0)
    ap.add_argument("--cases", default=None, help="e.g. 10:1,8:1")
    ap.add_argument("--shots", default=None, help="e.g. 1e8,1e10,1e12")
    ap.add_argument("--methods", default="SI,FOLD")
    ap.add_argument("--out", default="shot_noise.json")
    ap.add_argument("--noise_seed", type=int, default=0, help="0: RNG seeded with the realization seed (original runs); k>0: seed 1000*k + realization seed")
    a = ap.parse_args()
    if a.cases:
        CASES = [(float(c.split(":")[0]), int(c.split(":")[1])) for c in a.cases.split(",")]
    if a.shots:
        SHOTS = [None if x == "none" else float(x) for x in a.shots.split(",")]
    path = os.path.join(ROOT, "results", a.out)
    out = json.load(open(path)) if os.path.exists(path) else []
    done = {(r["W"], r["seed"], r["method"], r["shots"], r.get("boost", 1.0), r.get("noise_seed", 0)) for r in out}
    basis = sector_basis(L)
    for W, seed in CASES:
        H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed))
        Hm = pl.matrix(H, L)
        ev, V = np.linalg.eigh(Hm[basis][:, basis].toarray())
        H2 = pl.product(H, H)
        n1, n2, n4 = norm1(H), norm1(H2), norm1(pl.product(H2, H2))
        for method in a.methods.split(","):
            for shots in SHOTS:
                if (W, seed, method, shots, a.boost, a.noise_seed) in done:
                    continue
                nz = None if shots is None else ShotNoise(shots, n1, n2, n4, seed=seed if a.noise_seed == 0 else 1000 * a.noise_seed + seed, boost=a.boost)
                if method == "SI":
                    o = run_excited(H, L, 0.0, eps=0.9, K=150, smax=SMAX, eta=1e-6, guard=0.01, noise=nz)
                    r = o.result
                else:
                    b, _ = warm_start(Hm, basis, 0.0)
                    sch = build_schedule(H, md.bitstring_field(L, b), L, None, u1=True, K=150, max_level=4)
                    r = run(Hm, sch, md.ref_bitstring(L, b), L, "FOLD", delta=0.0, eps=0.9, dtau=0.1,
                            smax=SMAX, eta=1e-6, guard=0.01, noise=nz)
                psi = r.circuit.state()[basis]
                ov = (V.T @ psi) ** 2
                rec = dict(W=W, seed=seed, method=method, shots=shots, boost=a.boost, noise_seed=a.noise_seed, converged=r.converged, steps=r.steps,
                           layers=r.k, var=float(r.hist["var"][-1]), F=float(ov.max()),
                           var_trace=[float(v) for v in r.hist["var"][::10]], norms=[n1, n2, n4])
                out.append(rec)
                json.dump(out, open(path, "w"))
                print(W, seed, method, shots, a.boost, "conv", r.converged, "steps", r.steps, "layers", r.k,
                      "var %.1e F %.5f" % (rec["var"], rec["F"]), flush=True)
