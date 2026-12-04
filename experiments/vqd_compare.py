"""Low-lying excited states: shift-invert dynamic VITE (this work) vs variational quantum deflation
(VQD; Higgott, Wang & Brierley, Quantum 3, 156 (2019)) on the disordered Heisenberg chain, S^z = 0.

Targets: the first three excited levels n = 1, 2, 3 of each realization.

SI protocol (no exact information used): sort the non-resonant bitstrings by their second-order
(PT2) dressed energy; target n uses delta_n = PT2 energy of the (n+1)-th lowest one, so the warm
start is that bitstring. SI reports whichever exact level it converges to.

VQD protocol: state 0 from ground-state dynamic VITE (method VITE, schedule from the lowest PT2
bitstring), then for j = 1, 2, 3 BFGS minimization of
    E(theta) + beta_j sum_{i<j} |<psi_i|psi(theta)>|^2,   beta_j = 2 (delta_j - delta_0) + 2
(from the PT2 estimates, so beta_j exceeds E_j - E_0 without exact information)
on the circuit that SI grew for target j (chosen in hindsight, in favour of VQD), started from its
warm-start bitstring (theta = 0). Converged if Var(H) < 1e-6 at the optimum.

Circuit count (same conventions as hs_compare.py): each objective evaluation costs g(H) + j
(one compute-uncompute circuit per overlap); each gradient 2 N_theta parameter-shift evaluations
of the objective. VQD for level j is charged the cost of states 0..j, since deflation needs them.
Results -> results/vqd_compare.json
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import pauli as pl, models as md
from sidvite.excited import run_excited, sector_basis, pt2_energies
from sidvite.schedule import build_schedule
from sidvite.dynamic import run
from sidvite.circuit import Circuit
from sidvite.cost import Ledger

CFG = dict(eps=0.9, K=150, max_level=4, smax=1000, eta=1e-6, dtau=0.1, kappa=0.1, guard=0.01)


def pt2_ladder(Hm, basis, m=4, max_ratio=0.5):
    Hs = Hm[basis][:, basis].tocsr()
    e2, ratio = pt2_energies(Hs)
    ok = np.where(ratio <= max_ratio)[0]
    order = ok[np.argsort(e2[ok])][:m]
    return [(int(basis[i]), float(e2[i])) for i in order]


def vqd_state(Hm, circ, prev, j, gH, beta):
    """BFGS on E + beta sum |<psi_i|psi>|^2 over the parameters of `circ`."""
    nf = [0]

    def fg(th):
        nf[0] += 1
        p, J = circ.state_and_jacobian(th)
        Hp = Hm @ p
        f = float(p @ Hp)
        g = 2 * (J.T @ Hp)
        for q in prev:
            o = float(q @ p)
            f += beta * o * o
            g += 2 * beta * o * (J.T @ q)
        return f, g

    res = minimize(fg, np.zeros(len(circ.theta)), jac=True, method="BFGS",
                   options={"gtol": 1e-9, "maxiter": 3000})
    p = circ.state(res.x)
    Hp = Hm @ p
    E = float(p @ Hp)
    r = Hp - E * p
    nth = len(circ.theta)
    circuits = (gH + j) * nf[0] * (1 + 2 * nth)
    return p, E, float(r @ r), circuits, nf[0], res.nit


def main(L=10, Ws=(10.0, 6.0), seeds=range(4)):
    path = os.environ.get("SIDVITE_JSON", os.path.join(ROOT, "results", "vqd_compare.json"))
    out = json.load(open(path)) if os.path.exists(path) else []
    done = {(r["W"], r["seed"]) for r in out}
    basis = sector_basis(L)
    for W in Ws:
        for seed in seeds:
            if (W, seed) in done:
                continue
            t0 = time.time()
            H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed))
            Hm = pl.matrix(H, L)
            ev, V = np.linalg.eigh(Hm[basis][:, basis].toarray())
            ladder = pt2_ladder(Hm, basis, 4)
            gH = Ledger(H).gH
            # ---- VQD state 0: ground-state dynamic VITE from the lowest PT2 bitstring
            b0 = ladder[0][0]
            H0 = md.bitstring_field(L, b0)
            perms = md.symmetry_group(H, H0, md.chain_permutations(L, False))
            sch0 = build_schedule(H, H0, L, perms, u1=True, K=CFG["K"], max_level=CFG["max_level"])
            led0 = Ledger(H)
            r0 = run(Hm, sch0, md.ref_bitstring(L, b0), L, "VITE", eps=CFG["eps"], dtau=CFG["dtau"],
                     smax=CFG["smax"], eta=CFG["eta"], ledger=led0, guard=CFG["guard"])
            p0 = r0.circuit.state()
            prev = [p0]
            vqd_cum = float(led0.total)
            lvl = lambda p: int(np.argmax((V.T @ p[basis]) ** 2))
            rec = dict(L=L, W=W, seed=seed, E_exact=ev[:6].tolist(),
                       gs=dict(converged=r0.converged, k=lvl(p0), dE=abs(float(r0.hist["E"][-1]) - ev[0]),
                               circuits=float(led0.total)),
                       targets=[])
            for n in (1, 2, 3):
                b, d = ladder[n]
                # ---- SI
                o = run_excited(H, L, d, eps=CFG["eps"], K=CFG["K"], max_level=CFG["max_level"], smax=CFG["smax"],
                                eta=CFG["eta"], dtau=CFG["dtau"], kappa=CFG["kappa"], guard=CFG["guard"])
                psi = o.result.circuit.state()
                k_si = lvl(psi)
                E_si = float(o.result.hist["E"][-1])
                # ---- VQD on the SI circuit (hindsight)
                c = Circuit(md.ref_bitstring(L, o.b), L)
                for layer in o.schedule[: o.result.k]:
                    c.append(layer)
                beta = 2 * (d - ladder[0][1]) + 2
                p, E, var, circ_v, nfev, nit = vqd_state(Hm, c, prev, n, gH, beta)
                vqd_cum += circ_v
                prev.append(p)
                k_v = lvl(p)
                rec["targets"].append(dict(
                    n=n, delta=d, b=b,
                    si=dict(converged=o.result.converged, k=k_si, E=E_si, dE=abs(E_si - ev[k_si]),
                            F=float(((V.T @ psi[basis]) ** 2)[k_si]), circuits=float(o.ledger.total),
                            layers=o.result.k, steps=o.result.steps),
                    vqd=dict(converged=var < CFG["eta"], var=var, k=k_v, E=E, dE=abs(E - ev[k_v]),
                             F=float(((V.T @ p[basis]) ** 2)[k_v]), circuits=circ_v, circuits_cum=vqd_cum,
                             nfev=nfev, nit=nit, ntheta=len(c.theta), beta=beta)))
                print(W, seed, n, "SI k=%d conv=%s circ=%.2e | VQD k=%d var=%.1e circ=%.2e cum=%.2e" %
                      (k_si, o.result.converged, o.ledger.total, k_v, var, circ_v, vqd_cum), flush=True)
            rec["wall"] = time.time() - t0
            out.append(rec)
            json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
