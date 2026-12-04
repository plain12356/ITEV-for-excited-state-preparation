"""Linear McLachlan update (this work) vs the per-step nonlinear Hilbert-Schmidt minimisation of
Millar et al. (PRR 8, L022042, Eq. 6), on the same circuits.

For each realisation we run SI dynamic VITE, then give the HS method the *final* circuit SI grew
(chosen in hindsight, in favour of HS), the same warm start and sign, and per-step BFGS on
    D^2(theta', a) = || a H_d phi(theta') - (H_d - s dtau) phi(theta) ||^2   (a eliminated exactly)
with their step rule dtau = max(1e-3, kappa |E - delta|). Circuit count (same ledger conventions):
objective evaluation = <a|a> and the cross term (Hadamard tests between two parameter points,
controlled full-ansatz unitaries), each g(H^2) settings; gradient = 2 N_theta parameter-shift
evaluations; once per step <b|b> = g(H^2) and E = g(H).
Results -> results/hs_compare.json
"""
import json, os, sys, time
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import pauli as pl, models as md
from sidvite.excited import run_excited
from sidvite.circuit import Circuit


def hs_run(Hm, sched, psi0, n, k, delta, s, gH, gH2, smax=1000, eta=1e-6, kappa=0.1):
    c = Circuit(psi0, n)
    for L in sched[:k]:
        c.append(L)
    nf = ng = 0
    circuits = 0
    t0 = time.time()
    for step in range(smax + 1):
        psi = c.state()
        Hp = Hm @ psi
        E = float(psi @ Hp)
        r = Hp - E * psi
        var = float(r @ r)
        circuits += gH + gH2
        if var < eta:
            return dict(converged=True, steps=step, var=var, nfev=nf, njev=ng, circuits=circuits,
                        wall=time.time() - t0, psi=psi)
        dt = max(1e-3, kappa * abs(E - delta))
        b = (Hp - delta * psi) - s * dt * psi
        bb = float(b @ b)

        def fg(th):
            p, J = c.state_and_jacobian(th)
            u = Hm @ p - delta * p
            Hu = Hm @ J - delta * J
            ub, uu = float(u @ b), float(u @ u)
            f = (bb - ub * ub / uu) / dt ** 2
            g = -(2 * ub * (Hu.T @ b) / uu - 2 * ub ** 2 * (Hu.T @ u) / uu ** 2) / dt ** 2
            return f, g

        res = minimize(fg, c.theta.copy(), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 200})
        nf += res.nfev
        ng += res.njev
        circuits += 2 * gH2 * (res.nfev + 2 * k * res.njev)
        c.theta = res.x
    return dict(converged=False, steps=smax, var=var, nfev=nf, njev=ng, circuits=circuits,
                wall=time.time() - t0, psi=c.state())


if __name__ == "__main__":
    L = 8
    path = os.environ.get("SIDVITE_JSON", os.path.join(ROOT, "results", "hs_compare.json"))
    out = json.load(open(path)) if os.path.exists(path) else []
    done = {(r["W"], r["seed"]) for r in out}
    from sidvite.cost import Ledger
    _cases = [(float(c.split(":")[0]), int(c.split(":")[1])) for c in os.environ["SIDVITE_CASES"].split(",")] if os.environ.get("SIDVITE_CASES") else [(W, s) for W in (10.0, 6.0) for s in range(6)]
    for W, seed in _cases:
        if True:
            if (W, seed) in done:
                continue
            H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed))
            Hm = pl.matrix(H, L)
            o = run_excited(H, L, 0.0, eps=0.9, K=150, smax=1000, eta=1e-6, guard=0.01)
            r = o.result
            led = Ledger(H)
            hs = hs_run(Hm, o.schedule, md.ref_bitstring(L, o.b), L, r.k, 0.0, o.s, led.gH, led.gH2)
            same = float(abs(r.circuit.state() @ hs["psi"]) ** 2)
            rec = dict(L=L, W=W, seed=seed, layers=r.k,
                       si_conv=r.converged, si_steps=r.steps, si_circuits=float(o.ledger.total), si_wall=r.wall,
                       hs_conv=hs["converged"], hs_steps=hs["steps"], hs_var=hs["var"], hs_nfev=hs["nfev"],
                       hs_njev=hs["njev"], hs_circuits=float(hs["circuits"]), hs_wall=hs["wall"],
                       overlap_final_states=same)
            out.append(rec)
            json.dump(out, open(path, "w"), indent=1)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
