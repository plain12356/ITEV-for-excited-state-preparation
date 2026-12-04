"""Deflation deep into the spectrum: VQD chain from the ground state up to the level closest to
delta = 0, versus a single shift-invert dynamic VITE run at delta = 0 (L = 8, S^z = 0, D = 70).

SI: run_excited at delta = 0 (as in the main benchmark); its layer count d is recorded.
VQD: states j = 0, 1, ..., j_max, where j_max is the index of the level closest to 0 (from ED, used
only to decide when to stop). State j is optimized on the first d schedule layers built from the
j-th lowest bitstring in PT2 energy (its warm start), with penalty beta_j = 2 (e2_j - e2_0) + 2
on overlaps with all VQD states i < j. Same BFGS and circuit counting as vqd_compare.py.
Reported: the exact level of every VQD state, whether the chain reproduces levels 0..j without gaps
or duplicates, the cumulative circuits, and the level/energy error of the last state.
Results -> results/vqd_deep.json
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import pauli as pl, models as md
from sidvite.excited import run_excited, sector_basis, pt2_energies
from sidvite.schedule import build_schedule
from sidvite.circuit import Circuit
from sidvite.cost import Ledger
from vqd_compare import vqd_state, CFG


def main(L=8, cases=((8.0, 0), (8.0, 1), (8.0, 2), (10.0, 0), (10.0, 1), (10.0, 2))):
    path = os.environ.get("SIDVITE_JSON", os.path.join(ROOT, "results", "vqd_deep.json"))
    out = json.load(open(path)) if os.path.exists(path) else []
    done = {(r["W"], r["seed"]) for r in out}
    basis = sector_basis(L)
    for W, seed in cases:
        if (W, seed) in done:
            continue
        t0 = time.time()
        H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed))
        Hm = pl.matrix(H, L)
        ev, V = np.linalg.eigh(Hm[basis][:, basis].toarray())
        lvl = lambda p: int(np.argmax((V.T @ p[basis]) ** 2))
        jmax = int(np.argmin(np.abs(ev)))
        gH = Ledger(H).gH
        o = run_excited(H, L, 0.0, eps=CFG["eps"], K=CFG["K"], max_level=CFG["max_level"], smax=CFG["smax"],
                        eta=CFG["eta"], dtau=CFG["dtau"], kappa=CFG["kappa"], guard=CFG["guard"])
        psi = o.result.circuit.state()
        k_si = lvl(psi)
        d = o.result.k
        e2, _ = pt2_energies(Hm[basis][:, basis].tocsr())
        order = np.argsort(e2)
        prev, levels, cum, chain = [], [], 0.0, []
        for j in range(jmax + 1):
            b = int(basis[order[j]])
            H0 = md.bitstring_field(L, b)
            perms = md.symmetry_group(H, H0, md.chain_permutations(L, False))
            sch = build_schedule(H, H0, L, perms, u1=True, K=CFG["K"], max_level=CFG["max_level"])
            c = Circuit(md.ref_bitstring(L, b), L)
            for layer in sch[:d]:
                c.append(layer)
            beta = 2 * (e2[order[j]] - e2[order[0]]) + 2
            p, E, var, circ_v, nfev, nit = vqd_state(Hm, c, prev, j, gH, beta)
            cum += circ_v
            prev.append(p)
            k = lvl(p)
            levels.append(k)
            chain.append(dict(j=j, k=k, E=E, var=var, dE=abs(E - ev[k]), circuits=circ_v, cum=cum, nit=nit))
        ok_upto = next((j for j in range(len(levels)) if sorted(levels[: j + 1]) != list(range(j + 1))), len(levels))
        last = chain[-1]
        rec = dict(L=L, W=W, seed=seed, D=len(ev), jmax=jmax, layers=d,
                   si=dict(converged=o.result.converged, k=k_si, dE=abs(float(o.result.hist["E"][-1]) - ev[k_si]),
                           circuits=float(o.ledger.total), levels_from_target=abs(k_si - jmax)),
                   vqd=dict(levels=levels, correct_prefix=ok_upto, last_k=last["k"], last_dE=last["dE"],
                            last_var=last["var"], circuits=cum, distinct=len(set(levels)),
                            max_var=max(x["var"] for x in chain)),
                   chain=chain, wall=time.time() - t0)
        out.append(rec)
        json.dump(out, open(path, "w"), indent=1)
        print(W, seed, "jmax", jmax, "| SI k=%d circ=%.2e | VQD levels ok up to j=%d, last k=%d var=%.1e, distinct %d/%d, circ=%.2e, %.0fs" %
              (k_si, o.ledger.total, ok_upto - 1, last["k"], last["var"], len(set(levels)), len(levels), cum, time.time() - t0),
              flush=True)


if __name__ == "__main__":
    main()
