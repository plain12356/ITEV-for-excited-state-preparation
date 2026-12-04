"""Excited states with dynamic VITE: the shift-invert (SI) pipeline.

1. Warm start |b>: the non-resonant bitstring in the S^z sector whose second-order dressed energy
   E^(2)_b is closest to delta (O(nnz H) classically; l-bit picture of strongly disordered chains).
2. Parent operator H0 = -sum_j z_j Z_j (|b> is its ground state) -> commutator schedule with U(1)
   classes and the symmetry group of (H, H0), exactly as in the dynamic-VITE paper.
3. Two-sign probe: run the SI flow for `probe` steps with s = +1 and s = -1 and keep the sign with
   the lower Var(H) (the wrong sign suppresses the warm start's dominant near-delta component).
4. Continue Algorithm 1 with the chosen sign until Var(H) < eta or s_max.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp

from . import pauli as pl, models as md
from .schedule import build_schedule
from .dynamic import run, Result
from .circuit import Circuit
from .cost import Ledger


def sector_basis(n: int, n_down: int | None = None) -> np.ndarray:
    n_down = n // 2 if n_down is None else n_down
    return np.array([b for b in range(2 ** n) if bin(b).count("1") == n_down], dtype=np.int64)


def pt2_energies(Hs: sp.csr_matrix):
    """Second-order dressed energies of each basis state and the largest resonance ratio."""
    d = np.asarray(Hs.diagonal()).ravel()
    C = Hs.tocoo()
    off = C.row != C.col
    r, c, v = C.row[off], C.col[off], C.data[off]
    den = d[c] - d[r]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    e2 = d.copy()
    np.add.at(e2, c, v ** 2 / den)
    ratio = np.zeros_like(d)
    np.maximum.at(ratio, c, np.abs(v / den))
    return e2, ratio


def warm_start(Hm: sp.csr_matrix, basis: np.ndarray, delta: float, max_ratio: float = 0.5, rank: int = 0):
    """Non-resonant basis state whose PT2 energy is the (rank+1)-th closest to delta."""
    Hs = Hm[basis][:, basis].tocsr()
    e2, ratio = pt2_energies(Hs)
    order = np.argsort(np.abs(e2 - delta) + 1e3 * (ratio > max_ratio))
    i = int(order[rank])
    return int(basis[i]), float(e2[i])


def pair_warm_start(Hm: sp.csr_matrix, basis: np.ndarray, delta: float, max_ratio: float = 0.5):
    """Warm start that also admits resonant pairs (supplementary Sec. S10).
    Candidates: (i) non-resonant basis states with their PT2 energies, as in warm_start;
    (ii) each resonant basis state a and its strongest partner p, resolved exactly in their 2x2 block
    (diagonal: PT2 energies without the mutual a-p term; off-diagonal: H_ap), provided neither is
    resonant with any third state. The candidate whose estimated energy is closest to delta is chosen.
    Returns (b_sched, psi0_sector, e_est, info): b_sched is the dominant basis state (used for the
    schedule field H0), psi0_sector the warm start in sector coordinates."""
    Hs = Hm[basis][:, basis].tocsr()
    d = np.asarray(Hs.diagonal()).ravel().real
    C = Hs.tocoo()
    off = C.row != C.col
    r, c, v = C.row[off], C.col[off], C.data[off].real
    den = d[c] - d[r]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    e2 = d.copy()
    np.add.at(e2, c, v ** 2 / den)
    rr = np.abs(v / den)
    ratio = np.zeros_like(d)
    np.maximum.at(ratio, c, rr)
    cands = [(abs(e2[i] - delta), ("bit", int(i), None, float(e2[i]), None)) for i in np.where(ratio <= max_ratio)[0]]
    partner = {}
    for idx in np.lexsort((-rr, c)):
        partner.setdefault(int(c[idx]), (int(r[idx]), float(v[idx])))
    seen = set()
    for a in np.where(ratio > max_ratio)[0]:
        a = int(a)
        p, hap = partner[a]
        if (min(a, p), max(a, p)) in seen:
            continue
        seen.add((min(a, p), max(a, p)))
        third = [rr[(c == x) & (r != y)] for x, y in ((a, p), (p, a))]
        if any(t.size and t.max() > max_ratio for t in third):
            continue
        ea = e2[a] - hap ** 2 / (d[a] - d[p])
        ep = e2[p] - hap ** 2 / (d[p] - d[a])
        w, U = np.linalg.eigh(np.array([[ea, hap], [hap, ep]]))
        for k in range(2):
            cands.append((abs(w[k] - delta), ("pair", a, p, float(w[k]), U[:, k])))
    cands.sort(key=lambda x: x[0])
    kind, a, p, e, u = cands[0][1]
    vec = np.zeros(len(basis))
    if kind == "bit":
        vec[a] = 1.0
        b_sched = int(basis[a])
    else:
        vec[a], vec[p] = u
        b_sched = int(basis[a] if abs(u[0]) >= abs(u[1]) else basis[p])
    info = dict(kind=kind, a=int(basis[a]), p=None if p is None else int(basis[p]),
                u=None if u is None else [float(x) for x in u], e_est=e)
    return b_sched, vec, e, info


@dataclass
class SIOutput:
    result: Result
    ledger: Ledger
    b: int
    e2: float
    s: int
    probe_var: dict
    schedule: list


def run_excited(H: dict, n: int, delta: float, eps: float = 0.9, K: int = 120, max_level: int = 4,
                probe: int = 25, smax: int = 1000, eta: float = 1e-6, dtau: float = 0.1,
                kappa: float = 0.1, periodic: bool = False, verbose: bool = False,
                guard: float | None = None, noise=None, rank: int = 0, basis=None, u1: bool = True,
                warm: str = "bit", **accel) -> SIOutput:
    """rank: use the (rank+1)-th warm-start candidate (multi-start). basis/u1: the basis states
    searched for the warm start (default S^z = 0 sector) and whether the schedule uses U(1) classes."""
    Hm = pl.matrix(H, n)
    basis = sector_basis(n) if basis is None else basis
    warm_info = None
    if warm == "pair":
        b, vec, e2, warm_info = pair_warm_start(Hm, basis, delta)
    else:
        b, e2 = warm_start(Hm, basis, delta, rank=rank)
    H0 = md.bitstring_field(n, b)
    perms = md.symmetry_group(H, H0, md.chain_permutations(n, periodic))
    sched = build_schedule(H, H0, n, perms, u1=u1, K=K, max_level=max_level, verbose=verbose)
    psi0 = md.ref_bitstring(n, b)
    if warm_info is not None and warm_info["kind"] == "pair":
        psi0 = np.zeros(2 ** n)
        psi0[basis] = vec
    trials = {}
    for s in (1, -1):
        led = Ledger(H)
        r = run(Hm, sched, psi0, n, "SI", delta=delta, s=s, eps=eps, dtau=dtau, smax=probe,
                eta=eta, kappa=kappa, ledger=led, guard=guard, noise=noise, **accel)
        trials[s] = (r.hist["var"][-1], r, led)
    s_best = min(trials, key=lambda k: trials[k][0])
    _, r0, led = trials[s_best]
    other = trials[-s_best][2]
    led.by["probe"] = other.total          # the discarded probe is paid for too
    if not r0.converged:
        r = run(Hm, sched, psi0, n, "SI", delta=delta, s=s_best, eps=eps, dtau=dtau,
                smax=smax - probe, eta=eta, kappa=kappa, ledger=led, circuit=r0.circuit,
                k_start=r0.k, verbose=verbose, guard=guard, noise=noise, **accel)
        r.hist["tau"] = [t + r0.hist["tau"][-1] for t in r.hist["tau"]]
        for key in r.hist:                  # stitch the histories
            r.hist[key] = r0.hist[key][:-1] + r.hist[key]
        r.growth = r0.growth + [(st + r0.steps, k) for st, k in r.growth]
        r.steps += r0.steps
    else:
        r = r0
    out = SIOutput(r, led, b, e2, s_best, {s: trials[s][0] for s in trials}, sched)
    out.warm_info = warm_info
    return out


@dataclass
class HybridOutput:
    result: Result
    ledger: Ledger
    b: int
    s: int
    switch_step: int | None       # None: the folded phase converged on its own
    fold_steps: int
    schedule: list


def _stitch(h0: dict, h1: dict) -> dict:
    out = {}
    for key in h1:
        a, b = h0.get(key, []), h1[key]
        if key == "tau":
            b = [t + (a[-1] if a else 0.0) for t in b]
        out[key] = a[:-1] + b if a else b
    return out


def run_hybrid(H: dict, n: int, delta: float, eps: float = 0.9, K: int = 150, max_level: int = 4,
               probe: int = 25, smax: int = 1000, eta: float = 1e-6, dtau: float = 0.1,
               kappa: float = 0.1, guard: float | None = 0.01, stall=(40, 0.1),
               periodic: bool = False) -> HybridOutput:
    """Fold-then-invert. Phase 1: folded-spectrum dynamic VITE (cheap metric) until Var(H) stalls
    (decrease < stall[1] decades over stall[0] steps). Phase 2: two-sign probe, then the
    shift-invert flow on the same circuit and schedule pointer until Var(H) < eta. Every circuit
    of both phases and both probes is charged to one ledger."""
    Hm = pl.matrix(H, n)
    basis = sector_basis(n)
    b, _ = warm_start(Hm, basis, delta)
    H0 = md.bitstring_field(n, b)
    perms = md.symmetry_group(H, H0, md.chain_permutations(n, periodic))
    sched = build_schedule(H, H0, n, perms, u1=True, K=K, max_level=max_level)
    led = Ledger(H, with_h4=True)
    rf = run(Hm, sched, md.ref_bitstring(n, b), n, "FOLD", delta=delta, eps=eps, dtau=dtau,
             smax=smax, eta=eta, ledger=led, guard=guard, stall=stall)
    if rf.converged or not rf.stalled:
        return HybridOutput(rf, led, b, 0, None, rf.steps, sched)
    left = smax - rf.steps
    trials = {}
    for sg in (1, -1):
        lp = Ledger.__new__(Ledger)
        lp.gH, lp.gH2, lp.gH4 = led.gH, led.gH2, led.gH4
        lp.by = {"energies": 0, "force": 0, "metric": 0, "trials": 0}
        r = run(Hm, sched, None, n, "SI", delta=delta, s=sg, eps=eps, dtau=dtau, smax=min(probe, left),
                eta=eta, kappa=kappa, ledger=lp, guard=guard, circuit=rf.circuit.copy(), k_start=rf.k)
        trials[sg] = (r.hist["var"][-1], r, lp)
    s_best = min(trials, key=lambda q: trials[q][0])
    led.by["probe"] = led.by.get("probe", 0) + sum(t[2].total for t in trials.values())
    _, rp, _ = trials[s_best]
    if rp.converged or rp.steps >= left:
        r = rp
    else:
        r = run(Hm, sched, None, n, "SI", delta=delta, s=s_best, eps=eps, dtau=dtau,
                smax=left - rp.steps, eta=eta, kappa=kappa, ledger=led, guard=guard,
                circuit=rp.circuit, k_start=rp.k)
        r.hist = _stitch(rp.hist, r.hist)
        r.growth = rp.growth + [(st + rp.steps, k) for st, k in r.growth]
        r.steps += rp.steps
    hist = _stitch(rf.hist, r.hist)
    r.growth = rf.growth + [(st + rf.steps, k) for st, k in r.growth]
    r.steps += rf.steps
    r.hist = hist
    return HybridOutput(r, led, b, s_best, rf.steps, rf.steps, sched)
