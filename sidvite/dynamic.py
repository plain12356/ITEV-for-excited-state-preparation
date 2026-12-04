"""Algorithm 1 of the dynamic-VITE paper (pool-free, residual-triggered growth), generalised to
three flows that share the schedule, trigger and ledger:

    method="VITE"  imaginary time on H            (the paper's dynamic VITE)
    method="SI"    shift-invert flow, target closest eigenstate to delta on side s (this work)
    method="FOLD"  imaginary time on F = (H - delta)^2   (folded-spectrum baseline)

    theta <- (), k <- 1
    for s = 0, 1, ..., s_max:
        estimate quantities, compute rho
        while rho > eps and k <= K:  append exp(-i theta_k G_k) at theta_k = 0; k += 1; update rho
                                     [optional guard g: stop appending this step once an appended
                                      layer lowers rho by less than g * rho]
        step  h <- dtau (SI: min(dtau, kappa / Lambda), Lambda = |c| + ||psi_dot||, the inverse-free
              stiffness of H_eff); halve h, at most 8 times, while the monotone quantity would rise:
              <H> (VITE), <F> (FOLD), s <H_d>/<H_d^2> (SI, harmonic Rayleigh quotient);
              if all 8 trials fail, reject the step (theta unchanged), append the next layer at the next
              step, and stop as stalled once the schedule is exhausted
        theta <- theta + h theta_dot
        stop if Var(H) < eta

Circuits are counted with Table II of the paper (extended to SI and FOLD, see cost.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np

from .circuit import Circuit
from .flows import vite, shift_invert
from .cost import Ledger

# Number of steps rejected because all backtracking trials failed (per process; read before/after a job).
REJECTS = 0


@dataclass
class Result:
    hist: dict
    circuit: Circuit
    converged: bool
    steps: int
    k: int
    wall: float
    growth: list = field(default_factory=list)   # (step, k) for every appended layer
    s: int = 0
    stalled: bool = False


def _solve(method, cache, delta, s, noise=None, M_stale=None):
    psi, J, Hpsi, HJ = cache[:4]
    if method == "VITE":
        return vite(psi, J, Hpsi, noise=noise)
    if method == "FOLD":
        return vite(psi, J, Hpsi, cache[4], noise=noise)
    return shift_invert(psi, J, Hpsi, HJ, delta, s, noise=noise, M_stale=M_stale)


def _measure(method, circ, H, delta):
    psi, J = circ.state_and_jacobian()
    Hpsi = H @ psi
    HJ = H @ J if (method == "SI" and J.shape[1]) else J
    cache = [psi, J, Hpsi, HJ]
    if method == "FOLD":
        dpsi = Hpsi - delta * psi
        cache.append(H @ dpsi - delta * dpsi)
    return cache


def _grow_cache(method, cache, circ, H):
    """A layer appended at theta = 0 at the end leaves phi and all earlier tangent vectors
    unchanged; only the new column K_k phi is needed."""
    col = circ.gates[-1].applyK(cache[0])
    cache[1] = np.column_stack([cache[1], col])
    if method == "SI":
        cache[3] = np.column_stack([cache[3], H @ col])
    return cache


def _monitor(method, circ, H, delta, theta, s=1, noise=None):
    p = circ.state(theta)
    Hp = H @ p
    if method == "VITE":
        E = float(p @ Hp)
        return E if noise is None else float(noise(E, noise.n1))
    d = Hp - delta * p
    if method == "SI":
        e, q = float(p @ d), float(d @ d)
        if noise is not None:
            e, q = float(noise(e, noise.n1)), max(float(noise(q, noise.n2)), 1e-12)
        return s * e / q                               # harmonic Rayleigh quotient
    F = float(d @ d)
    return F if noise is None else float(noise(F, noise.n2))


def run(H, schedule, psi0, n: int, method: str = "VITE", delta: float = 0.0, s: int = 1,
        eps: float = 0.9, dtau: float = 0.1, smax: int = 150, eta: float = 1e-12,
        kappa: float = 0.1, max_halvings: int = 8, ledger: Ledger | None = None,
        guard: float | None = None, stall: tuple | None = None, noise=None,
        circuit: Circuit | None = None, k_start: int = 0, E_exact: float | None = None,
        verbose: bool = False, adapt: bool = False, dtau_max: float = 10.0, kappa_max: float = 10.0,
        metric_lag: int | None = None) -> Result:
    """adapt (SI): adaptive step. The stiffness multiplier kappa doubles after a step accepted without
    backtracking (up to kappa_max) and is reset to the accepted value otherwise; the cap is dtau_max.
    The linear update equals the Gauss-Newton step of the HS cost for any step size, so large steps
    are allowed, and backtracking on s f keeps the descent monotone.
    metric_lag (SI): re-measure the full H_d^2-weighted metric only every metric_lag steps, and after
    any step whose first trial was rejected; in between reuse it (lagged preconditioning). The growth
    trigger is evaluated only on refresh steps, where rho is exact. The direction is a descent
    direction for s f while the Schur complement M - m m^T / q of the reused matrix is positive
    definite; backtracking keeps s f monotone in any case."""
    circ = circuit if circuit is not None else Circuit(psi0, n)
    k = k_start if circuit is not None else 0
    K = len(schedule)
    hist = {key: [] for key in ("E", "var", "rho", "k", "h", "circuits", "tau", "obj", "refresh")}
    growth = []
    tau = 0.0
    t0 = time.time()
    converged = False
    step = 0
    kap = kappa
    M_stale, last_refresh, force = None, -10 ** 9, False
    force_grow = False   # set when a step was rejected: the circuit cannot descend, so grow it
    lagged = method == "SI" and metric_lag is not None and metric_lag > 1
    for step in range(smax + 1):
        cache = _measure(method, circ, H, delta)
        refresh = (not lagged) or force or (step - last_refresh >= metric_lag) or M_stale is None
        st = _solve(method, cache, delta, s, noise, None if refresh else M_stale)
        if refresh:
            last_refresh = step
        if ledger:
            ledger.step(method, circ, metric=refresh)
        # ---- residual-triggered growth (Algorithm 1, lines 4-6)
        # with a lagged metric rho is only trustworthy on refresh steps, so growth waits for them
        while (st.rho > eps or force_grow) and k < K and (refresh or not lagged):
            force_grow = False
            rho_before = st.rho
            circ.append(schedule[k])
            k += 1
            growth.append((step, k))
            if ledger:
                ledger.append(method, circ)
            cache = _grow_cache(method, cache, circ, H)
            st = _solve(method, cache, delta, s, noise, st.Md if lagged else None)
            # burst guard (optional; None = paper's Algorithm 1): a layer that does not lower rho at
            # the current point is kept, but further appends wait for the next step, when the state
            # has moved and zero-angle layers acquire new tangent directions.
            if guard is not None and rho_before - st.rho < guard * rho_before:
                break
        if lagged:
            M_stale = st.Md
        for key, v in (("E", st.E), ("var", st.var), ("rho", st.rho), ("k", k), ("tau", tau),
                       ("obj", st.obj), ("circuits", ledger.total if ledger else 0), ("refresh", refresh)):
            hist[key].append(v)
        if verbose and step % 25 == 0:
            msg = f"s={step:4d} k={k:3d} E={st.E:+.10f} var={st.var:.2e} rho={st.rho:.3f}"
            if E_exact is not None:
                msg += f" relerr={abs(st.E - E_exact) / abs(E_exact):.2e}"
            print(msg, flush=True)
        if st.var < eta:
            converged = True
            hist["h"].append(0.0)
            break
        if step == smax:
            hist["h"].append(0.0)
            break
        if stall is not None and step >= stall[0]:   # optional exit: Var(H) fell < stall[1] decades
            v0, v1 = hist["var"][step - stall[0]], st.var    # over the last stall[0] steps
            if np.log10(max(v0, 1e-300)) - np.log10(max(v1, 1e-300)) < stall[1]:
                hist["h"].append(0.0)
                return Result(hist, circ, False, step, k, time.time() - t0, growth, s, stalled=True)
        # ---- Euler step with step control (lines 7-8)
        td = st.theta_dot
        h = dtau
        if method == "SI" and st.lam > 0:     # rescale to the stiffness of H_eff (inverse-free)
            h = min(dtau_max, kap / st.lam) if adapt else min(dtau, kappa / st.lam)
        halved = 0
        accepted = False
        for _ in range(max_halvings):         # halve while the monotone quantity would rise
            trial = _monitor(method, circ, H, delta, circ.theta + h * td, s, noise)
            if ledger:
                ledger.trial(method)
            if trial <= st.obj:
                accepted = True
                break
            h *= 0.5
            halved += 1
        force = lagged and halved > 0          # a rejected trial: re-measure the metric next step
        if adapt and method == "SI":
            kap = min(kap * 2, kappa_max) if halved == 0 else max(kap * 0.5 ** halved, 1e-3)
        if not accepted:
            # every trial would raise the monotone quantity: reject the step (theta unchanged), so that
            # accepted steps are monotone. Treat it as a stalled circuit: append the next layer at the
            # next step, or stop as stalled once the schedule is exhausted.
            global REJECTS
            REJECTS += 1
            hist["h"].append(0.0)
            if k >= K:
                return Result(hist, circ, False, step, k, time.time() - t0, growth, s, stalled=True)
            force_grow = True
            continue
        circ.theta = circ.theta + h * td
        tau += h
        hist["h"].append(h)
    return Result(hist, circ, converged, step, k, time.time() - t0, growth, s)
