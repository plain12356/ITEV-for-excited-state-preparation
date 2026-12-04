"""Numerical validation of every theoretical statement in Sec. II of the paper.

A. Random-circuit checks (L = 8 and 10 disordered Heisenberg; random schedules, depths, angles,
   delta and sign):
   A1 Prop 1  with no parameters the solver gives R = R0 = Var/<H_d^2> (rho = 1);  R* <= R0
   A2 Prop 2  |c* - s<H_eff>| <= sqrt(R* <H_eff^2>)
   A3 Prop 3  d(sf)/dtau = -(2/q)(1 - rho) R0  (finite differences along the update)
   A4 Prop 3  rho non-increasing when layers are appended at zero angle
   A5 Prop 3  s f >= min_n s/(E_n - delta) for random states; equality at the target
   A6 Step rule: at eigenstates kappa/Lambda = kappa |E - delta|
B. Gauss-Newton: (i) the GN iterate of the HS problem equals dtau (theta_dot*, -c*) for every dtau;
   (ii) D^2/dtau^2 -> R* with O(dtau) error; (iii) the full HS minimiser (BFGS) differs from the
   linear update by O(dtau^2).
C. Prop 4 in the exact flows: optimal-fixed-step explicit Euler iterations needed from the actual
   PT2 warm start, N = max_n ln(w_n/(w_t eta)) / (-2 ln|1 - h gamma_n|), for SI and FOLD,
   L = 8..14; direct iteration confirms the closed form for SI.
D. Benchmark link: kappa of each L = 12 benchmark realisation vs the variational outcome.
E. Gap remark: relative gap of H_eff vs Delta0/(Delta0+eps)(1+eps/B).
Results -> results/theory_checks.json, figures/theory_checks.pdf
"""
import glob, json, os, sys, time
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import pauli as pl, models as md
from sidvite.schedule import build_schedule
from sidvite.circuit import Circuit
from sidvite.flows import shift_invert
from sidvite.excited import sector_basis, warm_start

rng = np.random.default_rng(2026)
OUT = {}


def system(L, W, seed):
    H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed))
    Hm = pl.matrix(H, L)
    basis = sector_basis(L)
    Hs = Hm[basis][:, basis].toarray()
    ev, V = np.linalg.eigh(Hs)
    return H, Hm, basis, ev, V


# ------------------------------------------------------------------ A. random circuits
def part_A(nsamp=150):
    rows = []
    for L in (8, 10):
        for i in range(nsamp):
            W, seed = rng.choice([2.0, 4.0, 8.0]), int(rng.integers(100))
            H, Hm, basis, ev, V = system(L, W, seed)
            b = int(rng.choice(basis))
            sch = build_schedule(H, md.bitstring_field(L, b), L, None, u1=True, K=40, max_level=3)
            c = Circuit(md.ref_bitstring(L, b), L)
            nl = int(rng.integers(1, len(sch) + 1))
            for Lay in sch[:nl]:
                c.append(Lay)
            c.theta = rng.normal(scale=0.6, size=nl)
            delta = float(rng.uniform(-1, 1))
            s = int(rng.choice([1, -1]))
            psi, J = c.state_and_jacobian()
            Hp, HJ = Hm @ psi, Hm @ J
            st = shift_invert(psi, J, Hp, HJ, delta, s)
            E = float(psi @ Hp); r = Hp - E * psi; var = float(r @ r)
            q = float((Hp - delta * psi) @ (Hp - delta * psi))
            R0 = var / q
            # A1: zero-velocity residual -- with no parameters the solver must return R = R0 (rho = 1)
            st0 = shift_invert(psi, J[:, :0], Hp, HJ[:, :0], delta, s)
            Rstar = st.rho * R0
            # A2: resolvent bound (exact inverse in the sector)
            pv = V.T @ psi[basis]
            heff, heff2 = float(pv @ (pv / (ev - delta))), float(pv @ (pv / (ev - delta) ** 2))
            lhs, rhs = abs(st.c - s * heff), np.sqrt(Rstar * heff2)
            # A3: descent identity by central differences
            def f(th):
                p = c.state(th); d = Hm @ p - delta * p
                return s * float(p @ d) / float(d @ d)
            h = 1e-6
            rate = (f(c.theta + h * st.theta_dot) - f(c.theta - h * st.theta_dot)) / (2 * h)
            pred = -(2 / q) * (1 - st.rho) * R0
            # A4: append one more layer at zero angle -> rho must not increase
            rho_inc = None
            if nl < len(sch):
                c.append(sch[nl])
                p2, J2 = c.state_and_jacobian()
                st2 = shift_invert(p2, J2, Hm @ p2, Hm @ J2, delta, s)
                rho_inc = st2.rho - st.rho
            rows.append(dict(L=L, R0_err=abs(st0.rho - 1.0), Rstar_le_R0=Rstar <= R0 * (1 + 1e-9) + 1e-14,
                             bound_ratio=lhs / rhs if rhs > 0 else 0.0, c_err=lhs, c_bound=rhs,
                             rate=rate, pred=pred, rate_relerr=abs(rate - pred) / max(abs(pred), 1e-12),
                             rho_inc=rho_inc, rho=st.rho))
    # A5: s f >= min_n s/eps_n on random sector states; equality at the target
    a5 = []
    for _ in range(300):
        L = int(rng.choice([8, 10])); W = float(rng.choice([2.0, 6.0])); seed = int(rng.integers(100))
        H, Hm, basis, ev, V = system(L, W, seed)
        delta, s = float(rng.uniform(-1, 1)), int(rng.choice([1, -1]))
        eps = ev - delta
        w = rng.dirichlet(np.full(len(ev), 0.05))
        sf = s * float(w @ eps) / float(w @ eps ** 2)
        m = float(np.min(s / eps))
        t = int(np.argmin(s / eps))
        a5.append(dict(gap=sf - m, target_side_ok=bool(np.sign(eps[t]) == s or not np.any(np.sign(eps) == s))))
    # A6: step rule at eigenstates
    H, Hm, basis, ev, V = system(8, 4.0, 1)
    a6 = []
    for k in range(0, len(ev), 7):
        for s in (1, -1):
            psi = np.zeros(2 ** 8); psi[basis] = V[:, k]
            st = shift_invert(psi, np.zeros((256, 0)), Hm @ psi, np.zeros((256, 0)), 0.05, s)
            a6.append(abs(0.1 / st.lam - 0.1 * abs(ev[k] - 0.05)) / (0.1 * abs(ev[k] - 0.05)))
    A = dict(n=len(rows),
             R0_max_err=max(r["R0_err"] for r in rows),
             Rstar_le_R0_all=all(r["Rstar_le_R0"] for r in rows),
             bound_ratio_max=max(r["bound_ratio"] for r in rows),
             bound_ratio_median=float(np.median([r["bound_ratio"] for r in rows])),
             descent_relerr_max=max(r["rate_relerr"] for r in rows),
             descent_relerr_median=float(np.median([r["rate_relerr"] for r in rows])),
             descent_all_nonpositive=all(r["rate"] <= 1e-10 for r in rows),
             rho_increase_max=max(r["rho_inc"] for r in rows if r["rho_inc"] is not None),
             n_append_tests=sum(r["rho_inc"] is not None for r in rows),
             harmonic_min_gap_min=min(x["gap"] for x in a5), n_harmonic=len(a5),
             step_rule_relerr_max=max(a6), n_step_rule=len(a6))
    return A, rows


# ------------------------------------------------------------------ B. Gauss-Newton / HS
def part_B():
    L, delta, s = 8, 0.1, 1
    H, Hm, basis, ev, V = system(L, 4.0, 2)
    b = 0b01101001
    sch = build_schedule(H, md.bitstring_field(L, b), L, None, u1=True, K=20, max_level=3)
    c = Circuit(md.ref_bitstring(L, b), L)
    for Lay in sch[:12]:
        c.append(Lay)
    c.theta = np.random.default_rng(5).normal(scale=0.4, size=12)
    psi, J = c.state_and_jacobian()
    Hp = Hm @ psi; HJ = Hm @ J
    st = shift_invert(psi, J, Hp, HJ, delta, s)
    E = float(psi @ Hp); r = Hp - E * psi; var = float(r @ r)
    q = float((Hp - delta * psi) @ (Hp - delta * psi))
    Rstar = st.rho * var / q
    dpsi = Hp - delta * psi
    out = []
    for dt in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
        bvec = dpsi - s * dt * psi
        # (i) GN iterate: linearise a H_d phi(theta + Delta) about (theta, a = 1)
        A = np.column_stack([HJ - delta * J, dpsi])
        y, *_ = np.linalg.lstsq(A, bvec - dpsi, rcond=None)
        gn_err = np.linalg.norm(y[:-1] / dt - st.theta_dot) / np.linalg.norm(st.theta_dot)
        mult_err = abs(-y[-1] / dt - st.c) / abs(st.c)
        # (ii) HS cost at the linear update
        th1 = c.theta + dt * st.theta_dot
        p1 = c.state(th1)
        lhs = (1 - dt * st.c) * (Hm @ p1 - delta * p1)
        D2 = float(np.sum((lhs - bvec) ** 2)) / dt ** 2
        # (iii) full HS minimiser (a eliminated exactly) by BFGS from the previous parameters
        bb = float(bvec @ bvec)

        def fg(th):
            p, Jp = c.state_and_jacobian(th)
            u = Hm @ p - delta * p
            Hu = Hm @ Jp - delta * Jp
            ub, uu = float(u @ bvec), float(u @ u)
            return (bb - ub * ub / uu) / dt ** 2, -(2 * ub * (Hu.T @ bvec) / uu - 2 * ub ** 2 * (Hu.T @ u) / uu ** 2) / dt ** 2
        res = minimize(fg, c.theta.copy(), jac=True, method="BFGS", options={"gtol": 1e-12, "maxiter": 2000})
        dev = np.linalg.norm(res.x - th1) / np.linalg.norm(dt * st.theta_dot)
        out.append(dict(dtau=dt, gn_rel_err=float(gn_err), gn_mult_err=float(mult_err),
                        hs_minus_R=float(D2 - Rstar), R=float(Rstar), hs_min_rel_dev=float(dev)))
    sl = lambda key: float(np.polyfit(np.log([o["dtau"] for o in out]), np.log([abs(o[key]) for o in out]), 1)[0])
    return dict(rows=out, slope_hs_minus_R=sl("hs_minus_R"), slope_hs_min_dev=sl("hs_min_rel_dev"),
                gn_err_max=max(o["gn_rel_err"] for o in out), gn_mult_err_max=max(o["gn_mult_err"] for o in out))


# ------------------------------------------------------------------ C. exact-flow step counts
def euler_steps(gam, w, t, eta=1e-6):
    """Optimal fixed-step explicit Euler on the linear relaxation with rates gam (>0 except t):
    h = 2/(gmin + gmax); component n relative to t is multiplied by |1 - h gam_n| per step."""
    others = np.delete(np.arange(len(gam)), t)
    g = gam[others]
    h = 2.0 / (g.min() + g.max())
    fac = np.abs(1 - h * g)
    need = np.log(np.maximum(w[others] / (w[t] * eta), 1.0)) / (-2 * np.log(fac))
    return float(np.max(np.ceil(need))), h


def part_C():
    rows = []
    for L, nseed in ((8, 10), (10, 10), (12, 10), (14, 3)):
        basis = sector_basis(L)
        for W in (2.0, 4.0, 6.0, 10.0):
            for seed in range(nseed):
                H, Hm, _, ev, V = system(L, W, seed)
                bstr, _ = warm_start(Hm, basis, 0.0)
                w = V[np.searchsorted(basis, bstr), :] ** 2
                eps = ev
                t = int(np.argmin(np.abs(eps)))
                s = 1 if eps[t] < 0 else -1
                g_si = s * (1 / eps - 1 / eps[t]); g_si[t] = 0.0
                g_f = eps ** 2 - eps[t] ** 2
                if w[t] < 1e-300:
                    continue
                n_si, h_si = euler_steps(g_si, w, t)
                n_f, _ = euler_steps(g_f, w, t)
                oth = np.delete(np.arange(len(ev)), t)
                k_si = g_si[oth].max() / g_si[oth].min()
                k_f = g_f[oth].max() / g_f[oth].min()
                rec = dict(L=L, W=W, seed=seed, dim=len(basis), kappa_SI=float(k_si), kappa_F=float(k_f),
                           N_SI=n_si, N_F=n_f, w_t=float(w[t]))
                # direct iteration for SI (closed form check), small/medium cases only
                if n_si < 20000:
                    a = np.sqrt(w).copy()
                    it = 0
                    while it < n_si + 5:
                        a = a * (1 - h_si * g_si)
                        a /= np.linalg.norm(a)
                        it += 1
                        if np.max(a[oth] ** 2) / a[t] ** 2 <= 1e-6:
                            break
                    rec["N_SI_iter"] = it
                rows.append(rec)
        print("C", L, "done", flush=True)
    return rows


# ------------------------------------------------------------------ D. benchmark link
def part_D():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "excited", "*_L12_*.json"))):
        d = json.load(open(f))
        H, Hm, basis, ev, V = system(12, d["W"], d["seed"])
        t = int(np.argmin(np.abs(ev)))
        s = 1 if ev[t] < 0 else -1
        oth = np.delete(np.arange(len(ev)), t)
        g_si = s * (1 / ev[oth] - 1 / ev[t]); g_f = ev[oth] ** 2 - ev[t] ** 2
        out.append(dict(method=d["method"], W=d["W"], seed=d["seed"], converged=d["converged"], steps=d["steps"],
                        kappa_SI=float(g_si.max() / g_si.min()), kappa_F=float(g_f.max() / g_f.min()),
                        circuits=d["circuits"]))
    return out


# ------------------------------------------------------------------ E. gap remark
def part_E():
    out = []
    for W in (0.5, 1.0):
        H, Hm, basis, ev, V = system(12, W, 0)
        B, D0 = ev[-1] - ev[0], ev[1] - ev[0]
        for eps in (0.01, 0.1, 1.0):
            lam = 1.0 / (ev - (ev[0] - eps))           # H_eff spectrum, all positive
            rel = (lam[0] - lam[1]) / (lam[0] - lam[-1])
            pred = D0 / (D0 + eps) * (1 + eps / B)
            out.append(dict(W=W, eps=eps, rel_gap=float(rel), formula=float(pred), H_rel_gap=float(D0 / B),
                            enhancement=float(rel / (D0 / B)), enh_formula=float(B / (D0 + eps) * (1 + eps / B))))
    return out


if __name__ == "__main__":
    t0 = time.time()
    A, Arows = part_A(); print("A", A, flush=True)
    B = part_B(); print("B slopes", B["slope_hs_minus_R"], B["slope_hs_min_dev"], "gn", B["gn_err_max"], flush=True)
    C = part_C()
    D = part_D()
    E = part_E(); print("E", E, flush=True)
    OUT = dict(A=A, A_rows=Arows, B=B, C=C, D=D, E=E, wall=time.time() - t0)
    json.dump(OUT, open(os.path.join(ROOT, "results", "theory_checks.json"), "w"), indent=1)
    print("done", time.time() - t0)
