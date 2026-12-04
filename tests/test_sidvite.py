"""Unit tests: python -m pytest -q tests"""
import os, sys
import numpy as np
import scipy.linalg as sl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sidvite import pauli as pl, models as md
from sidvite.schedule import build_schedule
from sidvite.circuit import Circuit, Gate
from sidvite.flows import shift_invert, vite
from sidvite.dynamic import run


def _dense(op, n):
    return pl.matrix(op, n, real=False).toarray()


def test_pauli_product_and_commutator():
    n = 3
    rng = np.random.default_rng(0)
    A = {pl.from_ops({0: "X", 1: "Y"}): 0.7, pl.from_ops({2: "Z"}): -1.1, pl.from_ops({1: "Y", 2: "X"}): 0.3}
    B = {pl.from_ops({0: "Z"}): 0.5, pl.from_ops({1: "X", 2: "Y"}): 1.3}
    a, b = _dense(A, n), _dense(B, n)
    assert np.allclose(_dense(pl.product(A, B), n), a @ b)
    assert np.allclose(_dense(pl.commutator(A, B), n), a @ b - b @ a)


def test_tfim_schedule_is_ladder_and_stops_at_half():
    N = 6
    H = md.ising_ring(N, 1.0, 1.0); H0 = md.x_field(N)
    G = md.symmetry_group(H, H0, md.chain_permutations(N, True))
    assert len(G) == 2 * N                        # dihedral group of the ring
    sch = build_schedule(H, H0, N, G, K=N // 2 + 3)
    assert all(L.n_strings == 2 * N for L in sch[: N // 2])
    r = run(pl.matrix(H, N), sch, md.ref_minus(N), N, "VITE", dtau=0.1, smax=150, eta=1e-13)
    assert r.k == N // 2 and r.converged


def test_gates_and_jacobian():
    N = 5
    H = md.ising_ring(N, -1.0, 1.05, 0.5); H0 = md.x_field(N)
    sch = build_schedule(H, H0, N, md.symmetry_group(H, H0, md.chain_permutations(N, True)), K=4)
    v = np.random.default_rng(1).normal(size=2 ** N)
    for L in sch:
        g, Gf = Gate(L, N), _dense(L.op, N)
        assert np.allclose(g.apply(0.41, v.copy()), (sl.expm(-0.41j * Gf) @ v).real)
    c = Circuit(md.ref_minus(N), N)
    for L in sch:
        c.append(L)
    th = np.random.default_rng(2).normal(size=len(sch)) * 0.3
    _, J = c.state_and_jacobian(th)
    for k in range(len(sch)):
        e = np.zeros(len(sch)); e[k] = 1e-6
        assert np.allclose((c.state(th + e) - c.state(th - e)) / 2e-6, J[:, k], atol=1e-7)


def test_local_gate_on_subset():
    n = 8
    h = md.disorder_fields(n, 4.0, 3)
    H = md.heisenberg_chain(n, h); b = int("00110101", 2)
    H0 = md.bitstring_field(n, b)
    sch = build_schedule(H, H0, n, None, u1=True, K=10)
    v = np.random.default_rng(4).normal(size=2 ** n)
    for L in sch:
        assert len(L.qubits) < n
        g, Gf = Gate(L, n), _dense(L.op, n)
        assert np.allclose(g.apply(0.6, v.copy()), (sl.expm(-0.6j * Gf) @ v).real)


def test_u1_layers_conserve_sz():
    n = 8
    H = md.heisenberg_chain(n, md.disorder_fields(n, 3.0, 0)); H0 = md.bitstring_field(n, 0b01011010)
    Sz = _dense({pl.from_ops({q: "Z"}): 1.0 for q in range(n)}, n)
    for L in build_schedule(H, H0, n, None, u1=True, K=30):
        G = _dense(L.op, n)
        assert np.allclose(G @ Sz, Sz @ G)


def test_si_residual_identities():
    """R0 = Var/<H_d^2>, rho = 1 with no parameters, rho non-increasing on zero-angle append,
    and |c - s<H_eff>| <= sqrt(R* <H_eff^2>)."""
    n, delta = 8, 0.1
    H = md.heisenberg_chain(n, md.disorder_fields(n, 4.0, 1)); Hm = pl.matrix(H, n)
    b = 0b01101001
    H0 = md.bitstring_field(n, b)
    sch = build_schedule(H, H0, n, None, u1=True, K=12)
    c = Circuit(md.ref_bitstring(n, b), n)
    rng = np.random.default_rng(5)
    prev = None
    for k in range(8):
        c.append(sch[k]); c.theta[-1] = 0.0
        if k == 4:
            c.theta = rng.normal(size=len(c.theta)) * 0.4
            prev = None
        psi, J = c.state_and_jacobian()
        Hpsi = Hm @ psi
        st = shift_invert(psi, J, Hpsi, Hm @ J, delta, 1)
        if prev is not None:
            assert st.rho <= prev + 1e-9
        prev = st.rho
    st0 = shift_invert(psi, J[:, :0], Hpsi, (Hm @ J)[:, :0], delta, 1)
    assert abs(st0.rho - 1.0) < 1e-12
    Hd = Hm.toarray() - delta * np.eye(2 ** n)
    x = np.linalg.solve(Hd, psi)
    Heff, Heff2 = psi @ x, x @ x
    R = st.rho * st.var / (st.var + (st.E - delta) ** 2)
    assert abs(st.c - Heff) <= np.sqrt(R * Heff2) + 1e-9


def test_harmonic_quotient_descends_along_si_step():
    """d(s f)/dtau = -(q/2)||P grad f||^2 <= 0 for f = <H_d>/<H_d^2>; check by a small step."""
    n, delta = 8, 0.05
    H = md.heisenberg_chain(n, md.disorder_fields(n, 3.0, 7)); Hm = pl.matrix(H, n)
    b = 0b10011010
    sch = build_schedule(H, md.bitstring_field(n, b), n, None, u1=True, K=20)
    c = Circuit(md.ref_bitstring(n, b), n)
    for L in sch[:15]:
        c.append(L)
    rng = np.random.default_rng(3)
    for trial in range(5):
        c.theta = rng.normal(size=15) * 0.5
        psi, J = c.state_and_jacobian()
        for s in (1, -1):
            st = shift_invert(psi, J, Hm @ psi, Hm @ J, delta, s)
            def f(th):
                p = c.state(th); d = Hm @ p - delta * p
                return s * (p @ d) / (d @ d)
            h = 1e-6
            rate = (f(c.theta + h * st.theta_dot) - f(c.theta - h * st.theta_dot)) / (2 * h)
            q = st.var + (st.E - delta) ** 2
            # 1 - rho = ||P grad||^2/||grad||^2 and R0 = (q^2/4)||grad||^2  =>  rate = -(2/q)(1-rho) R0
            R0 = st.var / q
            assert rate <= 1e-8
            assert np.isclose(rate, -(2 / q) * (1 - st.rho) * R0, rtol=1e-4, atol=1e-10)


def test_mclachlan_step_is_small_dtau_limit_of_hilbert_schmidt_cost():
    """Millar et al.'s D(theta', a) = ||a H_d phi(theta') - (H_d - s dtau) phi(theta)||. With
    theta' = theta + dtau x and a = 1 - dtau c:  D^2 / dtau^2 -> R(x, c), and the SI solution
    (x*, c*) minimises it (first Gauss-Newton iterate)."""
    n, delta, s = 8, 0.1, 1
    H = md.heisenberg_chain(n, md.disorder_fields(n, 4.0, 2)); Hm = pl.matrix(H, n)
    b = 0b01101001
    sch = build_schedule(H, md.bitstring_field(n, b), n, None, u1=True, K=12)
    c = Circuit(md.ref_bitstring(n, b), n)
    for L in sch[:10]:
        c.append(L)
    c.theta = np.random.default_rng(8).normal(size=10) * 0.4
    psi, J = c.state_and_jacobian()
    st = shift_invert(psi, J, Hm @ psi, Hm @ J, delta, s)
    q = st.var + (st.E - delta) ** 2
    R = st.rho * st.var / q

    def D2(x, cc, dt):
        p1 = c.state(c.theta + dt * x)
        lhs = (1 - dt * cc) * (Hm @ p1 - delta * p1)
        rhs = (Hm @ psi - delta * psi) - s * dt * psi
        return float(np.sum((lhs - rhs) ** 2)) / dt ** 2

    vals = [D2(st.theta_dot, st.c, dt) for dt in (1e-3, 1e-4, 1e-5)]
    assert abs(vals[-1] - R) < 1e-4 * max(R, 1e-6)
    rng = np.random.default_rng(9)
    for _ in range(5):   # any other (x, c) gives a larger limit
        x = st.theta_dot + 0.1 * rng.normal(size=10)
        assert D2(x, st.c + 0.1 * rng.normal(), 1e-5) > vals[-1]


def test_step_rule_reduces_to_taylor_rule_at_eigenstates():
    """At an eigenstate c* = s/(E - delta) and psi_dot = 0, so kappa/Lambda = kappa |E - delta|
    (Millar et al., SM Eq. 19)."""
    n, delta = 8, 0.05
    H = md.heisenberg_chain(n, md.disorder_fields(n, 4.0, 1)); Hm = pl.matrix(H, n)
    w, V = np.linalg.eigh(Hm.toarray())
    for k in (3, 100, 200):
        psi = V[:, k]
        for s in (1, -1):
            st = shift_invert(psi, np.zeros((2 ** n, 0)), Hm @ psi, np.zeros((2 ** n, 0)), delta, s)
            assert np.isclose(st.c, s / (w[k] - delta))
            assert np.isclose(0.1 / st.lam, 0.1 * abs(w[k] - delta))
