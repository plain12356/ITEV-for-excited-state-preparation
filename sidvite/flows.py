"""McLachlan directions and relative residuals, written in terms of the quantities that are
estimated on hardware (metric/force/normal-matrix entries), and solved with the pseudoinverse
of the paper (eigenvalues below 1e-6 of the largest are discarded).

VITE (dynamic-VITE paper, Eqs. 1-2), target ground state of an operator O (O = H or O = F):
    M_ij = Re<t_i|t_j>,  V_i = -Re<t_i|(O - <O>)|phi>,  theta_dot = M^+ V
    L2_min = Var(O) - V^T M^+ V,        rho = L2_min / Var(O)  in [0, 1]

SI (this work), shift-invert flow toward the ground state of s (H - delta)^{-1}, H_d = H - delta:
    R(theta_dot, c) = || H_d J theta_dot - c H_d phi + s phi ||^2
    normal matrix  N = [[M_d, -m], [-m^T, q]],  M_d = Re<d_i|H_d^2|d_j>, m_i = Re<d_i|H_d^2|phi>,
                   q = <H_d^2>;   rhs b = [-s g, s e],  g_i = Re<d_i|H_d|phi>,  e = <H_d>
    (theta_dot, c) = N^+ b  (cutoff applied to the Jacobi-equilibrated N),   R* = 1 - b^T N^+ b,   R0 = Var(H) / <H_d^2>,   rho = R* / R0
  The SI step is the projected gradient flow, in the H_d^2-weighted metric, of the harmonic Rayleigh
  quotient f = <H_d>/<H_d^2> (whose minimum over states, for s = +1, is the eigenstate closest to
  delta from below: f = 1/(E_n - delta)). s f is the monotone quantity used for step control, and
  rho = R*/R0 = 1 - ||P grad f||^2 / ||grad f||^2, the ratio of variational to exact descent rates.
  rho has the two properties used by the trigger: appending a layer at zero angle leaves phi and
  R0 unchanged and enlarges the tangent space (rho cannot increase); at a stationary point of the
  variational flow with Var(H) > 0, rho = 1.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

PINV_CUT = 1e-6


def pinv_solve(A: np.ndarray, b: np.ndarray, cut: float = PINV_CUT) -> np.ndarray:
    if A.size == 0:
        return np.zeros(0)
    w, U = np.linalg.eigh(A)
    wmax = max(w.max(), 0.0)
    if wmax <= 0:
        return np.zeros_like(b)
    keep = w > cut * wmax
    return U[:, keep] @ ((U[:, keep].T @ b) / w[keep])


@dataclass
class Step:
    theta_dot: np.ndarray
    rho: float
    E: float          # <H>
    var: float        # Var(H)
    obj: float        # monotone quantity for step control: <O> (VITE/FOLD), s<H_d>/<H_d^2> (SI)
    c: float = 0.0
    lam: float = 0.0  # inverse-free stiffness estimate |c| + ||psi_dot|| (SI)
    Md: np.ndarray | None = None   # H_d^2-weighted metric actually used (SI)


class ShotNoise:
    """Finite-shot model: every estimated entry gets Gaussian noise with standard deviation
    ||O||_1 / sqrt(shots), O the measured observable (Pauli 1-norm, identity excluded).
    n1 = ||H_d||_1, n2 = ||H_d^2||_1, n4 = ||H_d^4||_1."""
    def __init__(self, shots: float, n1: float, n2: float, n4: float = 0.0, seed: int = 0, boost: float = 1.0):
        """boost: shot multiplier for the O(N_theta) vector and scalar entries (and step-control
        trials) relative to the O(N_theta^2) metric entries ("shot allocation")."""
        self.rng = np.random.default_rng(seed)
        self.sh, self.n1, self.n2, self.n4, self.boost = float(shots), n1, n2, n4, float(boost)

    def __call__(self, x, norm):          # vectors and scalars
        x = np.asarray(x, dtype=float)
        return x + self.rng.normal(scale=norm / np.sqrt(self.sh * self.boost), size=x.shape)

    def sym(self, A, norm):                # metric entries
        Z = self.rng.normal(scale=norm / np.sqrt(self.sh), size=A.shape)
        return A + np.triu(Z) + np.triu(Z, 1).T


def vite(psi, J, Hpsi, Opsi=None, noise: ShotNoise | None = None) -> Step:
    """Standard VITE on O (O = H if Opsi is None)."""
    E = float(psi @ Hpsi)
    rH = Hpsi - E * psi
    varH = float(rH @ rH)                # Var(H) = ||(H - E) phi||^2 (no cancellation)
    if Opsi is None:
        Opsi, eO, varO = Hpsi, E, varH
    else:
        eO = float(psi @ Opsi)
        rO = Opsi - eO * psi
        varO = float(rO @ rO)
    if J.shape[1] == 0 or varO == 0.0:
        return Step(np.zeros(J.shape[1]), 1.0, E, varH, eO)
    M = J.T @ J
    V = -J.T @ (Opsi - eO * psi)
    if noise is not None:                # metric: no observable (norm 1); force: observable O
        nO = noise.n1 if Opsi is Hpsi else noise.n2
        M, V = noise.sym(M, 1.0), noise(V, nO)
        varO = max(float(noise(varO, noise.n4 if Opsi is not Hpsi else noise.n2)), 1e-300)
    td = pinv_solve(M, V)
    L2 = max(varO - float(V @ td), 0.0)
    return Step(td, min(L2 / varO, 1.0), E, varH, eO)


def shift_invert(psi, J, Hpsi, HJ, delta: float, s: int, noise: ShotNoise | None = None,
                 M_stale: np.ndarray | None = None) -> Step:
    """M_stale: optional previously estimated metric for the first M_stale.shape[0] parameters
    (lagged preconditioning); only the remaining rows/columns are taken from the current state."""
    E = float(psi @ Hpsi)
    rH = Hpsi - E * psi
    varH = float(rH @ rH)
    dpsi = Hpsi - delta * psi            # H_d phi
    dJ = HJ - delta * J                  # H_d J
    e = E - delta
    q = float(dpsi @ dpsi)
    Md = dJ.T @ dJ
    m = dJ.T @ dpsi
    g = J.T @ dpsi
    n = J.shape[1]
    N = np.zeros((n + 1, n + 1))
    N[:n, :n] = Md
    N[:n, n] = -m
    N[n, :n] = -m
    N[n, n] = q
    if noise is not None:
        Md, m, g = noise.sym(Md, noise.n2), noise(m, noise.n2), noise(g, noise.n1)
        q, e = max(float(noise(q, noise.n2)), 1e-12), float(noise(e, noise.n1))
    if M_stale is not None and M_stale.size:
        ns = M_stale.shape[0]
        Md = Md.copy()
        Md[:ns, :ns] = M_stale
    if noise is not None or (M_stale is not None and M_stale.size):
        N[:n, :n] = Md
        N[:n, n] = -m
        N[n, :n] = -m
        N[n, n] = q
    b = np.concatenate([-s * g, [s * e]])
    # The augmented matrix mixes scales (q = <H_d^2> -> 0 near convergence while the H_d^2-weighted
    # metric stays O(W^2)), so the paper's relative eigenvalue cutoff is applied after diagonal
    # (Jacobi) equilibration; otherwise it discards the multiplier direction.
    dN = np.abs(np.diag(N))
    dg = np.sqrt(np.maximum(dN, 1e-12 * max(dN.max(), 1e-300)))
    y = pinv_solve(N / np.outer(dg, dg), b / dg) / dg
    R = max(1.0 - float(b @ y), 0.0)
    R0 = (varH if noise is None else max(q - e * e, 1e-300)) / q if q > 0 else 0.0
    rho = 1.0 if R0 <= 0 else min(R / R0, 1.0)
    td, c = y[:n], float(y[n])
    vel = float(np.linalg.norm(J @ td)) if n else 0.0
    # Lyapunov function: harmonic Rayleigh quotient f = <H_d>/<H_d^2>; s f never increases along
    # the projected flow, d(s f)/dtau = -(q/2) ||P grad_w f||^2, and 1 - rho is the ratio of the
    # variational to the exact descent rate (the analogue of the energy in dynamic VITE).
    return Step(td, rho, E, varH, s * e / q if q > 0 else 0.0, c=c, lam=abs(c) + vel, Md=Md)
