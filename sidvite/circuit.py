"""|phi(theta)> = U_L(theta_L) ... U_1(theta_1) |psi_0>,  U_l = exp(-i theta_l G_l).

G_l has an odd number of Y's in every string, so K_l = -i G_l is real antisymmetric and the
state stays real. Each U_l acts on the support of its class only; we diagonalise the local
Hermitian G_l once (2^m x 2^m, m = support size) and apply U_l(theta) by tensor contraction.
Tangent vectors (paper App. C): d_l phi = U_{L:l+1} K_l U_{l:1} psi_0 (K_l commutes with U_l).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla

from . import pauli as pl

DENSE_MAX = 7    # local supports up to 2^7 are diagonalised densely; larger use expm_multiply


class Gate:
    def __init__(self, layer, n: int):
        self.layer = layer
        self.n = n
        self.qubits = list(layer.qubits)
        self.m = len(self.qubits)
        if self.m <= DENSE_MAX:
            G = pl.local_matrix(layer.op, self.qubits)
            lam, V = np.linalg.eigh(G)
            self.lam, self.V = lam, V
            self.K = np.real(-1j * G)
            self.full = False
        else:
            self.Kfull = pl.matrix(pl.scale(layer.op, -1j), n, real=True)
            self.full = True
        # tensor axes of the qubits (C-order reshape: axis 0 = qubit n-1)
        self.axes = [n - 1 - q for q in reversed(self.qubits)]

    def _local(self, A: np.ndarray, Psi: np.ndarray) -> np.ndarray:
        n, m = self.n, self.m
        cols = Psi.shape[1:]
        T = Psi.reshape((2,) * n + cols)
        A4 = A.reshape((2,) * (2 * m))
        out = np.tensordot(A4, T, axes=(list(range(m, 2 * m)), self.axes))
        out = np.moveaxis(out, list(range(m)), self.axes)
        return out.reshape(Psi.shape)

    def unitary(self, theta: float) -> np.ndarray:
        if getattr(self, "_cache_theta", None) != theta:
            self._cache_U = ((self.V * np.exp(-1j * theta * self.lam)) @ self.V.conj().T).real
            self._cache_theta = theta
        return self._cache_U

    def apply(self, theta: float, Psi: np.ndarray) -> np.ndarray:
        if theta == 0.0:
            return Psi
        if self.full:
            return spla.expm_multiply(theta * self.Kfull, Psi)
        return self._local(self.unitary(theta), Psi)

    def applyK(self, Psi: np.ndarray) -> np.ndarray:
        if self.full:
            return self.Kfull @ Psi
        return self._local(self.K, Psi)


class Circuit:
    def __init__(self, psi0: np.ndarray, n: int):
        self.psi0 = np.asarray(psi0, dtype=float)
        self.n = n
        self.gates: list[Gate] = []
        self.theta = np.zeros(0)

    def copy(self) -> "Circuit":
        c = Circuit(self.psi0, self.n)
        c.gates = list(self.gates)
        c.theta = self.theta.copy()
        return c

    @property
    def n_params(self) -> int:
        return len(self.gates)

    def append(self, layer):
        self.gates.append(Gate(layer, self.n))
        self.theta = np.append(self.theta, 0.0)

    def state(self, theta=None) -> np.ndarray:
        theta = self.theta if theta is None else theta
        psi = self.psi0.copy()
        for g, t in zip(self.gates, theta):
            psi = g.apply(t, psi)
        return psi

    def state_and_jacobian(self, theta=None):
        theta = self.theta if theta is None else theta
        psi = self.psi0.copy()
        L = len(self.gates)
        J = np.zeros((psi.size, L))
        for k, (g, t) in enumerate(zip(self.gates, theta)):
            psi = g.apply(t, psi)
            if k > 0 and t != 0.0:
                J[:, :k] = g.apply(t, J[:, :k])
            J[:, k] = g.applyK(psi)
        return psi, J

    def jacobian_column(self, k: int, theta=None) -> np.ndarray:
        """Tangent vector of a layer just appended at the end (cheap incremental update)."""
        psi = self.state(theta)
        return self.gates[k].applyK(psi)
