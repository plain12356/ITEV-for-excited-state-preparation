"""Circuit ledger, following Table II of the dynamic-VITE paper.

g(A) = number of greedy qubit-wise-commuting groups of the Pauli terms of A, |G_l| = number of
strings in layer l. Every distinct circuit is counted once per estimate.

  VITE (paper):  E -> g(H);  <H^2> -> g(H^2);  V_l -> |G_l| g(H);  M_ij (i<=j) -> |G_i||G_j|;
                 step-control trial -> g(H)
  SI (this work): e = <H_d> -> g(H);  q = <H_d^2> -> g(H^2);  g_l -> |G_l| g(H);
                 m_l -> |G_l| g(H^2);  M^d_ij (i<=j) -> |G_i||G_j| g(H^2)  (Hadamard test with two
                 controlled Paulis, observable H_d^2);  trial (s<H_d>/<H_d^2>) -> g(H) + g(H^2)
  FOLD:          <H> -> g(H);  <F> -> g(H^2);  <F^2> -> g(H^4) (needed for Var(F), i.e. rho);
                 V_l -> |G_l| g(H^2);  M_ij -> |G_i||G_j|;  trial -> g(H^2)
After a growth event only the new row/column of M (and the new V entry) is estimated.
"""
from __future__ import annotations

from . import pauli as pl


class Ledger:
    def __init__(self, H: dict, with_h4: bool = False):
        self.gH = pl.qwc_groups(H)
        H2 = pl.product(H, H)
        self.gH2 = pl.qwc_groups(H2)
        self.gH4 = pl.qwc_groups(pl.product(H2, H2)) if with_h4 else None
        self.by = {"energies": 0, "force": 0, "metric": 0, "trials": 0}

    @property
    def total(self) -> int:
        return sum(self.by.values())

    def _sizes(self, circ):
        return [g.layer.n_strings for g in circ.gates]

    def step(self, method: str, circ, metric: bool = True):
        G = self._sizes(circ)
        sG = sum(G)
        pairs = sum(G[i] * G[j] for i in range(len(G)) for j in range(i, len(G)))
        if method == "VITE":
            self.by["energies"] += self.gH + self.gH2
            self.by["force"] += sG * self.gH
            self.by["metric"] += pairs
        elif method == "SI":
            self.by["energies"] += self.gH + self.gH2
            self.by["force"] += sG * (self.gH + self.gH2)
            if metric:
                self.by["metric"] += pairs * self.gH2
        elif method == "FOLD":
            self.by["energies"] += self.gH + self.gH2 + self.gH4
            self.by["force"] += sG * self.gH2
            self.by["metric"] += pairs

    def append(self, method: str, circ):
        G = self._sizes(circ)
        Gk, row = G[-1], G[-1] * sum(G)
        if method == "VITE":
            self.by["force"] += Gk * self.gH
            self.by["metric"] += row
        elif method == "SI":
            self.by["force"] += Gk * (self.gH + self.gH2)
            self.by["metric"] += row * self.gH2
        elif method == "FOLD":
            self.by["force"] += Gk * self.gH2
            self.by["metric"] += row

    def trial(self, method: str):
        self.by["trials"] += {"VITE": self.gH, "FOLD": self.gH2, "SI": self.gH + self.gH2}[method]
