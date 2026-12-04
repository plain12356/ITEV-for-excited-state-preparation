"""Hamiltonians as PauliSums, parent operators H0, reference states, and the symmetry group
G (qubit permutations leaving both H and H0 invariant), as in Sec. II C of the dynamic-VITE paper."""
from __future__ import annotations

from itertools import product as iproduct
import numpy as np

from . import pauli as pl


# ---------------------------------------------------------------- spin models
def ising_ring(n: int, J: float = 1.0, hx: float = 1.0, hz: float = 0.0, periodic: bool = True) -> dict:
    """H = J sum Z_j Z_{j+1} + hx sum X_j + hz sum Z_j."""
    H = {}
    bonds = [(j, (j + 1) % n) for j in range(n if periodic else n - 1)]
    for a, b in bonds:
        H[pl.from_ops({a: "Z", b: "Z"})] = H.get(pl.from_ops({a: "Z", b: "Z"}), 0) + J
    for j in range(n):
        H[pl.from_ops({j: "X"})] = hx
        if hz:
            H[pl.from_ops({j: "Z"})] = hz
    return pl.clean(H)


def heisenberg_chain(n: int, h, J: float = 1.0, periodic: bool = False) -> dict:
    """H = J sum S_j . S_{j+1} + sum_j h_j S^z_j,  S = sigma / 2 (Millar et al., Eq. 1)."""
    H = {}
    bonds = [(j, (j + 1) % n) for j in range(n if periodic else n - 1)]
    for a, b in bonds:
        for c in "XYZ":
            k = pl.from_ops({a: c, b: c})
            H[k] = H.get(k, 0) + 0.25 * J
    for j in range(n):
        H[pl.from_ops({j: "Z"})] = 0.5 * h[j]
    return pl.clean(H)


def random_field_ising(n: int, W: float, seed: int, gamma: float = 1.0, Jmin: float = 0.5, Jmax: float = 1.5) -> dict:
    """Random-field Ising chain in a transverse field (Imbrie's model, Pauli normalization):
    H = sum_i J_i Z_i Z_{i+1} + sum_i h_i Z_i + gamma sum_i X_i, open chain,
    J_i ~ U[Jmin, Jmax], h_i ~ U[-W, W]. No U(1) symmetry; localized for gamma, J << W."""
    rng = np.random.default_rng(10_000 + seed)
    Jb = rng.uniform(Jmin, Jmax, size=n - 1)
    h = np.random.default_rng(seed).uniform(-W, W, size=n)
    H = {}
    for j in range(n - 1):
        H[pl.from_ops({j: "Z", j + 1: "Z"})] = float(Jb[j])
    for j in range(n):
        H[pl.from_ops({j: "Z"})] = float(h[j])
        H[pl.from_ops({j: "X"})] = gamma
    return pl.clean(H)


def disorder_fields(n: int, W: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-W, W, size=n)


def x_field(n: int, coef: float = 1.0) -> dict:
    return {pl.from_ops({j: "X"}): coef for j in range(n)}


def bitstring_field(n: int, b: int) -> dict:
    """H0 = -sum_j z_j Z_j with z_j = (-1)^{b_j}: |b> is its unique ground state.
    (The staggered-field parent of a Neel reference, generalised to any bitstring.)"""
    return {pl.from_ops({j: "Z"}): -(1 - 2 * ((b >> j) & 1)) for j in range(n)}


# ---------------------------------------------------------------- references
def ref_minus(n: int) -> np.ndarray:
    v = np.array([1.0, -1.0]) / np.sqrt(2)
    out = v
    for _ in range(n - 1):
        out = np.kron(v, out)
    return out


def ref_bitstring(n: int, b: int) -> np.ndarray:
    v = np.zeros(2 ** n)
    v[b] = 1.0
    return v


# ---------------------------------------------------------------- symmetry group
def chain_permutations(n: int, periodic: bool) -> list[list[int]]:
    """Candidate lattice operations: translations (ring) and reflection, closed as a group."""
    gens = [[(q + 1) % n for q in range(n)]] if periodic else []
    gens.append([n - 1 - q for q in range(n)])
    group = {tuple(range(n))}
    frontier = [tuple(range(n))]
    while frontier:
        new = []
        for g in frontier:
            for h in gens:
                c = tuple(h[g[q]] for q in range(n))
                if c not in group:
                    group.add(c)
                    new.append(c)
        frontier = new
    return [list(g) for g in sorted(group)]


def symmetry_group(H: dict, H0: dict, candidates: list[list[int]]) -> list[list[int]]:
    """Keep the candidate permutations that leave both H and H0 invariant."""
    return [g for g in candidates if pl.equal(pl.permute(H, g), H) and pl.equal(pl.permute(H0, g), H0)]
