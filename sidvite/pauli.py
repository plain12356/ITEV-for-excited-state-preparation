"""Symplectic Pauli algebra.

A Pauli string on n qubits is a pair of ints (x, z); qubit q <-> bit q (little-endian).
    P(x, z) = i^{|x & z|} X^x Z^z      (so Y = i X Z on a qubit with x = z = 1)
A PauliSum is a dict {(x, z): complex coefficient}.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np
import scipy.sparse as sp


def popc(v: int) -> int:
    return int(v).bit_count()


def label(p, n: int) -> str:
    """'XIZY...' with qubit 0 leftmost."""
    x, z = p
    out = []
    for q in range(n):
        xb, zb = (x >> q) & 1, (z >> q) & 1
        out.append("I" if not (xb or zb) else ("X" if xb and not zb else ("Z" if zb and not xb else "Y")))
    return "".join(out)


def from_ops(ops: dict) -> tuple[int, int]:
    """{qubit: 'X'|'Y'|'Z'} -> (x, z)."""
    x = z = 0
    for q, c in ops.items():
        if c in "XY":
            x |= 1 << q
        if c in "ZY":
            z |= 1 << q
    return x, z


def mul(p1, p2):
    """P1 P2 = phase * P3."""
    (x1, z1), (x2, z2) = p1, p2
    x, z = x1 ^ x2, z1 ^ z2
    k = popc(x1 & z1) + popc(x2 & z2) - popc(x & z) + 2 * popc(z1 & x2)
    return 1j ** (k % 4), (x, z)


def anticommute(p1, p2) -> bool:
    (x1, z1), (x2, z2) = p1, p2
    return (popc(x1 & z2) + popc(z1 & x2)) % 2 == 1


def clean(op: dict, tol: float = 1e-12) -> dict:
    return {k: v for k, v in op.items() if abs(v) > tol}


def add(*ops) -> dict:
    out = defaultdict(complex)
    for op in ops:
        for k, v in op.items():
            out[k] += v
    return clean(out)


def scale(op: dict, c) -> dict:
    return {k: c * v for k, v in op.items()}


def product(a: dict, b: dict) -> dict:
    out = defaultdict(complex)
    for p1, c1 in a.items():
        for p2, c2 in b.items():
            ph, p3 = mul(p1, p2)
            out[p3] += ph * c1 * c2
    return clean(out)


def commutator(a: dict, b: dict) -> dict:
    """[A, B]; only anticommuting pairs contribute, each as 2 P1 P2."""
    out = defaultdict(complex)
    for p1, c1 in a.items():
        for p2, c2 in b.items():
            if anticommute(p1, p2):
                ph, p3 = mul(p1, p2)
                out[p3] += 2 * ph * c1 * c2
    return clean(out)


def permute(op: dict, perm) -> dict:
    """Relabel qubit q -> perm[q]."""
    out = {}
    for (x, z), c in op.items():
        nx = nz = 0
        for q, pq in enumerate(perm):
            if (x >> q) & 1:
                nx |= 1 << pq
            if (z >> q) & 1:
                nz |= 1 << pq
        out[(nx, nz)] = out.get((nx, nz), 0) + c
    return out


def equal(a: dict, b: dict, tol: float = 1e-10) -> bool:
    keys = set(a) | set(b)
    return all(abs(a.get(k, 0) - b.get(k, 0)) < tol for k in keys)


def n_y(p) -> int:
    return popc(p[0] & p[1])


def support(p) -> int:
    return p[0] | p[1]


# ---------------------------------------------------------------- matrices
def matrix(op: dict, n: int, real: bool | None = None) -> sp.csr_matrix:
    """Sparse 2^n x 2^n matrix. P|b> = i^{|x&z|} (-1)^{|z&b|} |b ^ x>."""
    dim = 2 ** n
    b = np.arange(dim, dtype=np.int64)
    rows, cols, vals = [], [], []
    for (x, z), c in op.items():
        ph = (1j ** (popc(x & z) % 4)) * c
        sgn = 1 - 2 * (np.bitwise_count(b & z).astype(np.int64) & 1)
        rows.append(b ^ x); cols.append(b); vals.append(ph * sgn)
    if not rows:
        return sp.csr_matrix((dim, dim))
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(dim, dim))
    M.sum_duplicates()
    if real is None:
        real = np.allclose(M.data.imag, 0)
    if real:
        M = sp.csr_matrix((M.data.real, M.indices, M.indptr), shape=M.shape)
    M.eliminate_zeros()
    return M


def local_matrix(op: dict, qubits: list[int]) -> np.ndarray:
    """Dense matrix of op restricted to `qubits` (op must act trivially elsewhere).
    Local index bit j <-> qubits[j]."""
    m = len(qubits)
    loc = {}
    for (x, z), c in op.items():
        lx = lz = 0
        for j, q in enumerate(qubits):
            lx |= ((x >> q) & 1) << j
            lz |= ((z >> q) & 1) << j
        loc[(lx, lz)] = loc.get((lx, lz), 0) + c
    return matrix(loc, m, real=False).toarray()


# ---------------------------------------------------------------- measurement groups
def qwc_groups(op: dict) -> int:
    """Greedy qubit-wise-commuting colouring (largest support first); identity is free.
    Returns the number of groups, i.e. g(A) of the cost model."""
    terms = [p for p in op if p != (0, 0)]
    terms.sort(key=lambda p: -popc(support(p)))
    groups = []  # list of (xmask, zmask, suppmask) fixing a basis per qubit
    for x, z in terms:
        s = x | z
        placed = False
        for gi, (gx, gz, gs) in enumerate(groups):
            ov = s & gs
            if (x & ov) == (gx & ov) and (z & ov) == (gz & ov):
                groups[gi] = (gx | x, gz | z, gs | s)
                placed = True
                break
        if not placed:
            groups.append((x, z, s))
    return len(groups)
