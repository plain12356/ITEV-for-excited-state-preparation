"""Automatic commutator schedule (dynamic-VITE paper, Sec. II C).

    C_1 = i [H, H0],        C_{n+1} = -[H, [H, C_n]]                              (Eq. 3)

Each level C_n is split into classes: two Pauli strings share a class if they are related by
an element of the symmetry group G; with `u1=True` (particle-number / S^z conservation) strings
are also merged when they differ only by X <-> Y on the same qubits (identical support and
identical Z positions), so every layer conserves the U(1) charge. Each class not seen at an
earlier level becomes one layer
    G_c = sum_{P in c} a_P / max_{P' in c} |a_P'| P                                (Eq. 4)
Layers are ordered by level, then by support size, then by coefficient magnitude max|a_P|
(largest first). The first K layers form the schedule.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import pauli as pl


@dataclass
class Layer:
    name: str
    level: int
    op: dict                 # normalised generator G_c, real coefficients
    magnitude: float         # max |a_P| in C_n
    qubits: list             # union of supports, sorted

    @property
    def n_strings(self) -> int:
        return len(self.op)


def _class_key(p, u1: bool):
    x, z = p
    if not u1:
        return p
    return (x | z, z & ~x)          # support, Z positions


def _perm_mask(m: int, perm) -> int:
    out = 0
    for q, pq in enumerate(perm):
        if (m >> q) & 1:
            out |= 1 << pq
    return out


def _orbit_id(key, perms, u1: bool):
    a, b = key
    return min((_perm_mask(a, g), _perm_mask(b, g)) for g in perms)


def build_schedule(H: dict, H0: dict, n: int, perms: list | None = None, u1: bool = False,
                   K: int = 40, max_level: int = 6, rel_tol: float = 1e-10, verbose: bool = False) -> list[Layer]:
    perms = perms or [list(range(n))]
    layers: list[Layer] = []
    seen: set = set()
    C = pl.scale(pl.commutator(H, H0), 1j)
    for level in range(1, max_level + 1):
        if not C:
            break
        assert all(abs(v.imag) < 1e-9 for v in C.values()), "C_n must have real Pauli coefficients"
        assert all(pl.n_y(p) % 2 == 1 for p in C), "C_n must contain only odd-Y strings"
        amax = max(abs(v) for v in C.values())
        terms = {p: v.real for p, v in C.items() if abs(v) > rel_tol * amax}
        classes: dict = {}
        for p, a in terms.items():
            oid = _orbit_id(_class_key(p, u1), perms, u1)
            classes.setdefault(oid, {})[p] = a
        new = []
        for oid, cls in classes.items():
            key = frozenset(cls)
            if key in seen:
                continue
            seen.add(key)
            mag = max(abs(a) for a in cls.values())
            op = {p: a / mag for p, a in cls.items()}
            supp = 0
            for p in op:
                supp |= pl.support(p)
            qubits = [q for q in range(n) if (supp >> q) & 1]
            size = pl.popc(pl.support(next(iter(op))))
            new.append((size, -mag, Layer("", level, op, mag, qubits)))
        new.sort(key=lambda t: (t[0], t[1]))
        for _, _, L in new:
            L.name = f"C{level}." + pl.label(max(L.op, key=lambda p: abs(L.op[p])), n).replace("I", "_")
            layers.append(L)
        if verbose:
            print(f"level {level}: {len(terms)} strings, {len(new)} new classes, total {len(layers)}")
        if len(layers) >= K:
            break
        C = pl.scale(pl.commutator(H, pl.commutator(H, C)), -1)
    return layers[:K]
