"""Figure: structure of one grown shift-invert circuit (disordered Heisenberg chain, L=12, W=10, seed 1).
Each column is one layer exp(-i theta_k G_k) in the order it was appended. Markers show the support:
filled = sites where the strings act with X or Y (the hopping sites), open = sites with Z only.
Output: figures/circuit_structure.pdf"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import models as md, pauli as pl
from sidvite.schedule import build_schedule

plt.rcParams.update({"font.family": "serif", "font.size": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.linewidth": 0.6, "savefig.bbox": "tight", "mathtext.fontset": "cm"})
INK, INK2, WIRE = "#1f1e1c", "#52514e", "#c9c8c3"
TYPES = {  # colour, marker, legend label
    "nn": ("#2a78d6", "o", r"nearest-neighbor hop, $Y_iX_{i+1}-X_iY_{i+1}$"),
    "far": ("#1baf7a", "s", r"longer hop, $Y_iX_j-X_iY_j$"),
    "z": ("#eda100", "D", r"hop with $Z$ factors, e.g. $Z_iY_{i+1}X_{i+2}-Z_iX_{i+1}Y_{i+2}$"),
    "pair": ("#6250d6", "^", r"pair hop (4 or 8 strings)"),
}

f = os.path.join(ROOT, "results", "excited", "SI_L12_W10_s1.json")
r = json.load(open(f))
L = r["L"]
H = md.heisenberg_chain(L, md.disorder_fields(L, r["W"], r["seed"]))
H0 = md.bitstring_field(L, r["b"])
G = md.symmetry_group(H, H0, md.chain_permutations(L, False))
sch = build_schedule(H, H0, L, G, u1=True, K=150, max_level=4)[: r["layers"]]
bits = [(r["b"] >> j) & 1 for j in range(L)]


def kind(layer):
    labs = [pl.label(P, L) for P in layer.op]
    if len(labs) > 2:
        return "pair"
    if any("Z" in s for s in labs):
        return "z"
    q = layer.qubits
    return "nn" if q[-1] - q[0] == 1 else "far"


K = len(sch)
x0 = 2  # first layer column; column 0 holds the bitstring X gates
fig, ax = plt.subplots(figsize=(7.0, 2.35))
for q in range(L):
    ax.plot([-0.8, x0 + K - 0.2], [q, q], color=WIRE, lw=0.6, zorder=0)
    ax.text(-1.2, q, rf"$q_{{{q}}}$", ha="right", va="center", fontsize=7, color=INK2)
for q in range(L):
    if bits[q]:
        ax.add_patch(plt.Rectangle((-0.45, q - 0.38), 0.9, 0.76, fc="white", ec=INK, lw=0.7, zorder=3))
        ax.text(0, q, "X", ha="center", va="center", fontsize=6.5, zorder=4)
levels = [l.level for l in sch]
ax.text(-1.2, -1.0, "level", ha="right", va="center", fontsize=7, color=INK2)
for lv in sorted(set(levels)):
    ks = [k for k, v in enumerate(levels) if v == lv]
    ax.text(x0 + (ks[0] + ks[-1]) / 2, -1.0, str(lv), ha="center", va="center", fontsize=7, color=INK2)
    if ks[0] > 0:
        ax.axvline(x0 + ks[0] - 0.5, color=INK2, lw=0.5, ls=(0, (3, 3)), zorder=0)
for k, layer in enumerate(sch):
    x = x0 + k
    col, mk, _ = TYPES[kind(layer)]
    labs = [pl.label(P, L) for P in layer.op]
    hop = [q for q in layer.qubits if any(s[q] in "XY" for s in labs)]
    zon = [q for q in layer.qubits if q not in hop]
    ax.plot([x, x], [min(layer.qubits), max(layer.qubits)], color=col, lw=1.1, zorder=1)
    ax.plot([x] * len(hop), hop, mk, color=col, ms=3.6, mew=0.6, mec="white", zorder=2)
    if zon:
        ax.plot([x] * len(zon), zon, mk, color=col, mfc="white", ms=3.4, mew=0.8, zorder=2)
ax.set_ylim(L - 0.4, -1.4)
ax.set_xlim(-2.2, x0 + K)
ticks = [1] + list(range(10, K + 1, 10))
ax.set_xticks([x0 + t - 1 for t in ticks])
ax.set_xticklabels([str(t) for t in ticks])
ax.set_yticks([])
ax.text(0, L - 0.1, r"$|b\rangle$", ha="center", va="top", fontsize=7, color=INK2)
ax.set_xlabel(r"layer index $k$ (order of appending)", labelpad=2)
for s in ("left", "right", "top"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_bounds(x0, x0 + K - 1)
handles = [Line2D([0], [0], color=c, marker=m, lw=1.1, ms=4, mec="white", mew=0.6) for c, m, _ in TYPES.values()]
ax.legend(handles, [t[2] for t in TYPES.values()], ncol=2, frameon=False, loc="lower center",
          bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=1.8)
ax.text(-2.2, -2.9, "(a)", ha="left", va="center", fontsize=8)
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "figures", "circuit_structure.pdf"))
fig.savefig(os.path.join(ROOT, "figures", "circuit_structure.png"), dpi=200)
cnt = {t: sum(kind(l) == t for l in sch) for t in TYPES}
print("layers", K, "levels", sorted({l.level for l in sch}), cnt, "bits", "".join(map(str, bits)),
      "rotations", sum(len(l.op) for l in sch))
