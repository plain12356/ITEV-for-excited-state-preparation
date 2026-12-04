"""Equal-budget comparison: number of realizations (L = 12, W >= 6, 18 in total) that have converged
(sigma_H^2 < 1e-6) within a given number of circuits, for the shift-invert, folded and fold-then-invert
flows. Reads results/excited/*.json (or $SIDVITE_RES/excited) -> figures/budget.pdf/.png."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("SIDVITE_RES", os.path.join(ROOT, "results"))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
C_SI, C_FOLD, C_HYB, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                     "savefig.bbox": "tight", "mathtext.fontset": "cm"})


def load(method):
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(RES, "excited", f"{method}_L12_*.json"))]
    return [r for r in runs if r["W"] >= 6]


def counts(runs, budgets):
    c = np.array(sorted(r["circuits"] for r in runs if r["converged"]))
    return np.searchsorted(c, budgets, side="right")


if __name__ == "__main__":
    series = [("HYB", C_HYB, "fold-then-invert", 2.6, 1), ("FOLD", C_FOLD, "folded", 1.0, 2), ("SI", C_SI, "shift-invert", 1.8, 3)]
    budgets = np.logspace(5, 10, 800)
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    table = {}
    for m, col, lab, lw, z in series:
        runs = load(m)
        n = len(runs)
        y = counts(runs, budgets)
        ax.step(budgets, y, where="post", color=col, lw=lw, zorder=z, solid_capstyle="butt")
        ax.text(budgets[-1] * 1.15, y[-1] + (0.45 if m == "HYB" else 0.0), lab, color=col, va="center", fontsize=7)
        table[m] = {f"{b:.0e}": int(counts(runs, np.array([b]))[0]) for b in (1e7, 1e8, 3e8, 1e9)}
        table[m]["n"] = n
    ax.axhline(18, color=INK2, lw=0.6, ls="--")
    ax.text(10 ** 5.1, 18.4, "all 18 realizations", color=INK2, fontsize=6.5, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(1e5, 1e10)
    ax.set_ylim(0, 20)
    ax.set_yticks([0, 5, 10, 15, 18])
    ax.set_xlabel("circuit budget")
    ax.set_ylabel("converged realizations")
    ax.grid(color=GRID, lw=0.4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.savefig(os.path.join(FIG, "budget.pdf")); fig.savefig(os.path.join(FIG, "budget.png"), dpi=300)
    json.dump(table, open(os.path.join(RES, "budget_summary.json"), "w"), indent=1)
    print(json.dumps(table))
