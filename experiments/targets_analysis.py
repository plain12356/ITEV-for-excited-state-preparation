"""Analysis + figures for the targeting study: delta sweep, multi-start, second model, VQD.
Writes results/targets_summary.json and figures/targets_sweep.pdf, figures/vqd.pdf."""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import models as md, pauli as pl
from sidvite.excited import sector_basis

R, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
C = {6.0: "#1baf7a", 8.0: "#2a78d6", 10.0: "#eb6834"}
INK2, GRID = "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "savefig.bbox": "tight",
                     "mathtext.fontset": "cm"})
load = lambda d: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, d, "*.json")))]
_spec = {}


def spectrum(L, W, seed):
    if (L, W, seed) not in _spec:
        basis = sector_basis(L)
        H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed))
        _spec[(L, W, seed)] = np.linalg.eigvalsh(pl.matrix(H, L)[basis][:, basis].toarray())
    return _spec[(L, W, seed)]


def from_main(d):
    """Convert a results/excited SI record (delta = 0) to the targets format."""
    ev = spectrum(d["L"], d["W"], d["seed"])
    k = int(np.argmin(np.abs(ev - d["E_k"])))
    t = int(np.argmin(np.abs(ev)))
    E = float(d["hist"]["E"][-1])
    return dict(model="heis", L=d["L"], W=d["W"], seed=d["seed"], f=float(-ev[0] / (ev[-1] - ev[0])), rank=0,
                delta=0.0, converged=d["converged"], var=d["var"], E=E, k=k, t=t, levels_off=abs(k - t),
                dE=abs(E - ev[k]), F=d["F"], circuits=d["circuits"], E0=float(ev[0]), Emax=float(ev[-1]),
                gap_local=float(min(abs(ev[k] - ev[j]) for j in (k - 1, k + 1) if 0 <= j < len(ev))))


def med(x):
    x = np.asarray(x, float)
    return float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))


def bracket(d):
    """True if the reached level is one of the two levels bracketing delta (the closest level on
    either side), i.e. the correct shift-invert outcome for one of the two signs."""
    ev = spectrum(d["L"], d["W"], d["seed"])
    nb = int(np.searchsorted(ev, d["delta"]))       # first level above delta
    return d["k"] in (nb - 1, nb)


summ = {}
# ------------------------------------------------------------------ delta sweep
sweep = [d for d in load("targets_heis_sweep") if d["method"] == "SI"]
main = [from_main(d) for d in load("excited") if d["method"] == "SI" and d["W"] >= 6]
allr = sweep + main
fr_of = lambda d: d["f"] if d in sweep else 0.5          # main runs plotted at f = 0.5 (delta = 0)
rows = []
for f in sorted({d["f"] for d in sweep}) + [0.5]:
    grp = [d for d in allr if (d in main and f == 0.5) or (d in sweep and d["f"] == f)]
    c = [d for d in grp if d["converged"]]
    rows.append(dict(f=f, n=len(grp), conv=len(c), hit=sum(d["levels_off"] == 0 for d in grp),
                     bracket=sum(bracket(d) for d in grp),
                     within1=sum(d["levels_off"] <= 1 for d in grp),
                     dE_med=float(np.median([d["dE"] for d in c])) if c else None,
                     dE_max=float(max(d["dE"] for d in c)) if c else None,
                     infid_med=float(np.median([1 - d["F"] for d in c])) if c else None,
                     circ_med=float(np.median([d["circuits"] for d in c])) if c else None,
                     off_med=float(np.median([d["levels_off"] for d in grp])),
                     off_max=int(max(d["levels_off"] for d in grp))))
rows.sort(key=lambda r: r["f"])
summ["sweep"] = rows
csw = [d for d in allr if d["converged"]]
summ["sweep_all"] = dict(n=len(allr), conv=len(csw), dE_med=float(np.median([d["dE"] for d in csw])),
                         dE_max=float(max(d["dE"] for d in csw)),
                         dE_over_gap_max=float(max(d["dE"] / d["gap_local"] for d in csw)),
                         hit=sum(d["levels_off"] == 0 for d in allr), bracket=sum(bracket(d) for d in allr), within1=sum(d["levels_off"] <= 1 for d in allr),
                         within2=sum(d["levels_off"] <= 2 for d in allr))

# ------------------------------------------------------------------ multi-start at delta = 0
ms = {}
for d in load("targets_heis_multistart"):
    ms.setdefault((d["W"], d["seed"]), []).append(d)
mrows = []
for d in main:
    key = (d["W"], d["seed"])
    if key not in ms:
        continue
    cands = [d] + sorted(ms[key], key=lambda x: x["rank"])
    conv = [x for x in cands if x["converged"]]
    pick = min(conv, key=lambda x: abs(x["E"])) if conv else min(cands, key=lambda x: x["var"])
    mrows.append(dict(W=d["W"], seed=d["seed"], single_off=d["levels_off"], single_conv=d["converged"],
                      multi_off=pick["levels_off"], multi_conv=pick["converged"], pick_rank=pick["rank"],
                      cost_single=d["circuits"], cost_multi=float(sum(x["circuits"] for x in cands)),
                      n_cand=len(cands)))
if mrows:
    summ["multistart"] = dict(rows=mrows, n=len(mrows),
                              single_hit=sum(r["single_off"] == 0 for r in mrows),
                              multi_hit=sum(r["multi_off"] == 0 for r in mrows),
                              single_within1=sum(r["single_off"] <= 1 for r in mrows),
                              multi_within1=sum(r["multi_off"] <= 1 for r in mrows),
                              single_conv=sum(r["single_conv"] for r in mrows),
                              multi_conv=sum(r["multi_conv"] for r in mrows),
                              cost_ratio_med=float(np.median([r["cost_multi"] / r["cost_single"] for r in mrows])),
                              single_off_med=float(np.median([r["single_off"] for r in mrows])),
                              multi_off_med=float(np.median([r["multi_off"] for r in mrows])))

# ------------------------------------------------------------------ second model
rf = load("targets_rfim")
if rf:
    out = {}
    for m in ("SI", "FOLD"):
        for W in sorted({d["W"] for d in rf}):
            g = [d for d in rf if d["method"] == m and d["W"] == W]
            c = [d for d in g if d["converged"]]
            out[f"{m}_W{W:g}"] = dict(n=len(g), conv=len(c),
                                      dE_med=float(np.median([d["dE"] for d in c])) if c else None,
                                      infid_med=float(np.median([1 - d["F"] for d in g])) if g else None,
                                      circ_med=float(np.median([d["circuits"] for d in c])) if c else None,
                                      hit=sum(d["levels_off"] == 0 for d in g),
                                      off_med=float(np.median([d["levels_off"] for d in g])) if g else None,
                                      layers_med=float(np.median([d["layers"] for d in g])) if g else None,
                                      frac_med=float(np.median([(d["E_k"] - d["E0"]) / (d["Emax"] - d["E0"]) for d in g])) if g else None,
                                      D=g[0]["D"] if g else None)
    summ["rfim"] = out
    summ["rfim_rows"] = [{k: d[k] for k in ("method", "W", "seed", "converged", "k", "t", "levels_off", "dE", "F",
                                             "circuits", "layers", "var", "D")} for d in rf]

# ------------------------------------------------------------------ VQD
p = os.path.join(R, "vqd_compare.json")
if os.path.exists(p):
    vq = json.load(open(p))
    tg = [(r, t) for r in vq for t in r["targets"]]
    summ["vqd_low"] = dict(
        n_real=len(vq), n=len(tg),
        si_conv=sum(t["si"]["converged"] for _, t in tg), vqd_conv=sum(t["vqd"]["converged"] for _, t in tg),
        si_hit=sum(t["si"]["k"] == t["n"] for _, t in tg), vqd_hit=sum(t["vqd"]["k"] == t["n"] for _, t in tg),
        si_dE_med=float(np.median([t["si"]["dE"] for _, t in tg if t["si"]["converged"]])),
        vqd_dE_med=float(np.median([t["vqd"]["dE"] for _, t in tg])),
        si_circ_med=float(np.median([t["si"]["circuits"] for _, t in tg])),
        vqd_circ_cum_med=float(np.median([t["vqd"]["circuits_cum"] for _, t in tg])),
        ratio_med=float(np.median([t["si"]["circuits"] / t["vqd"]["circuits_cum"] for _, t in tg])),
        by_W={f"{W:g}": dict(si_hit=sum(t["si"]["k"] == t["n"] for r, t in tg if r["W"] == W),
                             vqd_hit=sum(t["vqd"]["k"] == t["n"] for r, t in tg if r["W"] == W),
                             n=sum(1 for r, t in tg if r["W"] == W),
                             si_k=[t["si"]["k"] for r, t in tg if r["W"] == W])
              for W in sorted({r["W"] for r in vq})})
p = os.path.join(R, "vqd_deep.json")
if os.path.exists(p):
    dp = json.load(open(p))
    summ["vqd_deep"] = [dict(W=r["W"], seed=r["seed"], jmax=r["jmax"], layers=r["layers"],
                             si_k=r["si"]["k"], si_conv=r["si"]["converged"], si_off=r["si"]["levels_from_target"],
                             si_circ=r["si"]["circuits"], si_dE=r["si"]["dE"],
                             vqd_prefix=r["vqd"]["correct_prefix"], vqd_last_k=r["vqd"]["last_k"],
                             vqd_last_var=r["vqd"]["last_var"], vqd_last_dE=r["vqd"]["last_dE"],
                             vqd_distinct=r["vqd"]["distinct"], vqd_circ=r["vqd"]["circuits"],
                             vqd_conv_states=sum(x["var"] < 1e-6 for x in r["chain"]),
                             vqd_max_var=r["vqd"]["max_var"]) for r in dp]

json.dump(summ, open(os.path.join(R, "targets_summary.json"), "w"), indent=1)

# ------------------------------------------------------------------ figure: delta sweep
fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.95), gridspec_kw={"wspace": 0.55, "width_ratios": [1.15, 1, 1, 1]})
# (a) one realization: spectrum and prepared states
ex = (8.0, 0)
ev = spectrum(12, *ex)
ax = axs[0]
ax.plot(np.arange(len(ev)), ev, "-", color="#b8b7b1", lw=0.8, zorder=1)
pts = [d for d in allr if (d["W"], d["seed"]) == ex]
for d in sorted(pts, key=lambda x: x["delta"]):
    ax.axhline(d["delta"], color=INK2, lw=0.4, ls=":", zorder=0)
    ax.plot(d["k"], ev[d["k"]], "o", ms=3.5, color=C[8.0], mec="white", mew=0.5, zorder=3)
ax.set_xlabel("level index $n$"); ax.set_ylabel(r"$E_n$")
ax.set_title("(a)", loc="left", fontsize=8)
fx = sorted({r["f"] for r in rows})
for W in (6.0, 8.0, 10.0):
    g = lambda f: [d for d in allr if d["W"] == W and ((d in main and f == 0.5) or (d in sweep and d["f"] == f))]
    axs[1].plot(fx, [np.mean([d["converged"] for d in g(f)]) for f in fx], "o-", ms=3, color=C[W], label=f"$W={W:g}$")
    m_ = [med([d["dE"] for d in g(f) if d["converged"]] or [np.nan]) for f in fx]
    axs[2].errorbar(np.array(fx) + (W - 8) * 0.008, [m[0] for m in m_], yerr=[[m[0] - m[1] for m in m_], [m[2] - m[0] for m in m_]],
                    fmt="o", ms=3, color=C[W], capsize=1.5, lw=0.7)

axs[1].set_ylabel("converged fraction"); axs[1].set_ylim(-0.05, 1.05); axs[1].legend(frameon=False, loc="lower left")
axs[2].set_yscale("log"); axs[2].set_ylabel(r"$|E-E_n|$ (converged)")
gp = lambda f: [d for d in allr if (d in main and f == 0.5) or (d in sweep and d["f"] == f)]
for key, lab, mk, col in ((lambda d: d["levels_off"] <= 2, r"within 2 levels", "^", "#9a9a95"),
                          (bracket, r"bracketing $\delta$", "s", "#6250d6"),
                          (lambda d: d["levels_off"] == 0, "closest level", "o", "#2a2a28")):
    axs[3].plot(fx, [np.mean([key(d) for d in gp(f)]) for f in fx], mk + "-", ms=3, color=col, label=lab)
axs[3].set_ylabel("fraction of runs"); axs[3].set_ylim(-0.05, 1.5); axs[3].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axs[3].legend(frameon=False, loc="upper center", fontsize=6, ncol=1, handlelength=1.6, borderaxespad=0.2)
for ax, t in zip(axs[1:], "bcd"):
    ax.set_xlabel(r"target $\nu$"); ax.set_xticks([0.1, 0.5, 0.9]); ax.set_title(f"({t})", loc="left", fontsize=8)
for ax in axs:
    ax.grid(color=GRID, lw=0.4)
fig.savefig(os.path.join(FIG, "targets_sweep.pdf")); fig.savefig(os.path.join(FIG, "targets_sweep.png"), dpi=200)
plt.close(fig)
print(json.dumps({k: v for k, v in summ.items() if k not in ("rfim_rows",)}, indent=1, default=float)[:6000])
