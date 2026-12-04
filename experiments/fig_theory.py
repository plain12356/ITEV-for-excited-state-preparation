"""Figure + summary for results/theory_checks.json and the refined kappa_F scaling."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
C_SI, C_FOLD, C3, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "savefig.bbox": "tight",
                     "mathtext.fontset": "cm"})
d = json.load(open(os.path.join(R, "theory_checks.json")))
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw={"wspace": 0.42})

# (a) HS cost vs linear update
B = d["B"]["rows"]
dt = np.array([r["dtau"] for r in B])
a1 = np.abs([r["hs_minus_R"] for r in B])
a2 = np.array([r["hs_min_rel_dev"] for r in B]) * dt
ax = axs[0]
ax.loglog(dt, a1, "o-", color=C_SI, ms=3.5, label=r"$|\mathcal{D}^2/d\tau^2-R^*|$")
ax.loglog(dt, a2, "s-", color=C_FOLD, ms=3.5, label=r"$\|\Delta\theta_{\rm HS}-d\tau\,\dot\theta^*\|/\|\dot\theta^*\|$")
ax.loglog(dt, a1[0] * (dt / dt[0]), ":", color=INK2, lw=0.7)
ax.loglog(dt, a2[0] * (dt / dt[0]) ** 2, ":", color=INK2, lw=0.7)
ax.text(dt[4] * 0.6, a1[4] * 5, r"$\propto d\tau$", fontsize=7, color=INK2)
ax.text(dt[3] * 1.5, a2[3] * 0.06, r"$\propto d\tau^2$", fontsize=7, color=INK2)
ax.set_xlabel(r"$d\tau$"); ax.set_ylabel("deviation"); ax.legend(frameon=False, loc="lower right", fontsize=6)

# (b) descent identity
rows = d["A_rows"]
pred = -np.array([r["pred"] for r in rows]); meas = -np.array([r["rate"] for r in rows])
ax = axs[1]
ax.loglog(pred, meas, "o", color=C_SI, ms=2.2, alpha=0.6)
lim = [min(pred.min(), meas.min()) * 0.5, max(pred.max(), meas.max()) * 2]
ax.loglog(lim, lim, "-", color=INK2, lw=0.6)
ax.set_xlabel(r"$(2/q)(1-\rho)R_0$"); ax.set_ylabel(r"$-d(sf)/d\tau$ (finite diff.)")

# (c) exact-flow step counts vs D
C = d["C"]
Ls = sorted({r["L"] for r in C})
dims = [next(r["dim"] for r in C if r["L"] == L) for L in Ls]
ax = axs[2]
fits = {}
for key, col, lab, mk in (("N_F", C_FOLD, "folded", "s"), ("N_SI", C_SI, "shift-invert", "o")):
    med = np.array([np.median([r[key] for r in C if r["L"] == L]) for L in Ls])
    lo = np.array([np.percentile([r[key] for r in C if r["L"] == L], 25) for L in Ls])
    hi = np.array([np.percentile([r[key] for r in C if r["L"] == L], 75) for L in Ls])
    ax.errorbar(dims, med, yerr=[med - lo, hi - med], fmt=mk + "-", color=col, ms=3.5, capsize=2, lw=1, label=lab)
    fits[key] = dict(dims=dims, median=med.tolist(), slope=float(np.polyfit(np.log(dims), np.log(med), 1)[0]))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"sector dimension $D$"); ax.set_ylabel("Euler steps (exact flow)")
ax.legend(frameon=False, loc="center right")
for a, t in zip(axs, "abc"):
    a.grid(color=GRID, lw=0.4); a.set_title(f"({t})", loc="left", fontsize=8)
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "figures", "theory_checks.pdf")); fig.savefig(os.path.join(ROOT, "figures", "theory_checks.png"), dpi=200)

# refined scaling: kappa_F / L vs D (Delta ~ sqrt(L)/D, B ~ L  =>  kappa_F ~ L D^2)
cond = json.load(open(os.path.join(R, "conditioning.json")))
Ls2 = sorted({r["L"] for r in cond})
D2 = [next(r["dim"] for r in cond if r["L"] == L) for L in Ls2]
mF = [np.median([r["kappa_F"] for r in cond if r["L"] == L]) for L in Ls2]
mFL = [np.median([r["kappa_F"] / r["L"] for r in cond if r["L"] == L]) for L in Ls2]
summ = dict(A=d["A"], B={k: v for k, v in d["B"].items() if k != "rows"}, steps=fits,
            kappaF_slope=float(np.polyfit(np.log(D2), np.log(mF), 1)[0]),
            kappaF_over_L_slope=float(np.polyfit(np.log(D2), np.log(mFL), 1)[0]),
            C_iter_match=[sum(1 for r in C if "N_SI_iter" in r and abs(r["N_SI_iter"] - r["N_SI"]) <= 1),
                          sum(1 for r in C if "N_SI_iter" in r)],
            D=dict((m, dict(kF_conv=float(np.median([x["kappa_F"] for x in d["D"] if x["method"] == m and x["converged"]])),
                            kF_fail=float(np.median([x["kappa_F"] for x in d["D"] if x["method"] == m and not x["converged"]]))))
                   for m in ("SI", "FOLD", "HYB")),
            E_max_relerr=max(abs(e["rel_gap"] - e["formula"]) / e["formula"] for e in d["E"]),
            E=d["E"])
json.dump(summ, open(os.path.join(R, "theory_summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k != "E"}, indent=1, default=float))
