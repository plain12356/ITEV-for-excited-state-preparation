"""Figures + summary for the excited-state benchmark (results/excited/*.json)."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

C_SI, C_FOLD, C_HYB, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#e4e3df"
CAT = {"energies": "#9a9a95", "force": "#1baf7a", "metric": "#2a78d6", "trials": "#eda100", "probe": "#6250d6"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                     "savefig.bbox": "tight", "mathtext.fontset": "cm"})


def load(method):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, "excited", f"{method}_L*.json")))]


def med_iqr(ys):
    ys = np.asarray(ys, float)
    return np.median(ys), np.percentile(ys, 25), np.percentile(ys, 75)


def summary(si, fo):
    Ws = sorted({d["W"] for d in si}, reverse=True)
    rows = []
    for W in Ws:
        a = [d for d in si if d["W"] == W]
        b = {d["seed"]: d for d in fo if d["W"] == W}
        both = [(d, b[d["seed"]]) for d in a if d["seed"] in b and d["converged"] and b[d["seed"]]["converged"]]
        rows.append(dict(
            W=W, n=len(a),
            si_conv=sum(d["converged"] for d in a), fold_conv=sum(d["converged"] for d in b.values()),
            si_med_infid=float(np.median([1 - d["F"] for d in a])),
            fold_med_infid=float(np.median([1 - d["F"] for d in b.values()])) if b else None,
            si_med_dE=float(np.median([d["dE_rel"] for d in a])),
            si_frac_closest=float(np.mean([d["n_closer"] == 0 for d in a])),
            si_med_layers=float(np.median([d["layers"] for d in a])),
            si_med_circ_conv=float(np.median([d["circuits"] for d in a if d["converged"]])) if any(d["converged"] for d in a) else None,
            fold_med_circ_conv=float(np.median([d["circuits"] for d in b.values() if d["converged"]])) if any(d["converged"] for d in b.values()) else None,
            ratio_circ_both=float(np.median([y["circuits"] / x["circuits"] for x, y in both])) if both else None,
            n_both=len(both),
            si_metric_share=float(np.median([d["ledger"]["metric"] / d["circuits"] for d in a])),
            S_mid=float(np.median([d["S"] for d in a])), S_gs=float(np.median([d["S_gs"] for d in a])),
            si_med_wall=float(np.median([d["wall"] for d in a]))))
    return rows


def fig_sweep(si, fo, hy=None):
    Ws = sorted({d["W"] for d in si})
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2), gridspec_kw={"wspace": 0.38})
    series = [(si, C_SI, "shift-invert", -0.15), (fo, C_FOLD, "folded", 0.0)]
    if hy:
        series.append((hy, C_HYB, "fold-then-invert", 0.15))
    for data, col, lab, dx in series:
        Wd = [W for W in Ws if any(d["W"] == W for d in data)]
        conv = [np.mean([d["converged"] for d in data if d["W"] == W]) for W in Wd]
        axs[0].plot(np.array(Wd) + dx, conv, "o-", color=col, ms=3.5, label=lab)
        for i, W in enumerate(Wd):
            inf = [max(1 - d["F"], 1e-9) for d in data if d["W"] == W]
            m, lo, hi = med_iqr(inf)
            axs[1].errorbar(W + dx, m, yerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=3.5, capsize=2, lw=0.8)
            cc = [d["circuits"] for d in data if d["W"] == W and d["converged"]]
            if cc:
                m, lo, hi = med_iqr(cc)
                axs[2].errorbar(W + dx, m, yerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=3.5, capsize=2, lw=0.8)
    axs[0].set_ylabel("converged fraction"); axs[0].set_ylim(-0.05, 1.42); axs[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axs[1].set_yscale("log"); axs[1].set_ylabel(r"$1-\mathcal{F}$")
    axs[2].set_yscale("log"); axs[2].set_ylabel("circuits (converged runs)")
    axs[0].legend(frameon=False, loc="upper left", borderaxespad=0.2)
    for ax, t in zip(axs, "abc"):
        ax.set_xlabel(r"$W/J$"); ax.grid(color=GRID, lw=0.4)
        ax.set_xticks(Ws if t != "c" else [W for W in Ws if W >= 6])
        ax.set_title(f"({t})", loc="left", fontsize=8)
    fig.savefig(os.path.join(FIG, "excited_sweep.pdf")); fig.savefig(os.path.join(FIG, "excited_sweep.png"), dpi=200)
    plt.close(fig)


def fig_traces(si, fo, W=6.0):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for data, col, lab in ((si, C_SI, "shift-invert"), (fo, C_FOLD, "folded")):
        for i, d in enumerate([d for d in data if d["W"] == W]):
            h = d["hist"]
            ax.loglog(np.maximum(h["circuits"], 1), np.maximum(h["var"], 1e-9), color=col, lw=0.8, alpha=0.8,
                      label=lab if i == 0 else None)
    ax.axhline(1e-6, color=INK2, lw=0.6, ls="--")
    ax.set_xlabel("cumulative circuits"); ax.set_ylabel(r"$\sigma_H^2$")
    ax.grid(color=GRID, lw=0.4); ax.legend(frameon=False)
    fig.savefig(os.path.join(FIG, f"excited_traces_W{W:g}.pdf")); fig.savefig(os.path.join(FIG, f"excited_traces_W{W:g}.png"), dpi=200)
    plt.close(fig)


def fig_ledger(si, fo):
    fig, ax = plt.subplots(figsize=(3.4, 1.4))
    rows = []
    for data, lab in ((si, "shift-invert"), (fo, "folded")):
        conv = [d for d in data if d["converged"]] or data
        tot = {k: np.median([d["ledger"].get(k, 0) / d["circuits"] for d in conv]) for k in CAT}
        rows.append((lab, tot))   # medians of per-run shares; they need not sum exactly to 1
    for i, (lab, sh) in enumerate(rows):
        left = 0
        for k, col in CAT.items():
            ax.barh(i, sh[k] * 100, left=left, color=col, height=0.6, edgecolor="white", linewidth=1,
                    label=k if i == 0 else None)
            if sh[k] > 0.08:
                ax.text(left + sh[k] * 50, i, (f"{sh[k] * 100:.1f}%" if sh[k] > 0.2 else f"{sh[k] * 100:.0f}%"), ha="center", va="center", color="white", fontsize=6.5)
            left += sh[k] * 100
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("median share of circuits (%)"); ax.set_xlim(0, 100)
    names = {"energies": "energies", "force": "forces", "metric": "metric", "trials": "step trials", "probe": "sign probe"}
    hs, ls = ax.get_legend_handles_labels()
    ax.legend(hs, [names[l] for l in ls], frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.45, 1.02), fontsize=6,
              handlelength=1.2, columnspacing=0.8)
    fig.savefig(os.path.join(FIG, "excited_ledger.pdf")); fig.savefig(os.path.join(FIG, "excited_ledger.png"), dpi=200)
    plt.close(fig)


def fig_conditioning():
    path = os.path.join(RES, "conditioning.json")
    if not os.path.exists(path):
        return None
    rows = json.load(open(path))
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    Ls = sorted({r["L"] for r in rows})
    out = {}
    for key, col, lab, mk in (("kappa_F", C_FOLD, r"folded, $\kappa_{\rm F}$", "s"),
                              ("kappa_SI", C_SI, r"shift-invert, $\kappa_{\rm SI}$", "o")):
        dims, med, lo, hi = [], [], [], []
        for L in Ls:
            v = [r[key] for r in rows if r["L"] == L]
            dims.append([r["dim"] for r in rows if r["L"] == L][0])
            med.append(np.median(v)); lo.append(np.percentile(v, 25)); hi.append(np.percentile(v, 75))
        med, lo, hi = map(np.array, (med, lo, hi))
        ax.errorbar(dims, med, yerr=[med - lo, hi - med], fmt=mk + "-", color=col, ms=4, capsize=2, lw=1, label=lab)
        out[key] = dict(dims=dims, median=med.tolist())
    d = np.array(out["kappa_F"]["dims"], float)
    slope = np.polyfit(np.log(d), np.log(out["kappa_F"]["median"]), 1)[0]
    out["kappa_F_slope_vs_dim"] = float(slope)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"sector dimension $D$  ($L=$" + ",".join(str(L) for L in Ls) + ")")
    ax.set_ylabel("condition number")
    ax.grid(color=GRID, lw=0.4)
    ax.legend(frameon=False, loc="center right")
    ax.text(0.03, 0.95, rf"$\kappa_{{\rm F}}\propto D^{{{slope:.2f}}}$", transform=ax.transAxes, va="top")
    fig.savefig(os.path.join(FIG, "conditioning.pdf")); fig.savefig(os.path.join(FIG, "conditioning.png"), dpi=200)
    plt.close(fig)
    return out




if __name__ == "__main__":
    si, fo, hy = load("SI"), load("FOLD"), load("HYB")
    out = {}
    if os.path.exists(os.path.join(RES, "validation.json")):
        out["validation"] = json.load(open(os.path.join(RES, "validation.json")))
    if si:
        out["excited"] = summary(si, fo)
        if hy:
            out["hybrid"] = summary(hy, fo)
        fig_sweep(si, fo, hy)
        for W in sorted({d["W"] for d in si}):
            fig_traces(si, fo, W)
        if fo:
            fig_ledger(si, fo)
    out["conditioning"] = fig_conditioning()
    json.dump(out, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    print(json.dumps(out.get("excited", []), indent=1))


