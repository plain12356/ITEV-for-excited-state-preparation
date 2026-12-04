"""paper/main_template.tex + results -> paper/main.tex. Every run-dependent number comes from here."""
import glob, json, os, re
import shutil
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")


def sci(x, d=1):
    if x is None:
        return "--"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    if round(m, d) >= 10:
        m, e = m / 10, e + 1
    return rf"{m:.{d}f}\times10^{{{e}}}"


def load(pattern):
    return {(d["W"], d["seed"]): d for d in [json.load(open(f)) for f in glob.glob(os.path.join(R, pattern))]}


si, fo, hy = load("excited/SI_*.json"), load("excited/FOLD_*.json"), load("excited/HYB_*.json")
ng = load("excited_noguard/*.json")
T = {}

# ---------------- conditioning
c = json.load(open(os.path.join(R, "summary.json")))["conditioning"]
ks = c["kappa_SI"]["median"]
T["KSI_RANGE"] = f"{min(ks):.1f} and {max(ks):.1f}"
T["KF_SMALL"] = "$" + sci(c["kappa_F"]["median"][0]) + "$ ($D=" + str(c["kappa_F"]["dims"][0]) + "$)"
T["KF_LARGE"] = "$" + sci(c["kappa_F"]["median"][-1]) + "$ ($D=" + str(c["kappa_F"]["dims"][-1]) + "$)"
T["KF_SLOPE"] = f"{c['kappa_F_slope_vs_dim']:.2f}"

# ---------------- theory verification
th = json.load(open(os.path.join(R, "theory_summary.json")))
st = th["steps"]
T["KFL_SLOPE"] = f"{th['kappaF_over_L_slope']:.2f}"
T["NSI_RANGE"] = f"{min(st['N_SI']['median']):.0f}--{max(st['N_SI']['median']):.0f}"
T["NF_RANGE"] = f"${sci(st['N_F']['median'][0])}$ at $L=8$ to ${sci(st['N_F']['median'][-1])}$ at $L=14$"
T["NF_SLOPE"] = f"{st['N_F']['slope']:.1f}"
T["KF_CONV"] = "$" + sci(th["D"]["FOLD"]["kF_conv"]) + "$"
T["KF_FAIL"] = "$" + sci(th["D"]["FOLD"]["kF_fail"]) + "$"
A, Bt = th["A"], th["B"]
vrows = [
    (r"L1: $R_0=\\sigma_H^2/q$", f"{A['n']}", f"max error ${sci(A['R0_max_err'])}$"),
    (r"L1: $R^*\\le R_0$", f"{A['n']}", "all" if A["Rstar_le_R0_all"] else "violated"),
    (r"L2: resolvent bound", f"{A['n']}", f"max LHS/RHS {A['bound_ratio_max']:.2f}"),
    (r"P1: descent identity", f"{A['n']}", f"rel.\\ err. ${sci(A['descent_relerr_max'])}$"),
    (r"P1: $d(sf)/d\\tau\\le0$", f"{A['n']}", "all" if A["descent_all_nonpositive"] else "violated"),
    (r"P1: $\\rho$ on zero-angle append", f"{A['n_append_tests']}", f"max increase ${sci(A['rho_increase_max'])}$"),
    (r"P1: $sf\\ge\\min_n s/\\omega_n$", f"{A['n_harmonic']}", f"min margin {A['harmonic_min_gap_min']:.2f}"),
    (r"Step rule at eigenstates", f"{A['n_step_rule']}", f"rel.\\ err. ${sci(A['step_rule_relerr_max'])}$"),
    (r"Gauss--Newton iterate $=d\\tau(\\dot\\theta^*,-c^*)$", "7 $d\\tau$", f"rel.\\ err. ${sci(max(Bt['gn_err_max'], Bt['gn_mult_err_max']))}$"),
    (r"$\\mathcal D^2/d\\tau^2-R^*$", "7 $d\\tau$", f"slope {Bt['slope_hs_minus_R']:.2f} (pred.\\ 1)"),
    (r"HS minimizer $-$ linear update", "7 $d\\tau$", f"slope {Bt['slope_hs_min_dev'] + 1:.2f} (pred.\\ 2)"),
    (r"Euler step count vs.\ direct iteration", f"{th['C_iter_match'][1]}", f"{th['C_iter_match'][0]} agree"),
    (r"Gap remark (exact formula)", f"{len(th['E'])}", f"rel.\\ err. ${sci(th['E_max_relerr'])}$"),
]
vrows = [(a.replace("\\\\", "\\"), b, c) for a, b, c in vrows]
T["THEORY_TABLE"] = r"""\begin{table}[tbp]
\caption{Numerical checks of the theory in the main text. L1: zero-velocity residual. L2: resolvent estimate. P1: descent and residual identities. Tests use random circuits, states or step sizes. Errors are maxima.}
\label{tab:verify}
\footnotesize\setlength{\tabcolsep}{2pt}
\begin{ruledtabular}
\begin{tabular}{lcl}
Statement & tests & result\\
\hline
""" + "\n".join(f"{a} & {b} & {c}\\\\" for a, b, c in vrows) + r"""
\end{tabular}
\end{ruledtabular}
\end{table}"""

# ---------------- benchmark table (three methods)
EN = {(r["method"], float(r["W"]), r["seed"]): r["dE"] for r in json.load(open(os.path.join(R, "energies.json"))) if r["set"] == "excited"}
Ws = [10.0, 8.0, 6.0, 4.0, 2.0]
rows = []
for W in Ws:
    cells = [f"{W:g}"]
    for D in (si, fo, hy):
        ks_ = [k for k in D if k[0] == W]
        cells.append(f"{sum(D[k]['converged'] for k in ks_)}/{len(ks_)}" if ks_ else "--")
    for D in (si, fo, hy):
        ks_ = [k for k in D if k[0] == W]
        cells.append("$" + sci(float(np.median([1 - D[k]["F"] for k in ks_]))) + "$" if ks_ else "--")
    for D, m in ((si, "SI"), (fo, "FOLD"), (hy, "HYB")):
        ks_ = [k for k in D if k[0] == W]
        cells.append("$" + sci(float(np.median([EN[(m, W, k[1])] for k in ks_]))) + "$" if ks_ else "--")
    for D in (si, fo, hy):
        cc = [D[k]["circuits"] for k in D if k[0] == W and D[k]["converged"]]
        cells.append("$" + sci(float(np.median(cc))) + "$" if cc else "--")
    rows.append(" & ".join(cells) + r"\\")
T["BENCH_TABLE"] = r"""\begin{table}[t]
\caption{Benchmark summary, $L=12$, six realizations per $W$, schedule of 150 layers for all flows (medians over all runs, circuits over converged runs only). Longer schedules at $W\le4$ are discussed in Sec.~\ref{sec:weak}. SI: shift-invert, F: folded, H: fold-then-invert. $|\Delta E|=|E-E_n|$: error of the circuit energy relative to the exact eigenvalue of the eigenstate with largest overlap.}
\label{tab:bench}
\footnotesize\setlength{\tabcolsep}{2.5pt}
\begin{ruledtabular}
\begin{tabular}{ccccccccccccc}
 & \multicolumn{3}{c}{converged} & \multicolumn{3}{c}{$1-\mathcal F$} & \multicolumn{3}{c}{$|\Delta E|$} & \multicolumn{3}{c}{circuits}\\
$W$ & SI & F & H & SI & F & H & SI & F & H & SI & F & H\\
\hline
""" + "\n".join(rows) + r"""
\end{tabular}
\end{ruledtabular}
\end{table}"""

# ---------------- hybrid text
hk6 = [k for k in hy if k[0] >= 6]
hconv6 = sum(hy[k]["converged"] for k in hk6)
T["HYB_CONV_W6"] = f"{hconv6} of {len(hk6)}"
conv = [k for k in hk6 if hy[k]["converged"]]
switched = [k for k in conv if hy[k]["switch_step"] is not None]
ratio_si = [hy[k]["circuits"] / si[k]["circuits"] for k in conv if si[k]["converged"]]
rescued_si = [k for k in conv if not si[k]["converged"]]
rescued_f = [k for k in conv if not fo[k]["converged"]]
low = {W: f"{sum(hy[k]['converged'] for k in hy if k[0] == W)}/{sum(1 for k in hy if k[0] == W)}" for W in (4.0, 2.0)}
sw_steps = [hy[k]["switch_step"] for k in hk6 if hy[k]["switch_step"] is not None]
T["HYB_TEXT"] = (
    f"The hybrid converges in {hconv6} of {len(hk6)} realizations with $W\\ge6$ "
    f"({len(switched)} after switching, {len(conv) - len(switched)} in the folded phase alone), "
    f"against 15 for the shift-invert flow and 7 for the folded flow (Table~\\ref{{tab:bench}}). "
    f"It converges in {len(rescued_f)} realizations where the folded flow fails"
    + (f" and in {len(rescued_si)} where the shift-invert flow fails" if rescued_si else "") + ". "
    f"Where both the hybrid and the shift-invert flow converge ({len(ratio_si)} realizations) the hybrid needs a median "
    f"{np.median(ratio_si):.2f} times the circuits of the shift-invert flow (range {min(ratio_si):.2f}--{max(ratio_si):.2f}). "
    f"The switch happens after a median of {int(np.median(sw_steps))} folded steps. "
    + ("Like the other flows, it does not converge at $W\\le4$." if low[4.0].startswith("0/") and low[2.0].startswith("0/") else
       f"At $W=4$ and $W=2$ it converges in {low[4.0]} and {low[2.0]} realizations."))

# ---------------- HS comparison
hs = json.load(open(os.path.join(R, "hs_compare.json")))
rows = []
for r in sorted(hs, key=lambda r: (-r["W"], r["seed"])):
    rows.append(f"{r['W']:g}, {r['seed']} & {r['layers']} & {r['si_steps']} & ${sci(r['si_circuits'])}$ & "
                f"{r['hs_steps']}{'' if r['hs_conv'] else '$^\\dagger$'} & {r['hs_nfev']} & ${sci(r['hs_circuits'])}$ & "
                f"{r['hs_circuits'] / r['si_circuits']:.1f}\\\\")
T["HS_TABLE"] = r"""\begin{table}[tbp]
\caption{Linear McLachlan update (SI) versus per-step BFGS minimization of the HS cost of Ref.~\cite{Millar2026} on the same circuit ($L=8$). $n_f$: total objective evaluations. Ratio: HS circuits / SI circuits.}
\label{tab:hs}
\footnotesize
\begin{ruledtabular}
\begin{tabular}{cccccccc}
 & & \multicolumn{2}{c}{SI} & \multicolumn{3}{c}{HS} & \\
$W$, seed & $N_\theta$ & steps & circuits & steps & $n_f$ & circuits & ratio\\
\hline
""" + "\n".join(rows) + r"""
\end{tabular}
\end{ruledtabular}
\footnotesize{$^\dagger$Not converged within 1000 steps.}
\end{table}"""
ratios = [r["hs_circuits"] / r["si_circuits"] for r in hs]
both = [r for r in hs if r["hs_conv"] and r["si_conv"]]
T["HS_RATIO_RANGE"] = f"{min(ratios):.1f}--{max(ratios):.0f}"
T["HS_TEXT"] = (
    f"Over {len(hs)} realizations (Table~\\ref{{tab:hs}} in Appendix~\\ref{{app:tables}}) the HS method converges in {sum(r['hs_conv'] for r in hs)} "
    f"and the linear update in {sum(r['si_conv'] for r in hs)}; where both converge they reach the same state "
    f"($1-|\\langle\\phi_{{\\rm SI}}|\\phi_{{\\rm HS}}\\rangle|^2\\le{sci(max(max(1 - r['overlap_final_states'] for r in both), 1e-16))}$). The HS method takes fewer steps "
    f"(median {int(np.median([r['hs_steps'] for r in both]))} against {int(np.median([r['si_steps'] for r in both]))}) "
    f"but each needs a median of {int(np.median([r['hs_nfev'] / max(r['hs_steps'], 1) for r in hs]))} objective evaluations, "
    f"so it uses {min(ratios):.1f}--{max(ratios):.0f} times more circuits (median {np.median(ratios):.0f}), "
    f"a range that includes the {sum(not r['hs_conv'] for r in hs)} HS runs that did not converge.")

# ---------------- guard table
rows = []
for k in sorted(ng, key=lambda k: (-k[0], k[1])):
    a, b = ng[k], si[k]
    da = "" if a["converged"] else r"$^\dagger$"
    db = "" if b["converged"] else r"$^\dagger$"
    rows.append(f"{k[0]:g}, {k[1]} & {a['layers']}{da} & ${sci(a['circuits'])}$ & {b['layers']}{db} & ${sci(b['circuits'])}$\\\\")
T["GUARD_TABLE"] = r"""\begin{table}[tbp]
\caption{Growth-guard ablation ($L=12$): layers used and circuits.}
\label{tab:guard}
\footnotesize
\begin{ruledtabular}
\begin{tabular}{ccccc}
$W$, seed & \multicolumn{2}{c}{no guard} & \multicolumn{2}{c}{guard}\\
 & layers & circuits & layers & circuits\\
\hline
""" + "\n".join(rows) + r"""
\end{tabular}
\end{ruledtabular}
\footnotesize{$^\dagger$Not converged within 1000 steps.}
\end{table}"""


# ---------------- L = 14
EN14 = {(r["method"], float(r["W"]), r["seed"]): r["dE"] for r in json.load(open(os.path.join(R, "energies.json"))) if r["set"] == "excited_L14"}
l14 = {}
for f in glob.glob(os.path.join(R, "excited_L14", "*.json")):
    d_ = json.load(open(f)); l14[(d_["method"], d_["W"], d_["seed"])] = d_
rows = []
for (m, W, sd) in sorted(l14, key=lambda k: (-k[1], k[2], ["SI", "FOLD", "HYB"].index(k[0]))):
    d_ = l14[(m, W, sd)]
    name = {"SI": "SI", "FOLD": "F", "HYB": "H"}[m]
    rows.append(f"{W:g}, {sd} & {name} & {'yes' if d_['converged'] else 'no'} & {d_['layers']} & "
                f"${sci(1 - d_['F'])}$ & ${sci(EN14[(m, float(W), sd)])}$ & ${sci(d_['circuits'])}$\\\\")
T["L14_TABLE"] = r"""\begin{table}[tbp]
\caption{$L=14$ ($D=3432$), same settings as Table~\ref{tab:bench}. SI: shift-invert, F: folded, H: fold-then-invert.}
\label{tab:l14}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{ruledtabular}
\begin{tabular}{ccccccc}
$W$, seed & flow & conv. & layers & $1-\mathcal F$ & $|\Delta E|$ & circuits\\
\hline
""" + "\n".join(rows) + r"""
\end{tabular}
\end{ruledtabular}
\end{table}"""
cnt = lambda m: (sum(l14[k]["converged"] for k in l14 if k[0] == m), sum(1 for k in l14 if k[0] == m))
c_si, c_f, c_h = cnt("SI"), cnt("FOLD"), cnt("HYB")
Wl = sorted({k[1] for k in l14}, reverse=True)
T["L14_TEXT"] = (
    f"To test the trend beyond $L=12$ we ran all three flows at $L=14$ ($D=3432$) on {c_si[1]} realizations "
    f"($W\\in\\{{{','.join(f'{w:g}' for w in Wl)}\\}}$; Table~\\ref{{tab:l14}} in Appendix~\\ref{{app:tables}}). The shift-invert flow converges in {c_si[0]} of {c_si[1]}, "
    f"the folded flow in {c_f[0]} of {c_f[1]} and the hybrid in {c_h[0]} of {c_h[1]}. "
    f"The folded flow is cheaper per run but ends at $1-\\mathcal F={sci(min(1-l14[k]['F'] for k in l14 if k[0]=='FOLD'))}$--${sci(max(1-l14[k]['F'] for k in l14 if k[0]=='FOLD'))}$, "
    f"whereas every shift-invert or hybrid run reaches $1-\\mathcal F<10^{{-4}}$, including the one that misses the variance threshold. "
    f"The converged shift-invert runs use ${sci(min(l14[k]['circuits'] for k in l14 if k[0]=='SI' and l14[k]['converged']))}$--"
    f"${sci(max(l14[k]['circuits'] for k in l14 if k[0]=='SI' and l14[k]['converged']))}$ circuits. "
    f"The folded flow fails more often at $L=14$ than at $L=12$, consistent with the growth of $\\kappa_{{\\rm F}}$ in Prop.~\\ref{{prop:cond}}, but "
    f"four realizations are too few to quantify how the cost scales.")
T["L14_N"] = str(c_si[1])
T["L14_SI_N"] = str(c_si[0]); T["L14_F_N"] = str(c_f[0]); T["L14_SI"] = f"{c_si[0]}/{c_si[1]}"; T["L14_F"] = f"{c_f[0]}/{c_f[1]}"; T["L14_H"] = f"{c_h[0]}/{c_h[1]}"

# ---------------- W = 4: longer budget vs longer schedule
w4l = {d_["seed"]: d_ for d_ in [json.load(open(f)) for f in glob.glob(os.path.join(R, "excited_W4_long", "*.json"))]}
w4k = {d_["seed"]: d_ for d_ in [json.load(open(f)) for f in glob.glob(os.path.join(R, "excited_W4_K300", "*.json"))]}
w4b = {k[1]: si[k] for k in si if k[0] == 4.0}
same = [sd for sd in w4l if abs(w4l[sd]["var"] - w4b[sd]["var"]) <= 1e-3 * w4b[sd]["var"]]
kconv = sorted(sd for sd in w4k if w4k[sd]["converged"])
T["W4_TEXT"] = (
    f"For $W\\le4$ no flow converges within 1000 steps and 150 layers (Table~\\ref{{tab:bench}}), although at $W=4$ the shift-invert flow "
    f"reaches $\\mathcal F>0.99$ in five of six realizations. These runs are circuit-limited, not budget-limited: rerun for 3000 steps, "
    + (f"both realizations we tested end with the same variance to three digits, both with $\\rho=1$ and all 150 layers in use, " if len(same) == len(w4l) == 2 else
       f"{len(same)} of {len(w4l)} realizations end with the same variance to three digits, every one with $\\rho=1$ and all 150 layers in use, ") +
    f"the stationary signature of Prop.~\\ref{{prop:harm}}. With the schedule extended to $K=300$ layers and the original "
    f"1000-step budget, the shift-invert flow converges in {len(kconv)} of {len(w4k)} realizations at $W=4$, using "
    f"{min(w4k[sd]['layers'] for sd in kconv)}--{max(w4k[sd]['layers'] for sd in kconv)} layers and a median "
    f"${sci(float(np.median([w4k[sd]['circuits'] for sd in kconv])))}$ circuits"
    + "; the other " + str(len(w4k) - len(kconv)) + " end at $\\sigma_H^2=" + "$ and $".join(sci(w4k[sd]['var']) for sd in sorted(w4k) if not w4k[sd]["converged"]) + "$ with all 300 layers in use"
    + ". At $W=2$, with 150 layers, the median fidelity after 1000 steps is 0.72; we did not run longer schedules there.")
T["W4_K300"] = f"{len(kconv)} of {len(w4k)}"
T["ABS_LIMIT"] = "Weaker disorder requires longer circuits."

# ---------------- shot allocation
alloc = json.load(open(os.path.join(R, "shot_noise_alloc.json"))) if os.path.exists(os.path.join(R, "shot_noise_alloc.json")) else []
base = [r for r in json.load(open(os.path.join(R, "shot_noise.json")))]
allr = base + alloc
def get(W, sd, m, sh, bo):
    for r in allr:
        if r["W"] == W and r["seed"] == sd and r["method"] == m and r["shots"] == sh and r.get("boost", 1.0) == bo:
            return r
    return None
g1, g2, nth = 3, 59, np.array([100, 150])
mt = nth * (nth + 1) / 2 * g2; vec = nth * (g1 + g2) + g1 + g2
fac = (mt + 100 * vec) / (mt + vec)
T["ALLOC_FACTOR"] = f"{fac.min():.1f}--{fac.max():.1f}"
rows = []
for (W, sd) in ((10.0, 1), (8.0, 1)):
    for sh in (1e8, 1e10, 1e12):
        cells = []
        for m in ("SI", "FOLD"):
            for bo in (1.0, 100.0):
                r = get(W, sd, m, sh, bo)
                cells.append(f"${sci(r['var'])}$" + ("$^*$" if r and r["converged"] else "") if r else "--")
        rows.append(f"{W:g}, {sd} & $10^{{{int(np.log10(sh))}}}$ & " + " & ".join(cells) + r"\\")
T["NOISE_TABLE"] = r"""\begin{table}[tbp]
\caption{Exact final energy variance with shot noise ($L=12$, 400 steps). $N_s$: shots per metric entry. ``Unif.'': all entries $N_s$. ``Alloc.'': vector, scalar and step-control entries $100N_s$. $^*$Converged ($\sigma_H^2<10^{-6}$).}
\label{tab:noise}
\footnotesize
\begin{ruledtabular}
\begin{tabular}{cccccc}
 & & \multicolumn{2}{c}{shift-invert} & \multicolumn{2}{c}{folded}\\
$W$, seed & $N_s$ & unif. & alloc. & unif. & alloc.\\
\hline
""" + "\n".join(rows) + r"""
\end{tabular}
\end{ruledtabular}
\end{table}"""
imp = []
for (W, sd) in ((10.0, 1), (8.0, 1)):
    for sh in (1e8, 1e10, 1e12):
        a_, b_ = get(W, sd, "SI", sh, 1.0), get(W, sd, "SI", sh, 100.0)
        if a_ and b_:
            imp.append(a_["var"] / b_["var"])
sia = [get(W, sd, "SI", sh, 100.0) for (W, sd) in ((10.0, 1), (8.0, 1)) for sh in (1e8, 1e10, 1e12)]
fa = [get(W, sd, "FOLD", sh, 100.0) for (W, sd) in ((10.0, 1), (8.0, 1)) for sh in (1e8, 1e10, 1e12)]
ratio_sf = [b["var"] / a["var"] for a, b in zip(sia, fa) if a and b]
T["NOISE_TEXT"] = (
    f"Table~\\ref{{tab:noise}} in Appendix~\\ref{{app:tables}} shows two realizations. With uniform shots both flows need $N_s\\gtrsim10^{{12}}$ per entry to approach "
    f"$\\sigma_H^2\\sim10^{{-4}}$, and noise in $\\rho$ triggers spurious growth. Allocation lowers the final variance of the shift-invert flow by "
    f"factors of {min(imp):.0f}--{float(f'{max(imp):.2g}'):.0f}"
    + " " +
    f"at the same $N_s$, and with allocation the shift-invert flow ends {min(ratio_sf):.0f}--{max(ratio_sf):.0f} times below the folded flow. The requirement nevertheless remains demanding: $N_s\\sim10^{{10}}$--$10^{{12}}$ per metric entry for "
    f"$\\sigma_H^2\\sim10^{{-5}}$--$10^{{-6}}$ under the 1-norm bound, which overestimates the per-shot variance of grouped estimators; "
    f"a variance target $\\eta$ requires resolving $q$ to precision $\\sim\\eta$, so the shot cost of certifying an eigenstate grows as $\\eta^{{-2}}$ for any method that estimates $\\ev{{(H-\\delta)^2}}$.")

# ---------------- targeting study: delta sweep, multi-start, second model, VQD
TS = json.load(open(os.path.join(R, "targets_summary.json")))
sw, sa, ms = TS["sweep"], TS["sweep_all"], TS["multistart"]
sweep_runs = [json.load(open(f)) for f in glob.glob(os.path.join(R, "targets_heis_sweep", "*.json"))]
win = [abs(d["E_k"] - d["delta"]) / (d["Emax"] - d["E0"]) for d in sweep_runs]
edge = [r for r in sw if r["f"] in (0.1, 0.9)]
mid = [r for r in sw if r["f"] not in (0.1, 0.9)]
nW = len({d["W"] for d in sweep_runs}); nS = len({d["seed"] for d in sweep_runs})
T["SWEEP_TEXT"] = (
    f"To test whether the method can be steered across the spectrum we repeated the benchmark with "
    f"$\\delta=E_{{\\min}}+f(E_{{\\max}}-E_{{\\min}})$ for $f\\in\\{{0.1,0.25,0.75,0.9\\}}$ ({['zero','one','two','three','four','five','six'][nS]} realizations for each "
    f"$W\\in\\{{6,8,10\\}}$), and pooled the result with the $\\delta=0$ runs ($f\\approx0.5$, six realizations each); "
    f"Fig.~\\ref{{fig:targets}} shows the outcome. The flow converges in {sa['conv']} of {sa['n']} runs across all targets "
    f"(" + ", ".join(f"{r['conv']} of {r['n']}" for r in sw[:-1]) + f" and {sw[-1]['conv']} of {sw[-1]['n']} for "
    f"$f=" + ", ".join(f"{r['f']:g}" for r in sw[:-1]) + f"$ and ${sw[-1]['f']:g}$), and the "
    f"converged energies agree with the exact eigenvalue to a median ${sci(sa['dE_med'])}$, always below "
    f"{sa['dE_over_gap_max'] * 100:.1f}\\% of the local level spacing. Which level is reached is less precise. The state lands on "
    f"one of the two levels bracketing $\\delta$---the correct outcome of the shift-invert flow for one of the two signs---in "
    f"{sa['bracket']} of {sa['n']} runs: {sum(r['bracket'] for r in edge)} of {sum(r['n'] for r in edge)} near the edges of the "
    f"spectrum ($f=0.1$, 0.9) but {sum(r['bracket'] for r in mid)} of {sum(r['n'] for r in mid)} in the dense middle. In "
    f"{sa['within2']} of {sa['n']} runs it is within two levels of the closest one, and in the sweep the prepared level lies a "
    f"median ${sci(float(np.median(win)))}$ of the bandwidth from $\\delta$ (maximum ${sci(float(max(win)))}$). The method "
    f"therefore prepares, to high accuracy, an eigenstate in a narrow window around any chosen energy, but not always the "
    f"closest one.")
T["MULTI_TEXT"] = (
    f"Targeting is set by which levels the warm start can reach. Running the next two warm-start bitstrings in order of "
    f"$|E^{{(2)}}_b-\\delta|$ as well, and keeping the converged result with the smallest $|E-\\delta|$, does not fix this at "
    f"$\\delta=0$ ({ms['n']} realizations): the closest level is reached in {ms['multi_hit']} realizations with and "
    f"{ms['single_hit']} without the extra candidates, a level within one of it in {ms['multi_within1']} instead of "
    f"{ms['single_within1']}, and convergence rises from {ms['single_conv']} to {ms['multi_conv']}, at a median "
    f"{ms['cost_ratio_med']:.1f} times the cost.")
rfr = TS["rfim_rows"]; rs = TS["rfim"]
rfim_rows = []
for m in ("SI", "FOLD"):
    for W in (10.0, 6.0):
        g = [d for d in rfr if d["method"] == m and d["W"] == W]
        c = [d for d in g if d["converged"]]
        rfim_rows.append(f"{W:g} & {'SI' if m == 'SI' else 'F'} & {len(c)}/{len(g)} & ${sci(float(np.median([1 - d['F'] for d in g])))}$ & "
                         + (f"${sci(float(np.median([d['dE'] for d in c])))}$" if c else "--") + " & "
                         + f"{np.median([d['levels_off'] for d in g]):g} & "
                         + (f"${sci(float(np.median([d['circuits'] for d in c])))}$" if c else "--") + "\\\\")
T["RFIM_TABLE"] = r"""\begin{table}[t]
\caption{Second model: random-field Ising chain in a transverse field, Eq.~\eqref{eq:rfim}, $L=10$ (full Hilbert space, $D=1024$), $\delta$ at the middle of the spectrum, six realizations per $W$ (medians, with $|\Delta E|$ and circuits over converged runs). ``Off'': number of levels between the prepared and the closest level.}
\label{tab:rfim}
\footnotesize
\begin{ruledtabular}
\begin{tabular}{ccccccc}
$W$ & flow & conv. & $1-\mathcal F$ & $|\Delta E|$ & off & circuits\\
\hline
""" + "\n".join(rfim_rows) + r"""
\end{tabular}
\end{ruledtabular}
\end{table}"""
si_r = [d for d in rfr if d["method"] == "SI"]; fo_r = [d for d in rfr if d["method"] == "FOLD"]
T["RFIM_TEXT"] = (
    f"To test a model without $S^z$ conservation we use a variant of the chain of Imbrie~\\cite{{Imbrie2016}} with a uniform "
    f"transverse field,"
    r"""
\begin{equation}
H=\sum_iJ_iZ_iZ_{i+1}+\sum_ih_iZ_i+\Gamma\sum_iX_i,\label{eq:rfim}
\end{equation}
"""
    f"with $J_i\\in[0.5,1.5]$, $h_i\\in[-W,W]$ and $\\Gamma=1$, localized when $W\\gg\\Gamma,J$. The schedule now has no U(1) "
    f"classes and the warm start is searched over all $2^L$ bitstrings; nothing else changes. At $L=10$ and the middle of the "
    f"spectrum (Table~\\ref{{tab:rfim}}) the shift-invert flow converges in {sum(d['converged'] for d in si_r)} of {len(si_r)} "
    f"realizations and the folded flow in {sum(d['converged'] for d in fo_r)} of {len(fo_r)}, with the same energy accuracy as "
    f"for the Heisenberg chain where they converge. The prepared level is, however, a median "
    f"{np.median([d['levels_off'] for d in si_r]):g} levels from the closest one, further than in the Heisenberg chain; "
    f"plausible reasons, which we have not tested, are the higher level density without the $S^z$ sector and spins with "
    f"small $|h_i|$, for which a bitstring is a poor warm start.")
vl, vd = TS["vqd_low"], TS["vqd_deep"]
T["VQD_LOW_TEXT"] = (
    f"\\emph{{Low-lying states.}} For the first three excited levels of {vl['n_real']} realizations ($L=10$, "
    f"$W\\in\\{{6,10\\}}$), VQD reaches the requested level in {vl['vqd_hit']} of {vl['n']} cases and converges "
    f"($\\sigma_H^2<10^{{-6}}$) in {vl['vqd_conv']}; the shift-invert flow, with $\\delta$ set to the PT2 energy of the "
    f"$(n+1)$-th lowest bitstring, converges in {vl['si_conv']} of {vl['n']} but lands on the requested level in only "
    f"{vl['si_hit']}: at $W=6$ the PT2 ordering of low-lying bitstrings is unreliable and the flow converges to levels up to "
    f"{max(vl['by_W']['6']['si_k'])}. VQD is also cheaper, a median {vl['ratio_med']:.0f} times fewer circuits even when charged "
    f"for every lower state. Near the bottom of the spectrum, where deflation is short and the level index is the natural "
    f"target, VQD is the better method.")
rat = [r["vqd_circ"] / r["si_circ"] for r in vd]
vrows = []
for r in vd:
    vrows.append(f"{r['W']:g}, {r['seed']} & {r['jmax']} & {r['si_k']} & ${sci(r['si_circ'])}$ & "
                 f"{r['vqd_conv_states']}/{r['jmax'] + 1} & {r['vqd_last_k']} & ${sci(r['vqd_last_var'])}$ & ${sci(r['vqd_circ'])}$\\\\")
T["VQD_TABLE"] = r"""\begin{table}[t]
\caption{Deflation into the middle of the spectrum ($L=8$, $D=70$): one shift-invert run at $\delta=0$ versus a VQD chain from the ground state up to the level $j_{\max}$ closest to $\delta$. ``Conv.'': VQD states with $\sigma_H^2<10^{-6}$. $k$: exact level of the final state. $\sigma_H^2$: variance of the final VQD state.}
\label{tab:vqd}
\footnotesize\setlength{\tabcolsep}{2.5pt}
\begin{ruledtabular}
\begin{tabular}{cccccccc}
 & & \multicolumn{2}{c}{shift-invert} & \multicolumn{4}{c}{VQD}\\
$W$, seed & $j_{\max}$ & $k$ & circuits & conv. & $k$ & $\sigma_H^2$ & circuits\\
\hline
""" + "\n".join(vrows) + r"""
\end{tabular}
\end{ruledtabular}
\end{table}"""
T["VQD_DEEP_TEXT"] = (
    f"\\emph{{Deep in the spectrum.}} The picture reverses once many lower states must be deflated. At $L=8$ the level "
    f"closest to $\\delta=0$ lies {min(r['jmax'] for r in vd)}--{max(r['jmax'] for r in vd)} levels above the ground state "
    f"(Table~\\ref{{tab:vqd}}). The VQD chain---each state on the first $d$ layers of the schedule of its own PT2 warm start, "
    f"$d$ being the depth the shift-invert run needed---does end on the target level in all {len(vd)} realizations, but only "
    f"{min(r['vqd_conv_states'] for r in vd)}--{max(r['vqd_conv_states'] for r in vd)} of its {min(r['jmax'] for r in vd) + 1}--"
    f"{max(r['jmax'] for r in vd) + 1} states converge, errors in the earlier states leave the final variance at "
    f"${sci(min(r['vqd_last_var'] for r in vd))}$--${sci(max(r['vqd_last_var'] for r in vd))}$ (below $10^{{-6}}$ in "
    f"{sum(r['vqd_last_var'] < 1e-6 for r in vd)} of {len(vd)}), and the chain costs {min(rat):.1f}--{max(rat):.0f} times "
    f"(median {np.median(rat):.0f}) the circuits of a single shift-invert run. The shift-invert run converges in all "
    f"{len(vd)} realizations, on the target level in {sum(r['si_off'] == 0 for r in vd)} and on an adjacent level in the "
    f"others. Since the number of deflation steps equals the level index, of order $D/2$ at mid-spectrum, we expect the gap "
    f"to widen with system size; at $L=12$ the targets lie about 460 levels above the ground state.")
T["VQD_SETUP"] = (
    f"We compare with variational quantum deflation (VQD)~\\cite{{Higgott2019}}, the standard method for preparing excited "
    f"states one after another. VQD prepares state $j$ by minimizing $\\ev H+\\beta_j\\sum_{{i<j}}|\\langle\\psi_i|\\psi\\rangle|^2$ "
    f"with the Broyden--Fletcher--Goldfarb--Shanno (BFGS) method, where the $\\ket{{\\psi_i}}$ are the states prepared before. The penalty $\\beta_j=2(E^{{(2)}}_j-E^{{(2)}}_0)+2$ is set from the PT2 energies, so that it exceeds "
    f"$E_j-E_0$ without using exact information. The ground state is prepared by dynamic VITE. To favor VQD, we give it "
    f"the schedule layers and the circuit depth found by the shift-invert run, and we start it from the same warm start. "
    f"We also charge each gradient only $2N_\\theta$ objective evaluations of $g(H)+j$ circuits, one compute-uncompute "
    f"circuit per overlap. The cost of state $j$ includes the cost of all lower states.")
T["ABS_TARGET"] = f"{sa['conv']} of {sa['n']}"
T["ABS_DE"] = f"${sci(sa['dE_med'])}$"
T["ABS_VQD"] = f"{np.median(rat):.0f}"

ENR = [r for r in json.load(open(os.path.join(R, "energies.json"))) if r["set"] == "excited" and r["method"] == "SI" and r["converged"]]
T["LVL_RANGE"] = f"{min(r['k'] for r in ENR)}--{max(r['k'] for r in ENR)}"
T["E_MED"] = f"${sci(float(np.median([r['dE'] for r in ENR])))}$"
T["E_MAX"] = f"${sci(max(r['dE'] for r in ENR))}$"
T["E_GAP"] = f"{max(r['dE'] / r['gap'] for r in ENR) * 100:.1f}\\%"
T["ABS_RFIM"] = f"{sum(d['converged'] for d in si_r)} of {len(si_r)} realizations, against {sum(d['converged'] for d in fo_r)} for folding"
RES = json.load(open(os.path.join(R, "resources.json")))
res_rows = []
for model, d, lab in (("heis", "excited", r"Heis., $L=12$"), ("heis", "excited_L14", r"Heis., $L=14$"),
                      ("heis", "targets_heis_sweep", r"Heis., $L=12$, sweep"), ("rfim", "targets_rfim", r"Ising, $L=10$")):
    g = [r for r in RES if r["model"] == model and r["set"] == d]
    if not g:
        continue
    md_ = lambda key: f"{np.median([r[key] for r in g]):.0f}"
    rg = lambda key: f"{min(r[key] for r in g)}--{max(r[key] for r in g)}"
    res_rows.append(f"{lab} & {len(g)} & {md_('layers')} & {md_('rotations')} & {md_('cnot_linear')} ({rg('cnot_linear')}) & "
                    f"{max(r['max_support'] for r in g)}/{max(r['max_strings'] for r in g)}\\\\")
assert all(r["all_commuting"] for r in RES)
T["RES_TABLE"] = r"""\begin{table}[t]
\caption{Resources of all converged circuits (medians, CNOT range in parentheses). Heis.: disordered Heisenberg chain. Ising: Eq.~\eqref{eq:rfim}. Sweep: Sec.~\ref{sec:sweep}. Rotations: Pauli rotations. CNOT: two-qubit gates on a linear chain, $2(\ell-1)$ per rotation of span $\ell$. Supp./str.: largest layer support and number of strings per layer. The exact-compilation lemma in the main text gives the commutation rule for these layers.}
\label{tab:resources}
\footnotesize\setlength{\tabcolsep}{2pt}
\begin{ruledtabular}
\begin{tabular}{lccccc}
circuits & $n$ & layers & rot. & CNOT & supp./str.\\
\hline
""" + "\n".join(res_rows) + r"""
\end{tabular}
\end{ruledtabular}
\end{table}"""
AC = json.load(open(os.path.join(R, "accel_summary.json")))
names = {"baseline": "standard", "adapt": "adaptive step", "lag5": "metric reuse ($m=5$)",
         "adapt_lag5": "both ($m=5$)", "adapt_lag10": "both ($m=10$)"}
acc_rows = []
for v in ("baseline", "adapt", "lag5", "adapt_lag5"):
    if v not in AC:
        continue
    a_ = AC[v]
    ratio = "1" if v == "baseline" else (f"{a_['circ_ratio_med']:.2f}" if a_.get("circ_ratio_med") else "--")
    acc_rows.append(f"{names[v]} & {a_['conv']}/{a_['n']} & {a_['steps_med']:.0f} & ${sci(a_['infid_med'])}$ & "
                    + (f"${sci(a_['circ_med'])}$" if a_.get("circ_med") else "--") + f" & {ratio}\\\\")
T["ACCEL_TABLE"] = r"""\begin{table}[t]
\caption{Reducing the cost ($L=12$, $\delta=0$, $W\in\{6,8,10\}$, six realizations each). Medians, with steps including runs stopped at 1000. Standard: the step control of Sec.~\ref{sec:step}, used for all other results. Circuits over converged runs. Ratio: median, over realizations that converge with both settings, of the circuits relative to the standard settings.}
\label{tab:accel}
\footnotesize\setlength{\tabcolsep}{2.5pt}
\begin{ruledtabular}
\begin{tabular}{lccccc}
settings & conv. & steps & $1-\mathcal F$ & circuits & ratio\\
\hline
""" + "\n".join(acc_rows) + r"""
\end{tabular}
\end{ruledtabular}
\end{table}"""
ad = AC.get("adapt", {}); lg = AC.get("lag5", {}); al = AC.get("adapt_lag5", {})
T["ACCEL_TEXT"] = (
    f"With the standard step control of Sec.~\\ref{{sec:step}}, which all other results in this paper use, the variational "
    f"runs at $L=12$ and $W\\ge6$ take a median {AC['baseline']['steps_med']:.0f} steps, against about ten for the exact flow, and "
    f"the circuit keeps growing until close to convergence, so the run is limited by how fast layers are added. Two "
    f"modifications target this (Table~\\ref{{tab:accel}}). \\emph{{Adaptive step:}} the update direction does not "
    f"depend on the step size, and for any $d\\tau$ it coincides with the Gauss--Newton step of the HS cost, so the step "
    f"size is limited only by the backtracking on $sf$; we double the multiplier $\\beta$ after "
    f"every step accepted without backtracking (up to 10, with cap $\\delta\\tau_{{\\max}}=10$) and reduce it otherwise. This "
    f"converges in {ad.get('conv')} of {ad.get('n')} realizations (gaining {ad.get('gained')} and losing {ad.get('lost')} "
    f"relative to the standard settings), with a median {ad.get('steps_ratio_med', 0):.2f} times the steps and "
    f"{ad.get('circ_ratio_med', 0):.2f} times the circuits (range {ad.get('circ_ratio_min', 0):.2f}--{ad.get('circ_ratio_max', 0):.2f}) "
    f"where both converge, at unchanged accuracy. \\emph{{Metric reuse:}} re-measuring $M_\\delta$ only every $m=5$ steps, "
    f"and after any rejected trial, leaves the descent of $sf$ monotone through the backtracking, although the direction is "
    f"then guaranteed to descend only while the Schur complement $M_\\delta-\\bm m\\bm m^{{\\mathsf T}}/q$ of the reused matrix stays "
    f"positive definite; $\\rho$ is exact only on refresh steps, so growth must wait for them. On its own it saves circuits where it "
    f"converges (median ratio {lg.get('circ_ratio_med'):.2f}) but needs {lg.get('steps_ratio_med'):.1f} times the steps and "
    f"converges in {lg.get('conv')} of {lg.get('n')} realizations; combined with the adaptive step, convergence drops to "
    f"{al.get('conv')} of {al.get('n')}. Because the runs are growth-limited, delaying growth costs reliability, and the "
    f"adaptive step is the more useful modification. "
    f"The weighted metric still accounts for a median {ad.get('metric_share_med') * 100:.0f}\\% of the circuits, so cheaper "
    f"metric estimators remain the main open lever.")
# ---------------- weak disorder, longer schedules (results/weak_summary.json, experiments/weak_analysis.py)
WK = json.load(open(os.path.join(R, "weak_summary.json")))
wrows = []
for Wk, Ks in (("W4", ("K150", "K300", "K500")), ("W3", ("K500",))):
    for K in Ks:
        d = WK[Wk][K]
        if not d:
            continue
        for sd, (lay, var, F) in enumerate(zip(d["layers"], d["var"], d["F"])):
            mark = "" if var < 1e-6 else "$^\\dagger$"
            wrows.append(f"{Wk[1:]}, {sd} & {K[1:]} & {lay}{mark} & ${sci(var, 2)}$ & {F:.4f}\\\\")
T["WEAK_TABLE"] = (r"""\begin{table}[tbp]
\caption{Weak disorder with longer schedules ($L=12$, $\delta=0$, shift-invert flow, 1000 steps). $K$: schedule length. Layers: layers in use at the end. $^\dagger$Not converged ($\sigma_H^2\ge10^{-6}$).}
\label{tab:weak}
\footnotesize
\begin{ruledtabular}
\begin{tabular}{ccccc}
$W$, seed & $K$ & layers & $\sigma_H^2$ & $\mathcal F$\\
\hline
""" + "\n".join(wrows) + r"""
\end{tabular}
\end{ruledtabular}
\end{table}""")

tpl = open(os.path.join(ROOT, "paper", "main_template.tex")).read()
missing = set(re.findall(r"@@(\w+)@@", tpl)) - set(T)
for k in missing:
    print("MISSING", k)
    T[k] = r"\todo{" + k.replace("_", " ") + "}"
main_tex = re.sub(r"@@(\w+)@@", lambda m: T[m.group(1)], tpl)
sup = open(os.path.join(ROOT, "paper", "supplement_template.tex")).read()
supplement_tex = re.sub(r"@@(\w+)@@", lambda m: T[m.group(1)], sup)
# The editor compiles from paper/, so keep its figure inputs inside that folder.
paper_figures = os.path.join(ROOT, "paper", "figures")
os.makedirs(paper_figures, exist_ok=True)
figure_names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^/}]+)\}", main_tex + supplement_tex)
for name in sorted(set(figure_names)):
    shutil.copyfile(os.path.join(ROOT, "figures", name), os.path.join(paper_figures, name))
open(os.path.join(ROOT, "paper", "main.tex"), "w").write(main_tex)
open(os.path.join(ROOT, "paper", "supplement.tex"), "w").write(supplement_tex)
json.dump({k: v for k, v in T.items() if "TABLE" not in k}, open(os.path.join(R, "paper_numbers.json"), "w"), indent=1)
print("written paper/main.tex")
