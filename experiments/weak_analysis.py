"""Summary of the weak-disorder runs with longer schedules (shift-invert flow, L = 12, delta = 0).
Reads results/excited_W4_K300, excited_W4_K500, excited_W3_K500, excited_W2_K500 (if present) and the
K = 150 benchmark in results/excited. Runs that converged with fewer than K' layers are identical for any
longer schedule, because the schedule of length K' is a prefix of the longer one.
Output: results/weak_summary.json and a printed table."""
import glob, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")


def load(d, W):
    out = {}
    for f in glob.glob(os.path.join(R, d, f"SI_L12_W{W:g}_s*.json")):
        r = json.load(open(f))
        out[r["seed"]] = r
    return out


def row(rs):
    if not rs:
        return None
    conv = [r for r in rs.values() if r["converged"]]
    return dict(n=len(rs), conv=len(conv),
                layers=[r["layers"] for r in sorted(rs.values(), key=lambda r: r["seed"])],
                var=[r["var"] for r in sorted(rs.values(), key=lambda r: r["seed"])],
                F=[r["F"] for r in sorted(rs.values(), key=lambda r: r["seed"])],
                circuits_conv_med=float(np.median([r["circuits"] for r in conv])) if conv else None,
                F_med=float(np.median([r["F"] for r in rs.values()])),
                dE_rel_conv_med=float(np.median([r["dE_rel"] for r in conv])) if conv else None,
                wall=[round(r["wall"]) for r in rs.values()])


summary = {}
for W in (4, 3, 2):
    base = load("excited", W)
    k300 = load("excited_W4_K300", W) if W == 4 else {}
    k500 = load(f"excited_W{W:g}_K500", W)
    if W == 4 and k500:   # only the K=300 failures were rerun; the others converged with < 300 layers
        merged = dict(k300)
        merged.update(k500)
        k500 = merged
    summary[f"W{W}"] = dict(K150=row(base), K300=row(k300), K500=row(k500))
json.dump(summary, open(os.path.join(R, "weak_summary.json"), "w"), indent=1)
for W, d in summary.items():
    for K, r in d.items():
        if r:
            print(f"{W} {K}: conv {r['conv']}/{r['n']}  F_med {r['F_med']:.4f}  layers {r['layers']}  "
                  f"var {[f'{v:.1e}' for v in r['var']]}  circ_med {r['circuits_conv_med']}")
