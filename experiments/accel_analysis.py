"""Paired comparison of the acceleration variants with the paper's settings (results/excited)."""
import glob, json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
base = {(d["W"], d["seed"]): d for d in (json.load(open(f)) for f in glob.glob(os.path.join(R, "excited", "SI_L12_*.json"))) if d["W"] >= 6}
acc = {}
for f in glob.glob(os.path.join(R, "accel", "*.json")):
    d = json.load(open(f)); acc.setdefault(d["variant"], {})[(float(d["W"]), d["seed"])] = d
out = {"baseline": dict(n=len(base), conv=sum(d["converged"] for d in base.values()),
                        steps_med=float(np.median([d["steps"] for d in base.values()])),
                        circ_med=float(np.median([d["circuits"] for d in base.values() if d["converged"]])),
                        infid_med=float(np.median([1 - d["F"] for d in base.values()])))}
for v, D in sorted(acc.items()):
    keys = [k for k in D if k in base]
    both = [k for k in keys if D[k]["converged"] and base[k]["converged"]]
    r_c = [D[k]["circuits"] / base[k]["circuits"] for k in both]
    r_s = [D[k]["steps"] / base[k]["steps"] for k in both]
    out[v] = dict(n=len(keys), conv=sum(D[k]["converged"] for k in keys),
                  gained=sum(D[k]["converged"] and not base[k]["converged"] for k in keys),
                  lost=sum(base[k]["converged"] and not D[k]["converged"] for k in keys),
                  steps_med=float(np.median([D[k]["steps"] for k in keys])),
                  circ_med=float(np.median([D[k]["circuits"] for k in keys if D[k]["converged"]])) if any(D[k]["converged"] for k in keys) else None,
                  infid_med=float(np.median([1 - D[k]["F"] for k in keys])),
                  n_both=len(both),
                  circ_ratio_med=float(np.median(r_c)) if r_c else None,
                  circ_ratio_min=float(min(r_c)) if r_c else None, circ_ratio_max=float(max(r_c)) if r_c else None,
                  steps_ratio_med=float(np.median(r_s)) if r_s else None,
                  metric_share_med=float(np.median([D[k]["ledger"]["metric"] / D[k]["circuits"] for k in keys])),
                  dE_med=float(np.median([D[k]["dE"] for k in keys if D[k]["converged"]])) if any(D[k]["converged"] for k in keys) else None)
json.dump(out, open(os.path.join(R, "accel_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
