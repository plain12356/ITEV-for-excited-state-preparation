"""Item 1: computed vs exact energies of the prepared eigenstates (results/excited, excited_L14).
Adds E (final circuit energy), level index k, |E - E_k| and the local level spacing."""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import models as md, pauli as pl
from sidvite.excited import sector_basis

out = []
spec_cache = {}
for d_ in ("excited", "excited_L14"):
    for f in sorted(glob.glob(os.path.join(ROOT, "results", d_, "*.json"))):
        d = json.load(open(f))
        key = (d["L"], d["W"], d["seed"])
        if key not in spec_cache:
            L = d["L"]; basis = sector_basis(L)
            H = md.heisenberg_chain(L, md.disorder_fields(L, d["W"], d["seed"]))
            spec_cache[key] = np.linalg.eigvalsh(pl.matrix(H, L)[basis][:, basis].toarray())
        ev = spec_cache[key]
        k = int(np.argmin(np.abs(ev - d["E_k"])))
        E = float(d["hist"]["E"][-1])
        gap = min(abs(ev[k] - ev[j]) for j in (k - 1, k + 1) if 0 <= j < len(ev))
        out.append(dict(set=d_, method=d["method"], L=d["L"], W=d["W"], seed=d["seed"], converged=d["converged"],
                        E=E, E_k=float(ev[k]), k=k, D=len(ev), E0=float(ev[0]), Emax=float(ev[-1]),
                        dE=abs(E - float(ev[k])), gap=float(gap), infid=1 - d["F"], frac=float((ev[k] - ev[0]) / (ev[-1] - ev[0]))))
json.dump(out, open(os.path.join(ROOT, "results", "energies.json"), "w"), indent=1)
for m in ("SI", "FOLD", "HYB"):
    c = [r for r in out if r["set"] == "excited" and r["method"] == m and r["converged"]]
    a = [r for r in out if r["set"] == "excited" and r["method"] == m and r["W"] >= 6]
    print(m, len(c), "conv: median dE %.1e max %.1e, dE/gap max %.1e | all W>=6: median dE %.1e" %
          (np.median([r["dE"] for r in c]), max(r["dE"] for r in c), max(r["dE"] / r["gap"] for r in c),
           np.median([r["dE"] for r in a])))
c = [r for r in out if r["set"] == "excited" and r["method"] == "SI" and r["converged"]]
print("level frac range %.3f-%.3f, k %d-%d" % (min(r["frac"] for r in c), max(r["frac"] for r in c), min(r["k"] for r in c), max(r["k"] for r in c)))
