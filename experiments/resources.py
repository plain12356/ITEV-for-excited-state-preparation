"""Hardware resources of the grown circuits: layers, Pauli rotations, supports, CNOT counts, and a
check that every layer consists of mutually commuting Pauli strings (so exp(-i theta G) is exactly a
product of Pauli rotations with a shared angle). Results -> results/resources.json"""
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import models as md
from sidvite.schedule import build_schedule

wt = lambda P: bin(int(P[0]) | int(P[1])).count("1")
def span(P):
    s = int(P[0]) | int(P[1]); bits = [i for i in range(64) if s >> i & 1]
    return bits[-1] - bits[0] + 1
commute = lambda P, Q: (bin(int(P[0]) & int(Q[1])).count("1") + bin(int(P[1]) & int(Q[0])).count("1")) % 2 == 0

rows = []
sets = [("heis", "excited", "SI_L12_*.json"), ("heis", "excited_L14", "SI_L14_*.json"),
        ("heis", "targets_heis_sweep", "SI_*.json"), ("rfim", "targets_rfim", "SI_*.json")]
for model, d, pat in sets:
    for f in sorted(glob.glob(os.path.join(ROOT, "results", d, pat))):
        r = json.load(open(f))
        if not r["converged"]:
            continue
        L, W, seed = r["L"], r["W"], r["seed"]
        H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed)) if model == "heis" else md.random_field_ising(L, W, seed)
        H0 = md.bitstring_field(L, r["b"])
        G = md.symmetry_group(H, H0, md.chain_permutations(L, False))
        sch = build_schedule(H, H0, L, G, u1=(model == "heis"), K=r.get("K", 150) if r.get("K", 150) else 150,
                             max_level=r.get("cfg", {}).get("max_level", 4))[: r["layers"]]
        strings = [P for l in sch for P in l.op]
        rows.append(dict(model=model, set=d, L=L, W=W, seed=seed, group_order=len(G), layers=len(sch),
                         rotations=len(strings), max_strings=max(len(l.op) for l in sch),
                         max_support=max(len(l.qubits) for l in sch), max_level=max(l.level for l in sch),
                         all_commuting=all(commute(P, Q) for l in sch for P in l.op for Q in l.op),
                         cnot_alltoall=int(sum(2 * (wt(P) - 1) for P in strings)),
                         cnot_linear=int(sum(2 * (span(P) - 1) for P in strings))))
json.dump(rows, open(os.path.join(ROOT, "results", "resources.json"), "w"), indent=1)
for (model, d) in sorted({(r["model"], r["set"]) for r in rows}):
    g = [r for r in rows if r["model"] == model and r["set"] == d]
    print(f"{model:4s} {d:20s} n={len(g):2d} L={g[0]['L']} groups={sorted({r['group_order'] for r in g})} commuting={all(r['all_commuting'] for r in g)} "
          f"layers {min(r['layers'] for r in g)}-{max(r['layers'] for r in g)} (med {np.median([r['layers'] for r in g]):.0f}) "
          f"CNOT(lin) {min(r['cnot_linear'] for r in g)}-{max(r['cnot_linear'] for r in g)} (med {np.median([r['cnot_linear'] for r in g]):.0f}) "
          f"CNOT(a2a) med {np.median([r['cnot_alltoall'] for r in g]):.0f} maxsupp {max(r['max_support'] for r in g)} maxstr {max(r['max_strings'] for r in g)} maxlev {max(r['max_level'] for r in g)}")
