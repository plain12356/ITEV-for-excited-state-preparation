"""Mid-spectrum eigenstates of the disordered Heisenberg chain (Millar et al., PRR 8, L022042):
dynamic VITE with the shift-invert flow (SI) versus the folded-spectrum flow (FOLD).
Both use the same warm start |b>, the same commutator schedule, the same trigger (eps = 0.9),
the same budget and the paper's circuit ledger. Results -> results/excited/<tag>.json (resumable).

usage: python experiments/excited_benchmark.py [--L 12] [--W 2 4 6 8 10] [--seeds 6] [--procs 2]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import pauli as pl, models as md
from sidvite.excited import run_excited, run_hybrid, sector_basis, warm_start
from sidvite.schedule import build_schedule
from sidvite.dynamic import run
from sidvite.cost import Ledger

OUT = os.path.join(ROOT, "results", "excited")
_env_cfg = os.environ.get("SIDVITE_CFG")
if _env_cfg:
    CFG.clear(); CFG.update(json.loads(_env_cfg))
if os.environ.get("SIDVITE_OUT"):
    OUT = os.environ["SIDVITE_OUT"]
CFG = dict(delta=0.0, eps=0.9, K=150, max_level=4, smax=1000, eta=1e-6, dtau=0.1, kappa=0.1, probe=25,
           guard=0.01)


def entropies(v, n):
    out = []
    for cut in range(1, n):
        s = np.linalg.svd(v.reshape(2 ** cut, 2 ** (n - cut)), compute_uv=False) ** 2
        s = s[s > 1e-14]
        out.append(float(-(s * np.log(s)).sum()))
    return float(np.mean(out))


def thin(x, k=5):
    x = list(x)
    return x[::k] + [x[-1]]


def job(spec):
    L, W, seed, method = spec["L"], spec["W"], spec["seed"], spec["method"]
    tag = f"{method}_L{L}_W{W:g}_s{seed}"
    path = os.path.join(OUT, tag + ".json")
    if os.path.exists(path):
        return tag, "skip"
    t0 = time.time()
    from sidvite import dynamic as _dyn
    _rej0 = _dyn.REJECTS
    H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed))
    Hm = pl.matrix(H, L)
    basis = sector_basis(L)
    if method == "SI":
        o = run_excited(H, L, CFG["delta"], eps=CFG["eps"], K=CFG["K"], max_level=CFG["max_level"],
                        probe=CFG["probe"], smax=CFG["smax"], eta=CFG["eta"], dtau=CFG["dtau"], kappa=CFG["kappa"],
                        guard=CFG.get("guard"))
        r, led, b, s, sched = o.result, o.ledger, o.b, o.s, o.schedule
        extra = dict(probe_var={str(k): v for k, v in o.probe_var.items()}, e2=o.e2)
    elif method == "HYB":
        o = run_hybrid(H, L, CFG["delta"], eps=CFG["eps"], K=CFG["K"], max_level=CFG["max_level"],
                       probe=CFG["probe"], smax=CFG["smax"], eta=CFG["eta"], dtau=CFG["dtau"],
                       kappa=CFG["kappa"], guard=CFG.get("guard"))
        r, led, b, s, sched = o.result, o.ledger, o.b, o.s, o.schedule
        extra = dict(switch_step=o.switch_step)
    else:
        b, e2 = warm_start(Hm, basis, CFG["delta"])
        H0 = md.bitstring_field(L, b)
        perms = md.symmetry_group(H, H0, md.chain_permutations(L, False))
        sched = build_schedule(H, H0, L, perms, u1=True, K=CFG["K"], max_level=CFG["max_level"])
        led = Ledger(H, with_h4=True)
        r = run(Hm, sched, md.ref_bitstring(L, b), L, "FOLD", delta=CFG["delta"], eps=CFG["eps"],
                dtau=CFG["dtau"], smax=CFG["smax"], eta=CFG["eta"], ledger=led, guard=CFG.get("guard"))
        s, extra = 0, dict(e2=e2)
    Hs = Hm[basis][:, basis].toarray()
    ev, V = np.linalg.eigh(Hs)
    psi = r.circuit.state()
    ov = (V.T @ psi[basis]) ** 2
    k = int(np.argmax(ov))
    if s == 0:
        side = np.ones_like(ev, dtype=bool)
        closer = int(np.sum(np.abs(ev - CFG["delta"]) < abs(ev[k] - CFG["delta"])))
    else:
        side = ev < CFG["delta"] if s == 1 else ev > CFG["delta"]
        closer = int(np.sum(side & (np.abs(ev - CFG["delta"]) < abs(ev[k] - CFG["delta"]))))
    eig_full = np.zeros(2 ** L); eig_full[basis] = V[:, k]
    gs_full = np.zeros(2 ** L); gs_full[basis] = V[:, 0]
    rec = dict(spec, tag=tag, converged=r.converged, steps=r.steps, layers=r.k, K=len(sched),
               F=float(ov[k]), E_k=float(ev[k]), dE_rel=float(abs(ev[k] - CFG["delta"]) / (ev[-1] - ev[0])),
               n_closer=closer, var=float(r.hist["var"][-1]), circuits=float(led.total),
               ledger={kk: float(v) for kk, v in led.by.items()}, s=s, b=b,
               warm_overlap=float(V[np.searchsorted(basis, b), k] ** 2),
               S=entropies(psi, L), S_eig=entropies(eig_full, L), S_gs=entropies(gs_full, L),
               levels_used=[l.level for l in sched[: r.k]],
               hist={key: thin(r.hist[key]) for key in ("E", "var", "rho", "k", "circuits", "tau")},
               growth=r.growth, wall=time.time() - t0, rejects=_dyn.REJECTS - _rej0, cfg=CFG, **extra)
    with open(path, "w") as f:
        json.dump(rec, f)
    return tag, f"{time.time() - t0:.0f}s conv={r.converged} F={ov[k]:.4f} layers={r.k} circ={led.total:.2e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=12)
    ap.add_argument("--W", type=float, nargs="+", default=[10, 8, 6, 4, 2])
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--methods", nargs="+", default=["SI", "FOLD"])
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--smax", type=int, default=None)
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--max_level", type=int, default=None)
    ap.add_argument("--seed_list", default=None, help="e.g. 1,3")
    ap.add_argument("--out", default=None, help="results subdirectory (default results/excited)")
    ap.add_argument("--noguard", action="store_true", help="disable the growth guard (ablation)")
    a = ap.parse_args()
    if a.smax:
        CFG["smax"] = a.smax
    if a.K:
        CFG["K"] = a.K
    if a.max_level:
        CFG["max_level"] = a.max_level
    if a.noguard:
        CFG.pop("guard", None)
    if a.out:
        OUT = os.path.join(ROOT, "results", a.out)
    os.makedirs(OUT, exist_ok=True)
    seeds = [int(x) for x in a.seed_list.split(",")] if a.seed_list else list(range(a.seeds))
    jobs = [dict(L=a.L, W=W, seed=sd, method=m) for m in a.methods for W in a.W for sd in seeds]
    os.environ["SIDVITE_CFG"] = json.dumps(CFG)
    if "OUT" in globals():
        os.environ["SIDVITE_OUT"] = OUT
    with Pool(a.procs) as p:
        for tag, msg in p.imap_unordered(job, jobs):
            print(tag, msg, flush=True)
