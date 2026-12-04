"""Targeting experiments for the shift-invert dynamic VITE (items: delta sweep, multi-start,
second model). One run = one (model, W, seed, target fraction, warm-start rank, method).

  model 'heis': disordered Heisenberg chain (Millar et al.), S^z = 0 sector, U(1) schedule
  model 'rfim': random-field Ising chain in a transverse field (Imbrie), full Hilbert space
  delta = E_min + f (E_max - E_min) of the searched space (f = --fracs), or delta = 0 with --abs0

usage: python experiments/excited_targets.py --model heis --L 12 --W 6 8 10 --seeds 4 \
           --fracs 0.1 0.25 0.75 0.9 --ranks 0 --methods SI --out targets_heis
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sidvite import pauli as pl, models as md
from sidvite.excited import run_excited, sector_basis, warm_start
from sidvite.schedule import build_schedule
from sidvite.dynamic import run
from sidvite.cost import Ledger

CFG = dict(eps=0.9, K=150, max_level=4, smax=1000, eta=1e-6, dtau=0.1, kappa=0.1, probe=25, guard=0.01)
OUT = None
_env_cfg = os.environ.get("SIDVITE_CFG")
if _env_cfg:
    CFG.clear(); CFG.update(json.loads(_env_cfg))
if os.environ.get("SIDVITE_OUT"):
    OUT = os.environ["SIDVITE_OUT"]


def system(model, L, W, seed):
    if model == "heis":
        H = md.heisenberg_chain(L, md.disorder_fields(L, W, seed))
        basis, u1 = sector_basis(L), True
    else:
        H = md.random_field_ising(L, W, seed)
        basis, u1 = np.arange(2 ** L, dtype=np.int64), False
    return H, basis, u1


def job(spec):
    model, L, W, seed, f, rank, method = (spec[k] for k in ("model", "L", "W", "seed", "f", "rank", "method"))
    warm = spec.get("warm", "bit") if isinstance(spec, dict) else "bit"
    tag = f"{method}_{model}_L{L}_W{W:g}_s{seed}_f{f if f is not None else 'abs0'}_r{rank}" + ("_pair" if warm == "pair" else "")
    path = os.path.join(OUT, tag + ".json")
    if os.path.exists(path):
        return tag, "skip"
    t0 = time.time()
    from sidvite import dynamic as _dyn
    _rej0 = _dyn.REJECTS
    H, basis, u1 = system(model, L, W, seed)
    Hm = pl.matrix(H, L)
    Hs = Hm[basis][:, basis].toarray()
    ev, V = np.linalg.eigh(Hs)
    delta = 0.0 if f is None else float(ev[0] + f * (ev[-1] - ev[0]))
    if method == "SI":
        o = run_excited(H, L, delta, eps=CFG["eps"], K=CFG["K"], max_level=CFG["max_level"], probe=CFG["probe"],
                        smax=CFG["smax"], eta=CFG["eta"], dtau=CFG["dtau"], kappa=CFG["kappa"], guard=CFG.get("guard"),
                        rank=rank, basis=basis, u1=u1, warm=warm)
        r, led, b, s = o.result, o.ledger, o.b, o.s
        warm_info = getattr(o, "warm_info", None)
    else:  # FOLD
        b, _ = warm_start(Hm, basis, delta, rank=rank)
        H0 = md.bitstring_field(L, b)
        perms = md.symmetry_group(H, H0, md.chain_permutations(L, False))
        sched = build_schedule(H, H0, L, perms, u1=u1, K=CFG["K"], max_level=CFG["max_level"])
        led = Ledger(H, with_h4=True)
        r = run(Hm, sched, md.ref_bitstring(L, b), L, "FOLD", delta=delta, eps=CFG["eps"], dtau=CFG["dtau"],
                smax=CFG["smax"], eta=CFG["eta"], ledger=led, guard=CFG.get("guard"))
        s = 0
    psi = r.circuit.state()
    ov = (V.T @ psi[basis]) ** 2
    k = int(np.argmax(ov))
    t = int(np.argmin(np.abs(ev - delta)))                       # closest level overall
    E = float(r.hist["E"][-1])
    rec = dict(spec, tag=tag, delta=delta, E0=float(ev[0]), Emax=float(ev[-1]), D=len(ev),
               converged=r.converged, steps=r.steps, layers=r.k, var=float(r.hist["var"][-1]),
               E=E, k=k, E_k=float(ev[k]), F=float(ov[k]), dE=abs(E - float(ev[k])),
               t=t, E_t=float(ev[t]), levels_off=int(abs(k - t)),
               n_closer=int(np.sum(np.abs(ev - delta) < abs(ev[k] - delta))),
               gap_local=float(min([abs(ev[k] - ev[j]) for j in (k - 1, k + 1) if 0 <= j < len(ev)])),
               spacing_mean=float((ev[-1] - ev[0]) / (len(ev) - 1)),
               circuits=float(led.total), ledger={kk: float(v) for kk, v in led.by.items()}, s=s, b=int(b),
               wall=time.time() - t0, rejects=_dyn.REJECTS - _rej0, cfg=CFG,
               warm=warm, warm_info=locals().get("warm_info"))
    with open(path, "w") as fh:
        json.dump(rec, fh)
    return tag, f"{time.time() - t0:.0f}s conv={r.converged} k={k} t={t} F={ov[k]:.4f} circ={led.total:.2e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="heis")
    ap.add_argument("--L", type=int, default=12)
    ap.add_argument("--W", type=float, nargs="+", default=[6, 8, 10])
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seed_list", default=None)
    ap.add_argument("--fracs", type=float, nargs="*", default=[0.1, 0.25, 0.75, 0.9])
    ap.add_argument("--abs0", action="store_true", help="delta = 0 instead of fractions")
    ap.add_argument("--ranks", type=int, nargs="+", default=[0])
    ap.add_argument("--methods", nargs="+", default=["SI"])
    ap.add_argument("--warm", default="bit", choices=["bit", "pair"], help="warm start: bitstring or resonant pair")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    OUT = os.path.join(ROOT, "results", a.out)
    os.makedirs(OUT, exist_ok=True)
    seeds = [int(x) for x in a.seed_list.split(",")] if a.seed_list else list(range(a.seeds))
    fr = [None] if a.abs0 else a.fracs
    jobs = [dict(model=a.model, L=a.L, W=W, seed=sd, f=f, rank=rk, method=m, warm=a.warm)
            for m in a.methods for rk in a.ranks for f in fr for W in a.W for sd in seeds]
    os.environ["SIDVITE_CFG"] = json.dumps(CFG)
    if "OUT" in globals():
        os.environ["SIDVITE_OUT"] = OUT
    with Pool(a.procs) as p:
        for tag, msg in p.imap_unordered(job, jobs):
            print(tag, msg, flush=True)
