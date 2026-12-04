import glob, json, os, subprocess, sys
ROOT = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(ROOT, "results"); P = os.path.join(R, "_parts")
def merged(prefix, order_key):
    recs = []
    for f in glob.glob(os.path.join(P, prefix + "*.json")):
        recs += json.load(open(f))
    return sorted(recs, key=order_key)
hs = merged("hs_", lambda r: (-r["W"], r["seed"])); json.dump(hs, open(os.path.join(R, "hs_compare.json"), "w"), indent=1)
vd = merged("vqdd_", lambda r: (r["W"], r["seed"])); json.dump(vd, open(os.path.join(R, "vqd_deep.json"), "w"), indent=1)
vc = merged("vqdc_", lambda r: (-r["W"], r["seed"])); json.dump(vc, open(os.path.join(R, "vqd_compare.json"), "w"), indent=1)
sn = merged("sn_", lambda r: (-r["W"], r["seed"], r["method"], r["shots"]))
json.dump([r for r in sn if r.get("boost", 1.0) == 1.0], open(os.path.join(R, "shot_noise.json"), "w"))
json.dump([r for r in sn if r.get("boost", 1.0) != 1.0], open(os.path.join(R, "shot_noise_alloc.json"), "w"))
print("merged: hs", len(hs), "vqd_deep", len(vd), "vqd_compare", len(vc), "shot", len(sn), flush=True)
env = dict(os.environ, OMP_NUM_THREADS="1")
for s in ["validate_paper", "energies", "resources", "make_figures", "targets_analysis", "accel_analysis", "weak_analysis", "fig_budget"]:
    p = subprocess.run([sys.executable, os.path.join("experiments", s + ".py")], cwd=ROOT, capture_output=True, text=True, env=env)
    print("==", s, "exit", p.returncode, "|", p.stdout[-400:].replace("\n", " | "), p.stderr[-600:], flush=True)
