import json, os, sys, time, traceback
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import importlib
tasks = json.load(open(sys.argv[1]))
mods = {}
for t in tasks:
    m = mods.get(t["mod"]) or importlib.import_module(t["mod"]); mods[t["mod"]] = m
    m.OUT = os.path.join(ROOT, "results", t["set"]); os.makedirs(m.OUT, exist_ok=True)
    if t["cfg"] is not None:
        m.CFG.clear(); m.CFG.update(t["cfg"])
    t0 = time.time()
    try:
        spec = tuple(t["spec"]) if isinstance(t["spec"], list) else t["spec"]
        res = m.job(spec)
        print(t["set"], res, "%.0fs" % (time.time() - t0), flush=True)
    except Exception:
        print("FAILED", t["set"], t["spec"], traceback.format_exc(), flush=True)
print("WORKER DONE", flush=True)
