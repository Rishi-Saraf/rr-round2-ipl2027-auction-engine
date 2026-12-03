import sys, time, random
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np, pandas as pd
import rr_common as rc
from fastscore import load_fast
from objective import Objective
pool = pd.read_csv(rc.V5 / "s0_setup/out/pool_2027.csv"); act = pool[(pool.active_12m == True) & pool.pid.notna()]
eo = dict(zip(act.pid.astype(int), act.overseas))
for eng in [rc.INPUTS / "engine/engine_state.pkl", rc.V5 / "s3_skills/out/engine_state_v5.pkl"]:
    fo, st = load_fast(eng, extra_os=eo); ob = Objective(eng, extra_os=eo)
    ids = [p for p in act.pid.astype(int) if p in st["U"].index]
    random.seed(1); R = list(rc.RR_IDS); mx = 0.0; mxe = 0.0; t1 = t2 = 0.0
    for i in range(60):
        r = R + random.sample(ids, random.randint(0, 6))
        a = time.time(); x = fo.expected(r); t1 += time.time() - a
        a = time.time(); y = ob.expected(r); t2 += time.time() - a
        mx = max(mx, abs(x[1] - y[1])); mxe = max(mxe, abs(x[0] - y[0]))
    print(f"{eng.name}: max |full diff| {mx:.2e}, max |expected diff| {mxe:.2e}; fast {t1:.1f}s vs original {t2:.1f}s for 60 rosters")
