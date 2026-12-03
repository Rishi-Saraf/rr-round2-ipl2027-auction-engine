"""S6a: marginal Best-12 gain of every active pool player for each of the 10 teams (own fixture mix, own overseas flags).
Usage: python3 -I s6a_team_gains.py [engine_state.pkl]   (default: v4.2 engine; pass s3_skills/out/engine_state_v5.pkl when ready)"""
import pickle
import sys
import time
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc

OUT = rc.V5 / "s6_auction_sim" / "out"
state_path = sys.argv[1] if len(sys.argv) > 1 else str(rc.INPUTS / "engine" / "engine_state.pkl")
st = pickle.load(open(state_path, "rb"))
if str(rc.ENGINE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(rc.ENGINE_SCRIPTS))
from rr_role_cluster_pipeline_p2 import FastVenueScorer
U = st["U"]
pool = pd.read_csv(rc.V5 / "s0_setup" / "out" / "pool_2027.csv")
act = pool[(pool.active_12m == True) & pool.pid.notna()].copy(); act["pid"] = act.pid.astype(int)
act = act[act.pid.isin(U.index)]
rost = pd.read_csv(rc.V5 / "s4_squad_audit" / "out" / "team_rosters_pid.csv").dropna(subset=["pid"])
teams = pd.read_csv(rc.V5 / "s4_squad_audit" / "out" / "team_best12_scores.csv")
os_map = dict(st["os_map"])
for _, r in rost.iterrows():
    os_map[int(r.pid)] = bool(r.overseas)
for _, r in act.iterrows():
    os_map[int(r.pid)] = bool(r.overseas)
sc = FastVenueScorer(U, os_map, *st["params"])
t0 = time.time()
rows = []
for _, t in teams.iterrows():
    fw = np.array(eval(t.fixture_mix)) if isinstance(t.fixture_mix, str) else np.array(t.fixture_mix)
    sc.fw_arr = fw / fw.sum(); sc._cache.clear()
    ids = [int(p) for p in rost[rost.team == t.team].pid if int(p) in U.index]
    base = sc.score_14games(ids)
    for pid in act.pid:
        rows.append({"team": t.team, "pid": int(pid), "gain": sc.score_14games(ids + [int(pid)]) - base})
g = pd.DataFrame(rows)
wide = g.pivot(index="pid", columns="team", values="gain")
wide.to_csv(OUT / "team_gain_matrix.csv")
name = dict(zip(act.pid, act.list_name))
summ = pd.DataFrame({"pid": wide.index, "player": [name[p] for p in wide.index], "rr_gain": wide["RR"].values,
                     "max_rival_gain": wide.drop(columns="RR").max(axis=1).values, "top_rival": wide.drop(columns="RR").idxmax(axis=1).values,
                     "n_teams_gain_gt_0.1": (wide > 0.1).sum(axis=1).values})
summ = summ.sort_values("rr_gain", ascending=False); summ.to_csv(OUT / "team_gain_summary.csv", index=False)
print(f"{len(act)} players x {len(teams)} teams in {time.time()-t0:.0f}s; engine: {state_path}")
print(summ.head(25).round(3).to_string(index=False))
