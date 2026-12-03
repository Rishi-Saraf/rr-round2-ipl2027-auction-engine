"""RR against all 10 teams before and after the final plan (rivals as retained; Model). v4.2 skills (same as S4) and v5 skills."""
import sys, json
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np, pandas as pd
import rr_common as rc
from fastscore import load_fast
OUT = rc.V5 / "s7_optimiser" / "out"
plan = pd.read_csv(OUT / (sys.argv[1] if len(sys.argv) > 1 else "FINAL_final_plan.csv")).pid.astype(int).tolist()
TAGB = sys.argv[2] if len(sys.argv) > 2 else "FINAL"
rost = pd.read_csv(rc.V5 / "s4_squad_audit/out/team_rosters_pid.csv").dropna(subset=["pid"])
teams = pd.read_csv(rc.V5 / "s4_squad_audit/out/team_best12_scores.csv")
pool = pd.read_csv(rc.V5 / "s0_setup/out/pool_2027.csv")
eo = {int(p): bool(o) for p, o in zip(rost.pid, rost.overseas)}; eo.update({int(p): bool(o) for p, o in zip(pool.pid.dropna(), pool[pool.pid.notna()].overseas)})
rows, caps = [], []
for eng, path in [("v42", rc.INPUTS / "engine/engine_state.pkl"), ("v5", rc.V5 / "s3_skills/out/engine_state_v5.pkl")]:
    fo, st = load_fast(path, extra_os=eo); fs = fo.fs; skills = fs.skills; topk = st["params"][5]
    for _, t in teams.iterrows():
        mix = np.array(json.loads(t.fixture_mix)) if isinstance(t.fixture_mix, str) else np.array(t.fixture_mix)
        fs.fw = mix / mix.sum(); fs._cache.clear(); fo._cache.clear()
        ids = [int(p) for p in rost[rost.team == t.team].pid if int(p) in fs.idx]
        for label, r in ([("before", ids), ("after", ids + plan)] if t.team == "RR" else [("before", ids)]):
            e, f = fo.expected(r)
            cap = np.zeros(9)
            for pz in range(4):
                _, ch = fs.best_k(r, fs.pitch_w[:, pz]); M = fs.M[[fs.idx[c] for c in ch]]
                for j in range(9):
                    v = np.sort(M[:, j])[::-1]; k = min(len(v), len(topk[j])); cap[j] += fs.fw[pz] * float(v[:k] @ np.asarray(topk[j])[:k])
            rows.append({"engine": eng, "team": t.team, "state": label, "best12_full": round(f, 3), "best12_expected": round(e, 3)})
            caps.append({"engine": eng, "team": t.team, "state": label, **dict(zip(skills, np.round(cap, 3)))})
S = pd.DataFrame(rows); K = pd.DataFrame(caps)
out = []
for eng in ["v42", "v5"]:
    for state in ["before", "after"]:
        s = S[(S.engine == eng) & ((S.team != "RR") | (S.state == state))]
        k = K[(K.engine == eng) & ((K.team != "RR") | (K.state == state))].set_index("team")
        rk = s.set_index("team").best12_expected.rank(ascending=False, method="min")
        rkf = s.set_index("team").best12_full.rank(ascending=False, method="min")
        sr = k[[c for c in k.columns if c not in ("engine", "state")]].rank(ascending=False, method="min").loc["RR"].astype(int)
        out.append({"engine": eng, "rr_state": state, "rr_expected": s.set_index("team").best12_expected["RR"], "rr_rank_expected": int(rk["RR"]),
                    "rr_full": s.set_index("team").best12_full["RR"], "rr_rank_full": int(rkf["RR"]), **{f"rank_{c}": int(v) for c, v in sr.items()}})
O = pd.DataFrame(out); O.to_csv(OUT / f"{TAGB}_rr_vs_all10_before_after.csv", index=False); S.to_csv(OUT / f"{TAGB}_team_scores.csv", index=False); K.to_csv(OUT / f"{TAGB}_team_capacities.csv", index=False)
print(O.to_string(index=False)); print(S[S.engine == "v42"].sort_values("best12_expected", ascending=False).to_string(index=False))
