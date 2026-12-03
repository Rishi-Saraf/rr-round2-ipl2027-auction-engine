"""S8h: V3 against Cautious RAR on V3's own target: realised IPL 2026 value (runs above par per innings for batters,
per match for bowlers; V3 engine compute_test_targets, min 8 innings / 60 legal balls). Predictors known at 15.12.2025:
V3 discipline value (s3_skills/out/v3_cut2026) and Cautious RAR per match (features_*_2025.csv). Two groups: every
player with an IPL 2026 target, and the 2026 auction lots only."""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/s3_skills/code/v3"); sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import rr_common as rc
from rr_v3_engine import load_raw_tables, slice_by_cutoff, measure_w_phase, compute_test_targets
bbb, matches, comps, players, p11 = load_raw_tables()
b_tr, m_tr, p_tr, _ = slice_by_cutoff(bbb, matches, p11, "2025-12-15")
w = measure_w_phase(b_tr)
tb, cb, rb, tw, cw, rw = compute_test_targets(bbb, [2026], w, 8, 60)
tb = tb["target"] if isinstance(tb, pd.DataFrame) else tb; tw = tw["target"] if isinstance(tw, pd.DataFrame) else tw
V = rc.V5 / "s3_skills" / "out" / "v3_cut2026"
vb = pd.read_csv(V / "v3_values_bat_cut2026.csv").set_index("player_id"); vw = pd.read_csv(V / "v3_values_bwl_cut2026.csv").set_index("player_id")
fb = pd.read_csv(rc.INPUTS / "leak_free_cutoffs" / "features_bat_2025.csv").set_index("player_id")["Cautious RAR/Match"]
fw = pd.read_csv(rc.INPUTS / "leak_free_cutoffs" / "features_bowl_2025.csv").set_index("player_id")["Cautious RAR/Match"]
lots = set(pd.read_csv(rc.V5 / "s8_backtest" / "out" / "backtest_2026_quality_v3_rows.csv").pid.dropna().astype(int))
rng = np.random.default_rng(5); rows = []
for disc, T, vv, cr in [("batting", tb, vb, fb), ("bowling", tw, vw, fw)]:
    D = pd.DataFrame({"target": T}); D["v3_value"] = D.index.map(vv.value_per_match); D["v3_consensus"] = D.index.map(vv.consensus_score)
    D["cautious_rar"] = D.index.map(cr)
    for grp, d0 in [("all players with an IPL 2026 target", D), ("2026 auction lots only", D[D.index.isin(lots)])]:
        d = d0.dropna(subset=["v3_value", "cautious_rar"])
        if len(d) < 10:
            continue
        r_v3 = spearmanr(d.v3_value, d.target).statistic; r_cr = spearmanr(d.cautious_rar, d.target).statistic
        win = np.mean([(lambda s: spearmanr(s.v3_value, s.target).statistic > spearmanr(s.cautious_rar, s.target).statistic)(d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))) for _ in range(500)])
        rows.append({"discipline": disc, "group": grp, "n": len(d), "rho V3 value": round(r_v3, 3), "rho Cautious RAR": round(r_cr, 3), "share of bootstraps V3 better": round(float(win), 3)})
R = pd.DataFrame(rows); R.to_csv(rc.V5 / "s8_backtest" / "out" / "backtest_2026_v3_own_target.csv", index=False); print(R.to_string(index=False))
