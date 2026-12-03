"""S8i: for players with little IPL/T20I cricket at the 2026 auction cutoff, which measure known on 15.12.2025 best predicts
how they actually did in IPL 2026? (Model, leak-free). Measures: Cautious RAR per match (features_*_2025; all tiers,
tier-weighted), V3 value per match (rebuilt at the cutoff), and the nine-skill engine at the cutoff (sum of the
discipline's skills, components.pkl fold_test U). Target: V3 engine compute_test_targets for IPL 2026 (batters >= 8 innings,
bowlers >= 60 legal balls). Domestic = fewer than 120 IPL or T20I balls in the data up to the cutoff."""
import pickle, sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/s3_skills/code/v3"); sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import rr_common as rc
from rr_v3_engine import load_raw_tables, slice_by_cutoff, measure_w_phase, compute_test_targets
bbb, matches, comps, players, p11 = load_raw_tables()
b_tr, m_tr, p_tr, _ = slice_by_cutoff(bbb, matches, p11, "2025-12-15")
tb, _, _, tw, _, _ = compute_test_targets(bbb, [2026], measure_w_phase(b_tr), 8, 60)
tb = tb["target"] if isinstance(tb, pd.DataFrame) else tb; tw = tw["target"] if isinstance(tw, pd.DataFrame) else tw
fb = pd.read_csv(rc.INPUTS / "leak_free_cutoffs" / "features_bat_2025.csv").set_index("player_id")
fw = pd.read_csv(rc.INPUTS / "leak_free_cutoffs" / "features_bowl_2025.csv").set_index("player_id")
V = rc.V5 / "s3_skills" / "out" / "v3_cut2026"
vb = pd.read_csv(V / "v3_values_bat_cut2026.csv").set_index("player_id"); vw = pd.read_csv(V / "v3_values_bwl_cut2026.csv").set_index("player_id")
U = pickle.load(open(rc.V5 / "s3_skills/out/cache/components.pkl", "rb"))["fold_test"]["U"]
bat_sk = ["bat_pp", "bat_mid_spin", "bat_mid_pace", "bat_death"]; bwl_sk = ["bowl_pp_pace", "bowl_mid_spin", "bowl_mid_pace", "bowl_death"]
top = b_tr[b_tr.tier.isin(["IPL", "T20I", "T20_WC"])]
TOP_BAT = top[top.is_ball_faced == 1].groupby("striker_id").size(); TOP_BWL = top[top.is_legal == 1].groupby("bowler_id").size()
rows = []; rng = np.random.default_rng(8)
for disc, T, F, VV, SK, TT in [("batting", tb, fb, vb, bat_sk, TOP_BAT), ("bowling", tw, fw, vw, bwl_sk, TOP_BWL)]:
    D = pd.DataFrame({"target": T})
    D["cautious_rar"] = D.index.map(F["Cautious RAR/Match"]); D["v3"] = D.index.map(VV.value_per_match)
    D["engine"] = [float(U.loc[p, SK].sum()) if p in U.index else np.nan for p in D.index]
    D["top_tier_balls"] = D.index.map(TT).fillna(0)
    for grp, d0 in [("domestic at cutoff (< 120 top-tier balls)", D[D.top_tier_balls < 120]), ("established (120+ top-tier balls)", D[D.top_tier_balls >= 120])]:
        d = d0.dropna(subset=["cautious_rar", "v3", "engine"])
        if len(d) < 8:
            rows.append({"discipline": disc, "group": grp, "n": len(d)}); continue
        r = {m: spearmanr(d[m], d.target).statistic for m in ["cautious_rar", "v3", "engine"]}
        win = np.mean([(lambda s: spearmanr(s.cautious_rar, s.target).statistic > max(spearmanr(s.v3, s.target).statistic, spearmanr(s.engine, s.target).statistic))(d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))) for _ in range(500)])
        rows.append({"discipline": disc, "group": grp, "n": len(d), "rho Cautious RAR": round(r["cautious_rar"], 3), "rho V3": round(r["v3"], 3),
                     "rho skill engine": round(r["engine"], 3), "share of bootstraps Cautious RAR best": round(float(win), 3)})
R = pd.DataFrame(rows); R.to_csv(rc.V5 / "s8_backtest" / "out" / "backtest_2026_domestic_translation.csv", index=False); print(R.to_string(index=False))
