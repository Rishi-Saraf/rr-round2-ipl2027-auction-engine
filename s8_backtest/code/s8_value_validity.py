"""S8c: across all 2026 lots, does the model's believed gain (at cutoff) predict realised gain after the auction better than
the market price? Spearman rank correlations, per-lot (Model + Data)."""
import pickle, sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import rr_common as rc
from fastscore import FastScore, FastObjective
if str(rc.ENGINE_SCRIPTS) not in sys.path: sys.path.insert(0, str(rc.ENGINE_SCRIPTS))
import rr_nonlinear_submod_v2 as nl
OUT = rc.V5 / "s8_backtest" / "out"
params = rc.load_engine_state()["params"]
comp = pickle.load(open(rc.V5 / "s3_skills/out/cache/components.pkl", "rb")); U_cut = comp["fold_test"]["U"]
players = pd.read_csv(rc.DATA_PACK / "players.csv"); os_all = {int(p): n != "India" for p, n in zip(players.player_id, players.nationality)}
bbb, matches, comps, pl, p11 = nl.load_raw_tables()
m_after = matches[matches.match_date > "2025-12-15"]
b_after = bbb[bbb.match_id.isin(m_after.match_id)]; p_after = p11[p11.match_id.isin(m_after.match_id)]
pred = pd.read_csv(rc.ENGINE_SCRIPTS.parent / "auction_sim_data/player_predictions_2027.csv")
wk = set(pd.to_numeric(pred.loc[pred.role == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int)) | {7260, 8182, 43798}
U_real, _, _ = nl.build_risk_adjusted_skill_matrix(b_after, p_after, pl, wk, target_season=2027)
balls_after = pd.concat([b_after.groupby("striker_id").size(), b_after.groupby("bowler_id").size()], axis=1).fillna(0).sum(axis=1)
def fo(U): return FastObjective(FastScore(U, {int(p): os_all.get(int(p), False) for p in U.index}, *params), 0.1929, 0.1515)
oc, orl = fo(U_cut), fo(U_real)
a26 = pd.read_csv(rc.INPUTS / "auctions/auction_players_2026.csv").reset_index().rename(columns={"index": "row"})
amap = pd.read_csv(rc.V5 / "s5_prices/out/auction_pid_map.csv")
a26 = a26.merge(amap[amap.source == "auction_2026"][["row", "pid"]], on="row", how="left")
a26 = a26[a26.pid.notna()].copy(); a26["pid"] = a26.pid.astype(int)
p11a = pd.read_csv(rc.DATA_PACK / "playing_eleven.csv")
rr26 = p11a[p11a.match_id.isin(matches[matches.comp_id == 3298].match_id) & (p11a.team_id == 3) & (p11a.is_played.astype(str).str.lower() == "true")].player_id.unique()
rrb = set(a26[(a26.team == "RR") & (a26.status == "sold")].pid)
pre = [int(p) for p in rr26 if int(p) not in rrb]
e0c, e0r = oc.expected(pre)[0], orl.expected(pre)[0]
L = a26[a26.pid.isin(U_cut.index)].copy()
L["believed_gain"] = [oc.expected(pre + [p])[0] - e0c for p in L.pid]
L["realised_gain"] = [orl.expected(pre + [p])[0] - e0r if p in U_real.index else np.nan for p in L.pid]
L["balls_after"] = L.pid.map(lambda p: balls_after.get(p, 0))
L.to_csv(OUT / "backtest_2026_lot_validity.csv", index=False)
rows = []
for lab, d in [("All 2026 lots with post-auction data", L.dropna(subset=["realised_gain"])),
               ("Lots with 120+ balls after the auction", L[(L.balls_after >= 120)].dropna(subset=["realised_gain"])),
               ("Sold lots only", L[(L.status == "sold")].dropna(subset=["realised_gain"]))]:
    r1 = spearmanr(d.believed_gain, d.realised_gain)
    r2 = spearmanr(d.price_cr.fillna(d.base_cr), d.realised_gain) if lab.startswith("Sold") else spearmanr(d.base_cr, d.realised_gain)
    top = d.sort_values("believed_gain", ascending=False).head(10)
    rows.append({"set": lab, "n": len(d), "spearman_model_vs_realised": round(r1.statistic, 3), "p_model": round(r1.pvalue, 4),
                 "spearman_market_vs_realised": round(r2.statistic, 3), "market_measure": "sale price" if lab.startswith("Sold") else "base price",
                 "top10_model_picks_mean_realised": round(top.realised_gain.mean(), 3), "all_mean_realised": round(d.realised_gain.mean(), 3)})
R = pd.DataFrame(rows); R.to_csv(OUT / "backtest_2026_value_validity.csv", index=False)
print(R.to_string(index=False))
print(L.sort_values("believed_gain", ascending=False).head(15)[["name", "status", "team", "price_cr", "believed_gain", "realised_gain", "balls_after"]].round(3).to_string(index=False))
print(L[L.pid.isin(rrb)][["name", "price_cr", "believed_gain", "realised_gain", "balls_after"]].round(3).to_string(index=False))
