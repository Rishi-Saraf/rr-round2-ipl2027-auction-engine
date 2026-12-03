"""S8d: which leak-free value measure, known at the 2026 auction cutoff, best predicts what a lot delivered for RR afterwards?
Candidates (all at 15.12.2025): (a) model Best-12 marginal gain (v4 objective); (b) soft gap-fill score: sum over 9 skills of
weight x max(0, player skill - RR's k-th best holder), no Best-12 threshold; (c) player quality: Cautious RAR per match
(user's v3 metric, cutoff vectors, bat + bowl); (d) gap-weighted skill sum; (e) market: base price; (f) last contract price.
Target 1: realised marginal gain (same objective, post-auction U). Target 2: realised soft gap-fill (smooth).
Spearman with 1,000 bootstrap CI."""
import pickle, sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import rr_common as rc
OUT = rc.V5 / "s8_backtest" / "out"
L = pd.read_csv(OUT / "backtest_2026_lot_validity.csv")
comp = pickle.load(open(rc.V5 / "s3_skills/out/cache/components.pkl", "rb")); U_cut = comp["fold_test"]["U"]
st = rc.load_engine_state(); skills, fw, base_w, pitch_w, taus, topk = st["params"]
avg_w = pitch_w @ fw
# realised U (rebuild quickly from s8 policy run is not saved; recompute)
if str(rc.ENGINE_SCRIPTS) not in sys.path: sys.path.insert(0, str(rc.ENGINE_SCRIPTS))
import rr_nonlinear_submod_v2 as nl
bbb, matches, comps, pl, p11 = nl.load_raw_tables()
ma = matches[matches.match_date > "2025-12-15"]; ba = bbb[bbb.match_id.isin(ma.match_id)]; pa = p11[p11.match_id.isin(ma.match_id)]
pred = pd.read_csv(rc.ENGINE_SCRIPTS.parent / "auction_sim_data/player_predictions_2027.csv")
wk = set(pd.to_numeric(pred.loc[pred.role == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int)) | {7260, 8182, 43798}
U_real, _, _ = nl.build_risk_adjusted_skill_matrix(ba, pa, pl, wk, target_season=2027)
p11a = pd.read_csv(rc.DATA_PACK / "playing_eleven.csv")
rr26 = p11a[p11a.match_id.isin(matches[matches.comp_id == 3298].match_id) & (p11a.team_id == 3) & (p11a.is_played.astype(str).str.lower() == "true")].player_id.unique()
a26 = pd.read_csv(rc.INPUTS / "auctions/auction_players_2026.csv")
rrb = set(L[(L.team == "RR") & (L.status == "sold")].pid)
pre = [int(p) for p in rr26 if int(p) not in rrb]


def softfill(U, pid, squad):
    """Sum over skills of avg weight x (player - k-th best squad holder)+ / tau, k = len(top-k caps)."""
    if pid not in U.index:
        return np.nan
    s = 0.0
    sq = U.loc[[p for p in squad if p in U.index], skills]
    for j, sk in enumerate(skills):
        k = len(topk[j]); vals = np.sort(sq[sk].to_numpy())[::-1]
        kth = vals[k - 1] if len(vals) >= k else 0.0
        s += avg_w[j] * max(0.0, U.loc[pid, sk] - kth) / taus[j]
    return 100 * s


# gap weights: how far RR is below the 10-team-style P75 standard is not available for 2026 squads -> use 1 - saturation of RR's capacity
cap = []
for j, sk in enumerate(skills):
    v = np.sort(U_cut.loc[[p for p in pre if p in U_cut.index], sk].to_numpy())[::-1]; k = min(len(v), len(topk[j]))
    cap.append(float(v[:k] @ np.asarray(topk[j])[:k]))
gapw = avg_w * np.exp(-np.array(cap) / taus) / taus  # marginal value of one more unit of each skill for RR (derivative of the saturation)
L["soft_fill_cut"] = [softfill(U_cut, p, pre) for p in L.pid]
L["soft_fill_real"] = [softfill(U_real, p, pre) for p in L.pid]
L["gap_weighted_skill_cut"] = [float(U_cut.loc[p, skills].to_numpy() @ gapw) if p in U_cut.index else np.nan for p in L.pid]
fb = pd.read_csv(rc.INPUTS / "leak_free_cutoffs/features_bat_2025.csv"); fw_ = pd.read_csv(rc.INPUTS / "leak_free_cutoffs/features_bowl_2025.csv")
rar = fb.set_index("player_id")["Cautious RAR/Match"].add(fw_.set_index("player_id")["Cautious RAR/Match"], fill_value=0)
L["rar_cut"] = L.pid.map(rar)
pm = pd.read_csv(rc.V5 / "s5_prices/out/features_all.csv") if (rc.V5 / "s5_prices/out/features_all.csv").exists() else None
if pm is not None and {"year", "pid", "lp"}.issubset(pm.columns):
    L["last_price"] = L.pid.map(pm[pm.year == 2026].drop_duplicates("pid").set_index("pid").lp)
else:
    L["last_price"] = np.nan
L.to_csv(OUT / "backtest_2026_predictor_race_rows.csv", index=False)
rng = np.random.default_rng(3)
preds = {"(a) Best-12 marginal gain (v4 objective)": "believed_gain", "(b) soft gap-fill, no threshold": "soft_fill_cut",
         "(c) Cautious RAR per match (user's vectors; not V3)": "rar_cut", "(d) gap-weighted skill sum": "gap_weighted_skill_cut",
         "(e) base price": "base_cr", "(f) last contract price": "last_price"}
rows = []
for tname, tcol in [("realised Best-12 marginal gain", "realised_gain"), ("realised soft gap-fill", "soft_fill_real")]:
    for sub_name, d0 in [("all lots with post-auction data", L), ("120+ balls after", L[L.balls_after >= 120])]:
        for pn, pc in preds.items():
            d = d0[[pc, tcol]].dropna()
            if len(d) < 15:
                continue
            r = spearmanr(d[pc], d[tcol]).statistic
            bs = [spearmanr(*d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))[[pc, tcol]].to_numpy().T).statistic for _ in range(300)]
            rows.append({"target": tname, "subset": sub_name, "predictor": pn, "n": len(d), "spearman": round(r, 3),
                         "ci90_lo": round(np.nanpercentile(bs, 5), 3), "ci90_hi": round(np.nanpercentile(bs, 95), 3)})
R = pd.DataFrame(rows); R.to_csv(OUT / "backtest_2026_predictor_race.csv", index=False)
print(R.to_string(index=False))
