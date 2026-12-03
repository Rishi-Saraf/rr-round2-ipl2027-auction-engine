#!/usr/bin/env python3
"""
Rajasthan Royals Analytical Squad-Graph & Non-Parametric Cross-Attention Layer (v2 — 14 Dimensions)
Upgrades over v1:
- Adds explicit WK_Quality_Depth dimension (using playing_eleven is_wk_pct).
- Isolates Middle-Order Spin-Hitting (roles 3-6) and Middle-Order Finishing (roles 5-6) so
  RR's elite openers (Sooryavanshi, Jaiswal) cannot mask middle-order / finisher deficits.
- Re-runs comparison against player_predictions_2027.csv (10,000-auction sim).
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

DATA_DIR = Path("/working_dir/c_8d68e3d5c3dc2806/data_r2/Round 2 Problem Statement & Data Pack")
INT_DIR = Path("/working_dir/c_8d68e3d5c3dc2806/intermediate")
OUT_DIR = Path("/working_dir/c_8d68e3d5c3dc2806/artifacts/file_generation/ttl=63d/output")
SQUAD_CSV = Path("/working_dir/c_8d68e3d5c3dc2806/skills/user/rr-auction-selector/08_rr_current_squad.csv")
PRED_CSV = Path("/working_dir/c_8d68e3d5c3dc2806/downloads/player_predictions_2027.csv")

DIMS = [
    ("Bat_Opener_PP", "Bat: Opener & PP Impact (1-2)"),
    ("Bat_MidOrder_Pace", "Bat: Middle-Order vs Pace (3-6)"),
    ("Bat_MidOrder_Spin", "Bat: Middle-Order vs Spin (3-6)"),
    ("Bat_Finisher_5_6", "Bat: Finisher & Death (5-6)"),
    ("Bat_RR_Home_Fit", "Bat: Jaipur/Guwahati Fit"),
    ("Bat_RHB_Balance", "Bat: RHB Order Balance"),
    ("WK_Quality_Depth", "WK: Keeping Depth & Batting"),
    ("Bowl_PP_Pace", "Bowl: Powerplay Pace"),
    ("Bowl_Mid_Spin", "Bowl: Middle Spin"),
    ("Bowl_Mid_Pace", "Bowl: Middle Pace"),
    ("Bowl_Death_Control", "Bowl: Death Control"),
    ("Bowl_RR_Home_Fit", "Bowl: Jaipur/Guwahati Fit"),
    ("Bowl_Dual_Hand", "Bowl: LHB+RHB Control"),
    ("AllRound_Utility", "All-Rounder Dual Utility"),
]
DIM_KEYS = [k for k, _ in DIMS]
DIM_LABELS = dict(DIMS)


def zscore_proven(s: pd.Series, prov_mask: pd.Series) -> pd.Series:
    sub = s[prov_mask].dropna()
    mu = float(sub.mean()) if len(sub) else 0.0
    sd = float(sub.std(ddof=1)) if len(sub) > 1 and sub.std(ddof=1) > 1e-8 else 1.0
    return ((s - mu) / sd).fillna(0.0).clip(-3.0, 3.0)


def main():
    bat = pd.read_csv(INT_DIR / "batters_vectors.csv")
    bwl = pd.read_csv(INT_DIR / "bowlers_vectors.csv")
    ov = pd.read_csv(OUT_DIR / "v3_leaderboard_overall.csv")
    sc = pd.read_csv(OUT_DIR / "v3_leaderboard_scouting.csv")
    sq = pd.read_csv(SQUAD_CSV)
    matches = pd.read_csv(DATA_DIR / "matches.csv")
    comps = pd.read_csv(DATA_DIR / "comps.csv")
    p11 = pd.read_csv(DATA_DIR / "playing_eleven.csv")
    pred = pd.read_csv(PRED_CSV)

    bat_i = bat.set_index("player_id")
    bwl_i = bwl.set_index("player_id")
    all_ids = sorted(set(bat_i.index) | set(bwl_i.index))

    K = pd.DataFrame(0.0, index=all_ids, columns=DIM_KEYS)
    K.index.name = "player_id"

    prov_bat = (bat_i["v3_pool"] == "Proven")
    prov_bwl = (bwl_i["v3_pool"] == "Proven")

    jaipur_w, guw_w = 19.0 / 28.0, 9.0 / 28.0
    active_bat = (bat_i["v3_sample"] >= 60)
    b_conf = np.sqrt(bat_i["v3_sample"].clip(lower=0) / (bat_i["v3_sample"].clip(lower=0) + 150.0))
    b_mult = np.where(active_bat, np.where(prov_bat, 1.0, np.maximum(b_conf, 0.45)), 0.0)

    # Role-isolated batting capabilities (openers can NO LONGER mask middle-order / finisher deficits!)
    is_opener = bat_i["v3_role"].isin(["1-2"]).astype(float)
    is_mid = bat_i["v3_role"].isin(["3-4", "5-6"]).astype(float)
    is_fin = bat_i["v3_role"].isin(["5-6"]).astype(float)
    # Give #3-4 partial finishing credit (0.35) and #7+ partial (0.4) if active
    fin_gate = np.where(bat_i["v3_role"] == "5-6", 1.0, np.where(bat_i["v3_role"] == "3-4", 0.30, 0.0))

    z_val_b = zscore_proven(bat_i["v3_value_per_match"], prov_bat)
    z_pp = 0.5 * zscore_proven(bat_i["startup_rae_b1_10"], prov_bat) + 0.5 * z_val_b
    z_pace = zscore_proven(bat_i["rae_vs_pace"], prov_bat)
    z_spin = zscore_proven(bat_i["rae_vs_spin"], prov_bat)
    z_fin = 0.5 * zscore_proven(bat_i["acceleration_slope"], prov_bat) + 0.5 * z_val_b
    z_home_b = zscore_proven(jaipur_w * bat_i["rae_c3"] + guw_w * bat_i["rae_c2"], prov_bat)
    is_rhb = bat_i["batting_type"].fillna("").str.contains("Right", case=False).astype(float)
    z_rhb = is_rhb * np.clip(z_val_b + 0.5, 0.0, 3.0)

    # Explicit WK dimension: is_wk_pct >= 0.20 in data OR marked Wicketkeeper in auction pool
    pred_wk_ids = set(pd.to_numeric(pred.loc[pred["role"] == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int))
    is_wk = ((bat_i["is_wk_pct"].fillna(0.0) >= 0.20) | (bat_i.index.isin(pred_wk_ids))).astype(float)
    # WK capability = 1.0 baseline keeping utility + batting value boost (only for active IPL-tested or registered WKs)
    wk_val = is_wk * np.clip(1.0 + 0.5 * z_val_b, 0.3, 3.0) * np.where((bat_i["v3_sample"] >= 30) | (bat_i["balls_faced"] >= 120), 1.0, 0.0)

    K.loc[bat_i.index, "Bat_Opener_PP"] = (z_pp + 0.5).clip(lower=0.0) * is_opener * b_mult
    K.loc[bat_i.index, "Bat_MidOrder_Pace"] = (z_pace + 0.5).clip(lower=0.0) * is_mid * b_mult
    K.loc[bat_i.index, "Bat_MidOrder_Spin"] = (z_spin + 0.5).clip(lower=0.0) * is_mid * b_mult
    K.loc[bat_i.index, "Bat_Finisher_5_6"] = (z_fin + 0.5).clip(lower=0.0) * fin_gate * b_mult
    K.loc[bat_i.index, "Bat_RR_Home_Fit"] = (z_home_b + 0.5).clip(lower=0.0) * b_mult
    K.loc[bat_i.index, "Bat_RHB_Balance"] = z_rhb * b_mult
    K.loc[bat_i.index, "WK_Quality_Depth"] = wk_val

    # Bowling capabilities
    active_bwl = (bwl_i["v3_sample"] >= 60)
    w_conf = np.sqrt(bwl_i["v3_sample"].clip(lower=0) / (bwl_i["v3_sample"].clip(lower=0) + 150.0))
    w_mult = np.where(active_bwl, np.where(prov_bwl, 1.0, np.maximum(w_conf, 0.45)), 0.0)

    is_pace = (bwl_i["pace_or_spin"].fillna("Pace") == "Pace").astype(float)
    is_spin = (bwl_i["pace_or_spin"].fillna("Pace") == "Spin").astype(float)
    bwl_pp = 0.6 * zscore_proven(-bwl_i["econ_vs_par_pp"], prov_bwl) + 0.4 * zscore_proven(bwl_i["wkt24_pp"], prov_bwl)
    bwl_mid = 0.6 * zscore_proven(-bwl_i["econ_vs_par_mid"], prov_bwl) + 0.4 * zscore_proven(bwl_i["wkt24_mid"], prov_bwl)
    bwl_death = 0.6 * zscore_proven(-bwl_i["econ_vs_par_death"], prov_bwl) + 0.4 * zscore_proven(bwl_i["wkt24_death"], prov_bwl)
    bwl_home = zscore_proven(jaipur_w * (-bwl_i["econ_vs_par_c3"]) + guw_w * (-bwl_i["econ_vs_par_c2"]), prov_bwl)
    bwl_dual = zscore_proven(np.minimum(-bwl_i["econ_vs_par_lhb"], -bwl_i["econ_vs_par_rhb"]), prov_bwl)

    K.loc[bwl_i.index, "Bowl_PP_Pace"] = (bwl_pp + 0.5).clip(lower=0.0) * is_pace * w_mult
    K.loc[bwl_i.index, "Bowl_Mid_Spin"] = (bwl_mid + 0.5).clip(lower=0.0) * is_spin * w_mult
    K.loc[bwl_i.index, "Bowl_Mid_Pace"] = (bwl_mid + 0.5).clip(lower=0.0) * is_pace * w_mult
    K.loc[bwl_i.index, "Bowl_Death_Control"] = (bwl_death + 0.5).clip(lower=0.0) * np.where(bwl_i["v3_role"].str.startswith("DEATH"), 1.0, 0.45) * w_mult
    K.loc[bwl_i.index, "Bowl_RR_Home_Fit"] = (bwl_home + 0.5).clip(lower=0.0) * w_mult
    K.loc[bwl_i.index, "Bowl_Dual_Hand"] = (bwl_dual + 0.5).clip(lower=0.0) * w_mult

    # All-Rounder Dual Utility (players with meaningful IPL batting AND bowling sample)
    ar_ids = set(bat_i[bat_i["v3_sample"] >= 90].index) & set(bwl_i[bwl_i["v3_sample"] >= 90].index)
    for pid in ar_ids:
        bv = float(bat_i.loc[pid, "v3_value_per_match"])
        wv = float(bwl_i.loc[pid, "v3_value_per_match"])
        K.loc[pid, "AllRound_Utility"] = float(np.clip(1.0 + 0.25 * (bv + wv), 0.3, 3.0))

    K = K.clip(0.0, 3.5)

    # --- STEP 1: IPL 2022-2026 PLAYOFF PLAYING XII BENCHMARK (75th percentile) ---
    ipl_ids = set(comps[comps["comp_name"].str.contains(r"\bIPL\b", case=False, na=False)]["comp_id"])
    ipl_m = matches[matches["comp_id"].isin(ipl_ids)].copy()
    po_m = ipl_m[ipl_m["stage"].fillna("").str.strip().str.lower().str.contains("qualifier|eliminator|final", regex=True)].copy()
    po_m["year"] = pd.to_datetime(po_m["match_date"]).dt.year

    po_p11 = p11[(p11["match_id"].isin(po_m["match_id"])) & (p11["is_played"] == True)].merge(po_m[["match_id", "year"]], on="match_id", how="left")
    playoff_vecs = []
    for (tid, yr), grp in po_p11.groupby(["team_id", "year"]):
        top12 = grp["player_id"].value_counts().head(12).index.tolist()
        valid_ids = [pid for pid in top12 if pid in K.index]
        if len(valid_ids) >= 10:
            playoff_vecs.append(K.loc[valid_ids].sum(axis=0))
    B_playoff = pd.DataFrame(playoff_vecs).quantile(0.75, axis=0)

    # --- STEP 2: RR RETAINED BEST XII GRAPH & QUERY VECTOR Q_RR ---
    with open(OUT_DIR / "_v3_final_summary.json") as f:
        summ = json.load(f)
    rr_xii_ids = [p["player_id"] for p in summ["base_xii_players"] if p["player_id"] in K.index]
    rr_all_ids = set(sq["player_id"].tolist())

    S_RR = K.loc[rr_xii_ids].sum(axis=0)
    raw_gap = B_playoff - S_RR
    Q_RR = raw_gap.clip(lower=0.0)
    q_norm = Q_RR / max(float(Q_RR.sum()), 1e-8)

    gap_df = pd.DataFrame({
        "dimension": DIM_KEYS,
        "label": [DIM_LABELS[k] for k in DIM_KEYS],
        "rr_current_xii": S_RR.round(2).values,
        "ipl_playoff_benchmark": B_playoff.round(2).values,
        "gap_vs_playoff": raw_gap.round(2).values,
        "query_weight_q": q_norm.round(4).values,
    }).sort_values("gap_vs_playoff", ascending=False).reset_index(drop=True)
    gap_df.to_csv(OUT_DIR / "rr_squad_gap_vector.csv", index=False)

    print("=== UPGRADED 14-DIM RR SQUAD GRAPH GAP VECTOR (WITH WK + ISOLATED MIDDLE/FINISHER) ===")
    print(gap_df.to_string(index=False))

    # --- STEP 3: CROSS-ATTENTION ON CANDIDATES + OVERLAY WITH 10,000-AUCTION SIM ---
    d = len(DIM_KEYS)
    ov_i = ov.set_index("player_id")
    sc_i = sc.set_index("player_id")
    cand_meta = pd.concat([
        ov_i[["name", "role", "pool", "nationality", "value_per_match", "low80", "sample", "availability", "rr_best_xii_delta"]],
        sc_i[["name", "role", "pool", "nationality", "value_per_match", "low80", "sample", "availability", "rr_best_xii_delta"]],
    ])
    cand_meta = cand_meta[~cand_meta.index.duplicated(keep="first")]
    cand_meta = cand_meta[~cand_meta.index.isin(rr_all_ids)].copy()

    K_sub = K.reindex(cand_meta.index).fillna(0.0)
    contrib = K_sub.mul(Q_RR.values, axis=1) / np.sqrt(d)
    scored = cand_meta.copy()
    scored["attn_fit_score"] = contrib.sum(axis=1).round(3)
    scored["top_gap_closed"] = contrib.idxmax(axis=1).map(DIM_LABELS)
    for k in DIM_KEYS:
        scored[f"c_{k}"] = contrib[k].round(3)

    scored_sorted = pd.concat([
        scored[scored["pool"] == "Proven"].sort_values("attn_fit_score", ascending=False),
        scored[scored["pool"] != "Proven"].sort_values("attn_fit_score", ascending=False),
    ])
    scored_sorted.reset_index().to_csv(OUT_DIR / "rr_squad_graph_attention_scores.csv", index=False)

    # Merge with 10,000-auction simulation
    pred["rr_pid_int"] = pd.to_numeric(pred["rr_player_id"], errors="coerce")
    m = pred.merge(scored_sorted.reset_index(), left_on="rr_pid_int", right_on="player_id", how="inner", suffixes=("_sim", "_v3"))
    m["median_cr"] = pd.to_numeric(m["median_cr"], errors="coerce").fillna(m["base_cr"])
    m["eff_price"] = np.maximum(m["median_cr"], m["base_cr"].fillna(0.3))
    m["xii_delta_per_cr"] = (m["rr_best_xii_delta"] / m["eff_price"]).round(3)
    m.sort_values(["attn_fit_score", "rr_best_xii_delta"], ascending=[False, False]).to_csv(
        OUT_DIR / "rr_sim_vs_attention_comparison.csv", index=False
    )

    cols = ["name_sim", "role_sim", "role_v3", "pool", "overseas", "median_cr", "p90_cr", "prob_RR", "value_per_match", "low80", "rr_best_xii_delta", "attn_fit_score", "top_gap_closed"]
    print("\n=== TOP 20 AUCTION-POOL PLAYERS BY UPGRADED 14-DIM CROSS-ATTENTION ===")
    print(m.sort_values("attn_fit_score", ascending=False)[cols].head(20).to_string(index=False))

    print("\n=== TOP 10 WICKETKEEPERS & MIDDLE-ORDER FINISHERS IN AUCTION POOL ===")
    wm = m[(m["role_sim"] == "Wicketkeeper") | (m["role_v3"].isin(["BAT_5-6", "BAT_3-4"])) | (m["role_sim"] == "All-Rounder")]
    print(wm.sort_values(["attn_fit_score", "rr_best_xii_delta"], ascending=[False, False])[cols].head(15).to_string(index=False))

    prov = m[m["pool"] == "Proven"]
    r_prob, p_prob = spearmanr(prov["prob_RR"], prov["attn_fit_score"])
    print(f"\nProven Auction Pool (n={len(prov)}): Spearman(prob_RR, upgraded_attn_fit) = {r_prob:+.3f} (p={p_prob:.3f})")


if __name__ == "__main__":
    main()
