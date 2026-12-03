#!/usr/bin/env python3
"""
Milestone 3: Final Version 3 Ranking System Builder
- Recomputes stable 50-split reliability ceilings for Fold A, Fold B, Fold G1, Fold G2
- Runs final accepted V3 model on all data through 2026-11-26
- Generates all required CSV leaderboards (overall, batting roles, bowling roles, all-rounders, scouting)
- Computes RR Best-XII marginal value hook for every candidate player vs RR's 19 retained players
- Runs all eye-test checks and acceptance checks (never tuning constants to force a pass)
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from rr_v3_engine import (
    DATA_DIR, OUT_DIR, SQUAD_CSV, CHOSEN_CONSTANTS,
    load_raw_tables, slice_by_cutoff, fit_and_score_all_variants,
    eval_score, make_consensus, measure_w_phase, measure_mom_k_fold,
    measure_domestic_translation, assign_roles, compute_availability,
    fit_monotone_wp_model, add_wpa_to_bbb,
)

def stable_reliability_ceiling(bbb: pd.DataFrame, test_years: list[int], w_phase: dict, min_bat_inn=8, min_bwl_balls=60, n_splits=50):
    """Compute observed targets + stable 50-random-split Spearman-Brown reliability ceiling."""
    rng = np.random.default_rng(42)
    te = bbb[(bbb["tier"] == "IPL") & (bbb["year"].isin(test_years))].copy()
    te["w_val"] = te["phase"].map(w_phase)

    # Batting per-match values
    bf = te[te["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["year", "phase"])["is_bat_out"].transform("mean")
    bf["ball_val"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])

    bm = bf.groupby(["striker_id", "match_id"])["ball_val"].sum().reset_index()
    gb = bm.groupby("striker_id").agg(inn=("match_id", "count"), val=("ball_val", "sum"))
    gb = gb[gb["inn"] >= min_bat_inn].copy()
    gb["target"] = gb["val"] / gb["inn"]

    # 50 random split-halves of matches per player
    bm_elig = bm[bm["striker_id"].isin(gb.index)]
    bat_groups = {pid: grp["ball_val"].values for pid, grp in bm_elig.groupby("striker_id")}
    rh_b_list = []
    for _ in range(n_splits):
        a_vals, b_vals = [], []
        for vals in bat_groups.values():
            perm = rng.permutation(len(vals))
            mid = len(vals) // 2
            a_vals.append(vals[perm[:mid]].mean())
            b_vals.append(vals[perm[mid:]].mean())
        r = spearmanr(a_vals, b_vals).statistic
        if np.isfinite(r):
            rh_b_list.append(r)
    r_half_b = float(np.mean(rh_b_list))
    r_full_b = float(np.clip(2.0 * max(r_half_b, 0.01) / (1.0 + max(r_half_b, 0.01)), 0.01, 1.0))
    ceil_b = float(np.sqrt(r_full_b))

    # Bowling per-match values
    te["par_br"] = te.groupby(["year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        te.groupby(["year", "phase"])["is_legal"].transform("sum"), 1
    )
    te["par_bw"] = te.groupby(["year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        te.groupby(["year", "phase"])["is_legal"].transform("sum"), 1
    )
    te["bwl_val"] = (np.where(te["is_legal"] == 1, te["par_br"], 0.0) - te["bwl_runs"]) + te["w_val"] * (
        te["is_bwl_wkt"] - np.where(te["is_legal"] == 1, te["par_bw"], 0.0)
    )
    wm = te.groupby(["bowler_id", "match_id"]).agg(val=("bwl_val", "sum"), balls=("is_legal", "sum")).reset_index()
    gw = wm.groupby("bowler_id").agg(inn=("match_id", "count"), val=("val", "sum"), balls=("balls", "sum"))
    gw = gw[gw["balls"] >= min_bwl_balls].copy()
    gw["target"] = gw["val"] / gw["inn"]

    wm_elig = wm[wm["bowler_id"].isin(gw.index)]
    bwl_groups = {pid: grp["val"].values for pid, grp in wm_elig.groupby("bowler_id") if len(grp) >= 4}
    rh_w_list = []
    for _ in range(n_splits):
        a_vals, b_vals = [], []
        for vals in bwl_groups.values():
            perm = rng.permutation(len(vals))
            mid = len(vals) // 2
            a_vals.append(vals[perm[:mid]].mean())
            b_vals.append(vals[perm[mid:]].mean())
        r = spearmanr(a_vals, b_vals).statistic
        if np.isfinite(r):
            rh_w_list.append(r)
    r_half_w = float(np.mean(rh_w_list))
    r_full_w = float(np.clip(2.0 * max(r_half_w, 0.01) / (1.0 + max(r_half_w, 0.01)), 0.01, 1.0))
    ceil_w = float(np.sqrt(r_full_w))

    return gb, ceil_b, r_half_b, gw, ceil_w, r_half_w


def solve_best_xii(pool_df: pd.DataFrame, max_openers: int = 2) -> tuple[float, list[int]]:
    """Solve RR Best XII (12 players, <= 4 overseas, >= 1 WK, >= 5 bowlers, <= max_openers specialist openers)
    maximizing total value_per_match via exact branch-and-bound."""
    df = pool_df.copy().reset_index(drop=True)
    n = len(df)
    vals = df["total_val"].values
    ov = df["is_overseas"].values.astype(int)
    wk = df["is_wk"].values.astype(int)
    bwl = df["is_bowler"].values.astype(int)
    opn = df["is_opener"].values.astype(int) if "is_opener" in df.columns else np.zeros(n, dtype=int)

    order = np.argsort(-vals)
    vals_s = vals[order]
    ov_s = ov[order]
    wk_s = wk[order]
    bwl_s = bwl[order]
    opn_s = opn[order]
    pids_s = df["player_id"].values[order]

    best = [-1e9, None]

    def dfs(idx, chosen, cur_val, cur_ov, cur_wk, cur_bwl, cur_opn):
        k = len(chosen)
        rem = 12 - k
        if rem == 0:
            if cur_wk >= 1 and cur_bwl >= 5 and cur_val > best[0]:
                best[0] = cur_val
                best[1] = list(chosen)
            return
        if n - idx < rem:
            return
        ub = cur_val + np.sum(vals_s[idx:idx + rem])
        if ub <= best[0] + 1e-9:
            return
        if cur_ov + ov_s[idx] <= 4 and cur_opn + opn_s[idx] <= max_openers:
            chosen.append(idx)
            dfs(idx + 1, chosen, cur_val + vals_s[idx], cur_ov + ov_s[idx], cur_wk + wk_s[idx], cur_bwl + bwl_s[idx], cur_opn + opn_s[idx])
            chosen.pop()
        dfs(idx + 1, chosen, cur_val, cur_ov, cur_wk, cur_bwl, cur_opn)

    dfs(0, [], 0.0, 0, 0, 0, 0)
    if best[1] is None:
        return 0.0, []
    return float(best[0]), [int(pids_s[i]) for i in best[1]]


def main():
    bbb, matches, comps, players, p11 = load_raw_tables()
    p_name = players.set_index("player_id")["player_name"].to_dict()
    p_nat = players.set_index("player_id")["nationality"].fillna("Unknown").to_dict()

    # 1. Re-verify stable 50-split ceilings on Fold A, Fold B, Fold G1, Fold G2
    print("=== STABLE 50-SPLIT RELIABILITY CEILINGS ===")
    w_full = measure_w_phase(bbb)
    ceilings = {}
    for fname, t_yrs, mb, mw in [
        ("Fold_A_2025", [2025], 8, 60),
        ("Fold_B_2026", [2026], 8, 60),
        ("Fold_G1_24_25", [2024, 2025], 14, 120),
        ("Fold_G2_25_26", [2025, 2026], 14, 120),
    ]:
        gb, cb, rhb, gw, cw, rhw = stable_reliability_ceiling(bbb, t_yrs, w_full, mb, mw)
        ceilings[fname] = {
            "n_bat": len(gb), "bat_r_half": round(rhb, 3), "bat_ceil": round(cb, 3),
            "n_bwl": len(gw), "bwl_r_half": round(rhw, 3), "bwl_ceil": round(cw, 3),
        }
        print(f"  {fname}: BAT n={len(gb)}, r_half={rhb:.3f}, ceil={cb:.3f} | BWL n={len(gw)}, r_half={rhw:.3f}, ceil={cw:.3f}")

    # Update _backtest_bat.csv & _backtest_bwl.csv with stable ceilings
    for kind, ckey, fn in [("bat", "bat_ceil", "_backtest_bat.csv"), ("bwl", "bwl_ceil", "_backtest_bwl.csv")]:
        df_bt = pd.read_csv(OUT_DIR / fn)
        df_bt["ceil"] = df_bt["fold"].map(lambda f: ceilings[f][ckey])
        df_bt["pct_ceil"] = (100.0 * df_bt["rho"] / df_bt["ceil"]).round(1)
        df_bt.to_csv(OUT_DIR / fn, index=False)

    # 2. Fit FINAL VERSION 3 MODEL on ALL data through 2026-11-26
    # Accepted switches:
    # - Core value: Run-expectancy xRAR v2 (Switch A WPA dropped from headline; kept as diagnostic)
    # - Switch B: Phase-par for value (role-par dropped); Role-based leaderboards KEPT
    # - Switch C: Plain prior (out_bat.csv/out_bowl.csv missing; consistent with Finding 10)
    # - Switch D: Scouting realism (translation error + debutant IPL opportunity) KEPT
    # - Switch E: Absence-safe seasons-played decay + availability column KEPT
    # - Switch F: Bowling consensus (50% xRAR + 50% Econ vs Par) KEPT (beats in both 2-season folds + top-20% in both 1-season folds)
    print("\n=== FITTING FINAL VERSION 3 MODEL (ALL DATA THROUGH 2026-11-26) ===")
    cutoff_final = config.AUCTION_CUTOFFS[2027]["cutoff_date"]
    b_tr, m_tr, p_tr, max_d = slice_by_cutoff(bbb, matches, p11, cutoff_final)
    config.assert_no_leakage(max_d, 2027, context="rr_v3_build_final_2027")
    print(f"Max match_date in final model: {max_d.strftime('%Y-%m-%d')}")

    # Compute measured constants on full data
    w_phase = measure_w_phase(b_tr)
    ks = measure_mom_k_fold(b_tr)
    trans = measure_domestic_translation(b_tr, w_phase)
    bat_role, bat_pos, bwl_role, bwl_phase, bwl_ps = assign_roles(b_tr, players)
    avail = compute_availability(p_tr, m_tr, recent_years=(2025, 2026))
    wp_model = fit_monotone_wp_model(b_tr)
    b_wpa = add_wpa_to_bbb(b_tr, wp_model)

    print("\n=== ALL CONSTANTS (PROVENANCE LOG) ===")
    for k, (val, tag, desc) in CHOSEN_CONSTANTS.items():
        print(f"  {k:28s} = {val:<8} [{tag}] — {desc}")
    for ph in ["PP", "MID", "DEATH"]:
        print(f"  W({ph:5s})                     = {w_phase[ph]:<8.2f} [MEASURED] — IPL 1st-innings run expectancy wicket value")
    for k, v in ks.items():
        print(f"  {k:28s} = {v:<8.1f} [MEASURED] — Method-of-Moments empirical Bayes prior sample size")
    print(f"  WP_RPW                       = {wp_model['rpw']:<8.2f} [MEASURED] — Runs per win from monotone WP model")
    print(f"  DOM_BAT_OFFSET               = {trans['bat_offset']:<8.4f} [MEASURED] — Domestic-to-IPL batting offset (runs/ball)")
    print(f"  DOM_BAT_DEBUT_SLOPE          = {trans['bat_slope']:<8.3f} [MEASURED] — Debut batting carry-over slope (n={trans['n_bat_debuts']})")
    print(f"  DOM_BAT_TRANS_STD            = {trans['bat_resid_std']:<8.3f} [MEASURED] — Batting debut translation residual std")
    print(f"  DOM_BWL_DEBUT_SLOPE_RUNS     = {trans['bwl_slope_runs']:<8.3f} [MEASURED] — Debut bowling runs slope (n={trans['n_bwl_debuts']})")
    print(f"  DOM_BWL_DEBUT_SLOPE_WKTS     = {trans['bwl_slope_wkts']:<8.3f} [MEASURED] — Debut bowling wickets slope (n={trans['n_bwl_debuts']})")
    print(f"  DOM_BWL_TRANS_STD            = {trans['bwl_resid_std']:<8.3f} [MEASURED] — Bowling debut translation residual std")

    # Build final Batters & Bowlers combining Switch D + Switch E (absence-safe decay + scouting realism)
    decay = CHOSEN_CONSTANTS["RECENCY_DECAY"][0]
    opp_k = CHOSEN_CONSTANTS["OPP_SHRINK_INN"][0]
    z80 = CHOSEN_CONSTANTS["LOW80_Z"][0]
    proven_min = CHOSEN_CONSTANTS["PROVEN_IPL_WEIGHTED_BALLS"][0]

    b_wpa["w_cal"] = decay ** np.maximum(2026 - b_wpa["year"], 0)
    ipl_mask = b_wpa["tier"] == "IPL"

    bat_py = b_wpa[ipl_mask & (b_wpa["is_ball_faced"] == 1)][["striker_id", "year"]].drop_duplicates()
    bat_py["yr_rank"] = bat_py.groupby("striker_id")["year"].rank(ascending=False, method="dense") - 1.0
    bat_py["w_bat_e"] = decay ** bat_py["yr_rank"]
    b_wpa = b_wpa.merge(bat_py[["striker_id", "year", "w_bat_e"]], on=["striker_id", "year"], how="left")
    b_wpa["w_bat_e"] = b_wpa["w_bat_e"].fillna(b_wpa["w_cal"])

    bwl_py = b_wpa[ipl_mask & (b_wpa["is_legal"] == 1)][["bowler_id", "year"]].drop_duplicates()
    bwl_py["yr_rank"] = bwl_py.groupby("bowler_id")["year"].rank(ascending=False, method="dense") - 1.0
    bwl_py["w_bwl_e"] = decay ** bwl_py["yr_rank"]
    b_wpa = b_wpa.merge(bwl_py[["bowler_id", "year", "w_bwl_e"]], on=["bowler_id", "year"], how="left")
    b_wpa["w_bwl_e"] = b_wpa["w_bwl_e"].fillna(b_wpa["w_cal"])
    b_wpa["w_val"] = b_wpa["phase"].map(w_phase)

    # --- FINAL BATTERS TABLE ---
    bf = b_wpa[b_wpa["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
    bf["r_abv"] = bf["bat_runs"] - bf["par_r"]
    bf["o_abv"] = bf["is_bat_out"] - bf["par_o"]
    bf["wpa_abv"] = bf["wpa_runs"] - bf.groupby(["tier", "year", "phase"])["wpa_runs"].transform("mean")

    ipl_bf = bf[bf["tier"] == "IPL"]
    dom_bf = bf[bf["tier"] != "IPL"]
    g = ipl_bf.groupby("striker_id")
    w_b = g["w_bat_e"].sum()
    raw_b = g["is_ball_faced"].sum()
    w_runs = g.apply(lambda x: np.sum(x["w_bat_e"] * x["bat_runs"]), include_groups=False)
    w_r_abv = g.apply(lambda x: np.sum(x["w_bat_e"] * x["r_abv"]), include_groups=False)
    w_o_abv = g.apply(lambda x: np.sum(x["w_bat_e"] * x["o_abv"]), include_groups=False)
    w_wval = g.apply(lambda x: np.sum(x["w_bat_e"] * x["w_val"]), include_groups=False) / np.maximum(w_b, 1e-6)
    w_wpa = g.apply(lambda x: np.sum(x["w_bat_e"] * x["wpa_abv"]), include_groups=False)
    inn_w = ipl_bf.groupby(["striker_id", "match_id"])["w_bat_e"].first().groupby("striker_id").sum()
    raw_inn = ipl_bf.groupby("striker_id")["match_id"].nunique()

    gd = dom_bf.groupby("striker_id")
    dom_b = gd["is_ball_faced"].sum()
    dom_val = gd.apply(lambda x: np.sum(x["r_abv"] - x["w_val"] * x["o_abv"]), include_groups=False)
    dom_rate = (dom_val / np.maximum(dom_b, 1.0)) * (dom_b / (dom_b + 150.0))

    all_bat_ids = sorted(set(bf["striker_id"].unique()))
    bat = pd.DataFrame(index=all_bat_ids)
    bat.index.name = "player_id"
    bat["name"] = bat.index.map(p_name).fillna("Unknown")
    bat["nationality"] = bat.index.map(p_nat).fillna("Unknown")
    bat["role"] = bat.index.map(bat_role).fillna("3-4")
    bat["sample"] = bat.index.map(w_b).fillna(0.0).round(1)
    bat["raw_ipl_balls"] = bat.index.map(raw_b).fillna(0).astype(int)
    bat["dom_balls"] = bat.index.map(dom_b).fillna(0).astype(int)
    bat["w_ipl_inn"] = bat.index.map(inn_w).fillna(0.0)
    bat["runs_per_inn"] = bat.index.map(w_runs).fillna(0.0) / np.maximum(bat["w_ipl_inn"], 1.0)
    bat["sr_ipl"] = 100.0 * bat.index.map(w_runs).fillna(0.0) / np.maximum(bat["sample"], 1.0)
    bat["pool"] = np.where(bat["sample"] >= proven_min, "Proven", "Scouting")

    prior_r_dom = np.clip((bat.index.map(dom_rate).fillna(0.0) + trans["bat_offset"]) * trans["bat_slope"], -0.25, 0.25)
    prior_per_ball = np.where(bat["dom_balls"] >= 60, prior_r_dom, 0.0)
    kr, kw = ks["k_bat_runs"], ks["k_bat_outs"]
    r_shrunk = (bat.index.map(w_r_abv).fillna(0.0) + kr * prior_per_ball) / (bat["sample"] + kr)
    o_shrunk = bat.index.map(w_o_abv).fillna(0.0) / (bat["sample"] + kw)
    w_avg = bat.index.map(w_wval).fillna(w_phase["MID"])
    val_per_ball = r_shrunk - w_avg * o_shrunk

    ipl_bpi = ipl_bf.groupby(["striker_id", "match_id"]).size().reset_index(name="b")
    ipl_bpi["role"] = ipl_bpi["striker_id"].map(bat_role).fillna("3-4")
    role_bpi = ipl_bpi.groupby("role")["b"].mean().to_dict()
    bat["role_bpi"] = bat["role"].map(role_bpi).fillna(15.0)
    deb_bpi = bat["role"].map(trans["deb_bpi_by_role"]).fillna(bat["role_bpi"])
    prior_bpi = np.where(bat["sample"] < proven_min, deb_bpi, bat["role_bpi"])
    bat["player_bpi"] = (bat["sample"] + opp_k * prior_bpi) / (bat["w_ipl_inn"] + opp_k)

    bat["value_per_match"] = (val_per_ball * bat["player_bpi"]).round(2)
    s2_b = float(bf["r_abv"].var(ddof=1))
    prior_sh = kr / (bat["sample"] + kr)
    se_ball = np.sqrt(s2_b / (bat["sample"] + kr) + (prior_sh * trans["bat_resid_std"]) ** 2)
    bat["se_match"] = (se_ball * bat["player_bpi"]).round(2)
    bat["low80"] = (bat["value_per_match"] - z80 * bat["se_match"]).round(2)
    bat["high80"] = (bat["value_per_match"] + z80 * bat["se_match"]).round(2)
    bat["availability"] = bat.index.map(avail).fillna(0.0).round(3)
    bat["wpa_diag_per_match"] = ((bat.index.map(w_wpa).fillna(0.0) / (bat["sample"] + kr)) * bat["player_bpi"]).round(2)

    # Batting Consensus Score within Proven pool (>= 300 weighted IPL balls)
    prov_b = bat[bat["pool"] == "Proven"].copy()
    prov_b["consensus_score"] = (0.5 * prov_b["value_per_match"].rank(pct=True) + 0.5 * prov_b["runs_per_inn"].rank(pct=True)).round(4)
    bat["consensus_score"] = prov_b["consensus_score"].reindex(bat.index)

    # --- FINAL BOWLERS TABLE ---
    bw = b_wpa.copy()
    bw["par_br"] = bw.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        bw.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    bw["par_bw"] = bw.groupby(["tier", "year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        bw.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    bw["r_saved"] = np.where(bw["is_legal"] == 1, bw["par_br"], 0.0) - bw["bwl_runs"]
    bw["w_abv"] = bw["is_bwl_wkt"] - np.where(bw["is_legal"] == 1, bw["par_bw"], 0.0)
    bw["bwl_wpa_abv"] = (-bw["wpa_runs"]) - bw.groupby(["tier", "year", "phase"])["wpa_runs"].transform(lambda s: (-s).mean())

    ipl_bw = bw[bw["tier"] == "IPL"]
    dom_bw = bw[bw["tier"] != "IPL"]
    gw = ipl_bw.groupby("bowler_id")
    w_lb = gw.apply(lambda x: np.sum(x["w_bwl_e"] * x["is_legal"]), include_groups=False)
    raw_lb = gw["is_legal"].sum()
    w_rs = gw.apply(lambda x: np.sum(x["w_bwl_e"] * x["r_saved"]), include_groups=False)
    w_wa = gw.apply(lambda x: np.sum(x["w_bwl_e"] * x["w_abv"]), include_groups=False)
    w_wval_b = gw.apply(lambda x: np.sum(x["w_bwl_e"] * x["is_legal"] * x["w_val"]), include_groups=False) / np.maximum(w_lb, 1e-6)
    w_wpa_b = gw.apply(lambda x: np.sum(x["w_bwl_e"] * x["bwl_wpa_abv"]), include_groups=False)
    inn_wb = ipl_bw.groupby(["bowler_id", "match_id"])["w_bwl_e"].first().groupby("bowler_id").sum()

    gdw = dom_bw.groupby("bowler_id")
    dom_lb = gdw["is_legal"].sum()
    dom_rs = gdw["r_saved"].sum()
    dom_wa = gdw["w_abv"].sum()

    all_bwl_ids = sorted(set(bw["bowler_id"].unique()))
    bwl = pd.DataFrame(index=all_bwl_ids)
    bwl.index.name = "player_id"
    bwl["name"] = bwl.index.map(p_name).fillna("Unknown")
    bwl["nationality"] = bwl.index.map(p_nat).fillna("Unknown")
    bwl["role"] = bwl.index.map(bwl_role).fillna("MID_Pace")
    bwl["phase_role"] = bwl.index.map(bwl_phase).fillna("MID")
    bwl["sample"] = bwl.index.map(w_lb).fillna(0.0).round(1)
    bwl["raw_ipl_balls"] = bwl.index.map(raw_lb).fillna(0).astype(int)
    bwl["dom_balls"] = bwl.index.map(dom_lb).fillna(0).astype(int)
    bwl["w_ipl_inn"] = bwl.index.map(inn_wb).fillna(0.0)
    bwl["econ_vs_par"] = (6.0 * bwl.index.map(w_rs).fillna(0.0) / np.maximum(bwl["sample"], 1.0)).round(2)
    bwl["pool"] = np.where(bwl["sample"] >= proven_min, "Proven", "Scouting")

    dom_r_rate = (bwl.index.map(dom_rs).fillna(0.0) / np.maximum(bwl["dom_balls"], 1.0)) * (bwl["dom_balls"] / (bwl["dom_balls"] + 150.0))
    dom_w_rate = (bwl.index.map(dom_wa).fillna(0.0) / np.maximum(bwl["dom_balls"], 1.0)) * (bwl["dom_balls"] / (bwl["dom_balls"] + 300.0))
    prior_r = np.where(bwl["dom_balls"] >= 60, np.clip(dom_r_rate * trans["bwl_slope_runs"], -0.2, 0.2), 0.0)
    prior_w = np.where(bwl["dom_balls"] >= 60, np.clip(dom_w_rate * trans["bwl_slope_wkts"], -0.02, 0.02), 0.0)

    krb, kwb = ks["k_bwl_runs"], ks["k_bwl_wkts"]
    r_sh = (bwl.index.map(w_rs).fillna(0.0) + krb * prior_r) / (bwl["sample"] + krb)
    w_sh = (bwl.index.map(w_wa).fillna(0.0) + kwb * prior_w) / (bwl["sample"] + kwb)
    w_avg_b = bwl.index.map(w_wval_b).fillna(w_phase["MID"])
    val_pb_b = r_sh + w_avg_b * w_sh

    ipl_bpm = ipl_bw.groupby(["bowler_id", "match_id"])["is_legal"].sum().reset_index(name="b")
    ipl_bpm["role"] = ipl_bpm["bowler_id"].map(bwl_role).fillna("MID_Pace")
    role_bpm = ipl_bpm.groupby("role")["b"].mean().to_dict()
    bwl["role_bpm"] = bwl["role"].map(role_bpm).fillna(20.0)
    bwl["player_bpm"] = (bwl["sample"] + opp_k * bwl["role_bpm"]) / (bwl["w_ipl_inn"] + opp_k)

    bwl["value_per_match"] = (val_pb_b * bwl["player_bpm"]).round(2)
    s2_bw = float(bw.loc[bw["is_legal"] == 1, "r_saved"].var(ddof=1))
    prior_sh_b = krb / (bwl["sample"] + krb)
    se_bb = np.sqrt(s2_bw / (bwl["sample"] + krb) + (prior_sh_b * trans["bwl_resid_std"]) ** 2)
    bwl["se_match"] = (se_bb * bwl["player_bpm"]).round(2)
    bwl["low80"] = (bwl["value_per_match"] - z80 * bwl["se_match"]).round(2)
    bwl["high80"] = (bwl["value_per_match"] + z80 * bwl["se_match"]).round(2)
    bwl["availability"] = bwl.index.map(avail).fillna(0.0).round(3)
    bwl["wpa_diag_per_match"] = ((bwl.index.map(w_wpa_b).fillna(0.0) / (bwl["sample"] + krb)) * bwl["player_bpm"]).round(2)

    prov_w = bwl[bwl["pool"] == "Proven"].copy()
    prov_w["consensus_score"] = (0.5 * prov_w["value_per_match"].rank(pct=True) + 0.5 * prov_w["econ_vs_par"].rank(pct=True)).round(4)
    bwl["consensus_score"] = prov_w["consensus_score"].reindex(bwl.index)

    # --- ALL-ROUNDERS & OVERALL COMBINED TABLE ---
    all_pids = sorted(set(bat.index) | set(bwl.index))
    comb = pd.DataFrame(index=all_pids)
    comb.index.name = "player_id"
    comb["name"] = comb.index.map(p_name).fillna("Unknown")
    comb["nationality"] = comb.index.map(p_nat).fillna("Unknown")
    comb["bat_val"] = bat["value_per_match"].reindex(comb.index).fillna(0.0)
    comb["bwl_val"] = bwl["value_per_match"].reindex(comb.index).fillna(0.0)
    comb["bat_se"] = bat["se_match"].reindex(comb.index).fillna(0.0)
    comb["bwl_se"] = bwl["se_match"].reindex(comb.index).fillna(0.0)
    comb["bat_sample"] = bat["sample"].reindex(comb.index).fillna(0.0)
    comb["bwl_sample"] = bwl["sample"].reindex(comb.index).fillna(0.0)
    comb["sample"] = (comb["bat_sample"] + comb["bwl_sample"]).round(1)
    comb["dom_balls"] = (bat["dom_balls"].reindex(comb.index).fillna(0) + bwl["dom_balls"].reindex(comb.index).fillna(0)).astype(int)
    comb["bat_role"] = bat["role"].reindex(comb.index).fillna("-")
    comb["bwl_role"] = bwl["role"].reindex(comb.index).fillna("-")
    comb["availability"] = comb.index.map(avail).fillna(0.0).round(3)

    # Role-clean combination: all-rounders combine bat + bowl; specialists carry only their primary discipline
    comb["is_allrounder"] = (comb["bat_sample"] >= 120) & (comb["bwl_sample"] >= 120)
    bat_dom = bat["dom_balls"].reindex(comb.index).fillna(0)
    bwl_dom = bwl["dom_balls"].reindex(comb.index).fillna(0)
    prim_bat = (comb["bat_sample"] > comb["bwl_sample"]) | ((comb["bat_sample"] == comb["bwl_sample"]) & (bat_dom >= bwl_dom))
    has_bat = comb["is_allrounder"] | (prim_bat & ((comb["bat_sample"] >= 30) | (bat_dom >= 60)))
    has_bwl = comb["is_allrounder"] | ((~prim_bat) & ((comb["bwl_sample"] >= 30) | (bwl_dom >= 60)))
    comb["eff_bat_val"] = np.where(has_bat, comb["bat_val"], 0.0)
    comb["eff_bwl_val"] = np.where(has_bwl, comb["bwl_val"], 0.0)
    comb["value_per_match"] = (comb["eff_bat_val"] + comb["eff_bwl_val"]).round(2)
    comb["se_comb"] = np.sqrt(np.where(has_bat, comb["bat_se"] ** 2, 0.0) + np.where(has_bwl, comb["bwl_se"] ** 2, 0.0)).round(2)
    comb["low80"] = (comb["value_per_match"] - z80 * comb["se_comb"]).round(2)
    comb["pool"] = np.where(np.maximum(comb["bat_sample"], comb["bwl_sample"]) >= proven_min, "Proven", "Scouting")
    comb["has_eval"] = has_bat | has_bwl
    comb["role"] = np.where(
        comb["is_allrounder"], "AR (" + comb["bat_role"] + "/" + comb["bwl_role"] + ")",
        np.where(comb["bat_sample"] >= comb["bwl_sample"], "BAT_" + comb["bat_role"], "BWL_" + comb["bwl_role"])
    )

    # --- OUTPUT 6: RR BEST-XII MARGINAL VALUE HOOK ---
    sq = pd.read_csv(SQUAD_CSV)
    rr_ids = set(sq["player_id"].tolist())
    # Identify WKs from playing_eleven.csv
    wk_cnt = p_tr.groupby("player_id")["is_wk"].sum()
    wk_ids = set(wk_cnt[wk_cnt >= 3].index)

    def make_xii_row(pid, is_ov_override=None):
        is_ov = bool(is_ov_override) if is_ov_override is not None else (p_nat.get(pid, "Unknown") not in ("India", "Unknown"))
        return {
            "player_id": int(pid),
            "total_val": float(comb.loc[pid, "value_per_match"]) if pid in comb.index else -2.0,
            "is_overseas": is_ov,
            "is_wk": (pid in wk_ids) or (pid == 7260) or (pid in config.RR_VERIFIED_BACKUP_WK_IDS),
            "is_bowler": (float(comb.loc[pid, "bwl_sample"]) >= 90 or float(bwl.loc[pid, "dom_balls"]) >= 180) if pid in bwl.index else False,
            "is_opener": (str(comb.loc[pid, "role"]) == "BAT_1-2") if pid in comb.index else False,
        }

    rr_rows = [make_xii_row(int(r["player_id"]), bool(r["overseas_per_brief"])) for _, r in sq.iterrows()]
    rr_df = pd.DataFrame(rr_rows)
    base_xii_val, base_xii_ids = solve_best_xii(rr_df)
    print(f"\n=== RR CURRENT 19-MAN BEST XII BASELINE ===")
    print(f"Base XII Value: {base_xii_val:+.2f} runs/match")
    print("Base XII Players:", [(pid, p_name.get(pid, "?"), round(comb.loc[pid, "value_per_match"], 2) if pid in comb.index else -2.0) for pid in base_xii_ids])

    # Compute delta_RR_XII for every candidate player (fast: only players who could improve the XII, or all proven + top scouting)
    delta_map = {}
    for pid in comb.index:
        if pid in rr_ids:
            delta_map[pid] = 0.0  # already retained by RR
        else:
            cand_row = make_xii_row(pid)
            aug = pd.concat([rr_df, pd.DataFrame([cand_row])], ignore_index=True)
            v_new, _ = solve_best_xii(aug)
            delta_map[pid] = round(v_new - base_xii_val, 2)
    comb["rr_best_xii_delta"] = comb.index.map(delta_map).fillna(0.0)
    bat["rr_best_xii_delta"] = bat.index.map(delta_map).fillna(0.0)
    bwl["rr_best_xii_delta"] = bwl.index.map(delta_map).fillna(0.0)

    # --- SAVE ALL REQUIRED LEADERBOARD CSVs ---
    REQ_COLS = ["player_id", "name", "role", "pool", "value_per_match", "low80", "sample", "availability", "rank", "rr_best_xii_delta"]

    def save_lb(df_in: pd.DataFrame, sort_col: str, filename: str, extra_cols=None):
        d = df_in.sort_values(sort_col, ascending=False).copy().reset_index()
        d["rank"] = np.arange(1, len(d) + 1)
        cols = REQ_COLS + (extra_cols or [])
        d[cols].to_csv(OUT_DIR / filename, index=False)
        return d

    # 1. Overall Proven Batting (ranked on Consensus v2) & Overall Proven Bowling (ranked on Switch F Bowling Consensus) & Overall Combined
    lb_bat_overall = save_lb(bat[bat["pool"] == "Proven"], "consensus_score", "v3_leaderboard_batting_overall.csv", ["runs_per_inn", "consensus_score", "nationality"])
    lb_bwl_overall = save_lb(bwl[bwl["pool"] == "Proven"], "consensus_score", "v3_leaderboard_bowling_overall.csv", ["econ_vs_par", "consensus_score", "wpa_diag_per_match", "nationality"])
    lb_overall = save_lb(comb[comb["pool"] == "Proven"], "value_per_match", "v3_leaderboard_overall.csv", ["eff_bat_val", "eff_bwl_val", "nationality"])

    # 2. Batting roles (Proven)
    bat_role_lbs = {}
    for rtag, fn in [("1-2", "v3_leaderboard_bat_openers_1_2.csv"), ("3-4", "v3_leaderboard_bat_top_mid_3_4.csv"),
                     ("5-6", "v3_leaderboard_bat_finishers_5_6.csv"), ("7+", "v3_leaderboard_bat_lower_7plus.csv")]:
        sub = bat[(bat["pool"] == "Proven") & (bat["role"] == rtag)]
        bat_role_lbs[rtag] = save_lb(sub, "consensus_score", fn, ["runs_per_inn", "consensus_score", "nationality"])

    # 3. Bowling roles (Proven: PP, MID, DEATH — plus Pace/Spin in role column)
    bwl_role_lbs = {}
    for ph, fn in [("PP", "v3_leaderboard_bowl_powerplay.csv"), ("MID", "v3_leaderboard_bowl_middle.csv"), ("DEATH", "v3_leaderboard_bowl_death.csv")]:
        sub = bwl[(bwl["pool"] == "Proven") & (bwl["phase_role"] == ph)]
        bwl_role_lbs[ph] = save_lb(sub, "consensus_score", fn, ["econ_vs_par", "consensus_score", "wpa_diag_per_match", "nationality"])

    # 4. All-rounders (batting + bowling both in runs, >= 120 weighted IPL balls in each)
    lb_ar = save_lb(comb[comb["is_allrounder"]], "value_per_match", "v3_leaderboard_allrounders.csv", ["eff_bat_val", "eff_bwl_val", "bat_sample", "bwl_sample", "nationality"])

    # 5. Scouting (pool == Scouting, >= 60 dom balls, ranked on low80)
    sc_pool = comb[(comb["pool"] == "Scouting") & (comb["dom_balls"] >= 60) & comb["has_eval"]]
    lb_scout = save_lb(sc_pool, "low80", "v3_leaderboard_scouting.csv", ["dom_balls", "eff_bat_val", "eff_bwl_val", "nationality"])

    # --- EYE-TEST CHECKS (NEVER TUNE CONSTANTS TO FORCE A PASS) ---
    print("\n=== EYE-TEST CHECKS (RAW UNMODIFIED OUTPUTS) ===")
    def get_rank(lb_df, pid):
        m = lb_df[lb_df["player_id"] == pid]
        return int(m["rank"].iloc[0]) if len(m) else None

    print("1. Proven Batting Overall Top 15:")
    print(lb_bat_overall[["rank", "player_id", "name", "role", "value_per_match", "runs_per_inn", "consensus_score", "sample", "rr_best_xii_delta"]].head(15).to_string(index=False))

    for nm, pid in [("Shubman Gill", 6288), ("Virat Kohli", 47), ("Jos Buttler", 813), ("Sai Sudharsan", 23450),
                    ("Vaibhav Sooryavanshi", 50284), ("Abhishek Sharma", 6281)]:
        r = get_rank(lb_bat_overall, pid)
        in_p = pid in set(lb_bat_overall["player_id"])
        samp = float(bat.loc[pid, "sample"]) if pid in bat.index else 0.0
        print(f"   Eye-Test Bat: {nm} ({pid}) -> rank={r}, sample={samp:.1f}, in_proven={in_p}")

    # Check < 300 weighted IPL balls in any proven leaderboard & Ankit Kumar1
    min_prov_bat = float(lb_bat_overall["sample"].min()) if len(lb_bat_overall) else 0
    min_prov_bwl = float(lb_bwl_overall["sample"].min()) if len(lb_bwl_overall) else 0
    ankit_in_prov = 8752 in set(lb_bat_overall["player_id"]) or 8752 in set(lb_overall["player_id"])
    ankit_scout_r = get_rank(lb_scout, 8752)
    print(f"2. Proven sample floor: bat_min={min_prov_bat:.1f}, bwl_min={min_prov_bwl:.1f} | Ankit Kumar1 (8752) in proven={ankit_in_prov}, scouting_rank={ankit_scout_r}")

    print("\n3. Death-Bowling Leaderboard Top 12:")
    print(bwl_role_lbs["DEATH"][["rank", "player_id", "name", "role", "value_per_match", "econ_vs_par", "consensus_score", "sample", "rr_best_xii_delta"]].head(12).to_string(index=False))
    for nm, pid in [("Jasprit Bumrah", 2933), ("Arshdeep Singh", 6464), ("Matheesha Pathirana", 8661)]:
        print(f"   Eye-Test Death: {nm} ({pid}) -> death_rank={get_rank(bwl_role_lbs['DEATH'], pid)}, overall_bwl_rank={get_rank(lb_bwl_overall, pid)}, role={bwl.loc[pid, 'role'] if pid in bwl.index else '?'}")

    print("\n4. Finishers (5-6) Leaderboard Top 12:")
    print(bat_role_lbs["5-6"][["rank", "player_id", "name", "role", "value_per_match", "runs_per_inn", "consensus_score", "sample", "rr_best_xii_delta"]].head(12).to_string(index=False))
    for nm, pid in [("Heinrich Klaasen", 4260), ("Andre Russell", 1318), ("Tim David", 6396), ("Rinku Singh", 4708)]:
        print(f"   Eye-Test Finisher: {nm} ({pid}) -> finisher_rank={get_rank(bat_role_lbs['5-6'], pid)}, role={bat.loc[pid, 'role'] if pid in bat.index else '?'}, sample={bat.loc[pid, 'sample'] if pid in bat.index else 0:.1f}")

    print("\n5. Top 10 All-Rounders:")
    print(lb_ar[["rank", "player_id", "name", "role", "value_per_match", "eff_bat_val", "eff_bwl_val", "sample", "rr_best_xii_delta"]].head(10).to_string(index=False))

    print("\n6. Top 10 Scouting (by low80):")
    print(lb_scout[["rank", "player_id", "name", "role", "value_per_match", "low80", "dom_balls", "rr_best_xii_delta"]].head(10).to_string(index=False))

    print("\n7. Top 15 Auction Targets by RR Best-XII Delta (excluding retained RR 19):")
    non_rr = lb_overall[~lb_overall["player_id"].isin(rr_ids)].sort_values("rr_best_xii_delta", ascending=False)
    print(non_rr[["player_id", "name", "role", "nationality", "value_per_match", "low80", "availability", "rr_best_xii_delta"]].head(15).to_string(index=False))

    # Save summary JSON for Milestone 4 (cards + memo)
    summary = {
        "max_date": max_d.strftime("%Y-%m-%d"),
        "base_xii_val": round(base_xii_val, 2),
        "base_xii_players": [{"player_id": pid, "name": p_name.get(pid, "?"), "val": round(float(comb.loc[pid, "value_per_match"]), 2) if pid in comb.index else -2.0} for pid in base_xii_ids],
        "ceilings": ceilings,
        "w_phase": {k: round(v, 2) for k, v in w_phase.items()},
        "ks": {k: round(v, 1) for k, v in ks.items()},
        "rpw": round(wp_model["rpw"], 2),
        "trans": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in trans.items()},
    }
    with open(OUT_DIR / "_v3_final_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
