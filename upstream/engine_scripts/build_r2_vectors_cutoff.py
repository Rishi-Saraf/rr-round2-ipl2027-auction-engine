#!/usr/bin/env python3
"""Leak-free cutoff builder for Round 2 Batter & Bowler feature CSVs.

Rebuilds all features strictly from deliveries with match_date <= cutoff_date,
including venue stats & ML 4-pitch clusters, Joint Player-Opponent-Venue Ridge
tier/opponent ratings, spatial unorthodoxy baselines, pressure engine, and form
trends. Nothing from after cutoff_date enters any step.
"""

import argparse
import pathlib
import time
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import config
DATA_DIR = config.DATA_DIR
FAM_DIR = config.AUCTION_SIM_DIR
OUT_DIR = config.CUTOFFS_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

FULL_MEMBERS = {
    "India", "Australia", "England", "South Africa", "New Zealand",
    "Pakistan", "West Indies", "Sri Lanka", "Bangladesh", "Afghanistan",
    "Ireland", "Zimbabwe"
}

def classify_tier_v3(row):
    u = str(row["comp_name"]).upper()
    fmt = str(row["match_format"])
    if "IPL" in u: return "IPL"
    if "WARM" in u: return "T20I_WARMUP"
    if "WORLD CUP" in u: return "T20_WC"
    if "ASIA CUP" in u and "EMERGING" not in u and "RISING" not in u: return "ASIA_CUP"
    if "SYED MUSHTAQ" in u or "SMAT" in u: return "SMAT"
    if "EMERGING" in u or "RISING STARS" in u: return "EMERGING"
    if fmt == "T20I": return "T20I"
    return "STATE_LEAGUE"

def refine_tier(row):
    bt = row["base_tier"]
    fm = (row["home_team"] in FULL_MEMBERS) and (row["away_team"] in FULL_MEMBERS)
    if bt == "T20_WC": return "T20_WC_FM" if fm else "T20_WC_ASSOC"
    if bt in ("ASIA_CUP", "T20I"): return "T20I_FM" if fm else "T20I_ASSOC"
    return bt

def fit_kmeans(X, k=4, n_init=50, max_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    best_in, best_lbl, best_ctr = np.inf, None, None
    for _ in range(n_init):
        ctr = X[rng.choice(len(X), k, replace=False)].copy()
        for _ in range(max_iter):
            d = np.linalg.norm(X[:, None, :] - ctr[None, :, :], axis=2)
            lbl = np.argmin(d, axis=1)
            nctr = np.array([X[lbl == j].mean(axis=0) if np.any(lbl == j) else ctr[j] for j in range(k)])
            if np.allclose(nctr, ctr): break
            ctr = nctr
        ine = np.sum((X - ctr[lbl]) ** 2)
        if ine < best_in:
            best_in, best_lbl, best_ctr = ine, lbl, ctr
    return best_lbl, best_ctr

def predict_gmm_diag(X, pis, means, vars_):
    n, k = len(X), len(pis)
    lp = np.zeros((n, k))
    for j in range(k):
        lp[:, j] = np.log(pis[j] + 1e-12) - 0.5 * np.sum(np.log(2 * np.pi * vars_[j]) + ((X - means[j]) ** 2) / vars_[j], axis=1)
    mx = np.max(lp, axis=1, keepdims=True)
    ls = mx + np.log(np.sum(np.exp(lp - mx), axis=1, keepdims=True))
    return np.exp(lp - ls)

def eb_shrink(num, den, prior, k):
    return (num + k * prior) / (den + k)

def zscore_qual(s, qual_mask):
    mu = s[qual_mask].mean()
    sd = s[qual_mask].std(ddof=0) + 1e-9
    return (s - mu) / sd

def calc_elo_form(df_inn):
    if len(df_inn) == 0:
        return pd.Series(dtype=float)
    df_inn = df_inn.copy()
    df_inn["rev_idx"] = df_inn.groupby(df_inn.columns[0]).cumcount(ascending=False)
    df_inn["w"] = np.power(0.5, df_inn["rev_idx"] / 15.0) * df_inn["ko_w"]
    df_inn["wy"] = df_inn["w"] * np.clip(df_inn["ym"], -2.0, 2.0)
    agg = df_inn.groupby(df_inn.columns[0]).agg(ws=("w", "sum"), wys=("wy", "sum"))
    return agg["wys"] / (agg["ws"] + 8.0)

def compute_wp_state(innings_arr, runs_arr, wkts_arr, bleft_arr, maxb_arr, target_arr, par_arr):
    w_in_hand = np.clip(10.0 - wkts_arr, 0.0, 10.0)
    rem_res = np.power(np.clip(bleft_arr / np.maximum(maxb_arr, 6.0), 0.0, 1.0), 0.85) * np.power(w_in_hand / 10.0, 0.55)
    proj_1 = runs_arr + par_arr * rem_res * 1.10
    z1 = (proj_1 - par_arr) / 28.0
    runs_needed = np.maximum(target_arr - runs_arr, 0.0)
    exp_rem_2 = par_arr * rem_res * 1.12
    z2 = (exp_rem_2 - runs_needed) / np.maximum(12.0 + 18.0 * np.sqrt(bleft_arr / 120.0), 6.0)
    z2 = np.where(runs_needed <= 0, 10.0, np.where((bleft_arr <= 0) | (w_in_hand <= 0), -10.0, z2))
    return 1.0 / (1.0 + np.exp(-np.clip(np.where(innings_arr == 1, z1, z2), -10.0, 10.0)))

def run_for_cutoff(cutoff_str: str, tag: str, target_season: int):
    t0 = time.time()
    cutoff_dt = pd.Timestamp(cutoff_str)
    cutoff_year = cutoff_dt.year
    print(f"\n================ CUTOFF {cutoff_str} (tag={tag}) ================")

    bbb_raw = pd.read_csv(DATA_DIR / "ball_by_ball (1).csv", low_memory=False)
    matches = pd.read_csv(DATA_DIR / "matches.csv")
    comps = pd.read_csv(DATA_DIR / "comps.csv")
    players = pd.read_csv(DATA_DIR / "players.csv")
    p11 = pd.read_csv(DATA_DIR / "playing_eleven.csv")

    matches["stage"] = matches["stage"].astype(str).str.strip()
    matches["match_date"] = pd.to_datetime(matches["match_date"], errors="coerce")
    matches["year"] = matches["match_date"].dt.year

    # STRICT CUTOFF FILTER ON MATCHES, BBB, AND PLAYING_ELEVEN BEFORE ANY COMPUTATION!
    matches = matches[matches["match_date"] <= cutoff_dt].copy()
    allowed_mids = set(matches["match_id"].values)
    bbb = bbb_raw[bbb_raw["match_id"].isin(allowed_mids) & bbb_raw["innings"].isin([1, 2])].copy()
    p11 = p11[p11["match_id"].isin(allowed_mids)].copy()

    max_date_used = matches.loc[matches["match_id"].isin(bbb["match_id"].unique()), "match_date"].max()
    print(f"Filtered matches: {len(matches)} | BBB rows: {len(bbb)} | Max match_date used: {max_date_used.strftime('%Y-%m-%d')}")
    assert max_date_used <= cutoff_dt, f"LEAKAGE DETECTED: {max_date_used} > {cutoff_dt}"

    comps["base_tier"] = comps.apply(classify_tier_v3, axis=1)
    matches = matches.merge(comps[["comp_id", "comp_name", "match_format", "base_tier"]], on="comp_id", how="left")
    matches["tier"] = matches.apply(refine_tier, axis=1)

    bbb = bbb.merge(
        matches[[
            "match_id", "comp_id", "tier", "year", "match_date", "venue_id", "venue_country",
            "stage", "knock_out", "home_team_id", "away_team_id", "toss_win_team_id",
            "toss_opted", "win_team_id", "man_of_the_match", "first_inn_revised_overs",
            "second_inn_revised_overs", "revised_target"
        ]],
        on="match_id", how="left",
    )
    bbb = bbb.sort_values(["match_date", "match_id", "innings", "innings_ball_num"]).reset_index(drop=True)

    ext = bbb["extras_type"].fillna("")
    bbb["is_wide"] = (ext == "wide").astype(np.int8)
    bbb["is_noball"] = ext.isin(["Overstep", "other"]).astype(np.int8)
    bbb["is_ball_faced"] = (1 - bbb["is_wide"]).astype(np.int8)
    bbb["is_legal_ball"] = ((bbb["is_wide"] == 0) & (bbb["is_noball"] == 0)).astype(np.int8)
    bbb["clean_runs"] = np.maximum(bbb["runs"].fillna(0) - bbb["over_throw_runs"].fillna(0), 0)
    bbb["total_runs"] = bbb["runs"].fillna(0) + bbb["extras1_runs"].fillna(0) + bbb["extras_2_runs"].fillna(0)
    bbb["bowler_runs"] = bbb["runs"].fillna(0) + np.where((bbb["is_wide"] == 1) | (bbb["is_noball"] == 1), bbb["extras1_runs"].fillna(0), 0)

    BOWLER_DISMISSALS = {"Caught", "Bowled", "LBW", "Stump", "Hit Wicket"}
    ATTACKING_DISMISSALS = {"Bowled", "LBW", "Stump", "Hit Wicket"}
    bbb["is_bowler_wkt"] = ((bbb["is_wicket"] == 1) & (bbb["dismissal_type"].isin(BOWLER_DISMISSALS))).astype(np.int8)
    bbb["is_batter_out"] = ((bbb["is_wicket"] == 1) & (bbb["dismissal_type"] != "Absent hurt")).astype(np.int8)
    bbb["phase"] = np.where(bbb["overid"] <= 6, "PP", np.where(bbb["overid"] <= 15, "MID", "DEATH"))

    # 1. REBUILD VENUE STATS & ML 4-PITCH CLUSTERS STRICTLY FROM FILTERED DATA!
    bbb["venue_tier_key"] = bbb["tier"].replace({"T20_WC_FM": "T20I_FM", "T20_WC_ASSOC": "T20I_ASSOC"})
    inn1_m = bbb[bbb["innings"] == 1].groupby("match_id").agg(
        inn1_tot=("total_runs", "sum"),
        inn1_team=("batting_team_id", "first"),
        venue_id=("venue_id", "first"),
        venue_tier_key=("venue_tier_key", "first"),
        win_team_id=("win_team_id", "first"),
        rev1=("first_inn_revised_overs", "first"),
    ).reset_index()
    inn1_m["chasing_won"] = np.where(inn1_m["win_team_id"].notna(), (inn1_m["win_team_id"] != inn1_m["inn1_team"]).astype(float), np.nan)
    inn1_full = inn1_m[inn1_m["rev1"].isna() | (inn1_m["rev1"] <= 0)]

    v_m = inn1_full.groupby(["venue_id", "venue_tier_key"]).agg(
        matches=("match_id", "nunique"),
        avg_first_inn_total=("inn1_tot", "mean"),
        chasing_win_pct=("chasing_won", lambda s: 100.0 * s.mean()),
    ).reset_index()
    lb_all = bbb[bbb["is_legal_ball"] == 1]
    vp = lb_all[lb_all["pace_or_spin"] == "Pace"].groupby(["venue_id", "venue_tier_key"]).agg(r=("bowler_runs", "sum"), b=("is_legal_ball", "sum")).reset_index()
    vp["pace_economy"] = 6.0 * vp["r"] / np.maximum(vp["b"], 1)
    vs = lb_all[lb_all["pace_or_spin"] == "Spin"].groupby(["venue_id", "venue_tier_key"]).agg(r=("bowler_runs", "sum"), b=("is_legal_ball", "sum")).reset_index()
    vs["spin_economy"] = 6.0 * vs["r"] / np.maximum(vs["b"], 1)
    vt = lb_all.groupby(["venue_id", "venue_tier_key"]).agg(tot_b=("is_legal_ball", "sum"), spin_b=("pace_or_spin", lambda s: (s == "Spin").sum())).reset_index()
    vt["spin_share_of_balls_pct"] = 100.0 * vt["spin_b"] / np.maximum(vt["tot_b"], 1)

    v_df = v_m.merge(vp[["venue_id", "venue_tier_key", "pace_economy"]], on=["venue_id", "venue_tier_key"], how="left")
    v_df = v_df.merge(vs[["venue_id", "venue_tier_key", "spin_economy"]], on=["venue_id", "venue_tier_key"], how="left")
    v_df = v_df.merge(vt[["venue_id", "venue_tier_key", "spin_share_of_balls_pct"]], on=["venue_id", "venue_tier_key"], how="left")

    v_feats = ["avg_first_inn_total", "chasing_win_pct", "pace_economy", "spin_economy", "spin_share_of_balls_pct"]
    vf = v_df[(v_df["matches"] >= 5) & (v_df[v_feats].notna().all(axis=1))].copy().reset_index(drop=True)
    valid_tiers = vf["venue_tier_key"].value_counts()
    valid_tiers = valid_tiers[valid_tiers >= 5].index
    vf_fit = vf[vf["venue_tier_key"].isin(valid_tiers)].copy().reset_index(drop=True)

    tier_stats = vf_fit.groupby("venue_tier_key")[v_feats].agg(["mean", "std"])
    X_tn = np.zeros((len(vf_fit), len(v_feats)))
    for i, col in enumerate(v_feats):
        mu = vf_fit["venue_tier_key"].map(tier_stats[(col, "mean")]).values
        sd = vf_fit["venue_tier_key"].map(tier_stats[(col, "std")]).values + 1e-9
        X_tn[:, i] = (vf_fit[col].values - mu) / sd

    km_lbl, km_ctr = fit_kmeans(X_tn, k=4, n_init=50, seed=42)
    c_flat, c_spin = km_ctr[:, 0], km_ctr[:, 4]
    idx_c0 = int(np.argmax(c_flat))
    idx_c2 = int(np.argmin(c_flat))
    rem = [i for i in range(4) if i not in (idx_c0, idx_c2)]
    idx_c3 = rem[0] if c_spin[rem[0]] > c_spin[rem[1]] else rem[1]
    idx_c1 = [i for i in rem if i != idx_c3][0]
    canon_order = [idx_c0, idx_c1, idx_c2, idx_c3]

    means_c = km_ctr[canon_order]
    vars_c = np.array([X_tn[km_lbl == orig].var(axis=0) + 0.25 for orig in canon_order])
    pis_c = np.array([np.mean(km_lbl == orig) for orig in canon_order])

    global_mu = vf_fit[v_feats].mean()
    global_sd = vf_fit[v_feats].std(ddof=0) + 1e-9
    X_all_v = np.zeros((len(v_df), len(v_feats)))
    for i, col in enumerate(v_feats):
        t_mu = v_df["venue_tier_key"].map(tier_stats[(col, "mean")]).fillna(global_mu[col]).values
        t_sd = v_df["venue_tier_key"].map(tier_stats[(col, "std")]).fillna(global_sd[col]).values + 1e-9
        val = np.where(v_df[col].isna().values, t_mu, v_df[col].values)
        X_all_v[:, i] = np.clip((val - t_mu) / t_sd, -3.5, 3.5)

    probs_v = predict_gmm_diag(X_all_v, pis_c, means_c, vars_c)
    for j in range(4):
        v_df[f"p_c{j}"] = probs_v[:, j]
    v_df["cluster_id"] = np.argmax(probs_v, axis=1)

    bbb = bbb.merge(
        v_df[["venue_id", "venue_tier_key", "avg_first_inn_total", "p_c0", "p_c1", "p_c2", "p_c3", "cluster_id"]],
        on=["venue_id", "venue_tier_key"], how="left",
    )
    for j in range(4):
        bbb[f"p_c{j}"] = bbb[f"p_c{j}"].fillna(0.25)
    bbb["cluster_id"] = bbb["cluster_id"].fillna(1).astype(int)

    # 2. JOINT PLAYER-OPPONENT-VENUE RIDGE STRICTLY ON FILTERED DELIVERIES
    bf_idx_mask = bbb["is_ball_faced"] == 1
    ridge_df = bbb.loc[bf_idx_mask, ["striker_id", "bowler_id", "venue_id", "tier", "phase", "pace_or_spin", "clean_runs", "is_batter_out"]].copy()
    ridge_df["rv"] = ridge_df["clean_runs"] - 6.0 * ridge_df["is_batter_out"]
    ridge_df["y"] = ridge_df["rv"] - ridge_df.groupby(["phase", "pace_or_spin"])["rv"].transform("mean")

    r_bat_ids, r_bwl_ids, r_ven_ids = ridge_df["striker_id"].unique(), ridge_df["bowler_id"].unique(), ridge_df["venue_id"].unique()
    r_bat_map = {k: i for i, k in enumerate(r_bat_ids)}
    r_bwl_map = {k: i for i, k in enumerate(r_bwl_ids)}
    r_ven_map = {k: i for i, k in enumerate(r_ven_ids)}
    nr, nrb, nrw, nrv = len(ridge_df), len(r_bat_ids), len(r_bwl_ids), len(r_ven_ids)
    r_rows = np.arange(nr)
    rb_i = ridge_df["striker_id"].map(r_bat_map).values
    rw_i = ridge_df["bowler_id"].map(r_bwl_map).values
    rv_i = ridge_df["venue_id"].map(r_ven_map).values

    X_ridge = sparse.csr_matrix(
        (np.concatenate([np.ones(nr), -np.ones(nr), np.ones(nr)]),
         (np.concatenate([r_rows, r_rows, r_rows]), np.concatenate([rb_i, nrb + rw_i, nrb + nrw + rv_i]))),
        shape=(nr, nrb + nrw + nrv)
    )
    sol = lsqr(X_ridge, ridge_df["y"].values, damp=np.sqrt(250.0), iter_lim=500)[0]
    alpha_r, beta_r = sol[:nrb], sol[nrb:nrb + nrw]
    bat_skill_map = dict(zip(r_bat_ids, alpha_r))
    bwl_skill_map = dict(zip(r_bwl_ids, beta_r))

    ridge_df["bat_s"] = alpha_r[rb_i] * 100.0
    ridge_df["bwl_s"] = beta_r[rw_i] * 100.0
    t_agg = ridge_df.groupby("tier").agg(avg_bwl=("bwl_s", "mean"), avg_bat=("bat_s", "mean")).reset_index()
    t_agg["comb"] = 0.5 * (t_agg["avg_bwl"] + t_agg["avg_bat"])
    ipl_bwl_s = float(t_agg.loc[t_agg["tier"] == "IPL", "avg_bwl"].values[0])
    ipl_bat_s = float(t_agg.loc[t_agg["tier"] == "IPL", "avg_bat"].values[0])
    ipl_comb_s = float(t_agg.loc[t_agg["tier"] == "IPL", "comb"].values[0])
    t_agg["bwl_diff_vs_ipl"] = t_agg["avg_bwl"] - ipl_bwl_s
    t_agg["bat_diff_vs_ipl"] = t_agg["avg_bat"] - ipl_bat_s
    t_agg["comb_diff_vs_ipl"] = t_agg["comb"] - ipl_comb_s
    t_agg["empirical_weight"] = np.exp(t_agg["comb_diff_vs_ipl"] / 15.0)

    TIER_QUALITY_W = dict(zip(t_agg["tier"], t_agg["empirical_weight"]))
    TIER_BAT_OFFSET_RPB = dict(zip(t_agg["tier"], t_agg["bwl_diff_vs_ipl"] / 100.0))
    TIER_BWL_OFFSET_RPB = dict(zip(t_agg["tier"], t_agg["bat_diff_vs_ipl"] / 100.0))

    # Recency anchored strictly to cutoff_dt (zero future date reference!)
    days_ago = np.maximum((cutoff_dt - bbb["match_date"]).dt.days.fillna(365).values, 0)
    bbb["rec_w"] = np.power(0.5, days_ago / 365.0)
    bbb["tier_q_w"] = bbb["tier"].map(TIER_QUALITY_W).fillna(0.42)
    bbb["eff_w"] = bbb["rec_w"] * bbb["tier_q_w"]
    bbb["press_w"] = bbb["tier_q_w"]

    bbb["opp_bowler_quality"] = bbb["bowler_id"].map(bwl_skill_map).fillna(ipl_bwl_s / 100.0 - 0.08) - (ipl_bwl_s / 100.0)
    bbb["opp_batter_quality"] = bbb["striker_id"].map(bat_skill_map).fillna(ipl_bat_s / 100.0 - 0.12) - (ipl_bat_s / 100.0)

    # Spatial / event indicators
    pmz = pd.to_numeric(bbb["picth_map_zone"], errors="coerce").fillna(0).astype(int)
    bbb["pm_len"] = np.select(
        [pmz.between(1, 9), pmz.between(10, 18), pmz.between(19, 27), pmz.between(28, 36), pmz.between(37, 45), pmz.between(46, 63)],
        ["FULL_TOSS", "YORKER", "FULL", "GOOD", "BOL", "SHORT"], default="UNK",
    )
    pm_col = np.where(pmz > 0, ((pmz - 1) % 9) + 1, 0)
    pm_col_mir = np.where((pm_col > 0) & (bbb["batting_type"] == "LHB"), 10 - pm_col, pm_col)
    bbb["pm_line_mir"] = pm_col_mir
    bbb["is_stumps_off_line"] = np.isin(pm_col_mir, [3, 4, 5]).astype(np.int8)

    wwz = pd.to_numeric(bbb["wagon_wheel_zone"], errors="coerce").fillna(0).astype(int)
    bbb["is_deep_ring"] = wwz.between(17, 24).astype(np.int8)
    bbb["is_behind_square"] = np.isin(wwz, [1, 8, 9, 16, 17, 24]).astype(np.int8)

    conn = bbb["batsman_shot_connection_type"].fillna("")
    bbb["has_conn"] = (conn != "").astype(np.int8)
    bbb["is_clean_contact"] = (conn == "Good contact").astype(np.int8)
    bbb["is_false_shot"] = ((conn != "") & (conn != "Good contact")).astype(np.int8)
    bbb["is_crease_disrupt"] = bbb["batsman_crease_movement"].fillna("").isin(["Charging", "Creating Room", "OutsideOff", "Walking Across"]).astype(np.int8)

    UNORTHODOX_STROKES = {"Paddle Scoop", "Reverse Sweep", "UpperCut", "Paddle Sweep", "Reverse Paddle Scoop", "Switch", "Late Cut", "Inside out"}
    ATTACKING_STROKES = {"Pull shot", "Slog", "Slog Sweep", "Sweep Shot", "Paddle Scoop", "Reverse Sweep", "UpperCut", "Hook Shot", "Inside out", "Switch", "PickUp", "Reverse Paddle Scoop", "Cover Drive", "Square Cut", "Square drive", "Off Drive", "On drive", "Straight Drive"}
    bbb["is_unorthodox_stroke"] = bbb["stroke"].isin(UNORTHODOX_STROKES).astype(np.int8)
    bbb["is_attacking_stroke"] = bbb["stroke"].isin(ATTACKING_STROKES).astype(np.int8)

    PACE_VARIATIONS = {"Off Cutter", "Slow Bouncer", "Leg Cut", "Back of Hand", "Slow Ball", "Knuckle", "Yorker", "Wide Yorker", "Bouncer"}
    SPIN_VARIATIONS = {"Googly", "Arm ball", "Carrom", "Flipper", "Slider", "Quicker Ball", "Doosra", "Top Spin"}
    bbb["is_variation_ball"] = np.where(bbb["pace_or_spin"] == "Pace", bbb["delivery_style"].isin(PACE_VARIATIONS), bbb["delivery_style"].isin(SPIN_VARIATIONS)).astype(np.int8)
    bbb["is_bad_ball"] = ((bbb["pm_len"] == "FULL_TOSS") | (bbb["is_wide"] == 1) | (bbb["is_noball"] == 1) | (bbb["delivery_style"].isin(["Full Toss", "Beamer"]))).astype(np.int8)

    spd = pd.to_numeric(bbb["bowling_speed"], errors="coerce")
    bbb["valid_speed"] = np.where((spd >= 60) & (spd <= 170), spd, np.nan)
    bt = bbb["bowling_type"].fillna("")
    bbb["is_turn_away"] = (
        ((bbb["batting_type"] == "RHB") & (bt.isin(["Right-arm Leg-Break", "Slow left-arm orthodox"]))) |
        ((bbb["batting_type"] == "LHB") & (bt.isin(["Right-arm offbreak", "Left-arm wrist-spin", "Slow left-arm chinaman"])))
    ).astype(np.int8)

    # RAE & Spatial Unorthodoxy (strictly on filtered deliveries)
    bf_mask = bbb["is_ball_faced"] == 1
    lb_mask = bbb["is_legal_ball"] == 1
    bbb["exp_runs"] = np.nan
    bbb.loc[bf_mask, "exp_runs"] = bbb[bf_mask].groupby(["tier", "phase", "cluster_id", "pace_or_spin"])["clean_runs"].transform("mean")
    bbb["exp_runs"] = bbb["exp_runs"].fillna(bbb.loc[bf_mask, "clean_runs"].mean())
    bbb["exp_bwl_runs"] = np.nan
    bbb.loc[lb_mask, "exp_bwl_runs"] = bbb[lb_mask].groupby(["tier", "phase", "cluster_id", "pace_or_spin"])["bowler_runs"].transform("mean")
    bbb["exp_bwl_runs"] = bbb["exp_bwl_runs"].fillna(bbb.loc[lb_mask, "bowler_runs"].mean())

    bbb["rae_ball"] = (bbb["clean_runs"] - bbb["exp_runs"]) + bbb["tier"].map(TIER_BAT_OFFSET_RPB).fillna(-0.08) + bbb["opp_bowler_quality"]
    bbb["bwl_runs_saved_ball"] = (bbb["exp_bwl_runs"] - bbb["bowler_runs"]) + bbb["tier"].map(TIER_BWL_OFFSET_RPB).fillna(-0.15) + bbb["opp_batter_quality"]

    valid_sp = (bbb["is_ball_faced"] == 1) & (pmz > 0) & (wwz > 0) & (bbb["shot_zone"] > 0) & (bbb["is_false_shot"] == 0)
    bbb["sp_key"] = bbb["pm_len"] + "_" + bbb["pm_line_mir"].astype(str) + "_" + bbb["pace_or_spin"]
    key_cnt = bbb.loc[valid_sp].groupby("sp_key")["match_id"].transform("count")
    ww_cnt = bbb.loc[valid_sp].groupby(["sp_key", "wagon_wheel_zone"])["match_id"].transform("count")
    sz_cnt = bbb.loc[valid_sp].groupby(["sp_key", "shot_zone"])["match_id"].transform("count")
    surp_raw = 0.5 * (-np.log((ww_cnt + 0.5) / (key_cnt + 12.0))) + 0.5 * (-np.log((sz_cnt + 0.5) / (key_cnt + 21.0)))
    bbb["spatial_surprisal"] = np.nan
    bbb.loc[valid_sp, "spatial_surprisal"] = (surp_raw - surp_raw.mean()) / (surp_raw.std() + 1e-9)
    bbb["unorthodox_rae_ball"] = np.where(valid_sp & (bbb["spatial_surprisal"] > 0.5), bbb["spatial_surprisal"] * bbb["rae_ball"], 0.0)

    # Pressure Engine (strictly on filtered deliveries)
    bbb["cum_runs_after"] = bbb.groupby(["match_id", "innings"])["total_runs"].cumsum()
    bbb["cum_runs_before"] = bbb["cum_runs_after"] - bbb["total_runs"]
    bbb["cum_wkts_after"] = bbb.groupby(["match_id", "innings"])["is_wicket"].cumsum()
    bbb["cum_wkts_before"] = np.clip(bbb["cum_wkts_after"] - bbb["is_wicket"], 0, 10)
    bbb["legal_balls_after"] = bbb.groupby(["match_id", "innings"])["is_legal_ball"].cumsum()
    bbb["legal_balls_before"] = bbb["legal_balls_after"] - bbb["is_legal_ball"]

    inn1_tot = bbb[bbb["innings"] == 1].groupby("match_id")["total_runs"].sum().rename("inn1_total")
    bbb = bbb.merge(inn1_tot, on="match_id", how="left")
    bbb["target"] = np.where(bbb["revised_target"].notna() & (bbb["revised_target"] > 0), bbb["revised_target"], bbb["inn1_total"] + 1)
    max_b1 = np.where(bbb["first_inn_revised_overs"].notna() & (bbb["first_inn_revised_overs"] > 0), bbb["first_inn_revised_overs"], 120.0)
    max_b2 = np.where(bbb["second_inn_revised_overs"].notna() & (bbb["second_inn_revised_overs"] > 0), bbb["second_inn_revised_overs"], 120.0)
    bbb["max_balls"] = np.where(bbb["innings"] == 1, max_b1, max_b2)
    bbb["balls_left_before"] = np.maximum(bbb["max_balls"] - bbb["legal_balls_before"], 1.0)
    bbb["balls_left_after"] = np.maximum(bbb["max_balls"] - bbb["legal_balls_after"], 0.0)
    tier_par = bbb[bbb["innings"] == 1].groupby(["tier", "cluster_id"])["inn1_total"].transform("mean").fillna(165.0)
    bbb["venue_par"] = bbb["avg_first_inn_total"].fillna(tier_par)

    bbb["wp_before"] = compute_wp_state(bbb["innings"].values, bbb["cum_runs_before"].values, bbb["cum_wkts_before"].values, bbb["balls_left_before"].values, bbb["max_balls"].values, bbb["target"].values, bbb["venue_par"].values)
    bbb["wp_after"] = compute_wp_state(bbb["innings"].values, bbb["cum_runs_after"].values, bbb["cum_wkts_after"].values, bbb["balls_left_after"].values, bbb["max_balls"].values, bbb["target"].values, bbb["venue_par"].values)
    bbb["delta_wp"] = bbb["wp_after"] - bbb["wp_before"]

    out_probs = {"0": 0.35, "1": 0.36, "2": 0.07, "4": 0.11, "6": 0.06, "W": 0.05}
    wp_outs = {}
    for k_out, (r_add, w_add) in [("0", (0, 0)), ("1", (1, 0)), ("2", (2, 0)), ("4", (4, 0)), ("6", (6, 0)), ("W", (0, 1))]:
        wp_outs[k_out] = compute_wp_state(
            bbb["innings"].values, bbb["cum_runs_before"].values + r_add,
            np.clip(bbb["cum_wkts_before"].values + w_add, 0, 10),
            np.maximum(bbb["balls_left_before"].values - 1.0, 0.0),
            bbb["max_balls"].values, bbb["target"].values, bbb["venue_par"].values
        ) - bbb["wp_before"].values
    e_dwp = sum(out_probs[k] * wp_outs[k] for k in out_probs)
    var_dwp = sum(out_probs[k] * ((wp_outs[k] - e_dwp) ** 2) for k in out_probs)
    bbb["sigma_t"] = np.sqrt(np.maximum(var_dwp, 1e-6))

    live_mask = (bbb["wp_before"] >= 0.02) & (bbb["wp_before"] <= 0.98)
    q_t = np.zeros(len(bbb))
    m1 = live_mask & (bbb["innings"] == 1)
    q_t[m1] = bbb.loc[m1].groupby("overid")["sigma_t"].rank(pct=True).values
    m2 = live_mask & (bbb["innings"] == 2)
    q_t[m2] = bbb.loc[m2, "sigma_t"].rank(pct=True).values
    s_t = q_t + np.where(bbb["innings"] == 2, 0.1517, 0.0)
    bbb["pressure_P"] = 0.0
    bbb.loc[live_mask, "pressure_P"] = pd.Series(s_t[live_mask]).rank(pct=True).values

    bbb["y_t_raw"] = np.clip((bbb["delta_wp"] - e_dwp) / np.maximum(bbb["sigma_t"], 0.005), -4.5, 4.5)
    ctx_mean = bbb.groupby(["tier", "phase", "cluster_id", "pace_or_spin"])["y_t_raw"].transform("mean")
    bbb["y_t_bat"] = (bbb["y_t_raw"] - ctx_mean) + 0.50 * bbb["opp_bowler_quality"]
    bbb["y_t_bwl"] = -(bbb["y_t_raw"] - ctx_mean) + 0.50 * bbb["opp_batter_quality"]

    # Sequential Cricket IQ indicators
    bbb["batter_ball_num"] = bbb.groupby(["match_id", "innings", "striker_id"])["is_ball_faced"].cumsum()
    wkt_ball_idx = np.where(bbb["is_wicket"] == 1, bbb["innings_ball_num"], np.nan)
    bbb["last_wkt_ball"] = pd.Series(wkt_ball_idx).groupby([bbb["match_id"], bbb["innings"]]).ffill().shift(1)
    same_inn_prev = (bbb["match_id"] == bbb["match_id"].shift(1)) & (bbb["innings"] == bbb["innings"].shift(1))
    bbb["last_wkt_ball"] = np.where(same_inn_prev, bbb["last_wkt_ball"], np.nan)
    bbb["is_post_wkt_6"] = ((bbb["innings_ball_num"] - bbb["last_wkt_ball"]).between(1, 6)).astype(np.int8)

    bbb["rrr_before"] = np.where(bbb["innings"] == 2, 6.0 * np.maximum(bbb["target"] - bbb["cum_runs_before"], 0.0) / np.maximum(bbb["balls_left_before"], 1.0), np.nan)
    bwl_q33, bwl_q67 = pd.Series(bwl_skill_map).quantile([0.33, 0.67]) - (ipl_bwl_s / 100.0)
    bbb["is_tough_bowler"] = (bbb["opp_bowler_quality"] >= bwl_q67).astype(np.int8)
    bbb["is_weak_bowler"] = (bbb["opp_bowler_quality"] <= bwl_q33).astype(np.int8)

    bbb["is_bndry"] = bbb["runs"].isin([4, 6]).astype(np.int8)
    same_bwl_over = (
        (bbb["match_id"] == bbb["match_id"].shift(1)) & (bbb["innings"] == bbb["innings"].shift(1)) &
        (bbb["overid"] == bbb["overid"].shift(1)) & (bbb["bowler_id"] == bbb["bowler_id"].shift(1))
    )
    same_bwl_over2 = (
        (bbb["match_id"] == bbb["match_id"].shift(2)) & (bbb["innings"] == bbb["innings"].shift(2)) &
        (bbb["overid"] == bbb["overid"].shift(2)) & (bbb["bowler_id"] == bbb["bowler_id"].shift(2))
    )
    bbb["is_post_bndry_2"] = ((same_bwl_over & (bbb["is_bndry"].shift(1) == 1)) | (same_bwl_over2 & (bbb["is_bndry"].shift(2) == 1))).astype(np.int8)
    prev1_trigger = same_bwl_over & ((bbb["is_bndry"].shift(1) == 1) | (bbb["batsman_crease_movement"].shift(1) == "Charging"))
    bbb["is_plan_b_opp"] = prev1_trigger.astype(np.int8)
    bbb["did_plan_b_switch"] = (prev1_trigger & ((bbb["pm_len"] != bbb["pm_len"].shift(1)) | (bbb["delivery_style"] != bbb["delivery_style"].shift(1)))).astype(np.int8)

    # Shared lookups (strictly filtered)
    valid_mom_matches = matches[matches["man_of_the_match"] != 0]
    mom_cnt = valid_mom_matches.groupby("man_of_the_match").size()
    p11_played = p11[p11["is_played"] == True]
    valid_m_played = p11_played[p11_played["match_id"].isin(valid_mom_matches["match_id"])].groupby("player_id")["match_id"].nunique()
    p11_g = p11.groupby("player_id").agg(squad_m=("match_id", "count"), played_m=("is_played", "sum"), imp_in=("is_impact", "sum"), imp_off=("is_impact_off", "sum"), wk_m=("is_wk", lambda s: (s == True).sum()))

    players["dob_dt"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
    raw_age = (pd.Timestamp("2027-04-01") - players["dob_dt"]).dt.days / 365.25
    valid_ages = np.where((raw_age >= 15) & (raw_age <= 50), np.round(raw_age, 1), np.nan)
    med_age = float(np.nanmedian(valid_ages))
    age_map = dict(zip(players["player_id"], np.where(np.isnan(valid_ages), med_age, valid_ages)))

    # ================= BATTERS =================
    bf = bbb[bbb["is_ball_faced"] == 1].copy()
    g_bat = bf.groupby("striker_id")
    bat = pd.DataFrame(index=g_bat.size().index)
    bat.index.name = "player_id"
    bat["Balls Faced"] = g_bat["is_ball_faced"].sum()
    bat["Innings"] = g_bat["match_id"].nunique()
    bat["Clean Runs"] = g_bat["clean_runs"].sum()
    bat["Raw SR"] = 100.0 * bat["Clean Runs"] / np.maximum(bat["Balls Faced"], 1)

    outs_by_p = bbb[bbb["is_batter_out"] == 1].groupby("dismissed_player_id").size()
    outs_s = pd.Series(bat.index.map(outs_by_p).fillna(0).astype(int), index=bat.index)
    pool_out_rate = bbb["is_batter_out"].sum() / max(bf["is_ball_faced"].sum(), 1)
    bat["Shrunk Out/100b"] = 100.0 * eb_shrink(outs_s, bat["Balls Faced"], pool_out_rate, 100.0)

    eff_w_sum = g_bat["eff_w"].sum()
    eff_rae_sum = g_bat.apply(lambda g: np.sum(g["eff_w"] * g["rae_ball"]))
    bat["RAE / 100b"] = 100.0 * eb_shrink(eff_rae_sum, eff_w_sum, -0.08, 80.0)
    bat["Avg Opp Quality"] = g_bat["opp_bowler_quality"].mean() * 100.0

    q_b_mask = bat["Balls Faced"] >= 120
    avg_out_q = (outs_s[q_b_mask].sum() / max(bat.loc[q_b_mask, "Balls Faced"].sum(), 1)) * 100.0
    shrunk_out_120 = 100.0 * (outs_s + 120.0 * (avg_out_q / 100.0)) / (bat["Balls Faced"] + 120.0)
    bat["Wkt Val / 100b"] = 6.5 * (avg_out_q - shrunk_out_120)
    bat["Total Bat Val/100b"] = bat["RAE / 100b"] + bat["Wkt Val / 100b"]
    balls_per_inn = np.minimum(bat["Balls Faced"] / np.maximum(bat["Innings"], 1), 35.0)
    bat["Cautious RAR/Match"] = balls_per_inn * (bat["Total Bat Val/100b"] / 100.0) - 0.5 * (12.0 / np.sqrt(np.maximum(bat["Innings"], 1)))

    sp_mask = bf["spatial_surprisal"].notna()
    g_sp = bf[sp_mask].groupby("striker_id")
    bat["Unorthodoxy"] = eb_shrink(g_sp["spatial_surprisal"].sum().reindex(bat.index, fill_value=0.0), g_sp.size().reindex(bat.index, fill_value=0.0), 0.0, 60.0)
    bat["Unorth. Runs/100b"] = 100.0 * eb_shrink(g_bat["unorthodox_rae_ball"].sum(), bat["Balls Faced"], 0.0, 100.0)
    bat["Unorth. Stroke %"] = eb_shrink(g_bat["is_unorthodox_stroke"].sum(), bat["Balls Faced"], bf["is_unorthodox_stroke"].mean(), 60.0)
    runs_tot = np.maximum(bat["Clean Runs"], 1)
    bat["Behind Sq %"] = eb_shrink(bf.groupby("striker_id").apply(lambda g: np.sum(g["clean_runs"] * g["is_behind_square"])), runs_tot, 0.20, 60.0)
    bat["Off-Side %"] = eb_shrink(bf.groupby("striker_id").apply(lambda g: np.sum(g["clean_runs"] * (g["on_or_off"] == "Off-side"))), runs_tot, 0.50, 60.0)
    bat["Deep Ring %"] = eb_shrink(g_bat["is_deep_ring"].sum(), bat["Balls Faced"], bf["is_deep_ring"].mean(), 60.0)
    bat["Boundary %"] = eb_shrink(g_bat["is_bndry"].sum(), bat["Balls Faced"], bf["is_bndry"].mean(), 80.0)
    bat["Dot %"] = eb_shrink(bf.groupby("striker_id").apply(lambda g: (g["clean_runs"] == 0).sum()), bat["Balls Faced"], (bf["clean_runs"] == 0).mean(), 80.0)
    bat["Rotation 1-3 %"] = eb_shrink(bf.groupby("striker_id").apply(lambda g: g["clean_runs"].isin([1, 2, 3]).sum()), bat["Balls Faced"], bf["clean_runs"].isin([1, 2, 3]).mean(), 80.0)

    for ln, col_name in [("FULL_TOSS", "RAE Full Toss"), ("YORKER", "RAE Yorker"), ("FULL", "RAE Full"), ("GOOD", "RAE Good"), ("BOL", "RAE Back-Len"), ("SHORT", "RAE Short")]:
        sub = bf[bf["pm_len"] == ln].groupby("striker_id").agg(b=("is_ball_faced", "sum"), r=("rae_ball", "sum"))
        bat[col_name] = 100.0 * (sub["r"].reindex(bat.index, fill_value=0.0) + 40.0 * (bat["RAE / 100b"] / 100.0)) / (sub["b"].reindex(bat.index, fill_value=0.0) + 40.0)

    conn_b = g_bat["has_conn"].sum()
    bat["Clean Contact %"] = eb_shrink(g_bat["is_clean_contact"].sum(), conn_b, bf.loc[bf["has_conn"] == 1, "is_clean_contact"].mean(), 60.0)
    bat["False Shot %"] = eb_shrink(g_bat["is_false_shot"].sum(), conn_b, bf.loc[bf["has_conn"] == 1, "is_false_shot"].mean(), 60.0)
    bat["Crease Move %"] = eb_shrink(g_bat["is_crease_disrupt"].sum(), bat["Balls Faced"], bf["is_crease_disrupt"].mean(), 60.0)

    b1_10 = bf[bf["batter_ball_num"] <= 10].groupby("striker_id").agg(b=("is_ball_faced", "sum"), r=("rae_ball", "sum"))
    b11p = bf[bf["batter_ball_num"] >= 11].groupby("striker_id").agg(b=("is_ball_faced", "sum"), r=("rae_ball", "sum"))
    bat["Startup RAE (1-10)"] = 100.0 * eb_shrink(b1_10["r"].reindex(bat.index, fill_value=0.0), b1_10["b"].reindex(bat.index, fill_value=0.0), -0.08, 60.0)
    set_rae = 100.0 * eb_shrink(b11p["r"].reindex(bat.index, fill_value=0.0), b11p["b"].reindex(bat.index, fill_value=0.0), -0.08, 60.0)
    bat["Accel. Slope (11+)"] = set_rae - bat["Startup RAE (1-10)"]

    for cond, col_name in [(bf["pace_or_spin"] == "Pace", "RAE vs Pace"), (bf["pace_or_spin"] == "Spin", "RAE vs Spin"), (bf["is_turn_away"] == 1, "RAE Turn Away")]:
        sub = bf[cond].groupby("striker_id").agg(b=("is_ball_faced", "sum"), r=("rae_ball", "sum"))
        bat[col_name] = 100.0 * eb_shrink(sub["r"].reindex(bat.index, fill_value=0.0), sub["b"].reindex(bat.index, fill_value=0.0), -0.08, 60.0)

    for j, lbl in [(0, "C0 Flat"), (1, "C1 Bal."), (2, "C2 Slow"), (3, "C3 SpinHi")]:
        pw = bf[f"p_c{j}"].values
        w_b = pd.Series(pw, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
        w_r = pd.Series(pw * bf["rae_ball"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
        w_bn = pd.Series(pw * bf["is_bndry"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
        w_cn_d = pd.Series(pw * bf["has_conn"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
        w_cn_n = pd.Series(pw * bf["is_clean_contact"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
        bat[f"{lbl} RAE"] = 100.0 * (w_r + 60.0 * (bat["RAE / 100b"] / 100.0)) / (w_b + 60.0)
        bat[f"C{j} Bndry %"] = (w_bn + 60.0 * bat["Boundary %"]) / (w_b + 60.0)
        bat[f"C{j} Control %"] = (w_cn_n + 60.0 * bat["Clean Contact %"]) / (w_cn_d + 60.0)

    bf["wy_bat"] = bf["press_w"] * bf["y_t_bat"]
    hp80_bat = bf[bf["pressure_P"] >= 0.80].groupby("striker_id").agg(hp80_b=("is_ball_faced", "sum"), hp80_w=("press_w", "sum"), hp80_wy=("wy_bat", "sum"), hp80_y2=("y_t_bat", lambda s: np.sum(s ** 2)), hp80_wpa=("delta_wp", "sum"), hp80_inn=("match_id", "nunique"))
    bat["HP80 Balls"] = hp80_bat["hp80_b"].reindex(bat.index, fill_value=0).astype(int)
    hp80_w = hp80_bat["hp80_w"].reindex(bat.index, fill_value=0.0)
    hp80_m = hp80_bat["hp80_wy"].reindex(bat.index, fill_value=0.0) / np.maximum(hp80_w, 1.0)
    bat_se = np.sqrt(np.maximum(hp80_bat["hp80_y2"].reindex(bat.index, fill_value=0.0) / np.maximum(bat["HP80 Balls"], 1) - hp80_m ** 2, 0.25) / np.maximum(bat["HP80 Balls"], 1))
    bat["Press. Level"] = eb_shrink(hp80_bat["hp80_wy"].reindex(bat.index, fill_value=0.0), hp80_w, -0.05, 55.0) - 0.5 * np.where(bat["HP80 Balls"] >= 10, bat_se, 0.15)
    bat["HP WPA / Inn"] = hp80_bat["hp80_wpa"].reindex(bat.index, fill_value=0.0) / np.maximum(hp80_bat["hp80_inn"].reindex(bat.index, fill_value=1), 1)

    p70_inn = bf[bf["pressure_P"] >= 0.70].groupby(["striker_id", "match_id"]).agg(b=("is_ball_faced", "sum"), ym=("y_t_bat", "mean"), ko_w=("press_w", "mean"), dt=("match_date", "max")).reset_index()
    p70_inn = p70_inn[p70_inn["b"] >= 3].sort_values(["striker_id", "dt"])
    p70_g = p70_inn.groupby("striker_id").agg(n=("ym", "count"), w_tot=("ko_w", "sum"), pos=("ym", lambda s: np.sum(p70_inn.loc[s.index, "ko_w"] * (s > 0))), blow=("ym", lambda s: np.sum(p70_inn.loc[s.index, "ko_w"] * (s < -0.45))))
    pool_cons_bat = ((p70_inn["ym"] > 0).mean() - (p70_inn["ym"] < -0.45).mean()) if len(p70_inn) > 0 else 0.20
    cons_n_b = p70_g["n"].reindex(bat.index, fill_value=0).astype(int)
    bat["Press. Cons."] = eb_shrink((p70_g["pos"] - p70_g["blow"]).reindex(bat.index, fill_value=0.0), p70_g["w_tot"].reindex(bat.index, fill_value=0.0), pool_cons_bat, 25.0)
    bat["Press. Form"] = calc_elo_form(p70_inn[["striker_id", "ym", "ko_w"]]).reindex(bat.index, fill_value=0.0)
    trust_b = cons_n_b / (cons_n_b + 25.0)
    bat["Pressure Final"] = (1.0 - 0.55 * trust_b) * zscore_qual(bat["Press. Level"], q_b_mask) + (0.30 * trust_b) * zscore_qual(bat["Press. Cons."], q_b_mask) + (0.25 * trust_b) * zscore_qual(bat["Press. Form"], q_b_mask)

    ko_bf = bf[bf["knock_out"] == 1].groupby("striker_id").agg(b=("is_ball_faced", "sum"), r=("rae_ball", "sum"))
    bat["KO Balls"] = ko_bf["b"].reindex(bat.index, fill_value=0).astype(int)
    bat["KO RAE/100b"] = 100.0 * eb_shrink(ko_bf["r"].reindex(bat.index, fill_value=0.0), bat["KO Balls"], bat["RAE / 100b"] / 100.0, 40.0)
    bat["MoM Rate"] = bat.index.map(mom_cnt).fillna(0) / np.maximum(bat.index.map(valid_m_played).fillna(1), 1)

    # Leak-free Form Trend: most recent year (cutoff_year) vs prior years (< cutoff_year)
    rec_b = bf[bf["year"] == cutoff_year].groupby("striker_id").agg(b=("eff_w", "sum"), r=("rae_ball", lambda s: np.sum(s * bf.loc[s.index, "eff_w"])))
    old_b = bf[bf["year"] < cutoff_year].groupby("striker_id").agg(b=("eff_w", "sum"), r=("rae_ball", lambda s: np.sum(s * bf.loc[s.index, "eff_w"])))
    bat["Form Trend 25-26"] = 100.0 * eb_shrink(rec_b["r"].reindex(bat.index, fill_value=0.0), rec_b["b"].reindex(bat.index, fill_value=0.0), -0.08, 50.0) - 100.0 * eb_shrink(old_b["r"].reindex(bat.index, fill_value=0.0), old_b["b"].reindex(bat.index, fill_value=0.0), -0.08, 50.0)

    top_tier_b = bf[bf["tier"].isin(["IPL", "T20_WC_FM", "T20I_FM"])].groupby("striker_id")["is_ball_faced"].sum()
    bat["Top-Tier %"] = top_tier_b.reindex(bat.index, fill_value=0) / np.maximum(bat["Balls Faced"], 1)
    bat["XI Trust %"] = (p11_g["played_m"] / np.maximum(p11_g["squad_m"], 1)).reindex(bat.index, fill_value=0.0)
    bat["Med Bat Pos"] = g_bat["batting_order"].median().fillna(5.0)
    bat["Med Entry Ov"] = bf.groupby(["striker_id", "match_id"])["overid"].min().groupby("striker_id").median().reindex(bat.index).fillna(8.0)
    bat["Impact In %"] = (p11_g["imp_in"] / np.maximum(p11_g["played_m"], 1)).reindex(bat.index, fill_value=0.0)
    bat["Impact Off %"] = (p11_g["imp_off"] / np.maximum(p11_g["played_m"], 1)).reindex(bat.index, fill_value=0.0)
    bat["WK %"] = (p11_g["wk_m"] / np.maximum(p11_g["played_m"], 1)).reindex(bat.index, fill_value=0.0)

    pw_sub = bf[bf["is_post_wkt_6"] == 1].groupby("striker_id").agg(b=("is_ball_faced", "sum"), fs=("is_false_shot", "sum"), rot=("clean_runs", lambda s: s.isin([1, 2, 3]).sum()))
    bat["Post-Wkt Comp."] = eb_shrink((pw_sub["rot"] - pw_sub["fs"]).reindex(bat.index, fill_value=0.0), pw_sub["b"].reindex(bat.index, fill_value=0.0), 0.0, 30.0) - (bat["Rotation 1-3 %"] - bat["False Shot %"])
    hi_rrr = bf[bf["rrr_before"] > 10].groupby("striker_id").agg(b=("is_ball_faced", "sum"), att=("is_attacking_stroke", "sum"))
    lo_rrr = bf[bf["rrr_before"] < 8].groupby("striker_id").agg(b=("is_ball_faced", "sum"), att=("is_attacking_stroke", "sum"))
    bat["Gear Shift IQ"] = eb_shrink(hi_rrr["att"].reindex(bat.index, fill_value=0.0), hi_rrr["b"].reindex(bat.index, fill_value=0.0), 0.45, 30.0) - eb_shrink(lo_rrr["att"].reindex(bat.index, fill_value=0.0), lo_rrr["b"].reindex(bat.index, fill_value=0.0), 0.35, 30.0)
    wk_b = bf[bf["is_weak_bowler"] == 1].groupby("striker_id").agg(b=("is_ball_faced", "sum"), att=("is_attacking_stroke", "sum"))
    tg_b = bf[bf["is_tough_bowler"] == 1].groupby("striker_id").agg(b=("is_ball_faced", "sum"), att=("is_attacking_stroke", "sum"))
    bat["Targeting IQ"] = eb_shrink(wk_b["att"].reindex(bat.index, fill_value=0.0), wk_b["b"].reindex(bat.index, fill_value=0.0), 0.42, 40.0) - eb_shrink(tg_b["att"].reindex(bat.index, fill_value=0.0), tg_b["b"].reindex(bat.index, fill_value=0.0), 0.38, 40.0)
    bat["Pitch Adapt IQ"] = bat["C2 Slow RAE"] - bat["C0 Flat RAE"]
    bat["Age (Apr 27)"] = bat.index.map(age_map).fillna(med_age)

    # ================= BOWLERS =================
    lb = bbb[bbb["is_legal_ball"] == 1].copy()
    g_bwl_all = bbb.groupby("bowler_id")
    g_bwl = lb.groupby("bowler_id")
    bwl = pd.DataFrame(index=g_bwl.size().index)
    bwl.index.name = "player_id"
    bwl["Legal Balls"] = g_bwl["is_legal_ball"].sum()
    bwl["Innings"] = g_bwl["match_id"].nunique()
    runs_conc = g_bwl_all["bowler_runs"].sum().reindex(bwl.index, fill_value=0)
    bwl["Wickets"] = g_bwl_all["is_bowler_wkt"].sum().reindex(bwl.index, fill_value=0)
    bwl["Raw Econ"] = 6.0 * runs_conc / np.maximum(bwl["Legal Balls"], 1)

    eff_wb_sum = g_bwl["eff_w"].sum()
    eff_sv_sum = g_bwl.apply(lambda g: np.sum(g["eff_w"] * g["bwl_runs_saved_ball"]))
    bwl["Econ vs Par"] = -6.0 * eb_shrink(eff_sv_sum, eff_wb_sum, -0.10, 100.0)
    bwl["Avg Opp Quality"] = g_bwl["opp_batter_quality"].mean() * 100.0

    bbb["adj_wkt_ball"] = (np.where((bbb["is_bowler_wkt"] == 1) & (bbb["dismissal_type"].isin(ATTACKING_DISMISSALS)), 1.15, np.where(bbb["is_bowler_wkt"] == 1, 0.95, 0.0))) * bbb["press_w"]
    pool_wkt_rate = bbb["is_bowler_wkt"].sum() / max(lb["is_legal_ball"].sum(), 1)
    bwl["Qual-Adj Wkt/24"] = 24.0 * eb_shrink(g_bwl_all["adj_wkt_ball"].sum().reindex(bwl.index, fill_value=0.0), g_bwl["press_w"].sum().reindex(bwl.index, fill_value=0.0), pool_wkt_rate * 0.90, 100.0)

    q_w_mask = bwl["Legal Balls"] >= 120
    avg_w24_q = bwl.loc[q_w_mask, "Qual-Adj Wkt/24"].mean()
    overs_per_inn = np.minimum((bwl["Legal Balls"] / 6.0) / np.maximum(bwl["Innings"], 1), 4.0)
    bwl["Cautious RAR/Match"] = (overs_per_inn / 4.0) * ((-4.0 * bwl["Econ vs Par"]) + 6.5 * (bwl["Qual-Adj Wkt/24"] - avg_w24_q)) - 0.5 * (10.0 / np.sqrt(np.maximum(bwl["Innings"], 1)))

    bwl["Yorker/Full %"] = eb_shrink(lb.groupby("bowler_id").apply(lambda g: g["pm_len"].isin(["YORKER", "FULL"]).sum()), bwl["Legal Balls"], 0.25, 60.0)
    bwl["Good/Hard %"] = eb_shrink(lb.groupby("bowler_id").apply(lambda g: g["pm_len"].isin(["GOOD", "BOL"]).sum()), bwl["Legal Balls"], 0.55, 60.0)
    bwl["Short %"] = eb_shrink(lb.groupby("bowler_id").apply(lambda g: (g["pm_len"] == "SHORT").sum()), bwl["Legal Balls"], 0.15, 60.0)
    tot_del = g_bwl_all.size().reindex(bwl.index, fill_value=1)
    bwl["Bad Ball %"] = eb_shrink(g_bwl_all["is_bad_ball"].sum().reindex(bwl.index, fill_value=0.0), tot_del, bbb["is_bad_ball"].mean(), 60.0)
    bwl["Stumps/Off %"] = eb_shrink(g_bwl["is_stumps_off_line"].sum(), bwl["Legal Balls"], lb["is_stumps_off_line"].mean(), 60.0)
    bwl["Around Wkt %"] = eb_shrink(lb.groupby("bowler_id").apply(lambda g: (g["over_or_around_name"] == "Around").sum()), bwl["Legal Balls"], 0.28, 60.0)
    bwl["Variation %"] = eb_shrink(g_bwl["is_variation_ball"].sum(), bwl["Legal Balls"], lb["is_variation_ball"].mean(), 60.0)

    spd_g = lb[lb["valid_speed"].notna()].groupby("bowler_id")["valid_speed"]
    spd_cnt = spd_g.count().reindex(bwl.index, fill_value=0)
    bwl["Speed Cov %"] = spd_cnt / np.maximum(bwl["Legal Balls"], 1)
    bwl_ps = lb.groupby("bowler_id")["pace_or_spin"].agg(lambda s: s.mode().iloc[0] if len(s) else "Pace")
    pace_med_spd = float(lb.loc[(lb["pace_or_spin"] == "Pace") & lb["valid_speed"].notna(), "valid_speed"].median())
    spin_med_spd = float(lb.loc[(lb["pace_or_spin"] == "Spin") & lb["valid_speed"].notna(), "valid_speed"].median())
    med_spd = spd_g.median().reindex(bwl.index)
    p10_spd = spd_g.quantile(0.10).reindex(bwl.index)
    fallback_spd = np.where(bwl.index.map(bwl_ps) == "Spin", spin_med_spd, pace_med_spd)
    bwl["Med Speed kph"] = np.where(spd_cnt >= 20, med_spd, fallback_spd)
    raw_gap = np.where(spd_cnt >= 20, med_spd - p10_spd, np.nan)
    med_gap = float(np.nanmedian(raw_gap))
    bwl["Pace-Off Gap"] = np.where(np.isnan(raw_gap), med_gap, raw_gap)

    bwl["Dot %"] = eb_shrink(lb.groupby("bowler_id").apply(lambda g: (g["bowler_runs"] == 0).sum()), bwl["Legal Balls"], (lb["bowler_runs"] == 0).mean(), 80.0)
    bwl["Deep Ring %"] = eb_shrink(g_bwl["is_deep_ring"].sum(), bwl["Legal Balls"], lb["is_deep_ring"].mean(), 80.0)
    conn_bwl = g_bwl["has_conn"].sum()
    bwl["False Shot %"] = eb_shrink(g_bwl["is_false_shot"].sum(), conn_bwl, lb.loc[lb["has_conn"] == 1, "is_false_shot"].mean(), 60.0)

    for hand, tag_h in [("LHB", "LHB"), ("RHB", "RHB")]:
        sub = lb[lb["batting_type"] == hand].groupby("bowler_id").agg(b=("is_legal_ball", "sum"), s=("bwl_runs_saved_ball", "sum"), w=("is_bowler_wkt", "sum"))
        bwl[f"Econ vs {tag_h}"] = -6.0 * eb_shrink(sub["s"].reindex(bwl.index, fill_value=0.0), sub["b"].reindex(bwl.index, fill_value=0.0), -0.10, 60.0)
        bwl[f"Wkt/24 {tag_h}"] = 24.0 * eb_shrink(sub["w"].reindex(bwl.index, fill_value=0.0), sub["b"].reindex(bwl.index, fill_value=0.0), pool_wkt_rate, 60.0)

    for ph, tag_p in [("PP", "PP"), ("MID", "Mid"), ("DEATH", "Death")]:
        sub = lb[lb["phase"] == ph].groupby("bowler_id").agg(b=("is_legal_ball", "sum"), s=("bwl_runs_saved_ball", "sum"), w=("is_bowler_wkt", "sum"))
        bwl[f"{tag_p} Econ vs Par"] = -6.0 * eb_shrink(sub["s"].reindex(bwl.index, fill_value=0.0), sub["b"].reindex(bwl.index, fill_value=0.0), -0.10, 60.0)
        bwl[f"{tag_p} Wkt/24"] = 24.0 * eb_shrink(sub["w"].reindex(bwl.index, fill_value=0.0), sub["b"].reindex(bwl.index, fill_value=0.0), pool_wkt_rate, 60.0)

    for j, lbl in [(0, "C0 Flat"), (1, "C1 Bal."), (2, "C2 Slow"), (3, "C3 SpinHi")]:
        pw = lb[f"p_c{j}"].values
        w_b = pd.Series(pw, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
        w_sv = pd.Series(pw * lb["bwl_runs_saved_ball"].values, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
        w_wk = pd.Series(pw * lb["is_bowler_wkt"].values, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
        w_dt = pd.Series(pw * (lb["bowler_runs"] == 0).astype(float).values, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
        bwl[f"{lbl} Econ"] = -6.0 * (w_sv + 60.0 * (-bwl["Econ vs Par"] / 6.0)) / (w_b + 60.0)
        bwl[f"C{j} Wkt/24"] = 24.0 * (w_wk + 60.0 * (bwl["Qual-Adj Wkt/24"] / 24.0)) / (w_b + 60.0)
        bwl[f"C{j} Dot %"] = (w_dt + 60.0 * bwl["Dot %"]) / (w_b + 60.0)

    bbb["wy_bwl"] = bbb["press_w"] * bbb["y_t_bwl"]
    hp80_bwl = bbb[bbb["pressure_P"] >= 0.80].groupby("bowler_id").agg(hp80_b=("is_legal_ball", "sum"), hp80_w=("press_w", "sum"), hp80_wy=("wy_bwl", "sum"), hp80_y2=("y_t_bwl", lambda s: np.sum(s ** 2)), hp80_wpa=("delta_wp", lambda s: -np.sum(s)), hp80_inn=("match_id", "nunique"))
    bwl["HP80 Balls"] = hp80_bwl["hp80_b"].reindex(bwl.index, fill_value=0).astype(int)
    hp80_wb = hp80_bwl["hp80_w"].reindex(bwl.index, fill_value=0.0)
    hp80_mb = hp80_bwl["hp80_wy"].reindex(bwl.index, fill_value=0.0) / np.maximum(hp80_wb, 1.0)
    bwl_se = np.sqrt(np.maximum(hp80_bwl["hp80_y2"].reindex(bwl.index, fill_value=0.0) / np.maximum(bwl["HP80 Balls"], 1) - hp80_mb ** 2, 0.25) / np.maximum(bwl["HP80 Balls"], 1))
    bwl["Press. Level"] = eb_shrink(hp80_bwl["hp80_wy"].reindex(bwl.index, fill_value=0.0), hp80_wb, -0.05, 55.0) - 0.5 * np.where(bwl["HP80 Balls"] >= 10, bwl_se, 0.15)
    bwl["HP WPA / Inn"] = hp80_bwl["hp80_wpa"].reindex(bwl.index, fill_value=0.0) / np.maximum(hp80_bwl["hp80_inn"].reindex(bwl.index, fill_value=1), 1)

    p70_bwl = bbb[bbb["pressure_P"] >= 0.70].groupby(["bowler_id", "match_id"]).agg(b=("is_legal_ball", "sum"), ym=("y_t_bwl", "mean"), ko_w=("press_w", "mean"), dt=("match_date", "max")).reset_index()
    p70_bwl = p70_bwl[p70_bwl["b"] >= 4].sort_values(["bowler_id", "dt"])
    p70_bg = p70_bwl.groupby("bowler_id").agg(n=("ym", "count"), w_tot=("ko_w", "sum"), pos=("ym", lambda s: np.sum(p70_bwl.loc[s.index, "ko_w"] * (s > 0))), blow=("ym", lambda s: np.sum(p70_bwl.loc[s.index, "ko_w"] * (s < -0.45))))
    pool_cons_bwl = ((p70_bwl["ym"] > 0).mean() - (p70_bwl["ym"] < -0.45).mean()) if len(p70_bwl) > 0 else 0.30
    cons_n_w = p70_bg["n"].reindex(bwl.index, fill_value=0).astype(int)
    bwl["Press. Cons."] = eb_shrink((p70_bg["pos"] - p70_bg["blow"]).reindex(bwl.index, fill_value=0.0), p70_bg["w_tot"].reindex(bwl.index, fill_value=0.0), pool_cons_bwl, 25.0)
    bwl["Press. Form"] = calc_elo_form(p70_bwl[["bowler_id", "ym", "ko_w"]]).reindex(bwl.index, fill_value=0.0)
    trust_w = cons_n_w / (cons_n_w + 25.0)
    bwl["Pressure Final"] = (1.0 - 0.55 * trust_w) * zscore_qual(bwl["Press. Level"], q_w_mask) + (0.30 * trust_w) * zscore_qual(bwl["Press. Cons."], q_w_mask) + (0.25 * trust_w) * zscore_qual(bwl["Press. Form"], q_w_mask)

    ko_lb = lb[lb["knock_out"] == 1].groupby("bowler_id").agg(b=("is_legal_ball", "sum"), s=("bwl_runs_saved_ball", "sum"))
    bwl["KO Balls"] = ko_lb["b"].reindex(bwl.index, fill_value=0).astype(int)
    bwl["KO Econ/Par"] = -6.0 * eb_shrink(ko_lb["s"].reindex(bwl.index, fill_value=0.0), bwl["KO Balls"], -bwl["Econ vs Par"] / 6.0, 40.0)
    bwl["MoM Rate"] = bwl.index.map(mom_cnt).fillna(0) / np.maximum(bwl.index.map(valid_m_played).fillna(1), 1)

    rec_bw = lb[lb["year"] == cutoff_year].groupby("bowler_id").agg(b=("eff_w", "sum"), s=("bwl_runs_saved_ball", lambda s: np.sum(s * lb.loc[s.index, "eff_w"])), raw_b=("is_legal_ball", "sum"))
    old_bw = lb[lb["year"] < cutoff_year].groupby("bowler_id").agg(b=("eff_w", "sum"), s=("bwl_runs_saved_ball", lambda s: np.sum(s * lb.loc[s.index, "eff_w"])))
    bwl["Form Trend 25-26"] = 6.0 * eb_shrink(rec_bw["s"].reindex(bwl.index, fill_value=0.0), rec_bw["b"].reindex(bwl.index, fill_value=0.0), -0.10, 50.0) - 6.0 * eb_shrink(old_bw["s"].reindex(bwl.index, fill_value=0.0), old_bw["b"].reindex(bwl.index, fill_value=0.0), -0.10, 50.0)

    top_tier_bw = lb[lb["tier"].isin(["IPL", "T20_WC_FM", "T20I_FM"])].groupby("bowler_id")["is_legal_ball"].sum()
    bwl["Top-Tier %"] = top_tier_bw.reindex(bwl.index, fill_value=0) / np.maximum(bwl["Legal Balls"], 1)
    bwl["XI Trust %"] = (p11_g["played_m"] / np.maximum(p11_g["squad_m"], 1)).reindex(bwl.index, fill_value=0.0)
    bwl["Overs 25-26"] = rec_bw["raw_b"].reindex(bwl.index, fill_value=0.0) / 6.0
    ph_sh = lb.groupby(["bowler_id", "phase"])["is_legal_ball"].sum().unstack(fill_value=0)
    ph_p = ph_sh.div(np.maximum(ph_sh.sum(axis=1), 1), axis=0)
    bwl["Phase Versat."] = np.exp(-(ph_p * np.log(np.maximum(ph_p, 1e-12))).sum(axis=1)).reindex(bwl.index, fill_value=1.0)
    bwl["Impact In %"] = (p11_g["imp_in"] / np.maximum(p11_g["played_m"], 1)).reindex(bwl.index, fill_value=0.0)
    bwl["Impact Off %"] = (p11_g["imp_off"] / np.maximum(p11_g["played_m"], 1)).reindex(bwl.index, fill_value=0.0)

    pb2 = bbb[(bbb["is_post_bndry_2"] == 1) & (bbb["is_legal_ball"] == 1)].groupby("bowler_id").agg(b=("is_legal_ball", "sum"), s=("bwl_runs_saved_ball", "sum"))
    bwl["Bounce-Back"] = 6.0 * eb_shrink(pb2["s"].reindex(bwl.index, fill_value=0.0), pb2["b"].reindex(bwl.index, fill_value=0.0), -0.10, 30.0)
    pb_opp = bbb.groupby("bowler_id")["is_plan_b_opp"].sum().reindex(bwl.index, fill_value=0.0)
    pb_sw = bbb.groupby("bowler_id")["did_plan_b_switch"].sum().reindex(bwl.index, fill_value=0.0)
    bwl["Plan-B Switch %"] = eb_shrink(pb_sw, pb_opp, bbb.loc[bbb["is_plan_b_opp"] == 1, "did_plan_b_switch"].mean(), 30.0)
    bwl["Pitch Adapt IQ"] = bwl["C0 Flat Econ"] - bwl["C2 Slow Econ"]
    bwl["Age (Apr 27)"] = bwl.index.map(age_map).fillna(med_age)

    # Align EXACTLY to families_bat.csv and families_bowl.csv column order!
    fam_bat = pd.read_csv(FAM_DIR / "families_bat.csv")
    fam_bowl = pd.read_csv(FAM_DIR / "families_bowl.csv")
    bat_cols = list(fam_bat["feature"])
    bwl_cols = list(fam_bowl["feature"])

    bat_final = bat.reset_index()[["player_id"] + bat_cols].copy()
    bwl_final = bwl.reset_index()[["player_id"] + bwl_cols].copy()

    bat_path = OUT_DIR / f"features_bat_{tag}.csv"
    bwl_path = OUT_DIR / f"features_bowl_{tag}.csv"
    bat_final.to_csv(bat_path, index=False)
    bwl_final.to_csv(bwl_path, index=False)

    # Step 3 Verification Checks
    for kind, df_out, fam_cols, path in [("bat", bat_final, bat_cols, bat_path), ("bowl", bwl_final, bwl_cols, bwl_path)]:
        uniq_ok = df_out["player_id"].is_unique
        cols_ok = set(fam_cols).issubset(set(df_out.columns)) and (len(df_out.columns) == len(fam_cols) + 1)
        num_vals = df_out[fam_cols].values.astype(float)
        fin_ok = bool(np.all(np.isfinite(num_vals)))
        config.assert_no_leakage(max_date_used, target_season, context=f"build_r2_vectors_cutoff_{tag}")
        date_ok = max_date_used <= cutoff_dt
        print(f"CHECK {path.name}: rows={len(df_out)}, cols={len(df_out.columns)} | unique_id={'PASS' if uniq_ok else 'FAIL'} | fam_cols={'PASS' if cols_ok else 'FAIL'} | max_date={max_date_used.strftime('%Y-%m-%d')} ({'PASS' if date_ok else 'FAIL'}) | all_finite={'PASS' if fin_ok else 'FAIL'}")

    print(f"Completed {tag} in {time.time() - t0:.1f}s.")

if __name__ == "__main__":
    run_for_cutoff(config.AUCTION_CUTOFFS[2025]["cutoff_date"], "2024", 2025)
    run_for_cutoff(config.AUCTION_CUTOFFS[2026]["cutoff_date"], "2025", 2026)
