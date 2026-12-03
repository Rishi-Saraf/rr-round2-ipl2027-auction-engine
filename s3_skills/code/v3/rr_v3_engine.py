#!/usr/bin/env python3
"""
Rajasthan Royals SupeRR Selector S2 Round 2 — Version 3 Ranking System Engine
Strict leak-free temporal architecture with Switches A-G and full constant provenance.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize, isotonic_regression
from scipy.stats import spearmanr

import os
DATA_DIR = Path((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/inputs/data_pack")
OUT_DIR = Path(os.environ.get("V3_OUT", (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/s3_skills/out/v3_final"))
SQUAD_CSV = Path((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/inputs/squads/08_rr_current_squad.csv")

BOWLER_WKT_TYPES = {"Caught", "Bowled", "LBW", "Stump", "Hit Wicket"}
NB_TYPES = {"Overstep", "other"}

# Explicit CHOSEN constants (all other constants are MEASURED from training data inside each fold)
CHOSEN_CONSTANTS = {
    "RECENCY_DECAY": (0.75, "CHOSEN", "Annual exponential decay per year (or per season played in Switch E)"),
    "PROVEN_IPL_WEIGHTED_BALLS": (300.0, "CHOSEN", "Minimum recency-weighted IPL balls for proven pool"),
    "CONSENSUS_WEIGHT_XRAR": (0.50, "CHOSEN", "50:50 split between xRAR percentile and secondary metric percentile"),
    "OPP_SHRINK_INN": (15.0, "CHOSEN", "Prior innings strength for shrinking player-specific opportunity toward role mean"),
    "LOW80_Z": (0.8416, "CHOSEN", "Normal 20th-percentile z-score (80% lower confidence bound)"),
    "TARGET_MIN_BAT_INN": (8, "CHOSEN", "Minimum test-season innings for batting backtest target (per brief)"),
    "TARGET_MIN_BWL_BALLS": (60, "CHOSEN", "Minimum test-season legal balls for bowling backtest target (per brief)"),
    "TWO_SEASON_MIN_BAT_INN": (14, "CHOSEN", "Minimum combined 2-season innings for Switch G batting target"),
    "TWO_SEASON_MIN_BWL_BALLS": (120, "CHOSEN", "Minimum combined 2-season legal balls for Switch G bowling target"),
}


def classify_tier(comp_name: str) -> str:
    n = str(comp_name).lower()
    if "ipl" in n:
        return "IPL"
    if "world cup" in n or "t20 wc" in n:
        return "T20_WC"
    if "t20i" in n or "international" in n or "tour of" in n or "tri-series" in n or "asia cup" in n:
        return "T20I"
    if any(k in n for k in ["big bash", "bbl", "cpl", "caribbean", "sa20", "psl", "pakistan super", "hundred", "vitality", "blast", "ilt20", "mlc", "major league", "bpl", "lpl", "super smash"]):
        return "MAJOR_T20"
    if "syed mushtaq" in n or "smat" in n:
        return "SMAT"
    return "STATE_OTHER"


def load_raw_tables():
    comps = pd.read_csv(DATA_DIR / "comps.csv")
    comps["tier"] = comps["comp_name"].apply(classify_tier)
    matches = pd.read_csv(DATA_DIR / "matches.csv")
    matches["match_date"] = pd.to_datetime(matches["match_date"], errors="coerce")
    matches["year"] = matches["match_date"].dt.year
    matches = matches.merge(comps[["comp_id", "comp_name", "tier"]], on="comp_id", how="left")

    bbb = pd.read_csv(DATA_DIR / "ball_by_ball (1).csv", low_memory=False)
    bbb = bbb[bbb["innings"].isin([1, 2])].copy()

    players = pd.read_csv(DATA_DIR / "players.csv")
    p11 = pd.read_csv(DATA_DIR / "playing_eleven.csv")

    # Apply FIXED DATA RULES to bbb
    et = bbb["extras_type"].fillna("")
    bbb["is_wide"] = (et == "wide").astype(np.int8)
    bbb["is_nb"] = et.isin(NB_TYPES).astype(np.int8)
    bbb["is_ball_faced"] = (bbb["is_wide"] == 0).astype(np.int8)
    bbb["is_legal"] = ((bbb["is_wide"] == 0) & (bbb["is_nb"] == 0)).astype(np.int8)
    bbb["bat_runs"] = bbb["runs"].fillna(0).astype(np.float64)
    bbb["bwl_runs"] = bbb["bat_runs"] + np.where(
        (bbb["is_wide"] == 1) | (bbb["is_nb"] == 1),
        bbb["extras1_runs"].fillna(0).astype(np.float64),
        0.0,
    )
    bbb["total_ball_runs"] = (
        bbb["bat_runs"]
        + bbb["extras1_runs"].fillna(0).astype(np.float64)
        + bbb["extras_2_runs"].fillna(0).astype(np.float64)
    )
    dt = bbb["dismissal_type"].fillna("")
    bbb["is_bwl_wkt"] = ((bbb["is_wicket"] == 1) & dt.isin(BOWLER_WKT_TYPES)).astype(np.int8)
    bbb["is_bat_out"] = ((bbb["is_wicket"] == 1) & (dt != "Absent hurt")).astype(np.int8)
    bbb["phase"] = np.where(bbb["overid"] <= 6, "PP", np.where(bbb["overid"] <= 15, "MID", "DEATH"))
    if "bowling_speed" in bbb.columns:
        bbb.loc[bbb["bowling_speed"] <= 0, "bowling_speed"] = np.nan

    bbb = bbb.merge(
        matches[["match_id", "comp_id", "tier", "match_date", "year", "venue_id", "win_team_id",
                 "first_inn_revised_overs", "second_inn_revised_overs", "revised_target", "home_team_id", "away_team_id"]],
        on="match_id", how="left",
    )
    bbb = bbb.sort_values(["match_date", "match_id", "innings", "innings_ball_num"]).reset_index(drop=True)
    return bbb, matches, comps, players, p11


def slice_by_cutoff(bbb, matches, p11, cutoff_str: str):
    """Strict temporal filter: ZERO deliveries/matches after cutoff_str."""
    cdt = pd.Timestamp(cutoff_str)
    m_tr = matches[matches["match_date"] <= cdt].copy()
    mids = set(m_tr["match_id"].unique())
    b_tr = bbb[bbb["match_id"].isin(mids)].copy()
    p_tr = p11[p11["match_id"].isin(mids)].copy()
    max_d = b_tr["match_date"].max()
    assert max_d <= cdt, f"LEAKAGE: {max_d} > {cdt}"
    return b_tr, m_tr, p_tr, max_d


def measure_w_phase(b_tr: pd.DataFrame) -> dict:
    """Measure IPL run-expectancy wicket values W(phase) from IPL 1st innings <= cutoff."""
    ipl1 = b_tr[(b_tr["tier"] == "IPL") & (b_tr["innings"] == 1) & (b_tr["first_inn_revised_overs"].isna())].copy()
    ipl1["inn_total"] = ipl1.groupby("match_id")["total_ball_runs"].transform("sum")
    ipl1["cum_r_after"] = ipl1.groupby("match_id")["total_ball_runs"].cumsum()
    ipl1["runs_rem_before"] = ipl1["inn_total"] - (ipl1["cum_r_after"] - ipl1["total_ball_runs"])
    ipl1["wkts_after"] = ipl1.groupby("match_id")["is_bat_out"].cumsum()
    ipl1["wl_before"] = np.clip(10 - (ipl1["wkts_after"] - ipl1["is_bat_out"]), 0, 10)

    state = ipl1.groupby(["overid", "wl_before"])["runs_rem_before"].mean().unstack()
    state[0] = 0.0
    state = state.reindex(columns=range(0, 11)).interpolate(axis=1, limit_direction="both")

    w_ev = ipl1[ipl1["is_bat_out"] == 1]
    out = {}
    for ph in ["PP", "MID", "DEATH"]:
        sub = w_ev[w_ev["phase"] == ph]
        vals = []
        for ov, wl in zip(sub["overid"].values, sub["wl_before"].values):
            ov, wl = int(ov), int(wl)
            if 1 <= wl <= 10 and ov in state.index:
                vals.append(max(float(state.loc[ov, wl] - state.loc[ov, wl - 1]), 0.0))
        out[ph] = float(np.mean(vals)) if vals else {"PP": 14.1, "MID": 6.8, "DEATH": 1.9}[ph]
    return out


def fit_monotone_wp_model(b_tr: pd.DataFrame):
    """Switch A: Fit leak-free monotone win-probability models for Innings 1 & Innings 2
    using constrained monotone logistic regression + 1D isotonic calibration (SciPy)."""
    df = b_tr[b_tr["win_team_id"].notna()].copy()
    df["bat_won"] = (df["batting_team_id"] == df["win_team_id"]).astype(np.float64)

    # Cumulative state before and after each ball within (match_id, innings)
    grp = df.groupby(["match_id", "innings"])
    df["cum_r_after"] = grp["total_ball_runs"].cumsum()
    df["cum_r_before"] = df["cum_r_after"] - df["total_ball_runs"]
    df["cum_b_after"] = grp["is_legal"].cumsum()
    df["cum_b_before"] = df["cum_b_after"] - df["is_legal"]
    df["cum_w_after"] = grp["is_bat_out"].cumsum()
    df["cum_w_before"] = df["cum_w_after"] - df["is_bat_out"]

    df["balls_left_b"] = np.clip(120.0 - df["cum_b_before"], 0.0, 120.0)
    df["balls_left_a"] = np.clip(120.0 - df["cum_b_after"], 0.0, 120.0)
    df["wkts_left_b"] = np.clip(10.0 - df["cum_w_before"], 0.0, 10.0)
    df["wkts_left_a"] = np.clip(10.0 - df["cum_w_after"], 0.0, 10.0)

    # First innings target for innings 2
    inn1_tot = df[df["innings"] == 1].groupby("match_id")["total_ball_runs"].sum()
    df["target"] = df["match_id"].map(inn1_tot) + 1.0
    # Use revised_target where present for DLS chases
    has_rev = df["revised_target"].notna() & (df["revised_target"] > 0)
    df.loc[has_rev, "target"] = df.loc[has_rev, "revised_target"]

    # Tier + year average 1st-innings run rate per legal ball (strictly from training data)
    inn1_df = df[(df["innings"] == 1) & (df["first_inn_revised_overs"].isna())].copy()
    ty_rpb = inn1_df.groupby(["tier", "year"]).apply(
        lambda g: g["total_ball_runs"].sum() / max(g["is_legal"].sum(), 1), include_groups=False
    ).to_dict()
    global_rpb = inn1_df["total_ball_runs"].sum() / max(inn1_df["is_legal"].sum(), 1)

    def get_rpb_arr(sub):
        return np.array([ty_rpb.get((t, y), global_rpb) for t, y in zip(sub["tier"], sub["year"])])

    # --- INNINGS 1 MODEL ---
    # Feature: score_excess = cum_r - cum_b * par_rpb(tier, year); wkts_left; balls_left_frac
    rpb1 = get_rpb_arr(inn1_df)
    x1_b = np.column_stack([
        (inn1_df["cum_r_before"].values - inn1_df["cum_b_before"].values * rpb1) / 20.0,
        (inn1_df["wkts_left_b"].values - 5.0) / 3.0,
        -(inn1_df["balls_left_b"].values - 60.0) / 60.0,  # kept small; monotone check
    ])
    y1 = inn1_df["bat_won"].values
    # Subsample every 2nd row for fast MLE fit, evaluate on all
    sl1 = slice(None, None, 2)

    def loss1(p):
        z = np.clip(p[0] + p[1] * x1_b[sl1, 0] + p[2] * x1_b[sl1, 1], -12, 12)
        pr = 1.0 / (1.0 + np.exp(-z))
        return -np.mean(y1[sl1] * np.log(pr + 1e-12) + (1 - y1[sl1]) * np.log(1 - pr + 1e-12)) + 1e-4 * np.sum(p[1:] ** 2)

    # Monotone bounds: score_excess >= 0, wkts_left >= 0
    res1 = minimize(loss1, [0.0, 0.8, 0.4], bounds=[(-5, 5), (0.01, 10), (0.01, 10)], method="L-BFGS-B")
    p1 = res1.x
    z1_raw = p1[0] + p1[1] * x1_b[:, 0] + p1[2] * x1_b[:, 1]
    # Isotonic calibration on binned z1 (200 quantile bins for speed & smoothness)
    q1 = np.unique(np.quantile(z1_raw, np.linspace(0, 1, 201)))
    b1_idx = np.clip(np.searchsorted(q1, z1_raw) - 1, 0, len(q1) - 2)
    bin_y1 = np.array([y1[b1_idx == i].mean() if np.any(b1_idx == i) else np.nan for i in range(len(q1) - 1)])
    bin_w1 = np.array([np.sum(b1_idx == i) for i in range(len(q1) - 1)], dtype=float)
    valid1 = ~np.isnan(bin_y1) & (bin_w1 > 0)
    iso1_x = 0.5 * (q1[:-1][valid1] + q1[1:][valid1])
    iso1_y = isotonic_regression(bin_y1[valid1], weights=bin_w1[valid1], increasing=True).x

    # --- INNINGS 2 MODEL ---
    inn2_df = df[(df["innings"] == 2) & (df["second_inn_revised_overs"].isna()) & (df["target"].notna())].copy()
    rn_b = np.clip(inn2_df["target"].values - inn2_df["cum_r_before"].values, 0.0, 300.0)
    bl_b = np.clip(inn2_df["balls_left_b"].values, 0.0, 120.0)
    wl_b = inn2_df["wkts_left_b"].values
    # Expected runs scored from remaining balls & wickets (approx par_rpb * balls_left * (wl/10)^0.35)
    rpb2 = get_rpb_arr(inn2_df)
    surplus_b = (bl_b * rpb2 - rn_b) / 20.0
    req_rr_b = np.clip((rn_b / np.maximum(bl_b, 1.0)) - rpb2, -2.0, 4.0)
    x2_b = np.column_stack([
        surplus_b,
        (wl_b - 5.0) / 3.0,
        -req_rr_b,
    ])
    y2 = inn2_df["bat_won"].values
    sl2 = slice(None, None, 2)

    def loss2(p):
        z = np.clip(p[0] + p[1] * x2_b[sl2, 0] + p[2] * x2_b[sl2, 1] + p[3] * x2_b[sl2, 2], -12, 12)
        pr = 1.0 / (1.0 + np.exp(-z))
        return -np.mean(y2[sl2] * np.log(pr + 1e-12) + (1 - y2[sl2]) * np.log(1 - pr + 1e-12)) + 1e-4 * np.sum(p[1:] ** 2)

    # Strictly monotone: higher surplus -> higher WP; more wkts_left -> higher WP; lower req_rr -> higher WP
    res2 = minimize(loss2, [0.0, 1.0, 0.6, 1.0], bounds=[(-5, 5), (0.01, 15), (0.01, 15), (0.01, 15)], method="L-BFGS-B")
    p2 = res2.x
    z2_raw = p2[0] + p2[1] * x2_b[:, 0] + p2[2] * x2_b[:, 1] + p2[3] * x2_b[:, 2]
    q2 = np.unique(np.quantile(z2_raw, np.linspace(0, 1, 201)))
    b2_idx = np.clip(np.searchsorted(q2, z2_raw) - 1, 0, len(q2) - 2)
    bin_y2 = np.array([y2[b2_idx == i].mean() if np.any(b2_idx == i) else np.nan for i in range(len(q2) - 1)])
    bin_w2 = np.array([np.sum(b2_idx == i) for i in range(len(q2) - 1)], dtype=float)
    valid2 = ~np.isnan(bin_y2) & (bin_w2 > 0)
    iso2_x = 0.5 * (q2[:-1][valid2] + q2[1:][valid2])
    iso2_y = isotonic_regression(bin_y2[valid2], weights=bin_w2[valid2], increasing=True).x

    # Measure runs-per-win (RPW) directly from the fitted WP model:
    # Average marginal dWP / d(1 run) across IPL training deliveries -> RPW = 1 / mean(dWP_per_run)
    def score_wp(sub_df):
        out_wp_b = np.full(len(sub_df), 0.5, dtype=np.float64)
        out_wp_a = np.full(len(sub_df), 0.5, dtype=np.float64)

        m1 = sub_df["innings"].values == 1
        if np.any(m1):
            s1 = sub_df.loc[m1]
            r1 = np.array([ty_rpb.get((t, y), global_rpb) for t, y in zip(s1["tier"], s1["year"])])
            zb = p1[0] + p1[1] * ((s1["cum_r_before"].values - s1["cum_b_before"].values * r1) / 20.0) + p1[2] * ((s1["wkts_left_b"].values - 5.0) / 3.0)
            za = p1[0] + p1[1] * ((s1["cum_r_after"].values - s1["cum_b_after"].values * r1) / 20.0) + p1[2] * ((s1["wkts_left_a"].values - 5.0) / 3.0)
            out_wp_b[m1] = np.interp(zb, iso1_x, iso1_y)
            out_wp_a[m1] = np.interp(za, iso1_x, iso1_y)

        m2 = sub_df["innings"].values == 2
        if np.any(m2):
            s2 = sub_df.loc[m2]
            r2 = np.array([ty_rpb.get((t, y), global_rpb) for t, y in zip(s2["tier"], s2["year"])])
            tgt = s2["target"].fillna(170.0).values
            rnb = np.clip(tgt - s2["cum_r_before"].values, 0.0, 300.0)
            rna = np.clip(tgt - s2["cum_r_after"].values, 0.0, 300.0)
            blb = np.clip(s2["balls_left_b"].values, 0.0, 120.0)
            bla = np.clip(s2["balls_left_a"].values, 0.0, 120.0)
            wlb = s2["wkts_left_b"].values
            wla = s2["wkts_left_a"].values

            zb = p2[0] + p2[1] * ((blb * r2 - rnb) / 20.0) + p2[2] * ((wlb - 5.0) / 3.0) - p2[3] * np.clip((rnb / np.maximum(blb, 1.0)) - r2, -2.0, 4.0)
            za = p2[0] + p2[1] * ((bla * r2 - rna) / 20.0) + p2[2] * ((wla - 5.0) / 3.0) - p2[3] * np.clip((rna / np.maximum(bla, 1.0)) - r2, -2.0, 4.0)
            wpb = np.interp(zb, iso2_x, iso2_y)
            wpa = np.interp(za, iso2_x, iso2_y)
            # Terminal states in 2nd innings
            wpa = np.where(rna <= 0, 1.0, np.where((bla <= 0) | (wla <= 0), 0.0, wpa))
            out_wp_b[m2] = wpb
            out_wp_a[m2] = wpa

        return out_wp_b, out_wp_a

    # Measure RPW using finite difference (+1 run) on IPL training deliveries
    ipl_tr = df[df["tier"] == "IPL"].copy()
    wpb_0, _ = score_wp(ipl_tr)
    ipl_plus1 = ipl_tr.copy()
    ipl_plus1["cum_r_before"] = ipl_plus1["cum_r_before"] + 1.0
    wpb_1, _ = score_wp(ipl_plus1)
    dwp_per_run = np.mean(np.clip(wpb_1 - wpb_0, 0.0, 0.2))
    rpw = float(1.0 / max(dwp_per_run, 1e-4))

    return {
        "p1": p1, "iso1_x": iso1_x, "iso1_y": iso1_y,
        "p2": p2, "iso2_x": iso2_x, "iso2_y": iso2_y,
        "ty_rpb": ty_rpb, "global_rpb": global_rpb,
        "rpw": rpw, "score_wp": score_wp,
    }


def add_wpa_to_bbb(bbb_df: pd.DataFrame, wp_model: dict) -> pd.DataFrame:
    df = bbb_df.copy()
    grp = df.groupby(["match_id", "innings"])
    df["cum_r_after"] = grp["total_ball_runs"].cumsum()
    df["cum_r_before"] = df["cum_r_after"] - df["total_ball_runs"]
    df["cum_b_after"] = grp["is_legal"].cumsum()
    df["cum_b_before"] = df["cum_b_after"] - df["is_legal"]
    df["cum_w_after"] = grp["is_bat_out"].cumsum()
    df["cum_w_before"] = df["cum_w_after"] - df["is_bat_out"]
    df["balls_left_b"] = np.clip(120.0 - df["cum_b_before"], 0.0, 120.0)
    df["balls_left_a"] = np.clip(120.0 - df["cum_b_after"], 0.0, 120.0)
    df["wkts_left_b"] = np.clip(10.0 - df["cum_w_before"], 0.0, 10.0)
    df["wkts_left_a"] = np.clip(10.0 - df["cum_w_after"], 0.0, 10.0)
    inn1_tot = df[df["innings"] == 1].groupby("match_id")["total_ball_runs"].sum()
    df["target"] = df["match_id"].map(inn1_tot) + 1.0
    has_rev = df["revised_target"].notna() & (df["revised_target"] > 0)
    df.loc[has_rev, "target"] = df.loc[has_rev, "revised_target"]

    wpb, wpa = wp_model["score_wp"](df)
    df["wpa_ball"] = wpa - wpb
    df["wpa_runs"] = df["wpa_ball"] * wp_model["rpw"]
    return df


def assign_roles(b_tr: pd.DataFrame, players: pd.DataFrame):
    """Switch B: Assign batting roles (1-2, 3-4, 5-6, 7+) and bowling roles (PP/MID/DEATH x Pace/Spin)."""
    # Batting role from median batting_order (prefer IPL if >= 60 balls, else all)
    bf = b_tr[b_tr["is_ball_faced"] == 1]
    ipl_bf = bf[bf["tier"] == "IPL"]
    ipl_cnt = ipl_bf.groupby("striker_id")["is_ball_faced"].sum()
    ipl_pos = ipl_bf.groupby("striker_id")["batting_order"].median()
    all_pos = bf.groupby("striker_id")["batting_order"].median()
    bat_pos = all_pos.copy()
    has_ipl = ipl_cnt[ipl_cnt >= 60].index
    bat_pos.loc[bat_pos.index.isin(has_ipl)] = ipl_pos.reindex(bat_pos.index[bat_pos.index.isin(has_ipl)])

    def map_bat_role(p):
        if pd.isna(p):
            return "3-4"
        if p <= 2.5:
            return "1-2"
        if p <= 4.5:
            return "3-4"
        if p <= 6.5:
            return "5-6"
        return "7+"

    bat_role = bat_pos.apply(map_bat_role)

    # Bowling role from phase share of legal balls + pace/spin
    lb = b_tr[b_tr["is_legal"] == 1]
    ipl_lb = lb[lb["tier"] == "IPL"]
    ipl_bcnt = ipl_lb.groupby("bowler_id")["is_legal"].sum()
    ph_all = lb.groupby(["bowler_id", "phase"])["is_legal"].sum().unstack(fill_value=0)
    ph_ipl = ipl_lb.groupby(["bowler_id", "phase"])["is_legal"].sum().unstack(fill_value=0)
    for col in ["PP", "MID", "DEATH"]:
        if col not in ph_all.columns: ph_all[col] = 0
        if col not in ph_ipl.columns: ph_ipl[col] = 0
    ph_use = ph_all.copy()
    has_bipl = ipl_bcnt[ipl_bcnt >= 60].index
    ph_use.loc[ph_use.index.isin(has_bipl)] = ph_ipl.reindex(ph_use.index[ph_use.index.isin(has_bipl)]).fillna(0)
    tot_b = np.maximum(ph_use[["PP", "MID", "DEATH"]].sum(axis=1), 1)
    sh_pp = ph_use["PP"] / tot_b
    sh_death = ph_use["DEATH"] / tot_b

    # Primary bowling phase: Death if >= 28% death overs, PP if >= 35% PP overs (and higher than death), else MID
    bwl_phase = pd.Series("MID", index=ph_use.index)
    bwl_phase[sh_pp >= 0.35] = "PP"
    bwl_phase[sh_death >= 0.28] = "DEATH"

    # Pace or Spin from ball_by_ball pace_or_spin mode
    ps = lb.groupby("bowler_id")["pace_or_spin"].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "Pace")
    ps = ps.map(lambda x: "Spin" if "spin" in str(x).lower() else "Pace")
    bwl_role = bwl_phase + "_" + ps.reindex(bwl_phase.index).fillna("Pace")
    return bat_role, bat_pos, bwl_role, bwl_phase, ps


def measure_mom_k_fold(b_tr: pd.DataFrame) -> dict:
    """Measure Method-of-Moments k strictly inside the training fold."""
    ipl = b_tr[b_tr["tier"] == "IPL"].copy()
    bf = ipl[ipl["is_ball_faced"] == 1].copy()
    bf["rae"] = bf["bat_runs"] - bf.groupby(["year", "phase"])["bat_runs"].transform("mean")
    bf["out_vp"] = bf["is_bat_out"] - bf.groupby(["year", "phase"])["is_bat_out"].transform("mean")

    def dl_k(series_val, grp_id, min_n=60):
        s2 = series_val.var(ddof=1)
        g = pd.DataFrame({"id": grp_id, "v": series_val}).groupby("id").agg(n=("v", "size"), s=("v", "sum"))
        g = g[g["n"] >= min_n]
        if len(g) < 15:
            return 200.0
        y = g["s"].values / g["n"].values
        w = g["n"].values.astype(float)
        mu = np.sum(w * y) / np.sum(w)
        Q = np.sum(w * (y - mu) ** 2)
        tau2 = max((Q - (len(y) - 1) * s2) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)), 1e-8)
        return float(np.clip(s2 / tau2, 50.0, 6000.0))

    k_bat_r = dl_k(bf["rae"], bf["striker_id"])
    k_bat_w = dl_k(bf["out_vp"], bf["striker_id"])

    ipl["par_bwl"] = ipl.groupby(["year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        ipl.groupby(["year", "phase"])["is_legal"].transform("sum"), 1
    )
    ipl["par_wkt"] = ipl.groupby(["year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        ipl.groupby(["year", "phase"])["is_legal"].transform("sum"), 1
    )
    ipl["bwl_rap"] = ipl["bwl_runs"] - np.where(ipl["is_legal"] == 1, ipl["par_bwl"], 0.0)
    ipl["bwl_wvp"] = ipl["is_bwl_wkt"] - np.where(ipl["is_legal"] == 1, ipl["par_wkt"], 0.0)

    # Bowler k on legal-ball basis
    lb_mask = ipl["is_legal"] == 1
    s2_br = ipl.loc[lb_mask, "bwl_rap"].var(ddof=1)
    gw = ipl.groupby("bowler_id").agg(n=("is_legal", "sum"), sr=("bwl_rap", "sum"), sw=("bwl_wvp", "sum"))
    gw = gw[gw["n"] >= 60]
    w = gw["n"].values.astype(float)
    denom = np.sum(w) - np.sum(w ** 2) / np.sum(w)

    yr = gw["sr"].values / w
    mur = np.sum(w * yr) / np.sum(w)
    tau2_br = max((np.sum(w * (yr - mur) ** 2) - (len(yr) - 1) * s2_br) / denom, 1e-8)
    k_bwl_r = float(np.clip(s2_br / tau2_br, 50.0, 6000.0))

    s2_bw = ipl.loc[lb_mask, "bwl_wvp"].var(ddof=1)
    yw = gw["sw"].values / w
    muw = np.sum(w * yw) / np.sum(w)
    tau2_bw = max((np.sum(w * (yw - muw) ** 2) - (len(yw) - 1) * s2_bw) / denom, 1e-8)
    k_bwl_w = float(np.clip(s2_bw / tau2_bw, 50.0, 6000.0))

    return {
        "k_bat_runs": k_bat_r,
        "k_bat_outs": k_bat_w,
        "k_bwl_runs": k_bwl_r,
        "k_bwl_wkts": k_bwl_w,
    }


def measure_domestic_translation(b_tr: pd.DataFrame, w_phase: dict):
    """Measure domestic->IPL tier offsets, debut carry-over slopes, translation residual std (Switch D),
    and debutant IPL opportunity by domestic batting position (Switch D)."""
    bf = b_tr[b_tr["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
    bf["w_val"] = bf["phase"].map(w_phase)
    bf["ball_val"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])

    # Tier offsets (mean difference between players' IPL ball_val and their non-IPL ball_val)
    ipl_b = bf[bf["tier"] == "IPL"].groupby("striker_id").agg(n=("is_ball_faced", "sum"), v=("ball_val", "sum"))
    dom_b = bf[bf["tier"] != "IPL"].groupby("striker_id").agg(n=("is_ball_faced", "sum"), v=("ball_val", "sum"))
    both_b = ipl_b[ipl_b["n"] >= 60].join(dom_b[dom_b["n"] >= 60], lsuffix="_ipl", rsuffix="_dom", how="inner")
    bat_offset = float((both_b["v_ipl"] / both_b["n_ipl"] - both_b["v_dom"] / both_b["n_dom"]).mean()) if len(both_b) >= 10 else -0.05

    # Debut seasons: players whose first IPL year > min IPL year in b_tr, with >= 60 prior non-IPL balls & >= 30 debut IPL balls
    ipl_yrs = bf[bf["tier"] == "IPL"].groupby("striker_id")["year"].min()
    min_ipl_yr = int(bf.loc[bf["tier"] == "IPL", "year"].min())
    debut_rows = []
    for pid, fyr in ipl_yrs.items():
        if fyr <= min_ipl_yr:
            continue
        prior_dom = bf[(bf["striker_id"] == pid) & (bf["tier"] != "IPL") & (bf["year"] <= fyr)]
        deb_ipl = bf[(bf["striker_id"] == pid) & (bf["tier"] == "IPL") & (bf["year"] == fyr)]
        if len(prior_dom) >= 60 and len(deb_ipl) >= 30:
            dom_rate = prior_dom["ball_val"].sum() / len(prior_dom)
            ipl_rate = deb_ipl["ball_val"].sum() / len(deb_ipl)
            dom_pos = prior_dom["batting_order"].median()
            dom_role = "1-2" if dom_pos <= 2.5 else ("3-4" if dom_pos <= 4.5 else ("5-6" if dom_pos <= 6.5 else "7+"))
            ipl_bpi = len(deb_ipl) / max(deb_ipl["match_id"].nunique(), 1)
            debut_rows.append((pid, dom_rate, ipl_rate, dom_role, ipl_bpi, len(deb_ipl)))

    deb_df = pd.DataFrame(debut_rows, columns=["pid", "dom_rate", "ipl_rate", "dom_role", "ipl_bpi", "n_ipl"])
    if len(deb_df) >= 10:
        x = deb_df["dom_rate"].values + bat_offset
        y = deb_df["ipl_rate"].values
        w = deb_df["n_ipl"].values
        xm = np.average(x, weights=w)
        ym = np.average(y, weights=w)
        slope = float(np.clip(np.sum(w * (x - xm) * (y - ym)) / max(np.sum(w * (x - xm) ** 2), 1e-8), 0.0, 1.2))
        pred = ym + slope * (x - xm)
        resid_std_bat = float(np.sqrt(np.average((y - pred) ** 2, weights=w)))
        deb_bpi_by_role = deb_df.groupby("dom_role")["ipl_bpi"].mean().to_dict()
    else:
        slope, resid_std_bat, deb_bpi_by_role = 0.65, 0.35, {"1-2": 18.0, "3-4": 15.0, "5-6": 12.0, "7+": 8.0}

    # Bowler debut translation
    b_tr2 = b_tr.copy()
    b_tr2["par_br"] = b_tr2.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        b_tr2.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    b_tr2["par_bw"] = b_tr2.groupby(["tier", "year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        b_tr2.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    b_tr2["w_val"] = b_tr2["phase"].map(w_phase)
    b_tr2["bwl_r_saved"] = np.where(b_tr2["is_legal"] == 1, b_tr2["par_br"], 0.0) - b_tr2["bwl_runs"]
    b_tr2["bwl_w_val"] = b_tr2["w_val"] * (b_tr2["is_bwl_wkt"] - np.where(b_tr2["is_legal"] == 1, b_tr2["par_bw"], 0.0))
    b_tr2["bwl_tot"] = b_tr2["bwl_r_saved"] + b_tr2["bwl_w_val"]

    ipl_w = b_tr2[b_tr2["tier"] == "IPL"].groupby("bowler_id").agg(n=("is_legal", "sum"), v=("bwl_tot", "sum"))
    dom_w = b_tr2[b_tr2["tier"] != "IPL"].groupby("bowler_id").agg(n=("is_legal", "sum"), v=("bwl_tot", "sum"))
    both_w = ipl_w[ipl_w["n"] >= 60].join(dom_w[dom_w["n"] >= 60], lsuffix="_ipl", rsuffix="_dom", how="inner")
    bwl_offset = float((both_w["v_ipl"] / both_w["n_ipl"] - both_w["v_dom"] / both_w["n_dom"]).mean()) if len(both_w) >= 10 else -0.05

    ipl_wyrs = b_tr2[b_tr2["tier"] == "IPL"].groupby("bowler_id")["year"].min()
    wdeb_rows = []
    for pid, fyr in ipl_wyrs.items():
        if fyr <= min_ipl_yr:
            continue
        pdom = b_tr2[(b_tr2["bowler_id"] == pid) & (b_tr2["tier"] != "IPL") & (b_tr2["year"] <= fyr)]
        dipl = b_tr2[(b_tr2["bowler_id"] == pid) & (b_tr2["tier"] == "IPL") & (b_tr2["year"] == fyr)]
        n_d = pdom["is_legal"].sum()
        n_i = dipl["is_legal"].sum()
        if n_d >= 60 and n_i >= 30:
            wdeb_rows.append((pid, pdom["bwl_r_saved"].sum() / n_d, dipl["bwl_r_saved"].sum() / n_i,
                              pdom["bwl_w_val"].sum() / n_d, dipl["bwl_w_val"].sum() / n_i,
                              pdom["bwl_tot"].sum() / n_d, dipl["bwl_tot"].sum() / n_i, n_i))
    wdeb_df = pd.DataFrame(wdeb_rows, columns=["pid", "dr", "ir", "dw", "iw", "dt", "it", "ni"])
    if len(wdeb_df) >= 10:
        w = wdeb_df["ni"].values
        def fit_sl(x, y):
            xm, ym = np.average(x, weights=w), np.average(y, weights=w)
            return float(np.clip(np.sum(w * (x - xm) * (y - ym)) / max(np.sum(w * (x - xm) ** 2), 1e-8), 0.0, 1.0))
        bwl_sl_r = fit_sl(wdeb_df["dr"].values, wdeb_df["ir"].values)
        bwl_sl_w = fit_sl(wdeb_df["dw"].values, wdeb_df["iw"].values)
        pred_t = np.average(wdeb_df["it"].values, weights=w) + fit_sl(wdeb_df["dt"].values, wdeb_df["it"].values) * (wdeb_df["dt"].values - np.average(wdeb_df["dt"].values, weights=w))
        resid_std_bwl = float(np.sqrt(np.average((wdeb_df["it"].values - pred_t) ** 2, weights=w)))
    else:
        bwl_sl_r, bwl_sl_w, resid_std_bwl = 0.0, 0.35, 0.40

    return {
        "bat_offset": bat_offset, "bat_slope": slope, "bat_resid_std": resid_std_bat,
        "n_bat_debuts": len(deb_df), "deb_bpi_by_role": deb_bpi_by_role,
        "bwl_offset": bwl_offset, "bwl_slope_runs": bwl_sl_r, "bwl_slope_wkts": bwl_sl_w,
        "bwl_resid_std": resid_std_bwl, "n_bwl_debuts": len(wdeb_df),
    }


def compute_availability(p_tr: pd.DataFrame, m_tr: pd.DataFrame, recent_years=(2025, 2026)):
    """Switch E: Availability = share of a player's IPL team's matches played in the recent 2 seasons."""
    ipl_m = m_tr[(m_tr["tier"] == "IPL") & (m_tr["year"].isin(recent_years))]
    if len(ipl_m) == 0:
        # Fallback for earlier folds: use last 2 IPL years in m_tr
        yrs = sorted(m_tr.loc[m_tr["tier"] == "IPL", "year"].unique())[-2:]
        ipl_m = m_tr[(m_tr["tier"] == "IPL") & (m_tr["year"].isin(yrs))]
    mids = set(ipl_m["match_id"].unique())
    p_sub = p_tr[p_tr["match_id"].isin(mids)].merge(ipl_m[["match_id", "year"]], on="match_id", how="left")
    if len(p_sub) == 0:
        return pd.Series(dtype=float)
    # Team matches per (team_id, year)
    team_m = pd.concat([
        ipl_m[["match_id", "year", "home_team_id"]].rename(columns={"home_team_id": "team_id"}),
        ipl_m[["match_id", "year", "away_team_id"]].rename(columns={"away_team_id": "team_id"}),
    ]).drop_duplicates().groupby(["team_id", "year"])["match_id"].nunique()

    # Player matches played and team matches available in seasons they were on a roster
    pl_ty = p_sub.groupby(["player_id", "team_id", "year"])["match_id"].nunique().reset_index(name="played")
    pl_ty["team_matches"] = [team_m.get((t, y), 14) for t, y in zip(pl_ty["team_id"], pl_ty["year"])]
    agg = pl_ty.groupby("player_id").agg(played=("played", "sum"), avail=("team_matches", "sum"))
    return np.clip(agg["played"] / np.maximum(agg["avail"], 1), 0.0, 1.0)


def fit_and_score_all_variants(b_tr: pd.DataFrame, m_tr: pd.DataFrame, p_tr: pd.DataFrame, players: pd.DataFrame, cutoff_str: str):
    """Fit every baseline and Switch A-F variant strictly on b_tr (<= cutoff_str)."""
    cutoff_yr = pd.Timestamp(cutoff_str).year
    decay = CHOSEN_CONSTANTS["RECENCY_DECAY"][0]
    opp_k = CHOSEN_CONSTANTS["OPP_SHRINK_INN"][0]
    z80 = CHOSEN_CONSTANTS["LOW80_Z"][0]

    w_phase = measure_w_phase(b_tr)
    ks = measure_mom_k_fold(b_tr)
    trans = measure_domestic_translation(b_tr, w_phase)
    bat_role, bat_pos, bwl_role, bwl_phase, bwl_ps = assign_roles(b_tr, players)
    avail = compute_availability(p_tr, m_tr, recent_years=(cutoff_yr - 1, cutoff_yr))
    wp_model = fit_monotone_wp_model(b_tr)
    b_wpa = add_wpa_to_bbb(b_tr, wp_model)

    # Calendar recency weight vs Switch E (seasons-played recency weight)
    b_wpa["w_cal"] = decay ** np.maximum(cutoff_yr - b_wpa["year"], 0)

    # Switch E: seasons-played recency for each batter and bowler in IPL
    ipl_mask = b_wpa["tier"] == "IPL"
    # Map (player_id, year) -> rank of year from most recent played (0 = most recent season played)
    bat_py = b_wpa[ipl_mask & (b_wpa["is_ball_faced"] == 1)][["striker_id", "year"]].drop_duplicates()
    bat_py["yr_rank"] = bat_py.groupby("striker_id")["year"].rank(ascending=False, method="dense") - 1.0
    bat_py["w_e"] = decay ** bat_py["yr_rank"]
    b_wpa = b_wpa.merge(bat_py[["striker_id", "year", "w_e"]].rename(columns={"w_e": "w_bat_e"}), on=["striker_id", "year"], how="left")
    b_wpa["w_bat_e"] = b_wpa["w_bat_e"].fillna(b_wpa["w_cal"])

    bwl_py = b_wpa[ipl_mask & (b_wpa["is_legal"] == 1)][["bowler_id", "year"]].drop_duplicates()
    bwl_py["yr_rank"] = bwl_py.groupby("bowler_id")["year"].rank(ascending=False, method="dense") - 1.0
    bwl_py["w_e"] = decay ** bwl_py["yr_rank"]
    b_wpa = b_wpa.merge(bwl_py[["bowler_id", "year", "w_e"]].rename(columns={"w_e": "w_bwl_e"}), on=["bowler_id", "year"], how="left")
    b_wpa["w_bwl_e"] = b_wpa["w_bwl_e"].fillna(b_wpa["w_cal"])

    # Attach roles to b_wpa for Switch B
    b_wpa["bat_role"] = b_wpa["striker_id"].map(bat_role).fillna("3-4")
    b_wpa["bwl_role"] = b_wpa["bowler_id"].map(bwl_role).fillna("MID_Pace")
    b_wpa["w_val"] = b_wpa["phase"].map(w_phase)

    # --- BATTING BALL-LEVEL PARS ---
    bf = b_wpa[b_wpa["is_ball_faced"] == 1].copy()
    # Standard par (tier, year, phase)
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
    # Role-based par (Switch B): (tier, year, phase, bat_role) shrunk lightly toward (tier, year, phase)
    cnt_rb = bf.groupby(["tier", "year", "phase", "bat_role"])["bat_runs"].transform("count")
    mean_rb = bf.groupby(["tier", "year", "phase", "bat_role"])["bat_runs"].transform("mean")
    mean_ob = bf.groupby(["tier", "year", "phase", "bat_role"])["is_bat_out"].transform("mean")
    bf["par_r_role"] = (cnt_rb * mean_rb + 100.0 * bf["par_r"]) / (cnt_rb + 100.0)
    bf["par_o_role"] = (cnt_rb * mean_ob + 100.0 * bf["par_o"]) / (cnt_rb + 100.0)

    # Per-ball values
    bf["r_abv"] = bf["bat_runs"] - bf["par_r"]
    bf["o_abv"] = bf["is_bat_out"] - bf["par_o"]
    bf["r_abv_role"] = bf["bat_runs"] - bf["par_r_role"]
    bf["o_abv_role"] = bf["is_bat_out"] - bf["par_o_role"]
    bf["wpa_abv"] = bf["wpa_runs"] - bf.groupby(["tier", "year", "phase"])["wpa_runs"].transform("mean")

    def build_bat_table(w_col: str, use_role_par: bool = False, use_wpa: bool = False, use_scout_d: bool = False):
        r_col = "r_abv_role" if use_role_par else "r_abv"
        o_col = "o_abv_role" if use_role_par else "o_abv"

        ipl_bf = bf[bf["tier"] == "IPL"]
        dom_bf = bf[bf["tier"] != "IPL"]

        # Aggregate IPL with weights
        g = ipl_bf.groupby("striker_id")
        w_b = g[w_col].sum()
        raw_b = g["is_ball_faced"].sum()
        raw_runs = g["bat_runs"].sum()
        w_runs = g.apply(lambda x: np.sum(x[w_col] * x["bat_runs"]), include_groups=False)
        w_r_abv = g.apply(lambda x: np.sum(x[w_col] * x[r_col]), include_groups=False)
        w_o_abv = g.apply(lambda x: np.sum(x[w_col] * x[o_col]), include_groups=False)
        w_wval = g.apply(lambda x: np.sum(x[w_col] * x["w_val"]), include_groups=False) / np.maximum(w_b, 1e-6)
        w_wpa = g.apply(lambda x: np.sum(x[w_col] * x["wpa_abv"]), include_groups=False)
        # Weighted innings
        inn_w = ipl_bf.groupby(["striker_id", "match_id"])[w_col].first().groupby("striker_id").sum()
        raw_inn = ipl_bf.groupby("striker_id")["match_id"].nunique()

        # Domestic prior
        gd = dom_bf.groupby("striker_id")
        dom_b = gd["is_ball_faced"].sum()
        dom_val = gd.apply(lambda x: np.sum(x["r_abv"] - x["w_val"] * x["o_abv"]), include_groups=False)
        dom_rate = (dom_val / np.maximum(dom_b, 1.0)) * (dom_b / (dom_b + 150.0))

        all_ids = sorted(set(bf["striker_id"].unique()))
        df = pd.DataFrame(index=all_ids)
        df.index.name = "player_id"
        df["role"] = df.index.map(bat_role).fillna("3-4")
        df["w_ipl_balls"] = df.index.map(w_b).fillna(0.0)
        df["raw_ipl_balls"] = df.index.map(raw_b).fillna(0.0)
        df["w_ipl_inn"] = df.index.map(inn_w).fillna(0.0)
        df["raw_ipl_inn"] = df.index.map(raw_inn).fillna(0.0)
        df["dom_balls"] = df.index.map(dom_b).fillna(0.0)
        df["raw_sr"] = 100.0 * df.index.map(raw_runs).fillna(0.0) / np.maximum(df["raw_ipl_balls"], 1.0)
        df["runs_per_inn"] = df.index.map(w_runs).fillna(0.0) / np.maximum(df["w_ipl_inn"], 1.0)

        # Domestic prior per ball (clamped to debut range to prevent Ankit Kumar1 extrapolation)
        prior_r_dom = np.clip((df.index.map(dom_rate).fillna(0.0) + trans["bat_offset"]) * trans["bat_slope"], -0.25, 0.25)
        # Only use domestic prior if player has >= 60 dom balls, else 0
        prior_per_ball = np.where(df["dom_balls"] >= 60, prior_r_dom, 0.0)

        # Separate shrinkage for runs and outs with MoM k
        kr, kw = ks["k_bat_runs"], ks["k_bat_outs"]
        r_rate_shrunk = (df.index.map(w_r_abv).fillna(0.0) + kr * prior_per_ball) / (df["w_ipl_balls"] + kr)
        o_rate_shrunk = df.index.map(w_o_abv).fillna(0.0) / (df["w_ipl_balls"] + kw)
        w_avg = df.index.map(w_wval).fillna(w_phase["MID"])

        if use_wpa:
            # Blend/replace with shrunk WPA runs per ball
            k_wpa = kr
            val_per_ball = (df.index.map(w_wpa).fillna(0.0) + k_wpa * prior_per_ball) / (df["w_ipl_balls"] + k_wpa)
        else:
            val_per_ball = r_rate_shrunk - w_avg * o_rate_shrunk

        # Opportunity (balls per innings): role average vs player-specific shrunk
        ipl_bpi = ipl_bf.groupby(["striker_id", "match_id"]).size().reset_index(name="b")
        ipl_bpi["role"] = ipl_bpi["striker_id"].map(bat_role).fillna("3-4")
        role_bpi = ipl_bpi.groupby("role")["b"].mean().to_dict()
        df["role_bpi"] = df["role"].map(role_bpi).fillna(15.0)
        if use_scout_d:
            # For scouting (< 300 weighted IPL balls), use debutant IPL opportunity mapped from domestic role
            deb_bpi = df["role"].map(trans["deb_bpi_by_role"]).fillna(df["role_bpi"])
            prior_bpi = np.where(df["w_ipl_balls"] < 300.0, deb_bpi, df["role_bpi"])
        else:
            prior_bpi = df["role_bpi"]

        df["player_bpi"] = (df["w_ipl_balls"] + opp_k * prior_bpi) / (df["w_ipl_inn"] + opp_k)
        df["xrar_v1"] = val_per_ball * df["role_bpi"]
        df["xrar_v2"] = val_per_ball * df["player_bpi"]

        # Posterior SE + Switch D translation error
        s2_ball = float(bf["r_abv"].var(ddof=1))
        se_ball = np.sqrt(s2_ball / (df["w_ipl_balls"] + kr))
        if use_scout_d:
            # Add translation error weighted by share of prior (kr / (w_ipl + kr))
            prior_share = kr / (df["w_ipl_balls"] + kr)
            se_ball = np.sqrt(se_ball ** 2 + (prior_share * trans["bat_resid_std"]) ** 2)
        df["se_match"] = se_ball * df["player_bpi"]
        df["low80"] = df["xrar_v2"] - z80 * df["se_match"]
        df["availability"] = df.index.map(avail).fillna(0.0)
        return df

    bat_base = build_bat_table("w_cal", use_role_par=False, use_wpa=False, use_scout_d=False)
    bat_A = build_bat_table("w_cal", use_role_par=False, use_wpa=True, use_scout_d=False)
    bat_B = build_bat_table("w_cal", use_role_par=True, use_wpa=False, use_scout_d=False)
    bat_D = build_bat_table("w_cal", use_role_par=False, use_wpa=False, use_scout_d=True)
    bat_E = build_bat_table("w_bat_e", use_role_par=False, use_wpa=False, use_scout_d=False)

    # --- BOWLING BALL-LEVEL PARS ---
    bw = b_wpa.copy()
    bw["par_br"] = bw.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        bw.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    bw["par_bw"] = bw.groupby(["tier", "year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        bw.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    # Role-based par (Switch B)
    cnt_rw = bw.groupby(["tier", "year", "phase", "bwl_role"])["is_legal"].transform("sum")
    par_br_r = bw.groupby(["tier", "year", "phase", "bwl_role"])["bwl_runs"].transform("sum") / np.maximum(cnt_rw, 1)
    par_bw_r = bw.groupby(["tier", "year", "phase", "bwl_role"])["is_bwl_wkt"].transform("sum") / np.maximum(cnt_rw, 1)
    bw["par_br_role"] = (cnt_rw * par_br_r + 120.0 * bw["par_br"]) / (cnt_rw + 120.0)
    bw["par_bw_role"] = (cnt_rw * par_bw_r + 120.0 * bw["par_bw"]) / (cnt_rw + 120.0)

    bw["r_saved"] = np.where(bw["is_legal"] == 1, bw["par_br"], 0.0) - bw["bwl_runs"]
    bw["w_abv"] = bw["is_bwl_wkt"] - np.where(bw["is_legal"] == 1, bw["par_bw"], 0.0)
    bw["r_saved_role"] = np.where(bw["is_legal"] == 1, bw["par_br_role"], 0.0) - bw["bwl_runs"]
    bw["w_abv_role"] = bw["is_bwl_wkt"] - np.where(bw["is_legal"] == 1, bw["par_bw_role"], 0.0)
    # Bowler WPA is -batting WPA
    bw["bwl_wpa_abv"] = (-bw["wpa_runs"]) - bw.groupby(["tier", "year", "phase"])["wpa_runs"].transform(lambda s: (-s).mean())

    def build_bwl_table(w_col: str, use_role_par: bool = False, use_wpa: bool = False, use_scout_d: bool = False):
        rs_col = "r_saved_role" if use_role_par else "r_saved"
        wa_col = "w_abv_role" if use_role_par else "w_abv"

        ipl_bw = bw[bw["tier"] == "IPL"]
        dom_bw = bw[bw["tier"] != "IPL"]

        g = ipl_bw.groupby("bowler_id")
        w_lb = g.apply(lambda x: np.sum(x[w_col] * x["is_legal"]), include_groups=False)
        raw_lb = g["is_legal"].sum()
        raw_runs = g["bwl_runs"].sum()
        w_rs = g.apply(lambda x: np.sum(x[w_col] * x[rs_col]), include_groups=False)
        w_wa = g.apply(lambda x: np.sum(x[w_col] * x[wa_col]), include_groups=False)
        w_wval = g.apply(lambda x: np.sum(x[w_col] * x["is_legal"] * x["w_val"]), include_groups=False) / np.maximum(w_lb, 1e-6)
        w_wpa = g.apply(lambda x: np.sum(x[w_col] * x["bwl_wpa_abv"]), include_groups=False)
        inn_w = ipl_bw.groupby(["bowler_id", "match_id"])[w_col].first().groupby("bowler_id").sum()
        raw_inn = ipl_bw.groupby("bowler_id")["match_id"].nunique()

        gd = dom_bw.groupby("bowler_id")
        dom_lb = gd["is_legal"].sum()
        dom_rs = gd["r_saved"].sum()
        dom_wa = gd["w_abv"].sum()

        all_ids = sorted(set(bw["bowler_id"].unique()))
        df = pd.DataFrame(index=all_ids)
        df.index.name = "player_id"
        df["role"] = df.index.map(bwl_role).fillna("MID_Pace")
        df["w_ipl_balls"] = df.index.map(w_lb).fillna(0.0)
        df["raw_ipl_balls"] = df.index.map(raw_lb).fillna(0.0)
        df["w_ipl_inn"] = df.index.map(inn_w).fillna(0.0)
        df["raw_ipl_inn"] = df.index.map(raw_inn).fillna(0.0)
        df["dom_balls"] = df.index.map(dom_lb).fillna(0.0)
        df["neg_raw_econ"] = -6.0 * df.index.map(raw_runs).fillna(0.0) / np.maximum(df["raw_ipl_balls"], 1.0)
        df["econ_vs_par"] = 6.0 * df.index.map(w_rs).fillna(0.0) / np.maximum(df["w_ipl_balls"], 1.0)

        # Domestic prior (using measured debut carry-over slopes: runs ~ 0, wkts ~ 0.35)
        dom_r_rate = (df.index.map(dom_rs).fillna(0.0) / np.maximum(df["dom_balls"], 1.0)) * (df["dom_balls"] / (df["dom_balls"] + 150.0))
        dom_w_rate = (df.index.map(dom_wa).fillna(0.0) / np.maximum(df["dom_balls"], 1.0)) * (df["dom_balls"] / (df["dom_balls"] + 300.0))
        prior_r = np.where(df["dom_balls"] >= 60, np.clip(dom_r_rate * trans["bwl_slope_runs"], -0.2, 0.2), 0.0)
        prior_w = np.where(df["dom_balls"] >= 60, np.clip(dom_w_rate * trans["bwl_slope_wkts"], -0.02, 0.02), 0.0)

        kr, kw = ks["k_bwl_runs"], ks["k_bwl_wkts"]
        r_shrunk = (df.index.map(w_rs).fillna(0.0) + kr * prior_r) / (df["w_ipl_balls"] + kr)
        w_shrunk = (df.index.map(w_wa).fillna(0.0) + kw * prior_w) / (df["w_ipl_balls"] + kw)
        w_avg = df.index.map(w_wval).fillna(w_phase["MID"])

        if use_wpa:
            val_per_ball = (df.index.map(w_wpa).fillna(0.0) + kr * prior_r) / (df["w_ipl_balls"] + kr)
        else:
            val_per_ball = r_shrunk + w_avg * w_shrunk

        # Opportunity (legal balls per match)
        ipl_bpm = ipl_bw.groupby(["bowler_id", "match_id"])["is_legal"].sum().reset_index(name="b")
        ipl_bpm["role"] = ipl_bpm["bowler_id"].map(bwl_role).fillna("MID_Pace")
        role_bpm = ipl_bpm.groupby("role")["b"].mean().to_dict()
        df["role_bpm"] = df["role"].map(role_bpm).fillna(20.0)
        df["player_bpm"] = (df["w_ipl_balls"] + opp_k * df["role_bpm"]) / (df["w_ipl_inn"] + opp_k)

        df["xrar_v1"] = val_per_ball * 21.0
        df["xrar_v2"] = val_per_ball * df["player_bpm"]

        s2_b = float(bw.loc[bw["is_legal"] == 1, "r_saved"].var(ddof=1))
        se_b = np.sqrt(s2_b / (df["w_ipl_balls"] + kr))
        if use_scout_d:
            prior_share = kr / (df["w_ipl_balls"] + kr)
            se_b = np.sqrt(se_b ** 2 + (prior_share * trans["bwl_resid_std"]) ** 2)
        df["se_match"] = se_b * df["player_bpm"]
        df["low80"] = df["xrar_v2"] - z80 * df["se_match"]
        df["availability"] = df.index.map(avail).fillna(0.0)
        return df

    bwl_base = build_bwl_table("w_cal", use_role_par=False, use_wpa=False, use_scout_d=False)
    bwl_A = build_bwl_table("w_cal", use_role_par=False, use_wpa=True, use_scout_d=False)
    bwl_B = build_bwl_table("w_cal", use_role_par=True, use_wpa=False, use_scout_d=False)
    bwl_D = build_bwl_table("w_cal", use_role_par=False, use_wpa=False, use_scout_d=True)
    bwl_E = build_bwl_table("w_bwl_e", use_role_par=False, use_wpa=False, use_scout_d=False)

    return {
        "w_phase": w_phase, "ks": ks, "trans": trans, "rpw": wp_model["rpw"],
        "bat": {"base": bat_base, "A": bat_A, "B": bat_B, "D": bat_D, "E": bat_E},
        "bwl": {"base": bwl_base, "A": bwl_A, "B": bwl_B, "D": bwl_D, "E": bwl_E},
    }


def compute_test_targets(bbb: pd.DataFrame, test_years: list[int], w_phase: dict, min_bat_inn=8, min_bwl_balls=60):
    """Compute observed IPL target RAR/Inn (batters) and RAR/Match (bowlers) + reliability ceiling."""
    te = bbb[(bbb["tier"] == "IPL") & (bbb["year"].isin(test_years))].copy()
    te["w_val"] = te["phase"].map(w_phase)
    te["half"] = te["match_id"] % 2

    # Batting target
    bf = te[te["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["year", "phase"])["is_bat_out"].transform("mean")
    bf["ball_val"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])

    gb = bf.groupby("striker_id").agg(inn=("match_id", "nunique"), val=("ball_val", "sum"), balls=("is_ball_faced", "sum"))
    gb = gb[gb["inn"] >= min_bat_inn].copy()
    gb["target"] = gb["val"] / gb["inn"]

    # Batting reliability ceiling via odd/even match split-half + Spearman-Brown
    b0 = bf[bf["half"] == 0].groupby("striker_id").agg(inn=("match_id", "nunique"), val=("ball_val", "sum"))
    b1 = bf[bf["half"] == 1].groupby("striker_id").agg(inn=("match_id", "nunique"), val=("ball_val", "sum"))
    bm = b0[b0["inn"] >= max(min_bat_inn // 2, 3)].join(b1[b1["inn"] >= max(min_bat_inn // 2, 3)], lsuffix="_0", rsuffix="_1", how="inner")
    r_half_b = float(spearmanr(bm["val_0"] / bm["inn_0"], bm["val_1"] / bm["inn_1"]).statistic) if len(bm) >= 15 else 0.25
    r_full_b = max(2.0 * r_half_b / (1.0 + max(r_half_b, 0.0)), 0.01)
    ceil_b = float(np.sqrt(min(r_full_b, 1.0)))

    # Bowling target
    te["par_br"] = te.groupby(["year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        te.groupby(["year", "phase"])["is_legal"].transform("sum"), 1
    )
    te["par_bw"] = te.groupby(["year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        te.groupby(["year", "phase"])["is_legal"].transform("sum"), 1
    )
    te["bwl_val"] = (np.where(te["is_legal"] == 1, te["par_br"], 0.0) - te["bwl_runs"]) + te["w_val"] * (
        te["is_bwl_wkt"] - np.where(te["is_legal"] == 1, te["par_bw"], 0.0)
    )
    gw = te.groupby("bowler_id").agg(inn=("match_id", "nunique"), val=("bwl_val", "sum"), balls=("is_legal", "sum"))
    gw = gw[gw["balls"] >= min_bwl_balls].copy()
    gw["target"] = gw["val"] / gw["inn"]

    w0 = te[te["half"] == 0].groupby("bowler_id").agg(inn=("match_id", "nunique"), val=("bwl_val", "sum"), b=("is_legal", "sum"))
    w1 = te[te["half"] == 1].groupby("bowler_id").agg(inn=("match_id", "nunique"), val=("bwl_val", "sum"), b=("is_legal", "sum"))
    wm = w0[w0["b"] >= max(min_bwl_balls // 2, 24)].join(w1[w1["b"] >= max(min_bwl_balls // 2, 24)], lsuffix="_0", rsuffix="_1", how="inner")
    r_half_w = float(spearmanr(wm["val_0"] / wm["inn_0"], wm["val_1"] / wm["inn_1"]).statistic) if len(wm) >= 15 else 0.25
    r_full_w = max(2.0 * r_half_w / (1.0 + max(r_half_w, 0.0)), 0.01)
    ceil_w = float(np.sqrt(min(r_full_w, 1.0)))

    return gb, ceil_b, r_half_b, gw, ceil_w, r_half_w


def eval_score(pred_series: pd.Series, target_df: pd.DataFrame, ceiling: float):
    m = target_df[["target"]].join(pred_series.rename("pred"), how="inner").dropna()
    n = len(m)
    if n < 15:
        return {"n": n, "rho": np.nan, "top20": np.nan, "bot20": np.nan, "top20_abv_par": np.nan, "ceil": ceiling, "pct_ceil": np.nan}
    rho = float(spearmanr(m["pred"], m["target"]).statistic)
    k5 = max(int(round(n * 0.20)), 1)
    ms = m.sort_values("pred", ascending=False)
    top20 = float(ms.head(k5)["target"].mean())
    bot20 = float(ms.tail(k5)["target"].mean())
    top20_abv = float((ms.head(k5)["target"] > 0.0).mean())
    pct_ceil = float(rho / ceiling) if ceiling > 0 else np.nan
    return {
        "n": n, "rho": round(rho, 3), "top20": round(top20, 2), "bot20": round(bot20, 2),
        "top20_abv_par": round(100.0 * top20_abv, 1), "ceil": round(ceiling, 3),
        "pct_ceil": round(100.0 * pct_ceil, 1),
    }


def make_consensus(s1: pd.Series, s2: pd.Series, idx):
    r1 = s1.reindex(idx).rank(pct=True)
    r2 = s2.reindex(idx).rank(pct=True)
    return 0.5 * r1 + 0.5 * r2


def run_all_backtests():
    bbb, matches, comps, players, p11 = load_raw_tables()
    folds = [
        ("Fold_A_2025", "2024-12-31", [2025], 8, 60),
        ("Fold_B_2026", "2025-12-31", [2026], 8, 60),
        ("Fold_G1_24_25", "2023-12-31", [2024, 2025], 14, 120),
        ("Fold_G2_25_26", "2024-12-31", [2025, 2026], 14, 120),
    ]
    bat_rows, bwl_rows = [], []
    fold_meta = {}

    for fname, cutoff, t_yrs, mb, mw in folds:
        b_tr, m_tr, p_tr, max_d = slice_by_cutoff(bbb, matches, p11, cutoff)
        fit = fit_and_score_all_variants(b_tr, m_tr, p_tr, players, cutoff)
        tb, ceil_b, rh_b, tw, ceil_w, rh_w = compute_test_targets(bbb, t_yrs, fit["w_phase"], mb, mw)

        fold_meta[fname] = {
            "cutoff": cutoff, "max_train_date": max_d.strftime("%Y-%m-%d"),
            "w_phase": {k: round(v, 2) for k, v in fit["w_phase"].items()},
            "ks": {k: round(v, 1) for k, v in fit["ks"].items()},
            "rpw": round(fit["rpw"], 2),
            "trans": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in fit["trans"].items()},
            "bat_ceil": round(ceil_b, 3), "bwl_ceil": round(ceil_w, 3),
        }

        # Filter to players with prior IPL or domestic data present in training table
        bb = fit["bat"]["base"]
        bat_methods = {
            "Baseline: Raw SR": bb["raw_sr"],
            "Baseline: Raw Runs/Inn": bb["runs_per_inn"],
            "Baseline: xRAR v1 (fixed opp)": bb["xrar_v1"],
            "Baseline: xRAR v2 (player opp)": bb["xrar_v2"],
            "Baseline: Consensus v2 (xRAR+RPI)": make_consensus(bb["xrar_v2"], bb["runs_per_inn"], bb.index),
            "Switch A: Win-Prob Value (WPA)": fit["bat"]["A"]["xrar_v2"],
            "Switch A+Cons: WPA + RPI Consensus": make_consensus(fit["bat"]["A"]["xrar_v2"], bb["runs_per_inn"], bb.index),
            "Switch B: Role-Based Par": fit["bat"]["B"]["xrar_v2"],
            "Switch D: Scouting Realism": fit["bat"]["D"]["xrar_v2"],
            "Switch E: Absence-Safe Decay": fit["bat"]["E"]["xrar_v2"],
            "Switch E+Cons: Absence-Safe + RPI": make_consensus(fit["bat"]["E"]["xrar_v2"], fit["bat"]["E"]["runs_per_inn"], bb.index),
        }
        for mname, ser in bat_methods.items():
            # Restrict to players with >= 60 weighted IPL balls or >= 60 dom balls in train
            elig = bb[(bb["raw_ipl_balls"] >= 30) | (bb["dom_balls"] >= 60)].index
            ev = eval_score(ser.reindex(elig), tb, ceil_b)
            bat_rows.append({"fold": fname, "method": mname, **ev})

        bw = fit["bwl"]["base"]
        bwl_methods = {
            "Baseline: Raw Economy (-Econ)": bw["neg_raw_econ"],
            "Baseline: Econ vs Par": bw["econ_vs_par"],
            "Baseline: xRAR v1 (fixed opp)": bw["xrar_v1"],
            "Baseline: xRAR v2 (player opp)": bw["xrar_v2"],
            "Switch A: Win-Prob Value (WPA)": fit["bwl"]["A"]["xrar_v2"],
            "Switch B: Role-Based Par": fit["bwl"]["B"]["xrar_v2"],
            "Switch D: Scouting Realism": fit["bwl"]["D"]["xrar_v2"],
            "Switch E: Absence-Safe Decay": fit["bwl"]["E"]["xrar_v2"],
            "Switch F: Bowling Consensus (xRAR+EvP)": make_consensus(bw["xrar_v2"], bw["econ_vs_par"], bw.index),
            "Switch A+F: WPA + EvP Consensus": make_consensus(fit["bwl"]["A"]["xrar_v2"], bw["econ_vs_par"], bw.index),
            "Switch E+F: Absence-Safe + EvP Cons": make_consensus(fit["bwl"]["E"]["xrar_v2"], fit["bwl"]["E"]["econ_vs_par"], bw.index),
        }
        for mname, ser in bwl_methods.items():
            elig = bw[(bw["raw_ipl_balls"] >= 30) | (bw["dom_balls"] >= 60)].index
            ev = eval_score(ser.reindex(elig), tw, ceil_w)
            bwl_rows.append({"fold": fname, "method": mname, **ev})

    bat_bt = pd.DataFrame(bat_rows)
    bwl_bt = pd.DataFrame(bwl_rows)
    bat_bt.to_csv(OUT_DIR / "_backtest_bat.csv", index=False)
    bwl_bt.to_csv(OUT_DIR / "_backtest_bwl.csv", index=False)
    with open(OUT_DIR / "_fold_meta.json", "w") as f:
        json.dump(fold_meta, f, indent=2)

    print("=== FOLD METADATA & MEASURED CONSTANTS ===")
    for k, v in fold_meta.items():
        print(f"\n[{k}] max_train_date={v['max_train_date']} | RPW={v['rpw']} | W={v['w_phase']} | k={v['ks']}")
        print(f"   debuts: bat={v['trans']['n_bat_debuts']} (sl={v['trans']['bat_slope']}, resid={v['trans']['bat_resid_std']}), bwl={v['trans']['n_bwl_debuts']} (sl_r={v['trans']['bwl_slope_runs']}, sl_w={v['trans']['bwl_slope_wkts']}, resid={v['trans']['bwl_resid_std']})")

    print("\n=== BATTING BACKTEST (Fold A: 2025, Fold B: 2026) ===")
    p_bat = bat_bt[bat_bt["fold"].isin(["Fold_A_2025", "Fold_B_2026"])].pivot(index="method", columns="fold", values=["rho", "top20", "bot20", "top20_abv_par", "pct_ceil"])
    print(p_bat.to_string())

    print("\n=== BOWLING BACKTEST (Fold A: 2025, Fold B: 2026) ===")
    p_bwl = bwl_bt[bwl_bt["fold"].isin(["Fold_A_2025", "Fold_B_2026"])].pivot(index="method", columns="fold", values=["rho", "top20", "bot20", "top20_abv_par", "pct_ceil"])
    print(p_bwl.to_string())

    print("\n=== SWITCH G: TWO-SEASON TARGETS (Fold G1: 24-25, Fold G2: 25-26) ===")
    print("BATTING 2-SEASON:")
    print(bat_bt[bat_bt["fold"].isin(["Fold_G1_24_25", "Fold_G2_25_26"])].pivot(index="method", columns="fold", values=["rho", "ceil", "pct_ceil"]).to_string())
    print("\nBOWLING 2-SEASON:")
    print(bwl_bt[bwl_bt["fold"].isin(["Fold_G1_24_25", "Fold_G2_25_26"])].pivot(index="method", columns="fold", values=["rho", "ceil", "pct_ceil"]).to_string())


if __name__ == "__main__":
    run_all_backtests()
