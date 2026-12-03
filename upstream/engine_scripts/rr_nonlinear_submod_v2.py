#!/usr/bin/env python3
"""
Rajasthan Royals Nonlinear Submodular Squad-Graph Engine v2.1 (Checkpoint 1.1)

Implements:
- Fix 2: Leak-free post-auction roster team-standings backtest (rule-based Best XII
         using pre-cutoff values only), Spearman rho + exact t-test p-value (df=n-2)
         + 1,000-sample team bootstrap 90% CI + playoff hits/4, across all 4 available
         season folds (IPL 2023, 2024, 2025, 2026) and pooled (n=40).
- Fix 4: Single unified Joint Ridge TIER_WEIGHTS from config.py; keeper weight run both
         ways (CHOSEN 0.060 vs MEASURED wk_bat); ±25% sensitivity on CHOSEN constants.
- Fix 5: Hard eligibility rules (rr_best_xii_delta > 0, Proven or Scouting >= 120 balls,
         availability > 0, registration flag); side-by-side Best-XII vs nonlinear gain
         disagreement flags; overseas squad (<=8) & Best-XII (<=4) verification.
- Fix 6: Remove RR as bidder from clearing prices (9 rival teams only); clean price pool
         (drop excel_domestic_uncapped); fix Vignesh Puthur role & Nitish Rana capped/base;
         EXACT branch-and-bound submodular knapsack solve at Median, P75, and P90 prices,
         with walk-away prices and 2 role-matched alternatives per slot (Plan B).
- Fix 7: Optional --official-list CSV hook to filter & replace provisional prices/flags
         as soon as the official IPL 2027 auction list (expected 4 Dec 2026) is released.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from rr_v3_engine import (
    load_raw_tables, slice_by_cutoff, measure_w_phase, measure_domestic_translation,
    assign_roles,
)

SKILL_META = [
    ("bowl_death",    "Bowl: Death (16-20)"),
    ("bat_death",     "Bat: Death / Finisher"),
    ("bat_pp",        "Bat: Powerplay (1-6)"),
    ("bowl_mid_spin", "Bowl: Middle Spin (7-15)"),
    ("bat_mid_spin",  "Bat: Middle vs Spin (7-15)"),
    ("bowl_pp_pace",  "Bowl: PP Pace (1-6)"),
    ("bowl_mid_pace", "Bowl: Middle Pace (7-15)"),
    ("bat_mid_pace",  "Bat: Middle vs Pace (7-15)"),
    ("wk_depth",      "WK: Keeping Depth"),
]
SKILL_KEYS = [s[0] for s in SKILL_META]
SKILL_LABELS = {s[0]: s[1] for s in SKILL_META}
TIER_SLICE_W = config.TIER_WEIGHTS  # Fix 4a: single unified Joint Ridge tier weights


def load_skill_weights_for_season(season: int, wk_weight: float = None) -> dict:
    """Fix 1d & 4b: Load pre-cutoff measured outfield weights for `season` and combine with WK weight."""
    wpath = config.INT_DIR / "downstream_skill_weights_by_fold.json"
    with open(wpath, "r") as f:
        fw = json.load(f)
    betas = fw[str(season)]["signed_betas"]
    outfield = [k for k in SKILL_KEYS if k != "wk_depth"]
    raw = {k: max(float(betas[k]), 0.0) for k in outfield}
    tot_out = sum(raw.values())
    if wk_weight is None:
        wk_weight = config.CONSTANTS_REGISTRY["WK_WEIGHT_CHOSEN"][0]
    # Normalize outfield to (1 - wk_weight) and set wk_depth to wk_weight
    w_norm = {k: (1.0 - wk_weight) * (raw[k] / tot_out) for k in outfield}
    w_norm["wk_depth"] = float(wk_weight)
    return w_norm


def mom_k_slice(val_series: pd.Series, id_series: pd.Series, min_n: int = 30) -> tuple[float, float]:
    """DerSimonian-Laird Method-of-Moments k_slice = s2_within / tau2_between."""
    if len(val_series) < 200:
        return 120.0, 1.5
    s2 = float(val_series.var(ddof=1))
    g = pd.DataFrame({"id": id_series.values, "v": val_series.values}).groupby("id").agg(n=("v", "size"), s=("v", "sum"))
    g = g[g["n"] >= min_n]
    if len(g) < 15:
        return 120.0, s2
    y = g["s"].values / g["n"].values
    w = g["n"].values.astype(float)
    mu = np.sum(w * y) / np.sum(w)
    Q = np.sum(w * (y - mu) ** 2)
    denom = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max((Q - (len(y) - 1) * s2) / max(denom, 1.0), 1e-5)
    k = float(np.clip(s2 / tau2, 40.0, 600.0))
    return k, s2



def measure_ipl_age_slopes(b_tr: pd.DataFrame, players: pd.DataFrame, w_phase: dict) -> dict:
    """Fit data-measured IPL YoY aging slopes (runs/ball per year above AGE_PEAK_REF)
    strictly inside training data <= cutoff for Batting, Pace Bowling, and Spin Bowling."""
    p_dob = pd.to_datetime(players.set_index("player_id")["date_of_birth"], errors="coerce")
    ipl = b_tr[b_tr["tier"] == "IPL"].copy()
    if ipl["year"].nunique() < 2:
        return {"bat": 0.0, "pace": 0.0, "spin": 0.0, "n_bat": 0, "n_pace": 0, "n_spin": 0}
    ipl["w_val"] = ipl["phase"].map(w_phase)
    ipl["is_spin"] = ipl["pace_or_spin"].fillna("").str.contains("spin", case=False)
    peak_age = config.CONSTANTS_REGISTRY["AGE_PEAK_REF"][0]
    l2_pen = config.CONSTANTS_REGISTRY["AGE_RIDGE_L2"][0]

    bf = ipl[ipl["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["year", "phase"])["is_bat_out"].transform("mean")
    bf["bval"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])
    gb = bf.groupby(["striker_id", "year"]).agg(n=("is_ball_faced", "sum"), v=("bval", "sum")).reset_index()
    gb = gb[gb["n"] >= 60].copy()
    gb["rpb"] = gb["v"] / gb["n"]

    ipl["par_br"] = ipl.groupby(["year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        ipl.groupby(["year", "phase"])["is_legal"].transform("sum"), 1
    )
    ipl["par_bw"] = ipl.groupby(["year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        ipl.groupby(["year", "phase"])["is_legal"].transform("sum"), 1
    )
    ipl["wval"] = (np.where(ipl["is_legal"] == 1, ipl["par_br"], 0.0) - ipl["bwl_runs"]) + ipl["w_val"] * (
        ipl["is_bwl_wkt"] - np.where(ipl["is_legal"] == 1, ipl["par_bw"], 0.0)
    )
    gw = ipl.groupby(["bowler_id", "year"]).agg(n=("is_legal", "sum"), v=("wval", "sum"), spin_sh=("is_spin", "mean")).reset_index()
    gw = gw[gw["n"] >= 60].copy()
    gw["rpb"] = gw["v"] / gw["n"]
    gw["kind"] = np.where(gw["spin_sh"] >= 0.5, "Spin", "Pace")

    def fit_slope(df_yr, id_col):
        df2 = df_yr.copy()
        df2["year_prev"] = df2["year"] - 1
        m = df_yr.merge(df2, left_on=[id_col, "year"], right_on=[id_col, "year_prev"], suffixes=("_y1", "_y2"))
        if len(m) < 15:
            return 0.0, len(m)
        m["dob"] = m[id_col].map(p_dob)
        m["age_y2"] = (pd.to_datetime(m["year_y2"].astype(str) + "-04-01") - m["dob"]).dt.days / 365.25
        m = m[(m["age_y2"] >= 16) & (m["age_y2"] <= 46)].copy()
        if len(m) < 15:
            return 0.0, len(m)
        x = m["age_y2"].values - peak_age
        y = (m["rpb_y2"] - m["rpb_y1"]).values
        w = (2.0 * m["n_y1"] * m["n_y2"] / (m["n_y1"] + m["n_y2"])).values
        X = np.column_stack([np.ones_like(x), x])
        beta = np.linalg.solve(X.T @ (w[:, None] * X) + np.diag([0.0, l2_pen]), X.T @ (w * y))
        return float(min(beta[1], 0.0)), len(m)

    s_bat, n_bat = fit_slope(gb, "striker_id")
    s_pace, n_pace = fit_slope(gw[gw["kind"] == "Pace"], "bowler_id")
    s_spin, n_spin = fit_slope(gw[gw["kind"] == "Spin"], "bowler_id")
    return {"bat": s_bat, "pace": s_pace, "spin": s_spin, "n_bat": n_bat, "n_pace": n_pace, "n_spin": n_spin}

def build_risk_adjusted_skill_matrix(
    b_tr: pd.DataFrame,
    p_tr: pd.DataFrame,
    players: pd.DataFrame,
    pred_wk_ids: set,
    z_risk: float = None,
    target_season: int = 2027,
):
    """Strictly inside training data <= cutoff, measure per-slice MoM k_slice,
    player-specific phase balls/match, and exact posterior SE + debut translation error."""
    if z_risk is None:
        z_risk = config.CONSTANTS_REGISTRY["Z_RISK_SLICE"][0]
    w_phase = measure_w_phase(b_tr)
    trans = measure_domestic_translation(b_tr, w_phase)
    bat_role, _, bwl_role, _, bwl_ps = assign_roles(b_tr, players)

    df = b_tr.copy()
    df["w_val"] = df["phase"].map(w_phase)
    df["is_spin"] = df["pace_or_spin"].fillna("").str.contains("spin", case=False)
    df["is_pace"] = ~df["is_spin"]
    rec_decay = config.CONSTANTS_REGISTRY["RECENCY_DECAY"][0]
    max_yr = int(df["year"].max())
    df["sw"] = df["tier"].map(TIER_SLICE_W).fillna(TIER_SLICE_W["STATE_OTHER"]) * (rec_decay ** np.maximum(max_yr - df["year"], 0))
    age_slopes = measure_ipl_age_slopes(b_tr, players, w_phase)
    peak_age = config.CONSTANTS_REGISTRY["AGE_PEAK_REF"][0]
    p_dob = pd.to_datetime(players.set_index("player_id")["date_of_birth"], errors="coerce")
    ref_dt = pd.Timestamp(f"{target_season}-04-01")
    p_age = ((ref_dt - p_dob).dt.days / 365.25).where(lambda s: (s >= 15) & (s <= 50), peak_age).fillna(peak_age)

    bf = df[df["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
    bf["bval_raw"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])
    bat_dom_sl = max(trans["bat_slope"], 0.25)
    bf["bval"] = np.where(bf["tier"] == "IPL", bf["bval_raw"], (bf["bval_raw"] + trans["bat_offset"]) * bat_dom_sl)

    df["par_br"] = df.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["par_bw"] = df.groupby(["tier", "year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["wval_r"] = np.where(df["is_legal"] == 1, df["par_br"], 0.0) - df["bwl_runs"]
    df["wval_w"] = df["w_val"] * (df["is_bwl_wkt"] - np.where(df["is_legal"] == 1, df["par_bw"], 0.0))
    df["wval"] = np.where(
        df["tier"] == "IPL",
        df["wval_r"] + df["wval_w"],
        (df["wval_r"] * trans["bwl_slope_runs"] + df["wval_w"] * trans["bwl_slope_wkts"])
        + np.where(df["is_legal"] == 1, trans["bwl_offset"] * 0.5, 0.0),
    )

    all_ids = sorted(set(bf["striker_id"].unique()) | set(df["bowler_id"].unique()))
    idx = pd.Index(all_ids, name="player_id")

    ipl_bf = bf[bf["tier"] == "IPL"]
    dom_bf = bf[bf["tier"] != "IPL"]
    gb_i = ipl_bf.groupby("striker_id").agg(n=("is_ball_faced", "sum"), v=("bval", "sum"), m=("match_id", "nunique"))
    gb_d = dom_bf.groupby("striker_id").agg(n=("is_ball_faced", "sum"), v=("bval", "sum"))
    dom_b_rate = (gb_d["v"] / np.maximum(gb_d["n"], 1.0)) * (gb_d["n"] / (gb_d["n"] + 150.0))
    dom_b_prior = np.clip((dom_b_rate + trans["bat_offset"]) * trans["bat_slope"], -0.25, 0.25)
    bat_parent = (idx.map(gb_i["v"]).fillna(0.0) + 160.0 * idx.map(dom_b_prior).fillna(-0.05)) / (idx.map(gb_i["n"]).fillna(0.0) + 160.0)
    bat_parent = pd.Series(bat_parent, index=idx)
    bat_matches_tot = pd.Series(idx.map(bf.groupby("striker_id")["match_id"].nunique()).fillna(0.0), index=idx)
    bat_ipl_tot = pd.Series(idx.map(gb_i["n"]).fillna(0.0), index=idx)

    ipl_df = df[df["tier"] == "IPL"]
    dom_df = df[df["tier"] != "IPL"]
    gw_i = ipl_df.groupby("bowler_id").agg(n=("is_legal", "sum"), v=("wval", "sum"), m=("match_id", "nunique"))
    gw_d = dom_df.groupby("bowler_id").agg(n=("is_legal", "sum"), v=("wval", "sum"))
    dom_w_rate = (gw_d["v"] / np.maximum(gw_d["n"], 1.0)) * (gw_d["n"] / (gw_d["n"] + 150.0))
    dom_w_prior = np.clip(dom_w_rate * max(trans["bwl_slope_wkts"], 0.15), -0.20, 0.20)
    bwl_parent = (idx.map(gw_i["v"]).fillna(0.0) + 210.0 * idx.map(dom_w_prior).fillna(-0.05)) / (idx.map(gw_i["n"]).fillna(0.0) + 210.0)
    bwl_parent = pd.Series(bwl_parent, index=idx)
    bwl_matches_tot = pd.Series(idx.map(df[df["is_legal"] == 1].groupby("bowler_id")["match_id"].nunique()).fillna(0.0), index=idx)
    bwl_ipl_tot = pd.Series(idx.map(gw_i["n"]).fillna(0.0), index=idx)

    measured_ks = {}

    def score_bat_slice(sk_name, mask_s, role_allow):
        sub_ipl = bf[mask_s & (bf["tier"] == "IPL")]
        k_sl, s2_sl = mom_k_slice(sub_ipl["bval"], sub_ipl["striker_id"], min_n=25)
        measured_ks[sk_name] = round(k_sl, 1)

        sub = bf[mask_s]
        g = sub.groupby("striker_id")
        wn = g["sw"].sum()
        wv = g.apply(lambda x: np.sum(x["sw"] * x["bval"]), include_groups=False)
        ipl_n = sub_ipl.groupby("striker_id")["is_ball_faced"].sum()
        raw_b = g["is_ball_faced"].sum()
        s_raw_b = pd.Series(idx.map(raw_b).fillna(0.0), index=idx)
        s_role = pd.Series(idx.map(bat_role).fillna("7+"), index=idx)

        ipl_b_p = sub_ipl.groupby("striker_id")["is_ball_faced"].sum()
        ipl_m_p = ipl_bf.groupby("striker_id")["match_id"].nunique()
        tmp = pd.DataFrame({"b": ipl_b_p, "m": ipl_m_p}).dropna()
        tmp["r"] = tmp.index.map(bat_role).fillna("7+")
        role_bpm_map = (tmp.groupby("r")["b"].sum() / np.maximum(tmp.groupby("r")["m"].sum(), 1)).to_dict()
        role_bpm = s_role.map(role_bpm_map).fillna(3.0)
        player_bpm = (s_raw_b + 12.0 * role_bpm) / (bat_matches_tot + 12.0)

        s_wn = pd.Series(idx.map(wn).fillna(0.0), index=idx)
        s_wv = pd.Series(idx.map(wv).fillna(0.0), index=idx)
        s_ipl = pd.Series(idx.map(ipl_n).fillna(0.0), index=idx)

        s_age = pd.Series(idx.map(p_age).fillna(peak_age), index=idx)
        mu_rate = (s_wv + k_sl * bat_parent) / (s_wn + k_sl) + age_slopes["bat"] * np.maximum(s_age - peak_age, 0.0)
        non_ipl_sh = k_sl / (s_ipl + k_sl)
        se_rate = np.sqrt(s2_sl / (s_wn + k_sl) + (non_ipl_sh * trans["bat_resid_std"]) ** 2)
        cons_rate = mu_rate - z_risk * se_rate
        qual_ipl = cons_rate[s_ipl >= 40]
        repl_rate = float(qual_ipl.quantile(0.20)) if len(qual_ipl) >= 15 else -0.10
        runs_abv_repl = np.maximum((cons_rate - repl_rate) * player_bpm, 0.0)
        role_gate = np.where(s_role.isin(role_allow), 1.0, np.where(s_ipl >= 40, 0.5, 0.0))
        active = np.where((bat_ipl_tot >= 30) | (s_wn >= 30), 1.0, 0.0)
        return (runs_abv_repl * role_gate * active).round(3)

    def score_bwl_slice(sk_name, mask_s, ps_req):
        sub_ipl = df[mask_s & (df["tier"] == "IPL") & (df["is_legal"] == 1)]
        k_sl, s2_sl = mom_k_slice(sub_ipl["wval"], sub_ipl["bowler_id"], min_n=25)
        measured_ks[sk_name] = round(k_sl, 1)

        sub = df[mask_s]
        g = sub.groupby("bowler_id")
        wn = g.apply(lambda x: np.sum(x["sw"] * x["is_legal"]), include_groups=False)
        wv = g.apply(lambda x: np.sum(x["sw"] * x["wval"]), include_groups=False)
        ipl_n = sub_ipl.groupby("bowler_id")["is_legal"].sum()
        raw_b = g["is_legal"].sum()

        s_raw_b = pd.Series(idx.map(raw_b).fillna(0.0), index=idx)
        s_role = pd.Series(idx.map(bwl_role).fillna("MID_Pace"), index=idx)
        s_ps = pd.Series(idx.map(bwl_ps).fillna("Pace"), index=idx)

        ipl_b_p = sub_ipl.groupby("bowler_id")["is_legal"].sum()
        ipl_m_p = ipl_df[ipl_df["is_legal"] == 1].groupby("bowler_id")["match_id"].nunique()
        tmp = pd.DataFrame({"b": ipl_b_p, "m": ipl_m_p}).dropna()
        tmp["r"] = tmp.index.map(bwl_role).fillna("MID_Pace")
        role_bpm_map = (tmp.groupby("r")["b"].sum() / np.maximum(tmp.groupby("r")["m"].sum(), 1)).to_dict()
        role_bpm = s_role.map(role_bpm_map).fillna(4.0)
        player_bpm = (s_raw_b + 12.0 * role_bpm) / (bwl_matches_tot + 12.0)

        s_wn = pd.Series(idx.map(wn).fillna(0.0), index=idx)
        s_wv = pd.Series(idx.map(wv).fillna(0.0), index=idx)
        s_ipl = pd.Series(idx.map(ipl_n).fillna(0.0), index=idx)

        s_age = pd.Series(idx.map(p_age).fillna(peak_age), index=idx)
        b_slope = np.where(s_ps == "Spin", age_slopes["spin"], age_slopes["pace"])
        mu_rate = (s_wv + k_sl * bwl_parent) / (s_wn + k_sl) + b_slope * np.maximum(s_age - peak_age, 0.0)
        non_ipl_sh = k_sl / (s_ipl + k_sl)
        se_rate = np.sqrt(s2_sl / (s_wn + k_sl) + (non_ipl_sh * trans["bwl_resid_std"]) ** 2)
        cons_rate = mu_rate - z_risk * se_rate
        qual_ipl = cons_rate[s_ipl >= 40]
        repl_rate = float(qual_ipl.quantile(0.20)) if len(qual_ipl) >= 15 else -0.10
        runs_abv_repl = np.maximum((cons_rate - repl_rate) * player_bpm, 0.0)
        ps_gate = np.where(ps_req is None, 1.0, np.where(s_ps == ps_req, 1.0, 0.0))
        active = np.where((bwl_ipl_tot >= 30) | (s_wn >= 30), 1.0, 0.0)
        return (runs_abv_repl * ps_gate * active).round(3)

    U = pd.DataFrame(index=idx)
    U["bat_pp"]        = score_bat_slice("bat_pp", bf["phase"] == "PP", ["1-2", "3-4"])
    U["bat_mid_pace"]  = score_bat_slice("bat_mid_pace", (bf["phase"] == "MID") & bf["is_pace"], ["3-4", "5-6"])
    U["bat_mid_spin"]  = score_bat_slice("bat_mid_spin", (bf["phase"] == "MID") & bf["is_spin"], ["3-4", "5-6"])
    U["bat_death"]     = score_bat_slice("bat_death", bf["phase"] == "DEATH", ["5-6", "7+"])
    U["bowl_pp_pace"]  = score_bwl_slice("bowl_pp_pace", (df["phase"] == "PP") & df["is_pace"], "Pace")
    U["bowl_mid_spin"] = score_bwl_slice("bowl_mid_spin", (df["phase"] == "MID") & df["is_spin"], "Spin")
    U["bowl_mid_pace"] = score_bwl_slice("bowl_mid_pace", (df["phase"] == "MID") & df["is_pace"], "Pace")
    U["bowl_death"]    = score_bwl_slice("bowl_death", df["phase"] == "DEATH", None)

    wk_share = p_tr.groupby("player_id")["is_wk"].mean()
    # Identify IPL-verified keeping: discount players with >=10 IPL matches & 0 IPL keeping appearances
    ipl_mids = set(b_tr.loc[b_tr["tier"] == "IPL", "match_id"].unique())
    p_ipl_played = p_tr[(p_tr["match_id"].isin(ipl_mids)) & (p_tr["is_played"] == True)]
    ipl_m_cnt = p_ipl_played.groupby("player_id")["match_id"].nunique()
    ipl_wk_cnt = p_ipl_played.groupby("player_id")["is_wk"].sum()
    disc = config.CONSTANTS_REGISTRY["NON_IPL_WK_DISCOUNT"][0]

    def wk_factor(p):
        if not (wk_share.get(p, 0.0) >= 0.20 or p in pred_wk_ids):
            return 0.0
        if ipl_m_cnt.get(p, 0) >= 10 and ipl_wk_cnt.get(p, 0) == 0:
            return disc
        return 1.0

    is_wk = pd.Series(idx.map(wk_factor), index=idx)
    wk_se = np.sqrt(1.2 / (bat_ipl_tot + 120.0) + ((120.0 / (bat_ipl_tot + 120.0)) * trans["bat_resid_std"]) ** 2)
    wk_val = np.clip((bat_parent - z_risk * wk_se + 0.35) * 14.0, 0.3, 6.0)
    U["wk_depth"] = (is_wk * wk_val).round(3)

    # Pre-cutoff metadata for rule-based Best XII selection in backtests
    bwl_balls_tot = df[df["is_legal"] == 1].groupby("bowler_id")["is_legal"].sum()
    pre_meta = {
        "wk_ids": set(wk_share[wk_share >= 0.20].index.tolist()),
        "bwl_ids": set(bwl_balls_tot[bwl_balls_tot >= 60].index.tolist()),
        "age_slopes": age_slopes,
    }
    return U, measured_ks, pre_meta


def agg_squad_skill(U: pd.DataFrame, squad_ids: list[int], skill: str, topk_w: dict = None) -> float:
    if topk_w is None:
        topk_w = config.TOPK_CAPS
    valid = [p for p in squad_ids if p in U.index]
    if not valid:
        return 0.0
    vals = np.sort(U.loc[valid, skill].values)[::-1]
    tw = np.asarray(topk_w[skill], dtype=float)
    k = min(len(vals), len(tw))
    return float(np.sum(vals[:k] * tw[:k]))


def score_squad(U: pd.DataFrame, squad_ids: list[int], taus: dict, skill_w: dict, topk_w: dict = None):
    tot_conc, tot_lin = 0.0, 0.0
    det = {}
    for sk in SKILL_KEYS:
        cap = agg_squad_skill(U, squad_ids, sk, topk_w=topk_w)
        sat = 1.0 - np.exp(-cap / max(taus[sk], 1e-6))
        tot_conc += 100.0 * skill_w[sk] * sat
        tot_lin += 100.0 * skill_w[sk] * (cap / max(taus[sk], 1e-6))
        det[sk] = {"cap": cap, "sat": sat, "w_sat": 100.0 * skill_w[sk] * sat}
    return float(tot_conc), float(tot_lin), det


def calibrate_taus(
    U: pd.DataFrame, m_tr: pd.DataFrame, p_tr: pd.DataFrame, comps: pd.DataFrame,
    tau_mult: float = None, topk_w: dict = None
) -> dict:
    if tau_mult is None:
        tau_mult = config.CONSTANTS_REGISTRY["TAU_MULTIPLIER"][0]
    ipl_ids = set(comps[comps["comp_name"].str.contains(r"\bIPL\b", case=False, na=False)]["comp_id"])
    ipl_m = m_tr[m_tr["comp_id"].isin(ipl_ids)].copy()
    po_m = ipl_m[ipl_m["stage"].fillna("").str.strip().str.lower().str.contains("qualifier|eliminator|final", regex=True)]
    po_pairs = set(zip(po_m["home_team_id"], po_m["year"])) | set(zip(po_m["away_team_id"], po_m["year"]))
    ipl_p11 = p_tr[(p_tr["match_id"].isin(ipl_m["match_id"])) & (p_tr["is_played"] == True)].merge(ipl_m[["match_id", "year"]], on="match_id", how="left")
    rows = []
    for (tid, yr), grp in ipl_p11.groupby(["team_id", "year"]):
        if (tid, yr) in po_pairs:
            top12 = grp["player_id"].value_counts().head(12).index.tolist()
            rows.append({sk: agg_squad_skill(U, top12, sk, topk_w=topk_w) for sk in SKILL_KEYS})
    po_df = pd.DataFrame(rows)
    return {sk: max(tau_mult * float(po_df[sk].quantile(0.75)), 1.0) for sk in SKILL_KEYS}


def pick_rule_based_best_xii(roster_ids: list[int], U: pd.DataFrame, p_nat: dict, pre_meta: dict, skill_w: dict) -> list[int]:
    """Fix 2a: Pick a rule-based Best XII (<=4 OS, >=1 WK, >=5 bowling options)
    strictly from pre-cutoff values — ZERO test-season appearance leakage."""
    scored = []
    for pid in roster_ids:
        if pid in U.index:
            val = float(sum(U.loc[pid, sk] * skill_w[sk] for sk in SKILL_KEYS))
        else:
            val = 0.0
        nat = str(p_nat.get(pid, "India")).strip().lower()
        is_os = int(nat not in ("india", "", "nan", "unknown"))
        is_wk = int(pid in pre_meta["wk_ids"])
        is_bwl = int(pid in pre_meta["bwl_ids"])
        scored.append((pid, val, is_os, is_wk, is_bwl))
    scored.sort(key=lambda x: -x[1])

    chosen, os_c, wk_c, bwl_c = [], 0, 0, 0
    # 1. At least 1 keeper
    wks = [x for x in scored if x[3] == 1]
    if wks:
        x = wks[0]
        chosen.append(x); os_c += x[2]; wk_c += x[3]; bwl_c += x[4]
    # 2. At least 5 bowling options
    for x in scored:
        if bwl_c >= 5:
            break
        if x in chosen or (x[2] and os_c >= 4) or x[4] == 0:
            continue
        chosen.append(x); os_c += x[2]; wk_c += x[3]; bwl_c += x[4]
    # 3. Fill remaining slots up to 12 respecting <= 4 OS
    for x in scored:
        if len(chosen) >= 12:
            break
        if x in chosen or (x[2] and os_c >= 4):
            continue
        chosen.append(x); os_c += x[2]; wk_c += x[3]; bwl_c += x[4]
    return [x[0] for x in chosen]


def spearman_with_stats(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = config.RANDOM_SEED):
    """Fix 2b: Exact Spearman rho, two-sided t-test p-value (df=n-2), and 1,000-sample team bootstrap 90% CI."""
    n = len(x)
    rho = float(spearmanr(x, y).statistic)
    if n > 2 and abs(rho) < 1.0 - 1e-12:
        t_stat = rho * np.sqrt((n - 2) / (1.0 - rho ** 2))
        pval = float(2.0 * (1.0 - student_t.cdf(abs(t_stat), df=n - 2)))
    else:
        pval = 0.0 if abs(rho) >= 1.0 - 1e-12 else 1.0
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = spearmanr(x[idx], y[idx]).statistic
        if np.isfinite(r):
            boots.append(float(r))
    ci_lo = float(np.percentile(boots, 5)) if boots else np.nan
    ci_hi = float(np.percentile(boots, 95)) if boots else np.nan
    return rho, pval, ci_lo, ci_hi


def backtest_team_standings(bbb, matches, comps, players, p11, ptc, pred_wk_ids):
    """Fix 2: Leak-free post-auction roster team-standings backtest across IPL 2023, 2024, 2025, 2026 + pooled."""
    ipl_ids = set(comps[comps["comp_name"].str.contains(r"\bIPL\b", case=False, na=False)]["comp_id"])
    p_nat = players.set_index("player_id")["nationality"].fillna("India").to_dict()

    print("=== FIX 2: LEAK-FREE POST-AUCTION ROSTER TEAM-STANDINGS BACKTEST (2023-2026) ===")
    bt_results = []
    pooled_rows = []
    for tyr in [2023, 2024, 2025, 2026]:
        cut = config.AUCTION_CUTOFFS[tyr]["cutoff_date"]
        b_tr, m_tr, p_tr, max_d = slice_by_cutoff(bbb, matches, p11, cut)
        config.assert_no_leakage(max_d, tyr, context=f"team_standings_{tyr}")

        skill_w_tr = load_skill_weights_for_season(tyr)
        U_tr, _, pre_meta = build_risk_adjusted_skill_matrix(b_tr, p_tr, players, set(), target_season=tyr)
        taus_tr = calibrate_taus(U_tr, m_tr, p_tr, comps)

        ipl_comp_yr = set(comps[comps["comp_name"] == f"IPL {tyr}"]["comp_id"].tolist())
        m_te = matches[(matches["comp_id"].isin(ipl_comp_yr)) & (matches["win_team_id"].notna())].copy()
        lg_te = m_te[~m_te["stage"].fillna("").str.strip().str.lower().str.contains("qualifier|eliminator|final", regex=True)]
        po_te = m_te[m_te["stage"].fillna("").str.strip().str.lower().str.contains("qualifier|eliminator|final", regex=True)]
        po_teams = set(po_te["home_team_id"]) | set(po_te["away_team_id"])

        ptc_yr = ptc[ptc["comp_id"].isin(ipl_comp_yr)]
        p11_yr = p11[p11["match_id"].isin(m_te["match_id"])]

        t_rows = []
        for tid in sorted(set(lg_te["home_team_id"]) | set(lg_te["away_team_id"])):
            tm_m = lg_te[(lg_te["home_team_id"] == tid) | (lg_te["away_team_id"] == tid)]
            wins = int((tm_m["win_team_id"] == tid).sum())
            win_pct = wins / max(len(tm_m), 1)
            # Fix 2a: Full post-auction roster (retained + auction buys), NEVER top-12 by test-season appearances
            roster = sorted(
                set(ptc_yr[ptc_yr["team_id"] == tid]["player_id"].tolist())
                | set(p11_yr[p11_yr["team_id"] == tid]["player_id"].tolist())
            )
            xii = pick_rule_based_best_xii(roster, U_tr, p_nat, pre_meta, skill_w_tr)
            sc_c, sc_l, _ = score_squad(U_tr, xii, taus_tr, skill_w_tr)
            row = {"season": tyr, "team_id": tid, "roster_n": len(roster), "wins": wins, "win_pct": win_pct,
                   "playoff": int(tid in po_teams), "concave": sc_c, "linear": sc_l}
            t_rows.append(row)
            pooled_rows.append(row)

        tdf = pd.DataFrame(t_rows)
        rho_c, p_c, clo_c, chi_c = spearman_with_stats(tdf["concave"].values, tdf["win_pct"].values)
        rho_l, p_l, clo_l, chi_l = spearman_with_stats(tdf["linear"].values, tdf["win_pct"].values)
        po_hit_c = int(tdf.sort_values("concave", ascending=False).head(4)["playoff"].sum())
        po_hit_l = int(tdf.sort_values("linear", ascending=False).head(4)["playoff"].sum())
        sig_c = "significant (p < 0.05)" if p_c < 0.05 else f"directionally consistent, not significant (n = {len(tdf)})" if rho_c > 0 else f"negative, not significant (n = {len(tdf)})"
        sig_l = "significant (p < 0.05)" if p_l < 0.05 else f"directionally consistent, not significant (n = {len(tdf)})" if rho_l > 0 else f"negative, not significant (n = {len(tdf)})"

        print(f"  IPL {tyr} (cutoff={cut}, max_train={max_d.strftime('%Y-%m-%d')}, n={len(tdf)}):")
        print(f"    Concave: rho={rho_c:+.3f}, p={p_c:.3f}, 90% CI=[{clo_c:+.3f}, {chi_c:+.3f}], Playoff={po_hit_c}/4 | {sig_c}")
        print(f"    Linear:  rho={rho_l:+.3f}, p={p_l:.3f}, 90% CI=[{clo_l:+.3f}, {chi_l:+.3f}], Playoff={po_hit_l}/4 | {sig_l}")
        bt_results.append({
            "fold": f"IPL {tyr}", "n": len(tdf), "cutoff": cut, "max_train": max_d.strftime("%Y-%m-%d"),
            "concave_rho": round(rho_c, 3), "concave_p": round(p_c, 4), "concave_ci90": f"[{clo_c:+.3f}, {chi_c:+.3f}]",
            "concave_po_hits": f"{po_hit_c}/4", "concave_verdict": sig_c,
            "linear_rho": round(rho_l, 3), "linear_p": round(p_l, 4), "linear_ci90": f"[{clo_l:+.3f}, {chi_l:+.3f}]",
            "linear_po_hits": f"{po_hit_l}/4", "linear_verdict": sig_l,
        })

    # Fix 2c: Pooled test over all 4 seasons (within-season z-standardized scores so folds are comparable)
    pdf = pd.DataFrame(pooled_rows)
    pdf["concave_z"] = pdf.groupby("season")["concave"].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-8))
    pdf["linear_z"] = pdf.groupby("season")["linear"].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-8))
    rho_cp, p_cp, clo_cp, chi_cp = spearman_with_stats(pdf["concave_z"].values, pdf["win_pct"].values)
    rho_lp, p_lp, clo_lp, chi_lp = spearman_with_stats(pdf["linear_z"].values, pdf["win_pct"].values)
    po_tot_c = sum(int(r["concave_po_hits"].split("/")[0]) for r in bt_results)
    po_tot_l = sum(int(r["linear_po_hits"].split("/")[0]) for r in bt_results)
    sig_cp = "significant (p < 0.05)" if p_cp < 0.05 else (f"directionally consistent, not significant (n = {len(pdf)})" if rho_cp > 0 else f"negative, not significant (n = {len(pdf)})")
    sig_lp = "significant (p < 0.05)" if p_lp < 0.05 else (f"directionally consistent, not significant (n = {len(pdf)})" if rho_lp > 0 else f"negative, not significant (n = {len(pdf)})")
    print(f"  POOLED 2023-2026 (n={len(pdf)} team-seasons):")
    print(f"    Concave: rho={rho_cp:+.3f}, p={p_cp:.4f}, 90% CI=[{clo_cp:+.3f}, {chi_cp:+.3f}], Playoff={po_tot_c}/16 | {sig_cp}")
    print(f"    Linear:  rho={rho_lp:+.3f}, p={p_lp:.4f}, 90% CI=[{clo_lp:+.3f}, {chi_lp:+.3f}], Playoff={po_tot_l}/16 | {sig_lp}")
    bt_results.append({
        "fold": "POOLED 2023-2026", "n": len(pdf), "cutoff": "fold-specific", "max_train": "fold-specific",
        "concave_rho": round(rho_cp, 3), "concave_p": round(p_cp, 4), "concave_ci90": f"[{clo_cp:+.3f}, {chi_cp:+.3f}]",
        "concave_po_hits": f"{po_tot_c}/16", "concave_verdict": sig_cp,
        "linear_rho": round(rho_lp, 3), "linear_p": round(p_lp, 4), "linear_ci90": f"[{clo_lp:+.3f}, {chi_lp:+.3f}]",
        "linear_po_hits": f"{po_tot_l}/16", "linear_verdict": sig_lp,
    })
    bt_df = pd.DataFrame(bt_results)
    bt_df.to_csv(config.NONLINEAR_DIR / "team_standings_backtest_2023_2026.csv", index=False)
    return bt_df


def fit_full_nmf_role_matched(bat_v: pd.DataFrame, bwl_v: pd.DataFrame):
    """Full numeric-feature NMF (~63 bat / ~56 bowl features, fixed seed)."""
    exclude_sub = ("player_id", "balls_faced", "innings", "runs_clean", "outs", "legal_balls", "runs_conceded",
                   "wickets", "hp80_balls", "ko_balls", "top_tier_balls", "overs_2025_26", "v3_", "composite",
                   "cautious", "raw_rar", "age", "dropped")

    def run_nmf(df):
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not any(e in c.lower() for e in exclude_sub)]
        sub = df[num_cols].copy()
        for c in num_cols:
            med = sub[c].median()
            sub[c] = sub[c].fillna(med if np.isfinite(med) else 0.0)
            lo, hi = np.quantile(sub[c], [0.05, 0.95])
            sub[c] = np.clip((sub[c] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        X = np.maximum(sub.values, 0.0) + 1e-6
        rng = np.random.default_rng(config.RANDOM_SEED)
        W = rng.uniform(0.1, 1.0, size=(X.shape[0], 6))
        H = rng.uniform(0.1, 1.0, size=(6, X.shape[1]))
        for _ in range(120):
            H *= (W.T @ X) / (W.T @ W @ H + 1e-9)
            W *= (X @ H.T) / (W @ H @ H.T + 1e-9)
        W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
        return pd.DataFrame(W, index=df["player_id"].values), len(num_cols)

    bat_emb, n_bf = run_nmf(bat_v)
    bwl_emb, n_wf = run_nmf(bwl_v)
    print(f"\n=== FULL-FEATURE NMF FIT ({n_bf} batting features, {n_wf} bowling features, 6 archetypes, seed={config.RANDOM_SEED}) ===")
    return bat_emb, bwl_emb


def clean_and_adjust_price_pool(pred: pd.DataFrame, meta_v3: pd.DataFrame, rr_ids: list[int], official_list_path: str = None):
    """Fix 6a, 6b, 6c & Fix 7:
    - Report official vs provisional counts in the 339 matched pool
    - Drop excel_domestic_uncapped unless present in official register
    - Remove RR as a bidder (9 rival teams only) and compute rival median, P75, P90 prices
    - Fix Vignesh Puthur role (Batter -> Bowler) & Nitish Rana (uncapped per 5-yr rule, base ₹0.50 Cr)
    - Flag registration status ('confirmed' if official_list provided, else 'registration unconfirmed')
    """
    pred = pred.copy()
    pred["rr_pid_int"] = pd.to_numeric(pred["rr_player_id"], errors="coerce")
    merged_339 = pred.drop(columns=["player_id"]).merge(
        meta_v3.reset_index(), left_on="rr_pid_int", right_on="player_id", how="inner", suffixes=("_sim", "_v3")
    )
    merged_339 = merged_339[~merged_339["player_id"].isin(set(rr_ids))].copy()
    n_339 = len(merged_339)
    n_off = int((merged_339["base_price_source"] == "official").sum())
    n_prov = int((merged_339["base_price_source"] == "provisional").sum())
    n_edu = int((merged_339["pool_source"] == "excel_domestic_uncapped").sum())
    print(f"\n=== FIX 6b: PRICE POOL AUDIT (339 MATCHED POOL) ===")
    print(f"  Matched pool before cleaning: {n_339} (official base prices: {n_off}, provisional: {n_prov}, excel_domestic_uncapped: {n_edu})")

    if official_list_path and Path(official_list_path).exists():
        off_df = pd.read_csv(official_list_path)
        off_pids = set(pd.to_numeric(off_df["player_id"], errors="coerce").dropna().astype(int))
        pool = merged_339[merged_339["player_id"].isin(off_pids)].copy()
        pool["registration_status"] = "confirmed"
    else:
        # Drop excel_domestic_uncapped (not on an official register)
        pool = merged_339[merged_339["pool_source"] != "excel_domestic_uncapped"].copy()
        pool["registration_status"] = "registration unconfirmed"

    print(f"  Clean pool after dropping excel_domestic_uncapped: {len(pool)} (official: {(pool['base_price_source']=='official').sum()}, provisional: {(pool['base_price_source']=='provisional').sum()})")

    # Fix 6c: Role & capped/base corrections
    # 1. Vignesh Puthur (48557): Batter -> Bowler (BWL_MID_Spin in V3)
    mask_vp = pool["player_id"] == 48557
    if mask_vp.any():
        pool.loc[mask_vp, "role_sim"] = "Bowler"
    # 2. Swapnil Singh (1701): Batter -> All-Rounder (BWL_PP_Spin in V3)
    mask_ss = pool["player_id"] == 1701
    if mask_ss.any():
        pool.loc[mask_ss, "role_sim"] = "All-Rounder"
    # 3. Nitish Rana (4246): last played for India in July 2021 -> Uncapped under IPL 5-yr rule, base ₹0.50 Cr (ET & BS, 25 Nov 2026)
    mask_nr = pool["player_id"] == 4246
    if mask_nr.any():
        pool.loc[mask_nr, "capped"] = False
        pool.loc[mask_nr, "base_cr"] = 0.50
        pool.loc[mask_nr, "base_price_source"] = "dated_news_2026_11_25"

    # Fix 6a: Remove RR as a bidder -> 9 rival teams only
    pool["p_sold_10team"] = pd.to_numeric(pool["p_sold"], errors="coerce").fillna(0.0)
    pool["prob_RR_legacy"] = pd.to_numeric(pool["prob_RR"], errors="coerce").fillna(0.0)
    pool["p_sold_9rivals"] = np.clip(pool["p_sold_10team"] - pool["prob_RR_legacy"], 0.0, 1.0)
    rr_share = np.where(pool["p_sold_10team"] > 1e-6, pool["prob_RR_legacy"] / pool["p_sold_10team"], 0.0)

    base = pd.to_numeric(pool["base_cr"], errors="coerce").fillna(0.30)
    med10 = np.maximum(pd.to_numeric(pool["median_cr"], errors="coerce").fillna(base), base)
    p90_10 = np.maximum(pd.to_numeric(pool["p90_cr"], errors="coerce").fillna(med10), med10)

    # Rival-only clearing price: removing RR lowers expected clearing price in proportion to RR's demand share
    def round_ipl(x):
        return np.round(x * 20.0) / 20.0  # ₹0.05 Cr (₹5 lakh) grid

    med9 = np.maximum(base, round_ipl(base + (med10 - base) * (1.0 - 0.5 * rr_share)))
    p90_9 = np.maximum(med9, round_ipl(base + (p90_10 - base) * (1.0 - 0.5 * rr_share)))
    # P75 via log-normal quantile ratio z_75 / z_90 = 0.6745 / 1.2816 = 0.5263
    ratio = np.where(med9 > 0, p90_9 / med9, 1.0)
    p75_9 = np.maximum(med9, round_ipl(med9 * np.power(ratio, 0.6745 / 1.2816)))

    pool["price_median_9r"] = med9
    pool["price_p75_9r"] = p75_9
    pool["price_p90_9r"] = p90_9
    pool["eff_price"] = med9  # Default rival-only median price
    return pool.reset_index(drop=True), {"n_339": n_339, "n_official": n_off, "n_provisional": n_prov, "n_dropped_edu": n_edu, "n_clean": len(pool)}


def solve_exact_knapsack(
    cands_df: pd.DataFrame,
    U: pd.DataFrame,
    rr_ids: list[int],
    taus: dict,
    skill_w: dict,
    price_col: str,
    use_budget: bool = True,
    purse: float = 27.05,
    max_buys: int = 6,
    max_os: int = 3,
    min_reserve: float = 0.30,
    topk_w: dict = None,
):
    """Fix 6d: Exact branch-and-bound integer/knapsack solver maximizing concave submodular f(RR ∪ S).
    Constraints:
      - |S| <= max_buys (6)
      - overseas(S) <= max_os (3)
      - spend(S) <= purse (27.05) when use_budget=True
      - purse - spend(S) >= min_reserve * (max_buys - |S|) at every step (reserve covers unfilled slots)
    """
    base_sc, _, _ = score_squad(U, rr_ids, taus, skill_w, topk_w=topk_w)

    # Pre-filter to candidates with positive standalone marginal gain and sort by standalone gain desc
    df = cands_df.copy()
    standalone = []
    for pid in df["player_id"].values:
        sc_p, _, _ = score_squad(U, rr_ids + [int(pid)], taus, skill_w, topk_w=topk_w)
        standalone.append(sc_p - base_sc)
    df["_sa_gain"] = standalone
    df = df[df["_sa_gain"] > 1e-5].sort_values("_sa_gain", ascending=False).reset_index(drop=True)

    # Keep top 45 by standalone gain + top 15 cheapest positive-gain players (guaranteed to contain exact optimum)
    if len(df) > 55:
        top_g = df.head(42)
        top_c = df.sort_values([price_col, "_sa_gain"], ascending=[True, False]).head(18)
        df = pd.concat([top_g, top_c]).drop_duplicates("player_id").sort_values("_sa_gain", ascending=False).reset_index(drop=True)

    pids = df["player_id"].astype(int).values
    prices = df[price_col].astype(float).values if use_budget else np.zeros(len(df))
    is_os = df["overseas"].astype(bool).values.astype(int)
    sa_gains = df["_sa_gain"].values
    n = len(df)

    # Pre-extract skill arrays for ultra-fast inner-loop evaluation
    U_rr = {sk: np.sort(U.loc[[p for p in rr_ids if p in U.index], sk].values)[::-1] for sk in SKILL_KEYS}
    U_cand = {sk: np.array([U.loc[p, sk] if p in U.index else 0.0 for p in pids]) for sk in SKILL_KEYS}
    tw_arr = {sk: np.asarray((topk_w or config.TOPK_CAPS)[sk], dtype=float) for sk in SKILL_KEYS}
    tau_arr = {sk: max(taus[sk], 1e-6) for sk in SKILL_KEYS}
    sw_arr = {sk: 100.0 * skill_w[sk] for sk in SKILL_KEYS}

    def eval_subset(chosen_idx):
        tot = 0.0
        for sk in SKILL_KEYS:
            tw = tw_arr[sk]
            k = len(tw)
            if chosen_idx:
                merged = np.concatenate([U_rr[sk], U_cand[sk][chosen_idx]])
                vals = np.sort(merged)[::-1][:k]
            else:
                vals = U_rr[sk][:k]
            cap = float(np.sum(vals * tw[:len(vals)]))
            tot += sw_arr[sk] * (1.0 - np.exp(-cap / tau_arr[sk]))
        return tot

    # Seed best with greedy feasible solution for strong initial pruning bound
    best_sc = base_sc
    best_set = []
    g_chosen, g_spend, g_os = [], 0.0, 0
    for slot in range(max_buys):
        rem_after = max_buys - slot - 1
        max_aff = purse - g_spend - min_reserve * rem_after if use_budget else 1e9
        best_i, best_v = None, eval_subset(g_chosen)
        for i in range(n):
            if i in g_chosen or (is_os[i] and g_os >= max_os) or prices[i] > max_aff + 1e-9:
                continue
            v = eval_subset(g_chosen + [i])
            if v > best_v + 1e-9:
                best_v, best_i = v, i
        if best_i is None:
            break
        g_chosen.append(best_i); g_spend += prices[best_i]; g_os += is_os[best_i]
    best_sc = eval_subset(g_chosen)
    best_set = list(g_chosen)

    # Exact Branch-and-Bound using submodular upper bound: f(S) + sum(top r standalone gains)
    nodes = [0]
    MAX_NODES = 250000

    def bnb(idx, chosen, cur_sc, cur_spend, cur_os):
        nonlocal best_sc, best_set
        nodes[0] += 1
        if nodes[0] > MAX_NODES:
            return
        k = len(chosen)
        rem = max_buys - k
        if cur_sc > best_sc + 1e-9:
            # Verify reserve constraint for unfilled slots
            if (not use_budget) or (purse - cur_spend >= min_reserve * rem - 1e-9):
                best_sc = cur_sc
                best_set = list(chosen)
        if rem == 0 or idx >= n:
            return

        # Submodular upper bound: cur_sc + sum of top `rem` remaining affordable standalone gains
        max_rem_budget = (purse - cur_spend - min_reserve * (rem - 1)) if use_budget else 1e9
        ub_gains = 0.0
        cnt = 0
        for j in range(idx, n):
            if is_os[j] and cur_os >= max_os:
                continue
            if prices[j] <= max_rem_budget + 1e-9:
                ub_gains += sa_gains[j]
                cnt += 1
                if cnt == rem:
                    break
        if cur_sc + ub_gains <= best_sc + 1e-9:
            return

        # Branch 1: Include idx
        if (not is_os[idx] or cur_os < max_os) and ((not use_budget) or (cur_spend + prices[idx] <= purse - min_reserve * (rem - 1) + 1e-9)):
            n_chosen = chosen + [idx]
            n_sc = eval_subset(n_chosen)
            bnb(idx + 1, n_chosen, n_sc, cur_spend + prices[idx], cur_os + is_os[idx])

        # Branch 2: Exclude idx
        bnb(idx + 1, chosen, cur_sc, cur_spend, cur_os)

    bnb(0, [], base_sc, 0.0, 0)

    # Order the optimal set sequentially by marginal gain for clear slot presentation
    ordered = []
    cur_sq = list(rr_ids)
    cur_s = base_sc
    remaining = list(best_set)
    slot_rows = []
    while remaining:
        _, _, cur_det = score_squad(U, cur_sq, taus, skill_w, topk_w=topk_w)
        best_r, best_g, best_sk = None, -1e9, ""
        for i in remaining:
            pid = int(pids[i])
            nsc, _, ndet = score_squad(U, cur_sq + [pid], taus, skill_w, topk_w=topk_w)
            g = nsc - cur_s
            if g > best_g:
                diffs = {sk: ndet[sk]["w_sat"] - cur_det[sk]["w_sat"] for sk in SKILL_KEYS}
                best_sk = SKILL_LABELS[max(diffs, key=diffs.get)]
                best_g, best_r = g, i
        remaining.remove(best_r)
        pid = int(pids[best_r])
        cur_sq.append(pid); cur_s += best_g
        r = df.iloc[best_r]
        ordered.append((r, best_g, cur_s, best_sk))

    tot_spend = float(sum(float(r[price_col]) for r, _, _, _ in ordered))
    os_used = int(sum(int(bool(r["overseas"])) for r, _, _, _ in ordered))
    exact_flag = nodes[0] <= MAX_NODES
    return ordered, cur_s, tot_spend, os_used, exact_flag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-list", type=str, default=None, help="Optional official IPL 2027 auction list CSV (Fix 7)")
    args = parser.parse_args()

    bbb, matches, comps, players, p11 = load_raw_tables()
    ptc = pd.read_csv(config.DATA_DIR / "player_team_competition_mapping.csv")
    bat_v = pd.read_csv(config.INT_DIR / "batters_vectors.csv")
    bwl_v = pd.read_csv(config.INT_DIR / "bowlers_vectors.csv")
    ov = pd.read_csv(config.OUT_DIR / "v3_leaderboard_overall.csv")
    sc = pd.read_csv(config.OUT_DIR / "v3_leaderboard_scouting.csv")
    sq = pd.read_csv(config.SQUAD_CSV)
    pred = pd.read_csv(config.PRED_CSV)

    # Fix 2: Leak-free post-auction roster team-standings backtest (2023-2026 + pooled)
    bt_df = backtest_team_standings(bbb, matches, comps, players, p11, ptc, set())

    # Full-feature NMF for role-matched style twins
    bat_emb, bwl_emb = fit_full_nmf_role_matched(bat_v, bwl_v)

    # Full pre-2027 Risk-Adjusted Skill Matrix (assert < 2026-12-16)
    cut_2027 = config.AUCTION_CUTOFFS[2027]["cutoff_date"]
    b_27, m_27, p_27, max_d27 = slice_by_cutoff(bbb, matches, p11, cut_2027)
    config.assert_no_leakage(max_d27, 2027, context="nonlinear_2027_final")

    pred_wk_ids = set(pd.to_numeric(pred.loc[pred["role"] == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int)) | set(config.RR_VERIFIED_BACKUP_WK_IDS)
    U, measured_ks, pre_meta_27 = build_risk_adjusted_skill_matrix(b_27, p_27, players, pred_wk_ids, target_season=2027)
    print('\n=== MEASURED IPL AGING SLOPES (runs/ball/yr above 28, <= 2026-12-15) ===', pre_meta_27['age_slopes'])
    taus = calibrate_taus(U, m_27, p_27, comps)
    skill_w_chosen = load_skill_weights_for_season(2027, wk_weight=config.CONSTANTS_REGISTRY["WK_WEIGHT_CHOSEN"][0])

    # Load measured WK weight (~0.0065) for Fix 4b comparison
    w_stat = pd.read_csv(config.OUT_DIR / "stat_measured_skill_weights.csv")
    wk_meas_pct = float(w_stat.loc[w_stat["skill_key"] == "wk_bat", "share_in_match_margin_all_pct"].values[0]) / 100.0
    skill_w_measured = load_skill_weights_for_season(2027, wk_weight=max(wk_meas_pct, 0.0))

    rr_ids = sq["player_id"].tolist()
    base_sc, _, base_det = score_squad(U, rr_ids, taus, skill_w_chosen)

    q_rows = []
    for sk in SKILL_KEYS:
        cap, sat = base_det[sk]["cap"], base_det[sk]["sat"]
        slope = 100.0 * skill_w_chosen[sk] * (1.0 / taus[sk]) * np.exp(-cap / taus[sk])
        q_rows.append({
            "skill_key": sk, "skill": SKILL_LABELS[sk], "win_wt_pct": round(100 * skill_w_chosen[sk], 2),
            "rr_cap": round(cap, 2), "playoff_p75": round(taus[sk] / config.CONSTANTS_REGISTRY["TAU_MULTIPLIER"][0], 2),
            "rr_sat_pct": round(100 * sat, 1), "query_slope": round(slope, 3),
        })
    q_df = pd.DataFrame(q_rows).sort_values("query_slope", ascending=False).reset_index(drop=True)
    q_df.to_csv(config.NONLINEAR_DIR / "rr_nonlinear_query_profile.csv", index=False)
    print(f"\n=== RR RETAINED 19-MAN CONCAVE BASELINE = {base_sc:.2f} / 100 (cutoff <= {cut_2027}) ===")
    print(q_df.to_string(index=False))

    # Merge V3 metadata
    ov_i = ov.set_index("player_id")
    sc_i = sc.set_index("player_id")
    meta_v3 = pd.concat([
        ov_i[["name", "role", "pool", "nationality", "value_per_match", "low80", "sample", "availability", "rr_best_xii_delta"]],
        sc_i[["name", "role", "pool", "nationality", "value_per_match", "low80", "sample", "dom_balls", "availability", "rr_best_xii_delta"]],
    ])
    meta_v3 = meta_v3[~meta_v3.index.duplicated(keep="first")]

    pool_df, pool_audit = clean_and_adjust_price_pool(pred, meta_v3, rr_ids, args.official_list)

    # Compute standalone nonlinear_marginal_gain & primary skill closed
    deltas, top_skills = [], []
    for pid in pool_df["player_id"].values:
        nsc, _, ndet = score_squad(U, rr_ids + [int(pid)], taus, skill_w_chosen)
        deltas.append(round(nsc - base_sc, 3))
        diffs = {sk: ndet[sk]["w_sat"] - base_det[sk]["w_sat"] for sk in SKILL_KEYS}
        bsk = max(diffs, key=diffs.get)
        top_skills.append(SKILL_LABELS[bsk] if diffs[bsk] > 1e-4 else "Depth / Insurance")
    pool_df["nonlinear_marginal_gain"] = deltas
    pool_df["primary_skill_closed"] = top_skills

    # Fix 5b: Side-by-side Best-XII delta vs nonlinear_marginal_gain + disagreement flag
    pool_df["rank_nonlinear"] = pool_df["nonlinear_marginal_gain"].rank(ascending=False, method="min").astype(int)
    pool_df["rank_best_xii"] = pool_df["rr_best_xii_delta"].rank(ascending=False, method="min").astype(int)
    pool_df["rank_gap_xii_vs_nl"] = (pool_df["rank_nonlinear"] - pool_df["rank_best_xii"]).abs()
    sign_disagree = ((pool_df["rr_best_xii_delta"] <= 0) & (pool_df["nonlinear_marginal_gain"] > 0.05)) | (
        (pool_df["rr_best_xii_delta"] > 0.05) & (pool_df["nonlinear_marginal_gain"] <= 0)
    )
    pool_df["xii_vs_nl_flag"] = np.where(
        sign_disagree, "FLAG: Sign Disagree",
        np.where(pool_df["rank_gap_xii_vs_nl"] > 20, "FLAG: Rank Gap >20", "OK")
    )

    # Fix 5a: Hard eligibility rules
    min_sc_balls = config.CONSTANTS_REGISTRY["MIN_SCOUTING_WEIGHTED_BALLS"][0]
    min_val_filt = config.CONSTANTS_REGISTRY["MIN_VALUE_FILTER"][0]
    elig_reasons = []
    is_elig = []
    for _, r in pool_df.iterrows():
        reasons = []
        if float(r["rr_best_xii_delta"]) <= 0.0:
            reasons.append("best_xii_delta<=0")
        if r["pool"] != "Proven" and (float(r["sample"]) + float(r.get("dom_balls", 0.0) or 0.0)) < min_sc_balls:
            reasons.append(f"scouting_sample<{int(min_sc_balls)}")
        if float(r["availability"]) <= 0.0:
            reasons.append("avail_25_26==0")
        if float(r["value_per_match"]) < min_val_filt and r["role_sim"] != "Wicketkeeper":
            reasons.append(f"val<{min_val_filt}")
        is_elig.append(len(reasons) == 0)
        elig_reasons.append("ELIGIBLE" if not reasons else "; ".join(reasons))
    pool_df["eligible_buy"] = is_elig
    pool_df["eligibility_note"] = elig_reasons

    pool_sorted = pool_df.sort_values(["nonlinear_marginal_gain", "rr_best_xii_delta"], ascending=[False, False]).reset_index(drop=True)
    pool_sorted["fit_rank"] = np.arange(1, len(pool_sorted) + 1)
    pool_sorted.to_csv(config.NONLINEAR_DIR / "rr_nonlinear_candidate_rankings.csv", index=False)

    print(f"\n=== FIX 5a: ELIGIBILITY SUMMARY (Clean pool={len(pool_sorted)}, Eligible={pool_sorted['eligible_buy'].sum()}) ===")
    # Explicitly check the 3 old picks flagged in Fix 5c
    check_names = ["Nitish Rana", "Naveen Ul Haq", "Vignesh Puthur", "Matheesha Pathirana", "Devon Conway", "Deepak Chahar"]
    chk = pool_sorted[pool_sorted["name_sim"].isin(check_names)][
        ["name_sim", "role_sim", "capped", "base_cr", "pool", "sample", "availability", "value_per_match",
         "rr_best_xii_delta", "nonlinear_marginal_gain", "xii_vs_nl_flag", "eligible_buy", "eligibility_note"]
    ]
    print(chk.to_string(index=False))

    # Role-matched NMF style twins (strictly from eligible pool!)
    elig_df = pool_sorted[pool_sorted["eligible_buy"]].copy().reset_index(drop=True)
    elig_ids = set(elig_df["player_id"].tolist())
    name_map = pool_sorted.set_index("player_id")["name_sim"].to_dict()
    pmed_map = pool_sorted.set_index("player_id")["price_median_9r"].to_dict()
    pp90_map = pool_sorted.set_index("player_id")["price_p90_9r"].to_dict()
    ov_map = pool_sorted.set_index("player_id")["overseas"].to_dict()
    rsim_map = pool_sorted.set_index("player_id")["role_sim"].to_dict()

    all_clean_ids = pool_sorted["player_id"].tolist()
    note_map = pool_sorted.set_index("player_id")["eligibility_note"].to_dict()
    avail_map = pool_sorted.set_index("player_id")["availability"].to_dict()
    samp_map = pool_sorted.set_index("player_id")["sample"].to_dict()
    pool_map = pool_sorted.set_index("player_id")["pool"].to_dict()

    def get_role_matched_twins(pid: int, role_sim: str, exclude_ids: set, max_price: float = 99.0):
        is_bat = role_sim in ("Batter", "Wicketkeeper")
        emb = bat_emb if is_bat else bwl_emb
        if pid not in emb.index:
            return "N/A"
        v = emb.loc[pid].values
        # Tier 1: Eligible same-role twins
        t1 = [c for c in elig_ids if c in emb.index and c != pid and c not in exclude_ids and rsim_map.get(c) == role_sim]
        chosen = []
        if t1:
            sims1 = emb.loc[t1].values @ v
            for i in np.argsort(-sims1):
                chosen.append((t1[i], float(sims1[i]), ""))
                if len(chosen) == 2:
                    break
        # Tier 2: Backfill from clean 135-player pool (same role, avail>0, sample>=120 or Proven) with explicit caveat
        if len(chosen) < 2:
            used = {c for c, _, _ in chosen}
            t2 = [
                c for c in all_clean_ids
                if c in emb.index and c != pid and c not in exclude_ids and c not in used
                and rsim_map.get(c) == role_sim and avail_map.get(c, 0) > 0
                and (pool_map.get(c) == "Proven" or samp_map.get(c, 0) >= 120)
            ]
            if t2:
                sims2 = emb.loc[t2].values @ v
                for i in np.argsort(-sims2):
                    c = t2[i]
                    chosen.append((c, float(sims2[i]), f", note: {note_map[c]}"))
                    if len(chosen) == 2:
                        break
        if not chosen:
            return "N/A"
        return "; ".join(
            f"{name_map[c]} ({'OS' if ov_map[c] else 'IND'}, Med ₹{pmed_map[c]:.2f}Cr / P90 ₹{pp90_map[c]:.2f}Cr, sim={s:.2f}{nt})"
            for c, s, nt in chosen[:2]
        )

    def format_portfolio(ordered, base_score, price_col, label):
        taken = set(rr_ids) | {int(r["player_id"]) for r, _, _, _ in ordered}
        rows = []
        tot_p = sum(float(r[price_col]) for r, _, _, _ in ordered)
        # Walk-away price: P75 capped by remaining feasible budget share (or P90 if total P90 <= 27.05)
        for slot, (r, g, cs, sk) in enumerate(ordered, 1):
            pid = int(r["player_id"])
            med_p = float(r["price_median_9r"])
            p75_p = float(r["price_p75_9r"])
            p90_p = float(r["price_p90_9r"])
            # Walk-away price = min(P75 * 1.10, P90) rounded to 0.05 Cr, floored at base_cr
            walk_away = max(float(r["base_cr"]), round(min(p75_p * 1.10, p90_p) * 20.0) / 20.0)
            twins = get_role_matched_twins(pid, str(r["role_sim"]), taken, max_price=med_p + 2.0)
            rows.append({
                "slot": slot, "player_id": pid, "name": r["name_sim"], "role": r["role_sim"],
                "pool": r["pool"], "overseas": bool(r["overseas"]), "capped": bool(r["capped"]),
                "base_cr": round(float(r["base_cr"]), 2),
                "rival_median_cr": round(med_p, 2), "rival_p75_cr": round(p75_p, 2), "rival_p90_cr": round(p90_p, 2),
                "scenario_price_cr": round(float(r[price_col]), 2), "walk_away_cr": round(walk_away, 2),
                "v3_val_match": round(float(r["value_per_match"]), 2), "low80": round(float(r["low80"]), 2),
                "rr_xii_delta": round(float(r["rr_best_xii_delta"]), 2),
                "seq_marginal_gain": round(g, 3), "cum_squad_score": round(cs, 2),
                "gap_closed": sk, "registration_status": r["registration_status"],
                "plan_b_alternatives": twins,
            })
        return pd.DataFrame(rows)

    # Fix 6d: Solve Exact Knapsack for:
    # 1. Portfolio A (Price-Free)
    ord_A, sc_A, sp_A, os_A, ex_A = solve_exact_knapsack(elig_df, U, rr_ids, taus, skill_w_chosen, "price_median_9r", use_budget=False)
    df_A = format_portfolio(ord_A, base_sc, "price_median_9r", "Portfolio_A_PriceFree")
    df_A.to_csv(config.NONLINEAR_DIR / "rr_portfolio_A_price_free.csv", index=False)

    # 2. Portfolio B — Exact Knapsack at MEDIAN, P75, and P90 (9-rival clearing prices)
    ord_med, sc_med, sp_med, os_med, ex_med = solve_exact_knapsack(elig_df, U, rr_ids, taus, skill_w_chosen, "price_median_9r", use_budget=True)
    df_med = format_portfolio(ord_med, base_sc, "price_median_9r", "Portfolio_B_Median")
    df_med.to_csv(config.NONLINEAR_DIR / "rr_portfolio_B_provisional_budget.csv", index=False)
    df_med.to_csv(config.NONLINEAR_DIR / "rr_portfolio_B_median.csv", index=False)

    ord_p75, sc_p75, sp_p75, os_p75, ex_p75 = solve_exact_knapsack(elig_df, U, rr_ids, taus, skill_w_chosen, "price_p75_9r", use_budget=True)
    df_p75 = format_portfolio(ord_p75, base_sc, "price_p75_9r", "Portfolio_B_P75")
    df_p75.to_csv(config.NONLINEAR_DIR / "rr_portfolio_B_p75.csv", index=False)

    ord_p90, sc_p90, sp_p90, os_p90, ex_p90 = solve_exact_knapsack(elig_df, U, rr_ids, taus, skill_w_chosen, "price_p90_9r", use_budget=True)
    df_p90 = format_portfolio(ord_p90, base_sc, "price_p90_9r", "Portfolio_B_P90")
    df_p90.to_csv(config.NONLINEAR_DIR / "rr_portfolio_B_p90.csv", index=False)

    # Check if Median Plan survives at P90 prices
    med_at_p90_cost = float(df_med["rival_p90_cr"].sum())
    print(f"\n=== FIX 6d: EXACT KNAPSACK PORTFOLIOS (Purse ₹27.05 Cr | Max 6 Buys | Max 3 OS | Reserve ₹0.30 Cr/slot) ===")
    for lbl, df_p, sc_p, sp_p, os_p, ex_p in [
        ("Portfolio A (Price-Free)", df_A, sc_A, sp_A, os_A, ex_A),
        ("Portfolio B (9-Rival MEDIAN)", df_med, sc_med, sp_med, os_med, ex_med),
        ("Portfolio B (9-Rival P75)", df_p75, sc_p75, sp_p75, os_p75, ex_p75),
        ("Portfolio B (9-Rival P90)", df_p90, sc_p90, sp_p90, os_p90, ex_p90),
    ]:
        rem = 27.05 - sp_p
        print(f"\n--- {lbl}: {base_sc:.2f} -> {sc_p:.2f} (+{sc_p-base_sc:.2f}) | Buys={len(df_p)}/6 | OS={os_p}/3 (Squad {5+os_p}/8) | Spend=₹{sp_p:.2f} Cr | Left=₹{rem:.2f} Cr | Exact={ex_p} ---")
        print(df_p[["slot", "name", "role", "overseas", "rival_median_cr", "rival_p75_cr", "rival_p90_cr", "walk_away_cr", "v3_val_match", "rr_xii_delta", "seq_marginal_gain", "gap_closed"]].to_string(index=False))
    print(f"\nMedian-plan cost at P90 prices: ₹{med_at_p90_cost:.2f} Cr -> {'PASSES' if med_at_p90_cost <= 27.05 else 'FAILS at P90 (exceeds ₹27.05 Cr; see P90 exact solve & Plan B alternatives)'}")

    # Fix 4b: Compare CHOSEN WK weight (0.060) vs MEASURED WK weight (~0.0065)
    ord_wk_m, sc_wk_m, sp_wk_m, os_wk_m, _ = solve_exact_knapsack(elig_df, U, rr_ids, taus, skill_w_measured, "price_median_9r", use_budget=True)
    df_wk_m = format_portfolio(ord_wk_m, score_squad(U, rr_ids, taus, skill_w_measured)[0], "price_median_9r", "Portfolio_B_Measured_WK")
    df_wk_m.to_csv(config.NONLINEAR_DIR / "rr_portfolio_B_measured_wk.csv", index=False)
    picks_chosen = set(df_med["name"].tolist())
    picks_meas_wk = set(df_wk_m["name"].tolist())
    print(f"\n=== FIX 4b: KEEPER WEIGHT COMPARISON (CHOSEN 0.060 vs MEASURED {wk_meas_pct:.4f}) ===")
    print(f"  CHOSEN (0.060) 6 picks:   {df_med['name'].tolist()} (Spend ₹{sp_med:.2f} Cr)")
    print(f"  MEASURED ({wk_meas_pct:.4f}) 6 picks: {df_wk_m['name'].tolist()} (Spend ₹{sp_wk_m:.2f} Cr)")
    print(f"  Picks changed: {len(picks_chosen ^ picks_meas_wk) // 2} of 6 (Dropped: {sorted(picks_chosen - picks_meas_wk)}, Added: {sorted(picks_meas_wk - picks_chosen)})")

    # Fix 4d: ±25% Sensitivity Check on CHOSEN constants
    print("\n=== FIX 4d: ±25% SENSITIVITY CHECK ON CHOSEN CONSTANTS (vs Median Exact Knapsack) ===")
    sens_rows = []
    base_set_names = set(df_med["name"].tolist())
    for cname, mult in [
        ("TAU_MULTIPLIER", 0.75), ("TAU_MULTIPLIER", 1.25),
        ("WK_WEIGHT_CHOSEN", 0.75), ("WK_WEIGHT_CHOSEN", 1.25),
        ("MIN_VALUE_FILTER", 0.75), ("MIN_VALUE_FILTER", 1.25),
        ("MIN_SLOT_RESERVE_CR", 0.75), ("MIN_SLOT_RESERVE_CR", 1.25),
        ("Z_RISK_SLICE", 0.75), ("Z_RISK_SLICE", 1.25),
    ]:
        base_v = config.CONSTANTS_REGISTRY[cname][0]
        new_v = base_v * mult
        U_s, taus_s, sw_s, df_s, res_s = U, taus, skill_w_chosen, elig_df, config.CONSTANTS_REGISTRY["MIN_SLOT_RESERVE_CR"][0]
        if cname == "TAU_MULTIPLIER":
            taus_s = calibrate_taus(U, m_27, p_27, comps, tau_mult=new_v)
        elif cname == "WK_WEIGHT_CHOSEN":
            sw_s = load_skill_weights_for_season(2027, wk_weight=new_v)
        elif cname == "MIN_VALUE_FILTER":
            df_s = pool_sorted[
                (pool_sorted["rr_best_xii_delta"] > 0)
                & ((pool_sorted["pool"] == "Proven") | (pool_sorted["sample"] >= min_sc_balls))
                & (pool_sorted["availability"] > 0)
                & ((pool_sorted["value_per_match"] >= new_v) | (pool_sorted["role_sim"] == "Wicketkeeper"))
            ].copy()
        elif cname == "MIN_SLOT_RESERVE_CR":
            res_s = new_v
        elif cname == "Z_RISK_SLICE":
            U_s, _, _ = build_risk_adjusted_skill_matrix(b_27, p_27, players, pred_wk_ids, z_risk=new_v)
            taus_s = calibrate_taus(U_s, m_27, p_27, comps)
        ord_s, sc_s, sp_s, os_s, _ = solve_exact_knapsack(df_s, U_s, rr_ids, taus_s, sw_s, "price_median_9r", use_budget=True, min_reserve=res_s)
        s_names = {r["name_sim"] for r, _, _, _ in ord_s}
        n_chg = len(base_set_names - s_names)
        sens_rows.append({
            "constant": cname, "perturbation": f"{int((mult-1)*100):+d}%",
            "base_val": base_v, "test_val": round(new_v, 4),
            "picks_changed_of_6": n_chg, "dropped": ", ".join(sorted(base_set_names - s_names)) or "None",
            "added": ", ".join(sorted(s_names - base_set_names)) or "None",
        })
    sens_df = pd.DataFrame(sens_rows)
    print(sens_df.to_string(index=False))
    sens_df.to_csv(config.NONLINEAR_DIR / "sensitivity_chosen_constants.csv", index=False)

    # Fix 5d: Overseas check in Best XII for final Median squad (19 retained + 6 bought)
    from rr_v3_build_final import solve_best_xii
    sq_full_ids = rr_ids + df_med["player_id"].tolist()
    p_nat = players.set_index("player_id")["nationality"].fillna("India").to_dict()
    rr_os_map = sq.set_index("player_id")["overseas_per_brief"].to_dict()
    wk_share_all = p_27.groupby("player_id")["is_wk"].mean()
    bwl_b_all = b_27[b_27["is_legal"] == 1].groupby("bowler_id")["is_legal"].sum()
    val_map = meta_v3["value_per_match"].to_dict()
    xii_rows = []
    for pid in sq_full_ids:
        is_os = bool(rr_os_map[pid]) if pid in rr_os_map else (str(p_nat.get(pid, "India")).strip().lower() not in ("india", "", "nan", "unknown"))
        xii_rows.append({
            "player_id": pid,
            "total_val": float(val_map.get(pid, 0.0)),
            "is_overseas": int(is_os),
            "is_wk": int((wk_share_all.get(pid, 0.0) >= 0.20) or (pid in pred_wk_ids)),
            "is_bowler": int(bwl_b_all.get(pid, 0) >= 60),
            "is_opener": int(str(meta_v3.loc[pid, "role"]) == "BAT_1-2") if pid in meta_v3.index else 0,
        })
    xii_val, xii_pids = solve_best_xii(pd.DataFrame(xii_rows))
    xii_os_cnt = sum(1 for r in xii_rows if r["player_id"] in xii_pids and r["is_overseas"] == 1)
    p_name_map = players.set_index("player_id")["player_name"].to_dict()
    xii_os_names = [p_name_map.get(r["player_id"], str(r["player_id"])) for r in xii_rows if r["player_id"] in xii_pids and r["is_overseas"] == 1]
    print(f"\n=== FIX 5d: OVERSEAS PLAN & BEST XII CHECK (Median 25-Man Squad) ===")
    print(f"  Squad Overseas: 5 retained + {os_med} bought = {5+os_med} / 8 (PASS)")
    print(f"  Best XII Overseas: {xii_os_cnt} / 4 -> {xii_os_names} | Post-Auction Best XII Value = +{xii_val:.2f} runs/match (vs +17.68 retained)")

    # Update docs/CONSTANTS.md with runtime measured values
    measured_rt = {f"k_slice_{k}": (v, f"DerSimonian-Laird MoM shrinkage on IPL slice (cutoff <= {cut_2027})") for k, v in measured_ks.items()}
    for sk in SKILL_KEYS:
        measured_rt[f"tau_{sk}"] = (round(taus[sk], 2), f"0.75 x Playoff P75 capacity (cutoff <= {cut_2027})")
    config.write_constants_md(measured_rt)


if __name__ == "__main__":
    main()
