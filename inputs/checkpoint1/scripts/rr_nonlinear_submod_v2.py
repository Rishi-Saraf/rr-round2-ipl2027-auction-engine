#!/usr/bin/env python3
"""
Rajasthan Royals Nonlinear Submodular Squad-Graph Engine v2 (All 4 Shortcuts Fixed)
Fix 1: Measured per-slice Method-of-Moments k_slice + player-specific phase balls/match.
Fix 2: True per-slice posterior uncertainty (SE + debut translation error) -> risk-adjusted skill (no flat 0.65).
Fix 3: Leak-free out-of-sample team-standings backtest of Concave f(S) vs Linear Sum on IPL 2025 & IPL 2026.
Fix 4: Full numeric-feature NMF (~55 bat / ~52 bowl features) + strict same-role Style-Twin Backup Trees.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

import sys
sys.path.insert(0, "scripts")
from rr_v3_engine import (
    load_raw_tables, slice_by_cutoff, measure_w_phase, measure_domestic_translation,
    assign_roles, CHOSEN_CONSTANTS,
)

DATA_DIR = Path("/working_dir/c_8d68e3d5c3dc2806/data_r2/Round 2 Problem Statement & Data Pack")
INT_DIR = Path("/working_dir/c_8d68e3d5c3dc2806/intermediate")
OUT_DIR = Path("/working_dir/c_8d68e3d5c3dc2806/artifacts/file_generation/ttl=63d/output")
SQUAD_CSV = Path("/working_dir/c_8d68e3d5c3dc2806/skills/user/rr-auction-selector/08_rr_current_squad.csv")
PRED_CSV = Path("/working_dir/c_8d68e3d5c3dc2806/downloads/player_predictions_2027.csv")

# Stage 1 data-measured win weights (IPL+T20I+Domestic, 1,538 matches) + WK roster depth
SKILL_SPECS = [
    ("bowl_death",    "Bowl: Death (16-20)",        0.149, [1.0, 0.85, 0.35]),
    ("bat_death",     "Bat: Death / Finisher",      0.144, [1.0, 0.85, 0.50, 0.20]),
    ("bat_pp",        "Bat: Powerplay (1-6)",       0.130, [1.0, 1.00, 0.45]),
    ("bowl_mid_spin", "Bowl: Middle Spin (7-15)",   0.127, [1.0, 0.85, 0.35]),
    ("bat_mid_spin",  "Bat: Middle vs Spin (7-15)", 0.126, [1.0, 0.90, 0.70, 0.35]),
    ("bowl_pp_pace",  "Bowl: PP Pace (1-6)",        0.118, [1.0, 0.85, 0.35]),
    ("bowl_mid_pace", "Bowl: Middle Pace (7-15)",   0.103, [1.0, 0.80, 0.35]),
    ("bat_mid_pace",  "Bat: Middle vs Pace (7-15)", 0.097, [1.0, 0.90, 0.70, 0.35]),
    ("wk_depth",      "WK: Keeping Depth",          0.060, [1.0, 0.35, 0.05]),
]
SKILL_KEYS = [s[0] for s in SKILL_SPECS]
SKILL_LABELS = {s[0]: s[1] for s in SKILL_SPECS}
RAW_W = np.array([s[2] for s in SKILL_SPECS], dtype=float)
SKILL_W = dict(zip(SKILL_KEYS, RAW_W / RAW_W.sum()))
TOPK_W = {s[0]: np.array(s[3], dtype=float) for s in SKILL_SPECS}
TIER_SLICE_W = {"IPL": 1.0, "T20_WC": 0.65, "T20I": 0.60, "MAJOR_T20": 0.55, "SMAT": 0.35, "STATE_OTHER": 0.30}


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


def build_risk_adjusted_skill_matrix(b_tr: pd.DataFrame, p_tr: pd.DataFrame, players: pd.DataFrame, pred_wk_ids: set, z_risk: float = 0.6745):
    """Fixes 1 & 2: Strictly inside training data <= cutoff, measure per-slice MoM k_slice,
    player-specific phase balls/match, and exact posterior SE + debut translation error."""
    w_phase = measure_w_phase(b_tr)
    trans = measure_domestic_translation(b_tr, w_phase)
    bat_role, _, bwl_role, _, bwl_ps = assign_roles(b_tr, players)

    df = b_tr.copy()
    df["w_val"] = df["phase"].map(w_phase)
    df["is_spin"] = df["pace_or_spin"].fillna("").str.contains("spin", case=False)
    df["is_pace"] = ~df["is_spin"]
    df["sw"] = df["tier"].map(TIER_SLICE_W).fillna(0.30)

    # Ball-level values vs (tier, year, phase) par
    bf = df[df["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
    bf["bval_raw"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])
    # Finding 5: translate non-IPL deliveries via measured domestic offset & carry-over slope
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
    # Finding 5: translate non-IPL bowling runs & wickets via measured IPL debut carry-over slopes
    df["wval"] = np.where(
        df["tier"] == "IPL",
        df["wval_r"] + df["wval_w"],
        (df["wval_r"] * trans["bwl_slope_runs"] + df["wval_w"] * trans["bwl_slope_wkts"]) + np.where(df["is_legal"] == 1, trans["bwl_offset"] * 0.5, 0.0)
    )

    all_ids = sorted(set(bf["striker_id"].unique()) | set(df["bowler_id"].unique()))
    idx = pd.Index(all_ids, name="player_id")

    # Overall player per-ball hierarchical parent rate (IPL shrunk to translated domestic prior)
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
        # Player-specific phase balls per match (shrunk toward role average with 12-match prior)
        raw_b = g["is_ball_faced"].sum()
        s_raw_b = pd.Series(idx.map(raw_b).fillna(0.0), index=idx)
        s_role = pd.Series(idx.map(bat_role).fillna("7+"), index=idx)

        # Compute role average phase balls per match among IPL players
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

        mu_rate = (s_wv + k_sl * bat_parent) / (s_wn + k_sl)
        # True posterior SE + IPL debut translation error weighted by non-IPL share!
        non_ipl_sh = k_sl / (s_ipl + k_sl)
        se_rate = np.sqrt(s2_sl / (s_wn + k_sl) + (non_ipl_sh * trans["bat_resid_std"]) ** 2)
        # Risk-adjusted conservative rate (lower quartile z = 0.6745) vs MEASURED IPL 20th-pct replacement level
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

        mu_rate = (s_wv + k_sl * bwl_parent) / (s_wn + k_sl)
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

    # WK Depth with true uncertainty penalty (proven IPL WK >> uncapped domestic WK)
    wk_share = p_tr.groupby("player_id")["is_wk"].mean()
    is_wk = pd.Series(idx.map(lambda p: 1.0 if (wk_share.get(p, 0.0) >= 0.20 or p in pred_wk_ids) else 0.0), index=idx)
    wk_se = np.sqrt(1.2 / (bat_ipl_tot + 120.0) + ((120.0 / (bat_ipl_tot + 120.0)) * trans["bat_resid_std"]) ** 2)
    wk_val = np.clip((bat_parent - z_risk * wk_se + 0.35) * 14.0, 0.3, 6.0)
    U["wk_depth"] = (is_wk * wk_val).round(3)

    return U, measured_ks


def agg_squad_skill(U: pd.DataFrame, squad_ids: list[int], skill: str) -> float:
    valid = [p for p in squad_ids if p in U.index]
    if not valid:
        return 0.0
    vals = np.sort(U.loc[valid, skill].values)[::-1]
    tw = TOPK_W[skill]
    k = min(len(vals), len(tw))
    return float(np.sum(vals[:k] * tw[:k]))


def score_squad(U: pd.DataFrame, squad_ids: list[int], taus: dict) -> tuple[float, float, dict]:
    """Returns (concave_submod_score, linear_sum_score, per_skill_details)."""
    tot_conc, tot_lin = 0.0, 0.0
    det = {}
    for sk in SKILL_KEYS:
        cap = agg_squad_skill(U, squad_ids, sk)
        sat = 1.0 - np.exp(-cap / max(taus[sk], 1e-6))
        tot_conc += 100.0 * SKILL_W[sk] * sat
        tot_lin += 100.0 * SKILL_W[sk] * (cap / max(taus[sk], 1e-6))
        det[sk] = {"cap": cap, "sat": sat, "w_sat": 100.0 * SKILL_W[sk] * sat}
    return float(tot_conc), float(tot_lin), det


def calibrate_taus(U: pd.DataFrame, m_tr: pd.DataFrame, p_tr: pd.DataFrame, comps: pd.DataFrame) -> dict:
    ipl_ids = set(comps[comps["comp_name"].str.contains(r"\bIPL\b", case=False, na=False)]["comp_id"])
    ipl_m = m_tr[m_tr["comp_id"].isin(ipl_ids)].copy()
    po_m = ipl_m[ipl_m["stage"].fillna("").str.strip().str.lower().str.contains("qualifier|eliminator|final", regex=True)]
    po_pairs = set(zip(po_m["home_team_id"], po_m["year"])) | set(zip(po_m["away_team_id"], po_m["year"]))
    ipl_p11 = p_tr[(p_tr["match_id"].isin(ipl_m["match_id"])) & (p_tr["is_played"] == True)].merge(ipl_m[["match_id", "year"]], on="match_id", how="left")
    rows = []
    for (tid, yr), grp in ipl_p11.groupby(["team_id", "year"]):
        if (tid, yr) in po_pairs:
            top12 = grp["player_id"].value_counts().head(12).index.tolist()
            rows.append({sk: agg_squad_skill(U, top12, sk) for sk in SKILL_KEYS})
    po_df = pd.DataFrame(rows)
    return {sk: max(0.75 * float(po_df[sk].quantile(0.75)), 1.0) for sk in SKILL_KEYS}


def backtest_team_standings(bbb, matches, comps, players, p11, pred_wk_ids):
    """Fix 3: Strictly leak-free out-of-sample test of Concave f(S) vs Linear Sum on IPL 2025 & IPL 2026 standings."""
    ipl_ids = set(comps[comps["comp_name"].str.contains(r"\bIPL\b", case=False, na=False)]["comp_id"])
    print("=== FIX 3: LEAK-FREE OUT-OF-SAMPLE TEAM STANDINGS BACKTEST (IPL 2025 & IPL 2026) ===")
    bt_results = []
    for fold, cut, tyr in [("FoldA_IPL2025", "2024-12-31", 2025), ("FoldB_IPL2026", "2025-12-31", 2026)]:
        b_tr, m_tr, p_tr, max_d = slice_by_cutoff(bbb, matches, p11, cut)
        U_tr, _ = build_risk_adjusted_skill_matrix(b_tr, p_tr, players, pred_wk_ids)
        taus_tr = calibrate_taus(U_tr, m_tr, p_tr, comps)

        # Actual test-season IPL teams, squads (top-12 played), league win %, and playoff status
        m_te = matches[(matches["comp_id"].isin(ipl_ids)) & (matches["year"] == tyr) & (matches["win_team_id"].notna())].copy()
        lg_te = m_te[~m_te["stage"].fillna("").str.strip().str.lower().str.contains("qualifier|eliminator|final", regex=True)]
        po_te = m_te[m_te["stage"].fillna("").str.strip().str.lower().str.contains("qualifier|eliminator|final", regex=True)]
        po_teams = set(po_te["home_team_id"]) | set(po_te["away_team_id"])

        p11_te = p11[(p11["match_id"].isin(m_te["match_id"])) & (p11["is_played"] == True)]
        t_rows = []
        for tid in sorted(set(lg_te["home_team_id"]) | set(lg_te["away_team_id"])):
            tm_m = lg_te[(lg_te["home_team_id"] == tid) | (lg_te["away_team_id"] == tid)]
            wins = int((tm_m["win_team_id"] == tid).sum())
            win_pct = wins / max(len(tm_m), 1)
            squad12 = p11_te[p11_te["team_id"] == tid]["player_id"].value_counts().head(12).index.tolist()
            sc_c, sc_l, _ = score_squad(U_tr, squad12, taus_tr)
            t_rows.append({"team_id": tid, "wins": wins, "win_pct": win_pct, "playoff": int(tid in po_teams), "concave": sc_c, "linear": sc_l})
        tdf = pd.DataFrame(t_rows)
        rho_c = float(spearmanr(tdf["concave"], tdf["win_pct"]).statistic)
        rho_l = float(spearmanr(tdf["linear"], tdf["win_pct"]).statistic)
        po_hit_c = int(tdf.sort_values("concave", ascending=False).head(4)["playoff"].sum())
        po_hit_l = int(tdf.sort_values("linear", ascending=False).head(4)["playoff"].sum())
        print(f"  {fold} (max_train={max_d.strftime('%Y-%m-%d')}, n=10 teams): Concave rho={rho_c:+.3f} (Top-4 Playoff hits: {po_hit_c}/4) | Linear rho={rho_l:+.3f} (Top-4 Playoff hits: {po_hit_l}/4)")
        bt_results.append({"fold": fold, "max_train": max_d.strftime("%Y-%m-%d"), "concave_rho": round(rho_c, 3), "concave_po_hits": po_hit_c, "linear_rho": round(rho_l, 3), "linear_po_hits": po_hit_l})
    return bt_results


def fit_full_nmf_role_matched(bat_v: pd.DataFrame, bwl_v: pd.DataFrame):
    """Fix 4: Full numeric-feature NMF (~55 bat / ~52 bowl features, excluding raw volume counts)."""
    exclude_sub = ("player_id", "balls_faced", "innings", "runs_clean", "outs", "legal_balls", "runs_conceded", "wickets", "hp80_balls", "ko_balls", "top_tier_balls", "overs_2025_26", "v3_", "composite", "cautious", "raw_rar", "age", "dropped")

    def run_nmf(df):
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not any(e in c.lower() for e in exclude_sub)]
        sub = df[num_cols].copy()
        for c in num_cols:
            med = sub[c].median()
            sub[c] = sub[c].fillna(med if np.isfinite(med) else 0.0)
            lo, hi = np.quantile(sub[c], [0.05, 0.95])
            sub[c] = np.clip((sub[c] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        X = np.maximum(sub.values, 0.0) + 1e-6
        rng = np.random.default_rng(42)
        W = rng.uniform(0.1, 1.0, size=(X.shape[0], 6))
        H = rng.uniform(0.1, 1.0, size=(6, X.shape[1]))
        for _ in range(120):
            H *= (W.T @ X) / (W.T @ W @ H + 1e-9)
            W *= (X @ H.T) / (W @ H @ H.T + 1e-9)
        W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
        return pd.DataFrame(W, index=df["player_id"].values), len(num_cols)

    bat_emb, n_bf = run_nmf(bat_v)
    bwl_emb, n_wf = run_nmf(bwl_v)
    print(f"\n=== FIX 4: FULL-FEATURE NMF FIT ({n_bf} batting features, {n_wf} bowling features, 6 archetypes each) ===")
    return bat_emb, bwl_emb


def main():
    bbb, matches, comps, players, p11 = load_raw_tables()
    bat_v = pd.read_csv(INT_DIR / "batters_vectors.csv")
    bwl_v = pd.read_csv(INT_DIR / "bowlers_vectors.csv")
    ov = pd.read_csv(OUT_DIR / "v3_leaderboard_overall.csv")
    sc = pd.read_csv(OUT_DIR / "v3_leaderboard_scouting.csv")
    sq = pd.read_csv(SQUAD_CSV)
    pred = pd.read_csv(PRED_CSV)

    pred_wk_ids = set(pd.to_numeric(pred.loc[pred["role"] == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int))

    # Fix 3: Backtest Concave f(S) vs Linear Sum on IPL 2025 & 2026 standings
    bt_res = backtest_team_standings(bbb, matches, comps, players, p11, pred_wk_ids)

    # Fix 4: Full-feature NMF
    bat_emb, bwl_emb = fit_full_nmf_role_matched(bat_v, bwl_v)

    # Full 2026 Risk-Adjusted Skill Matrix (Fixes 1 & 2)
    U, measured_ks = build_risk_adjusted_skill_matrix(bbb, p11, players, pred_wk_ids)
    taus = calibrate_taus(U, matches, p11, comps)
    print("\n=== FIX 1: MEASURED PER-SLICE METHOD-OF-MOMENTS k_slice (IPL DATA) ===")
    for k, v in measured_ks.items():
        print(f"  {SKILL_LABELS[k]:28s}: k_slice = {v:5.1f} [MEASURED] | tau = {taus[k]:.2f}")

    rr_ids = sq["player_id"].tolist()
    base_sc, _, base_det = score_squad(U, rr_ids, taus)

    q_rows = []
    for sk in SKILL_KEYS:
        cap, sat = base_det[sk]["cap"], base_det[sk]["sat"]
        slope = 100.0 * SKILL_W[sk] * (1.0 / taus[sk]) * np.exp(-cap / taus[sk])
        q_rows.append({"skill_key": sk, "skill": SKILL_LABELS[sk], "win_wt_pct": round(100 * SKILL_W[sk], 1),
                       "rr_cap": round(cap, 2), "playoff_p75": round(taus[sk] / 0.75, 2),
                       "rr_sat_pct": round(100 * sat, 1), "query_slope": round(slope, 3)})
    q_df = pd.DataFrame(q_rows).sort_values("query_slope", ascending=False).reset_index(drop=True)
    q_df.to_csv(OUT_DIR / "rr_nonlinear_query_profile.csv", index=False)
    print(f"\n=== RR RETAINED 19-MAN RISK-ADJUSTED CONCAVE SCORE = {base_sc:.2f} / 100 ===")
    print(q_df.to_string(index=False))

    # Merge with 339 auction-pool candidates
    ov_i = ov.set_index("player_id")
    sc_i = sc.set_index("player_id")
    meta_v3 = pd.concat([
        ov_i[["name", "role", "pool", "nationality", "value_per_match", "low80", "sample", "availability", "rr_best_xii_delta"]],
        sc_i[["name", "role", "pool", "nationality", "value_per_match", "low80", "sample", "availability", "rr_best_xii_delta"]],
    ])
    meta_v3 = meta_v3[~meta_v3.index.duplicated(keep="first")]

    pred["rr_pid_int"] = pd.to_numeric(pred["rr_player_id"], errors="coerce")
    pool_df = pred.drop(columns=["player_id"]).merge(meta_v3.reset_index(), left_on="rr_pid_int", right_on="player_id", how="inner", suffixes=("_sim", "_v3"))
    pool_df = pool_df[~pool_df["player_id"].isin(set(rr_ids))].copy().reset_index(drop=True)
    pool_df["median_cr"] = pd.to_numeric(pool_df["median_cr"], errors="coerce").fillna(pool_df["base_cr"])
    pool_df["p90_cr"] = pd.to_numeric(pool_df["p90_cr"], errors="coerce").fillna(pool_df["median_cr"])
    pool_df["eff_price"] = np.maximum(pool_df["median_cr"], pool_df["base_cr"].fillna(0.3))

    deltas, top_skills = [], []
    for pid in pool_df["player_id"].values:
        nsc, _, ndet = score_squad(U, rr_ids + [int(pid)], taus)
        deltas.append(round(nsc - base_sc, 3))
        diffs = {sk: ndet[sk]["w_sat"] - base_det[sk]["w_sat"] for sk in SKILL_KEYS}
        bsk = max(diffs, key=diffs.get)
        top_skills.append(SKILL_LABELS[bsk] if diffs[bsk] > 1e-4 else "Depth / Insurance")
    pool_df["nonlinear_marginal_gain"] = deltas
    pool_df["primary_skill_closed"] = top_skills

    pool_sorted = pool_df.sort_values(["nonlinear_marginal_gain", "rr_best_xii_delta"], ascending=[False, False]).reset_index(drop=True)
    pool_sorted["fit_rank"] = np.arange(1, len(pool_sorted) + 1)
    pool_sorted.to_csv(OUT_DIR / "rr_nonlinear_candidate_rankings.csv", index=False)

    show_cols = ["fit_rank", "name_sim", "role_sim", "pool", "overseas", "eff_price", "p90_cr", "value_per_match", "low80", "rr_best_xii_delta", "nonlinear_marginal_gain", "primary_skill_closed"]
    print("\n=== TOP 18 AUCTION-POOL PLAYERS (FIXES 1-4 APPLIED: RISK-ADJUSTED NONLINEAR GAIN) ===")
    print(pool_sorted[show_cols].head(18).to_string(index=False))

    # Role-matched NMF style twin helper (Fix 4: strictly same role_sim!)
    pool_ids = set(pool_df["player_id"].tolist())
    name_map = pool_df.set_index("player_id")["name_sim"].to_dict()
    price_map = pool_df.set_index("player_id")["eff_price"].to_dict()
    ov_map = pool_df.set_index("player_id")["overseas"].to_dict()
    rsim_map = pool_df.set_index("player_id")["role_sim"].to_dict()

    def get_role_matched_twins(pid: int, role_sim: str, exclude_ids: set):
        is_bat = role_sim in ("Batter", "Wicketkeeper")
        emb = bat_emb if is_bat else bwl_emb
        if pid not in emb.index:
            return "N/A"
        v = emb.loc[pid].values
        # Strictly require SAME role_sim (WK->WK, Bowler->Bowler, Batter->Batter, All-Rounder->All-Rounder)
        cands = [c for c in pool_ids if c in emb.index and c != pid and c not in exclude_ids and rsim_map.get(c) == role_sim]
        if not cands:
            return "N/A"
        sims = emb.loc[cands].values @ v
        top_idx = np.argsort(-sims)[:2]
        return "; ".join(f"{name_map[cands[i]]} ({'OS' if ov_map[cands[i]] else 'IND'}, ₹{price_map[cands[i]]:.1f}Cr, sim={sims[i]:.2f})" for i in top_idx)

    # Sequential 6-slot Price-Free & Provisional Budget portfolios
    def run_seq(use_budget: bool, purse: float = 27.05):
        cur_sq = list(rr_ids)
        cur_sc, _, _ = score_squad(U, cur_sq, taus)
        rows, os_used, spent, taken = [], 0, 0.0, set(rr_ids)
        for slot in range(1, 7):
            max_aff = purse - spent - 0.30 * (6 - slot)
            _, _, cur_det = score_squad(U, cur_sq, taus)
            best_row, best_obj, best_gain, best_sk = None, -1e9, 0.0, ""
            for _, r in pool_sorted.iterrows():
                pid = int(r["player_id"])
                if pid in taken or (bool(r["overseas"]) and os_used >= 3):
                    continue
                if float(r["value_per_match"]) < -0.50 and r["role_sim"] != "Wicketkeeper":
                    continue
                price = float(r["eff_price"])
                if use_budget and price > max_aff:
                    continue
                nsc, _, ndet = score_squad(U, cur_sq + [pid], taus)
                gain = nsc - cur_sc
                if gain <= 1e-4:
                    continue
                obj = gain if not use_budget else gain / (price ** 0.35)
                if obj > best_obj:
                    diffs = {sk: ndet[sk]["w_sat"] - cur_det[sk]["w_sat"] for sk in SKILL_KEYS}
                    best_sk = SKILL_LABELS[max(diffs, key=diffs.get)]
                    best_obj, best_gain, best_row = obj, gain, r
            if best_row is None:
                break
            pid = int(best_row["player_id"])
            cur_sq.append(pid); cur_sc += best_gain; taken.add(pid)
            if bool(best_row["overseas"]): os_used += 1
            spent += float(best_row["eff_price"])
            twins = get_role_matched_twins(pid, str(best_row["role_sim"]), taken)
            rows.append({
                "slot": slot, "player_id": pid, "name": best_row["name_sim"], "role_sim": best_row["role_sim"],
                "pool": best_row["pool"], "overseas": bool(best_row["overseas"]),
                "prov_median_cr": round(float(best_row["eff_price"]), 2), "prov_p90_cr": round(float(best_row["p90_cr"]), 2),
                "v3_val_match": round(float(best_row["value_per_match"]), 2), "low80": round(float(best_row["low80"]), 2),
                "rr_xii_delta": round(float(best_row["rr_best_xii_delta"]), 2),
                "seq_marginal_gain": round(best_gain, 3), "cum_squad_score": round(cur_sc, 2),
                "gap_closed": best_sk, "role_matched_nmf_twins": twins,
            })
        return pd.DataFrame(rows), cur_sc, spent, os_used

    pf, scf, spf, osf = run_seq(False)
    pb, scb, spb, osb = run_seq(True)
    pf.to_csv(OUT_DIR / "rr_portfolio_A_price_free.csv", index=False)
    pb.to_csv(OUT_DIR / "rr_portfolio_B_provisional_budget.csv", index=False)

    print(f"\n=== UPDATED PORTFOLIO A (PRICE-FREE: {base_sc:.2f} -> {scf:.2f} [+{scf-base_sc:.2f}] | OS {osf}/3 | Prov ₹{spf:.2f} Cr) ===")
    print(pf[["slot", "name", "role_sim", "pool", "overseas", "prov_median_cr", "v3_val_match", "seq_marginal_gain", "gap_closed", "role_matched_nmf_twins"]].to_string(index=False))

    print(f"\n=== UPDATED PORTFOLIO B (PROVISIONAL ₹27.05 Cr: {base_sc:.2f} -> {scb:.2f} [+{scb-base_sc:.2f}] | OS {osb}/3 | Prov ₹{spb:.2f} Cr) ===")
    print(pb[["slot", "name", "role_sim", "pool", "overseas", "prov_median_cr", "v3_val_match", "seq_marginal_gain", "gap_closed", "role_matched_nmf_twins"]].to_string(index=False))


if __name__ == "__main__":
    main()
