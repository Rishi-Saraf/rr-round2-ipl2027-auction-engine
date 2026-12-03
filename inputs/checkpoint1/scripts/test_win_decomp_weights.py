#!/usr/bin/env python3
"""
Statistically measure skill weights w_j from match outcomes (2022-2026) across 3 training regimes:
  1. IPL only
  2. IPL + Full-Member T20Is / World Cups (tier-weighted)
  3. IPL + Full-Member T20Is / World Cups + Domestic SMAT & State Leagues (tier-weighted)
Evaluated strictly leak-free out-of-sample on IPL 2025 (train <= 2024) and IPL 2026 (train <= 2025).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize

import sys
sys.path.insert(0, "scripts")
from rr_v3_engine import load_raw_tables, measure_w_phase

DATA_DIR = Path("/working_dir/c_8d68e3d5c3dc2806/data_r2/Round 2 Problem Statement & Data Pack")
OUT_DIR = Path("/working_dir/c_8d68e3d5c3dc2806/artifacts/file_generation/ttl=63d/output")

# Measured tier weights from Joint Ridge calibration
TIER_W = {"IPL": 1.00, "T20_WC": 0.68, "T20I": 0.60, "MAJOR_T20": 0.55, "SMAT": 0.455, "STATE_OTHER": 0.426}

SKILLS = [
    ("bat_pp", "Bat: Powerplay (1-6)"),
    ("bat_mid_pace", "Bat: Middle vs Pace (7-15)"),
    ("bat_mid_spin", "Bat: Middle vs Spin (7-15)"),
    ("bat_death", "Bat: Death (16-20)"),
    ("bowl_pp_pace", "Bowl: PP Pace"),
    ("bowl_mid_spin", "Bowl: Middle Spin"),
    ("bowl_mid_pace", "Bowl: Middle Pace"),
    ("bowl_death", "Bowl: Death (16-20)"),
    ("wk_bat", "WK: Batting Contribution"),
    ("rhb_balance", "Struct: Top-6 Handedness Balance"),
]
SKILL_KEYS = [k for k, _ in SKILLS]


def build_team_match_table(bbb: pd.DataFrame, matches: pd.DataFrame, p11: pd.DataFrame, w_phase: dict):
    """Build one row per (match_id, team_id) with net runs above par in each orthogonal skill bucket."""
    df = bbb[bbb["win_team_id"].notna()].copy()
    df["w_val"] = df["phase"].map(w_phase)
    df["is_spin"] = df["pace_or_spin"].fillna("").str.contains("spin", case=False)
    df["is_pace"] = ~df["is_spin"]

    # Batting ball value vs (tier, year, phase) par
    bf = df[df["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
    bf["bval"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])

    # Bowling ball value vs (tier, year, phase) par
    df["par_br"] = df.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["par_bw"] = df.groupby(["tier", "year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["wval"] = (np.where(df["is_legal"] == 1, df["par_br"], 0.0) - df["bwl_runs"]) + df["w_val"] * (
        df["is_bwl_wkt"] - np.where(df["is_legal"] == 1, df["par_bw"], 0.0)
    )

    # Identify WKs per match from playing_eleven
    wk_pairs = set(zip(p11.loc[p11["is_wk"] == True, "match_id"], p11.loc[p11["is_wk"] == True, "player_id"]))
    bf["is_wk_bat"] = [((m, p) in wk_pairs) for m, p in zip(bf["match_id"], bf["striker_id"])]

    # Team batting buckets
    bat_pp = bf[bf["phase"] == "PP"].groupby(["match_id", "batting_team_id"])["bval"].sum()
    bat_mp = bf[(bf["phase"] == "MID") & bf["is_pace"]].groupby(["match_id", "batting_team_id"])["bval"].sum()
    bat_ms = bf[(bf["phase"] == "MID") & bf["is_spin"]].groupby(["match_id", "batting_team_id"])["bval"].sum()
    bat_de = bf[bf["phase"] == "DEATH"].groupby(["match_id", "batting_team_id"])["bval"].sum()
    wk_bat = bf[bf["is_wk_bat"]].groupby(["match_id", "batting_team_id"])["bval"].sum()

    # Structural top-6 handedness balance: 1 - |share_RHB - 0.5|*2 (peaks at 1.0 for 3 RHB + 3 LHB, 0.0 for all same hand)
    top6 = bf[bf["batting_order"] <= 6][["match_id", "batting_team_id", "striker_id", "batting_type"]].drop_duplicates()
    top6["is_rhb"] = top6["batting_type"].fillna("").str.contains("Right", case=False).astype(float)
    rhb_sh = top6.groupby(["match_id", "batting_team_id"])["is_rhb"].mean()
    rhb_bal = 1.0 - 2.0 * np.abs(rhb_sh - 0.5)

    # Team bowling buckets
    bwl_pp = df[(df["phase"] == "PP") & df["is_pace"]].groupby(["match_id", "bowling_team_id"])["wval"].sum()
    bwl_ms = df[(df["phase"] == "MID") & df["is_spin"]].groupby(["match_id", "bowling_team_id"])["wval"].sum()
    bwl_mp = df[(df["phase"] == "MID") & df["is_pace"]].groupby(["match_id", "bowling_team_id"])["wval"].sum()
    bwl_de = df[df["phase"] == "DEATH"].groupby(["match_id", "bowling_team_id"])["wval"].sum()

    # Assemble team-match frame
    m_valid = matches[matches["win_team_id"].notna() & matches["match_id"].isin(df["match_id"].unique())].copy()
    t1 = m_valid[["match_id", "tier", "year", "match_date", "home_team_id", "away_team_id", "win_team_id"]].rename(
        columns={"home_team_id": "team_id", "away_team_id": "opp_id"}
    )
    t2 = m_valid[["match_id", "tier", "year", "match_date", "away_team_id", "home_team_id", "win_team_id"]].rename(
        columns={"away_team_id": "team_id", "home_team_id": "opp_id"}
    )
    tm = pd.concat([t1, t2], ignore_index=True)
    tm["won"] = (tm["team_id"] == tm["win_team_id"]).astype(float)
    idx = pd.MultiIndex.from_frame(tm[["match_id", "team_id"]])

    tm["bat_pp"] = idx.map(bat_pp).fillna(0.0).values
    tm["bat_mid_pace"] = idx.map(bat_mp).fillna(0.0).values
    tm["bat_mid_spin"] = idx.map(bat_ms).fillna(0.0).values
    tm["bat_death"] = idx.map(bat_de).fillna(0.0).values
    tm["bowl_pp_pace"] = idx.map(bwl_pp).fillna(0.0).values
    tm["bowl_mid_spin"] = idx.map(bwl_ms).fillna(0.0).values
    tm["bowl_mid_pace"] = idx.map(bwl_mp).fillna(0.0).values
    tm["bowl_death"] = idx.map(bwl_de).fillna(0.0).values
    tm["wk_bat"] = idx.map(wk_bat).fillna(0.0).values
    tm["rhb_balance"] = idx.map(rhb_bal).fillna(0.5).values
    return tm


def fit_ridge_logit(X, y, sample_w, l2=10.0):
    mu = np.average(X, axis=0, weights=sample_w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=sample_w)) + 1e-8
    Xs = (X - mu) / sd

    def loss(p):
        z = np.clip(p[0] + Xs @ p[1:], -15, 15)
        pr = 1.0 / (1.0 + np.exp(-z))
        ll = -np.sum(sample_w * (y * np.log(pr + 1e-12) + (1 - y) * np.log(1 - pr + 1e-12))) / np.sum(sample_w)
        return ll + (l2 / np.sum(sample_w)) * np.sum(p[1:] ** 2)

    res = minimize(loss, np.zeros(X.shape[1] + 1), method="BFGS")
    return res.x, mu, sd


def eval_logit(params, mu, sd, X_te, y_te):
    Xs = (X_te - mu) / sd
    z = np.clip(params[0] + Xs @ params[1:], -15, 15)
    pr = 1.0 / (1.0 + np.exp(-z))
    logloss = float(-np.mean(y_te * np.log(pr + 1e-12) + (1 - y_te) * np.log(1 - pr + 1e-12)))
    acc = float(np.mean((pr >= 0.5) == (y_te >= 0.5)))
    # AUC via rank sum
    pos = pr[y_te == 1]
    neg = pr[y_te == 0]
    auc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    return {"auc": round(auc, 4), "logloss": round(logloss, 4), "acc": round(100 * acc, 1)}


def main():
    bbb, matches, comps, players, p11 = load_raw_tables()
    w_phase = measure_w_phase(bbb)
    tm = build_team_match_table(bbb, matches, p11, w_phase)

    regimes = {
        "1_IPL_Only": ["IPL"],
        "2_IPL_plus_T20I_WC": ["IPL", "T20_WC", "T20I"],
        "3_IPL_T20I_plus_Domestic": ["IPL", "T20_WC", "T20I", "SMAT", "STATE_OTHER"],
    }

    print("=== OUT-OF-SAMPLE IPL MATCH WIN PREDICTION (FOLD A: 2025, FOLD B: 2026) ===")
    for rname, tiers in regimes.items():
        res_str = []
        for fold, cut, tyr in [("FoldA_2025", "2024-12-31", 2025), ("FoldB_2026", "2025-12-31", 2026)]:
            tr = tm[(tm["match_date"] <= pd.Timestamp(cut)) & (tm["tier"].isin(tiers))]
            te = tm[(tm["tier"] == "IPL") & (tm["year"] == tyr)]
            w = tr["tier"].map(TIER_W).values
            p, mu, sd = fit_ridge_logit(tr[SKILL_KEYS].values, tr["won"].values, w)
            ev = eval_logit(p, mu, sd, te[SKILL_KEYS].values, te["won"].values)
            res_str.append(f"{fold}: AUC={ev['auc']:.4f}, LogLoss={ev['logloss']:.4f}, Acc={ev['acc']:.1f}% (n_tr={len(tr)//2}m)")
        print(f"  {rname:26s} | " + " | ".join(res_str))

    # Print standardized skill weights (1 SD impact on win log-odds, normalized to %) for all 3 regimes on full data
    print("\n=== STANDARDIZED SKILL WEIGHTS (% OF TOTAL EXPLAINED WIN SIGNAL, 2022-2026) ===")
    rows = []
    wt_dict = {}
    for rname, tiers in regimes.items():
        tr = tm[tm["tier"].isin(tiers)]
        w = tr["tier"].map(TIER_W).values
        p, mu, sd = fit_ridge_logit(tr[SKILL_KEYS].values, tr["won"].values, w)
        coefs = p[1:]
        pos_c = np.maximum(coefs, 0.0)
        pct = 100.0 * pos_c / max(np.sum(pos_c), 1e-8)
        wt_dict[rname] = (coefs, pct)

    for i, (k, lbl) in enumerate(SKILLS):
        rows.append({
            "skill": lbl,
            "IPL_beta": round(wt_dict["1_IPL_Only"][0][i], 3),
            "IPL_wt%": round(wt_dict["1_IPL_Only"][1][i], 1),
            "IPL+T20I_wt%": round(wt_dict["2_IPL_plus_T20I_WC"][1][i], 1),
            "All_incl_Dom_wt%": round(wt_dict["3_IPL_T20I_plus_Domestic"][1][i], 1),
        })
    wdf = pd.DataFrame(rows).sort_values("All_incl_Dom_wt%", ascending=False)
    print(wdf.to_string(index=False))
    wdf.to_csv(OUT_DIR / "stat_measured_skill_weights.csv", index=False)


if __name__ == "__main__":
    main()
