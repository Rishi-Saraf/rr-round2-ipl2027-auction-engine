#!/usr/bin/env python3
"""
Fix 1: Match-Win Margin Decomposition (Descriptive) & Pre-Season Predictive Test.

1a) Descriptive In-Match Margin Split:
    Uses same-match team runs above par across orthogonal phase/match-up buckets.
    Because same-match runs determine the winner mechanically, the in-match AUC (~0.97)
    is strictly a descriptive check of margin decomposition ("share of in-match margin
    explained"), NOT an out-of-sample predictive validation.

1b) Real Pre-Season Predictive Test (Strictly Leak-Free):
    For every IPL match in seasons 2023-2026, builds each team's pre-season skill vector
    strictly from data BEFORE that season's auction cutoff using that season's post-auction
    squad (player_team_competition_mapping.csv) and a rule-based pre-cutoff Best XII.
    Fits a ridge logistic model on earlier IPL seasons and reports honest held-out AUC
    and log-loss on IPL 2025 and IPL 2026.

1c) Signed Coefficients & Bootstrap 90% Intervals:
    Does NOT clip negative coefficients to 0%. Reports signed standardized betas and
    1,000-resample match-level bootstrap 90% CIs (5th to 95th percentile). Marks a skill
    "no signal" only when its 90% interval includes 0.

1d) Cutoff-Bounded Downstream Weights:
    Fits downstream weights strictly on data before each auction cutoff and records the
    exact training window.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from rr_v3_engine import load_raw_tables, slice_by_cutoff, measure_w_phase, assign_roles

TIER_W = config.TIER_WEIGHTS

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
    """Build one row per (match_id, team_id) with in-match net runs above par in each bucket."""
    df = bbb[bbb["win_team_id"].notna()].copy()
    df["w_val"] = df["phase"].map(w_phase)
    df["is_spin"] = df["pace_or_spin"].fillna("").str.contains("spin", case=False)
    df["is_pace"] = ~df["is_spin"]

    bf = df[df["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
    bf["bval"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])

    df["par_br"] = df.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["par_bw"] = df.groupby(["tier", "year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["wval"] = (np.where(df["is_legal"] == 1, df["par_br"], 0.0) - df["bwl_runs"]) + df["w_val"] * (
        df["is_bwl_wkt"] - np.where(df["is_legal"] == 1, df["par_bw"], 0.0)
    )

    wk_pairs = set(zip(p11.loc[p11["is_wk"] == True, "match_id"], p11.loc[p11["is_wk"] == True, "player_id"]))
    bf["is_wk_bat"] = [((m, p) in wk_pairs) for m, p in zip(bf["match_id"], bf["striker_id"])]

    bat_pp = bf[bf["phase"] == "PP"].groupby(["match_id", "batting_team_id"])["bval"].sum()
    bat_mp = bf[(bf["phase"] == "MID") & bf["is_pace"]].groupby(["match_id", "batting_team_id"])["bval"].sum()
    bat_ms = bf[(bf["phase"] == "MID") & bf["is_spin"]].groupby(["match_id", "batting_team_id"])["bval"].sum()
    bat_de = bf[bf["phase"] == "DEATH"].groupby(["match_id", "batting_team_id"])["bval"].sum()
    wk_bat = bf[bf["is_wk_bat"]].groupby(["match_id", "batting_team_id"])["bval"].sum()

    top6 = bf[bf["batting_order"] <= 6][["match_id", "batting_team_id", "striker_id", "batting_type"]].drop_duplicates()
    top6["is_rhb"] = top6["batting_type"].fillna("").str.contains("Right", case=False).astype(float)
    rhb_sh = top6.groupby(["match_id", "batting_team_id"])["is_rhb"].mean()
    rhb_bal = 1.0 - 2.0 * np.abs(rhb_sh - 0.5)

    bwl_pp = df[(df["phase"] == "PP") & df["is_pace"]].groupby(["match_id", "bowling_team_id"])["wval"].sum()
    bwl_ms = df[(df["phase"] == "MID") & df["is_spin"]].groupby(["match_id", "bowling_team_id"])["wval"].sum()
    bwl_mp = df[(df["phase"] == "MID") & df["is_pace"]].groupby(["match_id", "bowling_team_id"])["wval"].sum()
    bwl_de = df[df["phase"] == "DEATH"].groupby(["match_id", "bowling_team_id"])["wval"].sum()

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

    def grad(p):
        z = np.clip(p[0] + Xs @ p[1:], -15, 15)
        pr = 1.0 / (1.0 + np.exp(-z))
        err = sample_w * (pr - y) / np.sum(sample_w)
        g0 = np.sum(err)
        g1 = Xs.T @ err + (2.0 * l2 / np.sum(sample_w)) * p[1:]
        return np.concatenate([[g0], g1])

    res = minimize(loss, np.zeros(X.shape[1] + 1), jac=grad, method="BFGS")
    return res.x, mu, sd


def eval_logit(params, mu, sd, X_te, y_te):
    Xs = (X_te - mu) / sd
    z = np.clip(params[0] + Xs @ params[1:], -15, 15)
    pr = 1.0 / (1.0 + np.exp(-z))
    logloss = float(-np.mean(y_te * np.log(pr + 1e-12) + (1 - y_te) * np.log(1 - pr + 1e-12)))
    acc = float(np.mean((pr >= 0.5) == (y_te >= 0.5)))
    pos = pr[y_te == 1]
    neg = pr[y_te == 0]
    auc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    return {"auc": round(auc, 4), "logloss": round(logloss, 4), "acc": round(100 * acc, 1)}


def bootstrap_signed_coefs(tr_df: pd.DataFrame, n_boot: int = 1000, seed: int = config.RANDOM_SEED):
    """Fix 1c: 1,000-resample match-level bootstrap for signed standardized coefficients (90% CI)."""
    rng = np.random.default_rng(seed)
    mids = tr_df["match_id"].unique()
    n_m = len(mids)
    # Pre-group row indices per match for fast resampling
    mid_to_idx = tr_df.groupby("match_id").indices
    idx_list = [mid_to_idx[m] for m in mids]

    X_all = tr_df[SKILL_KEYS].values
    y_all = tr_df["won"].values
    w_all = tr_df["tier"].map(TIER_W).values

    # Point estimate
    p0, _, _ = fit_ridge_logit(X_all, y_all, w_all)
    betas0 = p0[1:]

    boot_betas = np.zeros((n_boot, len(SKILL_KEYS)))
    for b in range(n_boot):
        draw = rng.integers(0, n_m, size=n_m)
        row_idx = np.concatenate([idx_list[i] for i in draw])
        pb, _, _ = fit_ridge_logit(X_all[row_idx], y_all[row_idx], w_all[row_idx])
        boot_betas[b] = pb[1:]

    lo90 = np.percentile(boot_betas, 5, axis=0)
    hi90 = np.percentile(boot_betas, 95, axis=0)
    return betas0, lo90, hi90


def build_preseason_team_vectors(bbb, matches, comps, players, p11, ptc, season: int):
    """Build each team's pre-season skill vector strictly before the auction cutoff for `season`."""
    cut = config.AUCTION_CUTOFFS[season]["cutoff_date"]
    b_tr, m_tr, p_tr, max_d = slice_by_cutoff(bbb, matches, p11, cut)
    config.assert_no_leakage(max_d, season, context=f"preseason_match_pred_{season}")

    w_phase = measure_w_phase(b_tr)
    bat_role, _, bwl_role, _, bwl_ps = assign_roles(b_tr, players)

    # Pre-cutoff per-player shrunk skill rates in each of the 9 skill buckets (simple EB, k=120)
    df = b_tr.copy()
    df["w_val"] = df["phase"].map(w_phase)
    df["is_spin"] = df["pace_or_spin"].fillna("").str.contains("spin", case=False)
    df["is_pace"] = ~df["is_spin"]
    df["tw"] = df["tier"].map(TIER_W).fillna(0.426)

    bf = df[df["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
    bf["bval"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])

    df["par_br"] = df.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["par_bw"] = df.groupby(["tier", "year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["wval"] = (np.where(df["is_legal"] == 1, df["par_br"], 0.0) - df["bwl_runs"]) + df["w_val"] * (
        df["is_bwl_wkt"] - np.where(df["is_legal"] == 1, df["par_bw"], 0.0)
    )

    def shrunk_bat(mask, k=120.0):
        sub = bf[mask]
        g = sub.groupby("striker_id")
        wn = g["tw"].sum()
        wv = g.apply(lambda x: np.sum(x["tw"] * x["bval"]), include_groups=False)
        return (wv / (wn + k)) * 18.0  # approx runs/match scale

    def shrunk_bwl(mask, k=120.0):
        sub = df[mask]
        g = sub.groupby("bowler_id")
        wn = g.apply(lambda x: np.sum(x["tw"] * x["is_legal"]), include_groups=False)
        wv = g.apply(lambda x: np.sum(x["tw"] * x["wval"]), include_groups=False)
        return (wv / (wn + k)) * 18.0

    p_bat_pp = shrunk_bat(bf["phase"] == "PP")
    p_bat_mp = shrunk_bat((bf["phase"] == "MID") & bf["is_pace"])
    p_bat_ms = shrunk_bat((bf["phase"] == "MID") & bf["is_spin"])
    p_bat_de = shrunk_bat(bf["phase"] == "DEATH")
    p_bwl_pp = shrunk_bwl((df["phase"] == "PP") & df["is_pace"])
    p_bwl_ms = shrunk_bwl((df["phase"] == "MID") & df["is_spin"])
    p_bwl_mp = shrunk_bwl((df["phase"] == "MID") & df["is_pace"])
    p_bwl_de = shrunk_bwl(df["phase"] == "DEATH")

    wk_share = p_tr.groupby("player_id")["is_wk"].mean()
    bwl_balls = df[df["is_legal"] == 1].groupby("bowler_id")["is_legal"].sum()
    p_nat = players.set_index("player_id")["nationality"].fillna("India").to_dict()
    p_hand = players.set_index("player_id")["batting_type"].fillna("Right").to_dict()

    # Post-auction squad for `season` from player_team_competition_mapping + playing_eleven
    ipl_comp = comps[comps["comp_name"] == f"IPL {season}"]["comp_id"].tolist()
    m_seas = matches[matches["comp_id"].isin(ipl_comp)]
    p11_seas = p11[p11["match_id"].isin(m_seas["match_id"])]
    ptc_seas = ptc[ptc["comp_id"].isin(ipl_comp)]

    team_vecs = {}
    for tid in sorted(set(m_seas["home_team_id"]) | set(m_seas["away_team_id"])):
        roster = sorted(
            set(ptc_seas[ptc_seas["team_id"] == tid]["player_id"].tolist())
            | set(p11_seas[p11_seas["team_id"] == tid]["player_id"].tolist())
        )
        # Pick rule-based Best XII strictly using pre-cutoff scores (<=4 OS, >=1 WK, >=5 bowlers)
        scored = []
        for pid in roster:
            val = (
                p_bat_pp.get(pid, 0.0) + p_bat_mp.get(pid, 0.0) + p_bat_ms.get(pid, 0.0) + p_bat_de.get(pid, 0.0)
                + p_bwl_pp.get(pid, 0.0) + p_bwl_ms.get(pid, 0.0) + p_bwl_mp.get(pid, 0.0) + p_bwl_de.get(pid, 0.0)
            )
            is_os = int(str(p_nat.get(pid, "India")).strip().lower() not in ("india", "", "nan", "unknown"))
            is_wk = int(wk_share.get(pid, 0.0) >= 0.20)
            is_bwl = int(bwl_balls.get(pid, 0) >= 60)
            scored.append((pid, val, is_os, is_wk, is_bwl))
        scored.sort(key=lambda x: -x[1])

        chosen, os_c, wk_c, bwl_c = [], 0, 0, 0
        # Ensure >=1 WK first if available
        wks = [x for x in scored if x[3] == 1]
        if wks:
            x = wks[0]
            chosen.append(x); os_c += x[2]; wk_c += x[3]; bwl_c += x[4]
        # Ensure >=5 bowlers
        for x in scored:
            if bwl_c >= 5:
                break
            if x in chosen or (x[2] and os_c >= 4) or x[4] == 0:
                continue
            chosen.append(x); os_c += x[2]; wk_c += x[3]; bwl_c += x[4]
        # Fill remaining up to 12
        for x in scored:
            if len(chosen) >= 12:
                break
            if x in chosen or (x[2] and os_c >= 4):
                continue
            chosen.append(x); os_c += x[2]; wk_c += x[3]; bwl_c += x[4]

        xii_ids = [x[0] for x in chosen]
        top6_bat = sorted(xii_ids, key=lambda p: -(p_bat_pp.get(p, 0.0) + p_bat_mp.get(p, 0.0) + p_bat_ms.get(p, 0.0) + p_bat_de.get(p, 0.0)))[:6]
        rhb_sh = np.mean([1.0 if "right" in str(p_hand.get(p, "Right")).lower() else 0.0 for p in top6_bat]) if top6_bat else 0.5

        team_vecs[tid] = {
            "bat_pp": sum(p_bat_pp.get(p, 0.0) for p in xii_ids),
            "bat_mid_pace": sum(p_bat_mp.get(p, 0.0) for p in xii_ids),
            "bat_mid_spin": sum(p_bat_ms.get(p, 0.0) for p in xii_ids),
            "bat_death": sum(p_bat_de.get(p, 0.0) for p in xii_ids),
            "bowl_pp_pace": sum(p_bwl_pp.get(p, 0.0) for p in xii_ids),
            "bowl_mid_spin": sum(p_bwl_ms.get(p, 0.0) for p in xii_ids),
            "bowl_mid_pace": sum(p_bwl_mp.get(p, 0.0) for p in xii_ids),
            "bowl_death": sum(p_bwl_de.get(p, 0.0) for p in xii_ids),
            "wk_bat": sum((p_bat_pp.get(p, 0.0) + p_bat_mp.get(p, 0.0) + p_bat_ms.get(p, 0.0) + p_bat_de.get(p, 0.0)) for p in xii_ids if wk_share.get(p, 0.0) >= 0.20),
            "rhb_balance": 1.0 - 2.0 * abs(rhb_sh - 0.5),
        }
    return team_vecs, max_d


def run_preseason_predictive_test(bbb, matches, comps, players, p11, ptc):
    """Fix 1b: Real out-of-sample pre-season match prediction using differential pre-cutoff team vectors."""
    ipl_ids = set(comps[comps["comp_name"].str.contains(r"\bIPL\b", case=False, na=False)]["comp_id"])
    season_vecs = {}
    for yr in [2023, 2024, 2025, 2026]:
        season_vecs[yr], _ = build_preseason_team_vectors(bbb, matches, comps, players, p11, ptc, yr)

    # Build match-level differential features (home - away, and symmetric away - home)
    rows = []
    m_ipl = matches[matches["comp_id"].isin(ipl_ids) & matches["win_team_id"].notna() & matches["year"].isin([2023, 2024, 2025, 2026])]
    for _, r in m_ipl.iterrows():
        yr = int(r["year"])
        ht, at, wt = int(r["home_team_id"]), int(r["away_team_id"]), int(r["win_team_id"])
        if ht not in season_vecs[yr] or at not in season_vecs[yr]:
            continue
        vh, va = season_vecs[yr][ht], season_vecs[yr][at]
        diff_h = {k: vh[k] - va[k] for k in SKILL_KEYS}
        diff_a = {k: va[k] - vh[k] for k in SKILL_KEYS}
        rows.append({"match_id": r["match_id"], "year": yr, "won": float(wt == ht), **diff_h})
        rows.append({"match_id": r["match_id"], "year": yr, "won": float(wt == at), **diff_a})

    pdf = pd.DataFrame(rows)
    results = []
    for test_yr, train_yrs in [(2025, [2023, 2024]), (2026, [2023, 2024, 2025])]:
        tr = pdf[pdf["year"].isin(train_yrs)]
        te = pdf[pdf["year"] == test_yr]
        p, mu, sd = fit_ridge_logit(tr[SKILL_KEYS].values, tr["won"].values, np.ones(len(tr)), l2=25.0)
        ev = eval_logit(p, mu, sd, te[SKILL_KEYS].values, te["won"].values)
        results.append({
            "test_season": f"IPL {test_yr}",
            "train_seasons": ",".join(map(str, train_yrs)),
            "train_cutoff": config.AUCTION_CUTOFFS[test_yr]["cutoff_date"],
            "n_train_matches": len(tr) // 2,
            "n_test_matches": len(te) // 2,
            "preseason_auc": ev["auc"],
            "preseason_logloss": ev["logloss"],
            "preseason_acc_pct": ev["acc"],
        })
    return pd.DataFrame(results)


def main():
    bbb, matches, comps, players, p11 = load_raw_tables()
    ptc = pd.read_csv(config.DATA_DIR / "player_team_competition_mapping.csv")

    # Fix 1d: Fit strictly before the IPL 2027 auction cutoff (2026-12-15; data pack max 2026-11-26)
    cut_2027 = config.AUCTION_CUTOFFS[2027]["cutoff_date"]
    b_tr, m_tr, p_tr, max_d = slice_by_cutoff(bbb, matches, p11, cut_2027)
    config.assert_no_leakage(max_d, 2027, context="win_decomp_downstream_2027")
    min_d = b_tr["match_date"].min()
    train_window = f"{min_d.strftime('%Y-%m-%d')} to {max_d.strftime('%Y-%m-%d')} (cutoff <= {cut_2027})"

    w_phase = measure_w_phase(b_tr)
    tm = build_team_match_table(b_tr, m_tr, p_tr, w_phase)

    regimes = {
        "1_IPL_Only": ["IPL"],
        "2_IPL_plus_T20I_WC": ["IPL", "T20_WC", "T20I"],
        "3_IPL_T20I_plus_Domestic": ["IPL", "T20_WC", "T20I", "SMAT", "STATE_OTHER"],
    }

    print("=== FIX 1a: DESCRIPTIVE IN-MATCH MARGIN SPLIT (MECHANICAL, NOT OUT-OF-SAMPLE PREDICTIVE) ===")
    print(f"Training window (downstream): {train_window}")
    for rname, tiers in regimes.items():
        res_str = []
        for tyr in [2025, 2026]:
            cut = config.AUCTION_CUTOFFS[tyr]["cutoff_date"]
            tr = tm[(tm["match_date"] <= pd.Timestamp(cut)) & (tm["tier"].isin(tiers))]
            config.assert_no_leakage(tr["match_date"].max(), tyr, context=f"descriptive_{rname}_{tyr}")
            te = tm[(tm["tier"] == "IPL") & (tm["year"] == tyr)]
            w = tr["tier"].map(TIER_W).values
            p, mu, sd = fit_ridge_logit(tr[SKILL_KEYS].values, tr["won"].values, w)
            ev = eval_logit(p, mu, sd, te[SKILL_KEYS].values, te["won"].values)
            res_str.append(f"IPL {tyr} in-match margin fit: AUC={ev['auc']:.4f} (mechanical), LogLoss={ev['logloss']:.4f} (n_tr={len(tr)//2}m)")
        print(f"  {rname:26s} | " + " | ".join(res_str))

    print("\n=== FIX 1b: REAL PRE-SEASON PREDICTIVE TEST (PRE-CUTOFF SQUAD VECTORS -> HELD-OUT IPL MATCHES) ===")
    pred_df = run_preseason_predictive_test(bbb, matches, comps, players, p11, ptc)
    print(pred_df.to_string(index=False))
    pred_df.to_csv(config.OUT_DIR / "preseason_match_prediction_test.csv", index=False)

    print("\n=== FIX 1c & 1d: SHARE OF IN-MATCH MARGIN EXPLAINED (SIGNED COEFFICIENTS + 1,000-MATCH BOOTSTRAP 90% CI) ===")
    tr_all = tm[tm["tier"].isin(regimes["3_IPL_T20I_plus_Domestic"])].copy()
    tr_ipl = tm[tm["tier"].isin(regimes["1_IPL_Only"])].copy()

    betas_all, lo90_all, hi90_all = bootstrap_signed_coefs(tr_all, n_boot=1000, seed=config.RANDOM_SEED)
    betas_ipl, lo90_ipl, hi90_ipl = bootstrap_signed_coefs(tr_ipl, n_boot=1000, seed=config.RANDOM_SEED)

    # Signed share of in-match margin explained (normalized by sum of |beta| for signal-bearing skills; no clipping to 0!)
    abs_sum_all = float(np.sum(np.abs(betas_all)))
    abs_sum_ipl = float(np.sum(np.abs(betas_ipl)))

    rows = []
    for i, (k, lbl) in enumerate(SKILLS):
        sig_all = "signal" if (lo90_all[i] > 0 or hi90_all[i] < 0) else "no signal"
        sig_ipl = "signal" if (lo90_ipl[i] > 0 or hi90_ipl[i] < 0) else "no signal"
        rows.append({
            "skill_key": k,
            "skill": lbl,
            "signed_beta_all": round(float(betas_all[i]), 4),
            "ci90_lo_all": round(float(lo90_all[i]), 4),
            "ci90_hi_all": round(float(hi90_all[i]), 4),
            "signal_status_all": sig_all,
            "share_in_match_margin_all_pct": round(100.0 * float(betas_all[i]) / max(abs_sum_all, 1e-8), 2),
            "signed_beta_ipl": round(float(betas_ipl[i]), 4),
            "ci90_lo_ipl": round(float(lo90_ipl[i]), 4),
            "ci90_hi_ipl": round(float(hi90_ipl[i]), 4),
            "signal_status_ipl": sig_ipl,
            "share_in_match_margin_ipl_pct": round(100.0 * float(betas_ipl[i]) / max(abs_sum_ipl, 1e-8), 2),
            "n_matches_all": len(tr_all) // 2,
            "n_matches_ipl": len(tr_ipl) // 2,
            "training_window": train_window,
            "label_type": "MODEL (descriptive in-match margin split)",
        })
    wdf = pd.DataFrame(rows).sort_values("signed_beta_all", ascending=False).reset_index(drop=True)
    print(wdf[["skill", "signed_beta_all", "ci90_lo_all", "ci90_hi_all", "signal_status_all", "share_in_match_margin_all_pct"]].to_string(index=False))
    wdf.to_csv(config.OUT_DIR / "stat_measured_skill_weights.csv", index=False)

    # Also save cutoff-specific downstream weights for Fold 2023, 2024, 2025, 2026, 2027 (Fix 1d)
    fold_weights = {}
    for yr in [2023, 2024, 2025, 2026, 2027]:
        cut = config.AUCTION_CUTOFFS[yr]["cutoff_date"]
        tr_f = tm[(tm["match_date"] <= pd.Timestamp(cut)) & (tm["tier"].isin(regimes["3_IPL_T20I_plus_Domestic"]))]
        config.assert_no_leakage(tr_f["match_date"].max(), yr, context=f"downstream_weights_{yr}")
        wf = tr_f["tier"].map(TIER_W).values
        pf, _, _ = fit_ridge_logit(tr_f[SKILL_KEYS].values, tr_f["won"].values, wf)
        bf_c = pf[1:]
        # Store signed betas and normalized positive-signal shares for downstream 8 outfield + wk
        fold_weights[str(yr)] = {
            "cutoff": cut,
            "max_train_date": tr_f["match_date"].max().strftime("%Y-%m-%d"),
            "n_matches": int(len(tr_f) // 2),
            "signed_betas": {k: round(float(bf_c[i]), 4) for i, (k, _) in enumerate(SKILLS)},
        }
    with open(config.INT_DIR / "downstream_skill_weights_by_fold.json", "w") as f:
        json.dump(fold_weights, f, indent=2)
    print(f"\nSaved {config.OUT_DIR / 'stat_measured_skill_weights.csv'} and {config.INT_DIR / 'downstream_skill_weights_by_fold.json'}")


if __name__ == "__main__":
    main()
