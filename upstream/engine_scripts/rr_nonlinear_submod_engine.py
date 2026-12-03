import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import config
#!/usr/bin/env python3
"""
Rajasthan Royals Nonlinear Submodular Squad-Graph & Cross-Attention Engine (Full 4-Stage Pipeline)
Stage 1: Data-measured skill weights w_j (Match-Win Decomposition across IPL+T20I+Domestic)
         + Playoff vs Non-Playoff separation (50 IPL team-seasons)
         + Unsupervised NMF Archetypes (from ~70 features, for Style-Twin Backup Trees only)
Stage 2: Hierarchical Empirical Bayes player skill scoring in runs above replacement (+ domestic priors)
Stage 3: Concave Submodular Set Aggregation (1 - exp(-x/tau)) with Top-k slot caps (e.g., WK, Openers, Death)
Stage 4: Nonlinear Cross-Attention (Q_RR = w_j * g'_j(S_RR)), 6-slot sequential greedy optimization
         (Price-Free Pure Fit AND Provisional ₹27.05 Cr Test Portfolio), and NMF Style-Twin Backups.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, "scripts")
from rr_v3_engine import load_raw_tables, measure_w_phase

DATA_DIR = config.DATA_DIR
INT_DIR = config.INT_DIR
OUT_DIR = config.OUT_DIR
SQUAD_CSV = config.SQUAD_CSV
PRED_CSV = config.PRED_CSV

# Stage 1 measured weights from 1,538 IPL+T20I+Domestic matches (stat_measured_skill_weights.csv)
# Plus WK_Depth as explicit roster capacity weight (0.06 normalized alongside the 8 win-driving skills)
SKILL_SPECS = [
    ("bowl_death",    "Bowl: Death (16-20)",       0.149, [1.0, 0.85, 0.35]),
    ("bat_death",     "Bat: Death / Finisher",     0.144, [1.0, 0.85, 0.50, 0.20]),
    ("bat_pp",        "Bat: Powerplay (1-6)",      0.130, [1.0, 1.00, 0.45]),
    ("bowl_mid_spin", "Bowl: Middle Spin (7-15)",  0.127, [1.0, 0.85, 0.35]),
    ("bat_mid_spin",  "Bat: Middle vs Spin (7-15)",0.126, [1.0, 0.90, 0.70, 0.35]),
    ("bowl_pp_pace",  "Bowl: PP Pace (1-6)",       0.118, [1.0, 0.85, 0.35]),
    ("bowl_mid_pace", "Bowl: Middle Pace (7-15)",  0.103, [1.0, 0.80, 0.35]),
    ("bat_mid_pace",  "Bat: Middle vs Pace (7-15)",0.097, [1.0, 0.90, 0.70, 0.35]),
    ("wk_depth",      "WK: Keeping Depth",         0.060, [1.0, 0.35, 0.05]),  # Hard capacity: 1st huge, 2nd backup, 3rd ~0
]
SKILL_KEYS = [s[0] for s in SKILL_SPECS]
SKILL_LABELS = {s[0]: s[1] for s in SKILL_SPECS}
RAW_W = np.array([s[2] for s in SKILL_SPECS], dtype=float)
SKILL_W = dict(zip(SKILL_KEYS, RAW_W / RAW_W.sum()))
TOPK_W = {s[0]: np.array(s[3], dtype=float) for s in SKILL_SPECS}


def fit_nmf_numpy(X: np.ndarray, n_components: int = 5, n_iter: int = 120, seed: int = 42):
    """Pure-NumPy Multiplicative-Update Non-Negative Matrix Factorization (X >= 0)."""
    rng = np.random.default_rng(seed)
    X_pos = np.maximum(X, 0.0) + 1e-6
    n, m = X_pos.shape
    W = rng.uniform(0.1, 1.0, size=(n, n_components))
    H = rng.uniform(0.1, 1.0, size=(n_components, m))
    eps = 1e-9
    for _ in range(n_iter):
        H *= (W.T @ X_pos) / (W.T @ W @ H + eps)
        W *= (X_pos @ H.T) / (W @ H @ H.T + eps)
    # Row-normalize W for cosine style similarity
    norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-9
    return W / norms, H


def build_nmf_archetypes(bat_v: pd.DataFrame, bwl_v: pd.DataFrame):
    """Stage 1C: Unsupervised NMF on ~70 feature vectors purely for Style-Twin Backup Trees."""
    bat_cols = [
        "rae_per_100b", "unorthodoxy_score", "boundary_pct", "dot_pct", "rotation_123_pct",
        "deep_ring_pct", "clean_contact_pct", "false_shot_pct", "startup_rae_b1_10",
        "acceleration_slope", "rae_vs_pace", "rae_vs_spin", "rae_c2", "rae_c3",
        "pressure_final_score", "post_wicket_composure", "gear_shift_elasticity", "pitch_adaptation_iq",
    ]
    bwl_cols = [
        "econ_vs_par", "len_yorker_full_pct", "len_good_hard_pct", "bad_ball_pct",
        "variation_mix_pct", "dot_pct", "induced_false_shot_pct", "econ_vs_par_pp",
        "econ_vs_par_mid", "econ_vs_par_death", "wkt24_pp", "wkt24_mid", "wkt24_death",
        "econ_vs_par_c2", "econ_vs_par_c3", "pressure_final_score", "post_bndry_bounce_back", "in_over_plan_b_pct",
    ]

    def make_pos_matrix(df, cols):
        sub = df[cols].copy()
        for c in cols:
            med = sub[c].median()
            sub[c] = sub[c].fillna(med if np.isfinite(med) else 0.0)
            # Min-max to [0, 1] using 5th-95th pct clipping so NMF is robust & non-negative
            lo, hi = np.quantile(sub[c], [0.05, 0.95])
            sub[c] = np.clip((sub[c] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return sub.values

    Wb, Hb = fit_nmf_numpy(make_pos_matrix(bat_v, bat_cols), n_components=5)
    Ww, Hw = fit_nmf_numpy(make_pos_matrix(bwl_v, bwl_cols), n_components=5)

    # Auto-label top feature of each NMF archetype
    bat_arch_names = [f"BatStyle_{k+1}({bat_cols[int(np.argmax(Hb[k]))][:10]})" for k in range(5)]
    bwl_arch_names = [f"BwlStyle_{k+1}({bwl_cols[int(np.argmax(Hw[k]))][:10]})" for k in range(5)]

    bat_emb = pd.DataFrame(Wb, index=bat_v["player_id"].values, columns=[f"b_nmf_{i}" for i in range(5)])
    bat_dom = pd.Series([bat_arch_names[i] for i in np.argmax(Wb, axis=1)], index=bat_v["player_id"].values)
    bwl_emb = pd.DataFrame(Ww, index=bwl_v["player_id"].values, columns=[f"w_nmf_{i}" for i in range(5)])
    bwl_dom = pd.Series([bwl_arch_names[i] for i in np.argmax(Ww, axis=1)], index=bwl_v["player_id"].values)
    return bat_emb, bat_dom, bwl_emb, bwl_dom


def compute_hierarchical_skill_scores(bbb: pd.DataFrame, bat_v: pd.DataFrame, bwl_v: pd.DataFrame, pred: pd.DataFrame, w_phase: dict):
    """Stage 2: Hierarchical Empirical Bayes skill scoring in runs above replacement (+ domestic priors)."""
    df = bbb.copy()
    df["w_val"] = df["phase"].map(w_phase)
    df["is_spin"] = df["pace_or_spin"].fillna("").str.contains("spin", case=False)
    df["is_pace"] = ~df["is_spin"]

    # Ball-level values vs (tier, year, phase) par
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

    bat_i = bat_v.set_index("player_id")
    bwl_i = bwl_v.set_index("player_id")
    all_ids = sorted(set(bat_i.index) | set(bwl_i.index))

    # Player overall per-ball V3 skill (already includes domestic prior!)
    # Convert V3 value_per_match -> approx per-ball prior rate (divide by 18 balls for bat, 20 for bowl)
    bat_prior_pb = (bat_i["v3_value_per_match"].fillna(0.0) / 18.0).clip(-0.35, 0.35)
    bwl_prior_pb = (bwl_i["v3_value_per_match"].fillna(0.0) / 20.0).clip(-0.35, 0.35)

    # Tier weight for domestic slice evidence (IPL=1.0, T20I/WC=0.65, SMAT/State=0.35)
    tier_slice_w = {"IPL": 1.0, "T20_WC": 0.65, "T20I": 0.60, "MAJOR_T20": 0.55, "SMAT": 0.35, "STATE_OTHER": 0.30}
    bf["sw"] = bf["tier"].map(tier_slice_w).fillna(0.30)
    df["sw"] = df["tier"].map(tier_slice_w).fillna(0.30)

    def hier_bat_slice(mask_series, role_allow, typical_balls, k_slice=80.0):
        sub = bf[mask_series]
        g = sub.groupby("striker_id")
        wn = g["sw"].sum()
        wv = g.apply(lambda x: np.sum(x["sw"] * x["bval"]), include_groups=False)
        ipl_n = sub[sub["tier"] == "IPL"].groupby("striker_id")["is_ball_faced"].sum()

        s_wn = pd.Series(all_ids, index=all_ids).map(wn).fillna(0.0)
        s_wv = pd.Series(all_ids, index=all_ids).map(wv).fillna(0.0)
        s_ipl = pd.Series(all_ids, index=all_ids).map(ipl_n).fillna(0.0)
        s_pr = pd.Series(all_ids, index=all_ids).map(bat_prior_pb).fillna(-0.08)
        s_role = pd.Series(all_ids, index=all_ids).map(bat_i["v3_role"]).fillna("7+")
        s_tot_b = pd.Series(all_ids, index=all_ids).map(bat_i["balls_faced"]).fillna(0.0)

        # Hierarchical shrinkage toward player's own V3 overall per-ball skill!
        rate = (s_wv + k_slice * s_pr) / (s_wn + k_slice)
        # Convert to runs above replacement per match in that phase (replacement = -0.10 runs/ball)
        runs_abv_repl = np.maximum((rate + 0.10) * typical_balls, 0.0)
        # Apply role gate (so openers don't get full finisher credit unless they actually bat death/5-6)
        role_gate = np.where(s_role.isin(role_allow), 1.0, np.where(s_ipl >= 40, 0.5, 0.0))
        # Uncertainty damping for zero-IPL domestic scouts (honest translation discount)
        conf = np.where(s_ipl >= 60, 1.0, np.where(s_wn >= 30, 0.65, 0.0))
        active = np.where(s_tot_b >= 60, 1.0, 0.0)
        return (runs_abv_repl * role_gate * conf * active).round(3)

    def hier_bwl_slice(mask_series, ps_req, typical_balls, k_slice=90.0):
        sub = df[mask_series]
        g = sub.groupby("bowler_id")
        wn = g.apply(lambda x: np.sum(x["sw"] * x["is_legal"]), include_groups=False)
        wv = g.apply(lambda x: np.sum(x["sw"] * x["wval"]), include_groups=False)
        ipl_n = sub[sub["tier"] == "IPL"].groupby("bowler_id")["is_legal"].sum()

        s_wn = pd.Series(all_ids, index=all_ids).map(wn).fillna(0.0)
        s_wv = pd.Series(all_ids, index=all_ids).map(wv).fillna(0.0)
        s_ipl = pd.Series(all_ids, index=all_ids).map(ipl_n).fillna(0.0)
        s_pr = pd.Series(all_ids, index=all_ids).map(bwl_prior_pb).fillna(-0.08)
        s_ps = pd.Series(all_ids, index=all_ids).map(bwl_i["pace_or_spin"]).fillna("Pace")
        s_tot_b = pd.Series(all_ids, index=all_ids).map(bwl_i["legal_balls"]).fillna(0.0)

        rate = (s_wv + k_slice * s_pr) / (s_wn + k_slice)
        runs_abv_repl = np.maximum((rate + 0.10) * typical_balls, 0.0)
        ps_gate = np.where(ps_req is None, 1.0, np.where(s_ps == ps_req, 1.0, 0.0))
        conf = np.where(s_ipl >= 60, 1.0, np.where(s_wn >= 30, 0.65, 0.0))
        active = np.where(s_tot_b >= 60, 1.0, 0.0)
        return (runs_abv_repl * ps_gate * conf * active).round(3)

    U = pd.DataFrame(index=all_ids)
    U.index.name = "player_id"
    U["bat_pp"]        = hier_bat_slice(bf["phase"] == "PP", ["1-2", "3-4"], typical_balls=16.0)
    U["bat_mid_pace"]  = hier_bat_slice((bf["phase"] == "MID") & bf["is_pace"], ["3-4", "5-6"], typical_balls=12.0)
    U["bat_mid_spin"]  = hier_bat_slice((bf["phase"] == "MID") & bf["is_spin"], ["3-4", "5-6"], typical_balls=12.0)
    U["bat_death"]     = hier_bat_slice(bf["phase"] == "DEATH", ["5-6", "7+"], typical_balls=12.0)
    U["bowl_pp_pace"]  = hier_bwl_slice((df["phase"] == "PP") & df["is_pace"], "Pace", typical_balls=12.0)
    U["bowl_mid_spin"] = hier_bwl_slice((df["phase"] == "MID") & df["is_spin"], "Spin", typical_balls=18.0)
    U["bowl_mid_pace"] = hier_bwl_slice((df["phase"] == "MID") & df["is_pace"], "Pace", typical_balls=12.0)
    U["bowl_death"]    = hier_bwl_slice(df["phase"] == "DEATH", None, typical_balls=12.0)

    # WK Depth: baseline keeping ability (2.0 runs equiv) + batting quality above replacement
    pred_wk_ids = set(pd.to_numeric(pred.loc[pred["role"] == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int))
    is_wk = pd.Series(all_ids, index=all_ids).map(lambda p: 1.0 if ((p in bat_i.index and bat_i.loc[p, "is_wk_pct"] >= 0.20) or p in pred_wk_ids) else 0.0)
    wk_bat_q = np.clip(pd.Series(all_ids, index=all_ids).map(bat_i["v3_value_per_match"]).fillna(0.0) + 2.0, 0.5, 6.0)
    wk_conf = pd.Series(all_ids, index=all_ids).map(lambda p: 1.0 if (p in bat_i.index and bat_i.loc[p, "v3_sample"] >= 60) else 0.65)
    U["wk_depth"] = (is_wk * wk_bat_q * wk_conf).round(3)
    return U


def agg_squad_skill(U: pd.DataFrame, squad_ids: list[int], skill: str) -> float:
    """Top-k slot-capped raw capacity for a squad on a single skill."""
    vals = np.sort(U.loc[[p for p in squad_ids if p in U.index], skill].values)[::-1]
    tw = TOPK_W[skill]
    k = min(len(vals), len(tw))
    return float(np.sum(vals[:k] * tw[:k]))


def squad_submod_score(U: pd.DataFrame, squad_ids: list[int], taus: dict) -> tuple[float, dict]:
    """Stage 3: Concave Submodular Set Aggregation f(S) = 100 * sum_j w_j * (1 - exp(-C_j(S) / tau_j))."""
    per_skill = {}
    total = 0.0
    for sk in SKILL_KEYS:
        cap = agg_squad_skill(U, squad_ids, sk)
        sat = 1.0 - np.exp(-cap / max(taus[sk], 1e-6))
        per_skill[sk] = {"cap": cap, "sat": sat, "w_sat": 100.0 * SKILL_W[sk] * sat}
        total += 100.0 * SKILL_W[sk] * sat
    return float(total), per_skill


def main():
    bbb, matches, comps, players, p11 = load_raw_tables()
    bat_v = pd.read_csv(INT_DIR / "batters_vectors.csv")
    bwl_v = pd.read_csv(INT_DIR / "bowlers_vectors.csv")
    ov = pd.read_csv(OUT_DIR / "v3_leaderboard_overall.csv")
    sc = pd.read_csv(OUT_DIR / "v3_leaderboard_scouting.csv")
    sq = pd.read_csv(SQUAD_CSV)
    pred = pd.read_csv(PRED_CSV)

    w_phase = measure_w_phase(bbb)

    # Stage 1C: NMF Archetypes
    bat_emb, bat_dom, bwl_emb, bwl_dom = build_nmf_archetypes(bat_v, bwl_v)

    # Stage 2: Hierarchical Empirical Bayes Skill Matrix U (in runs above replacement)
    U = compute_hierarchical_skill_scores(bbb, bat_v, bwl_v, pred, w_phase)

    # Stage 1B: Playoff vs Non-Playoff Separation across all 50 IPL 2022-2026 team-seasons
    ipl_ids = set(comps[comps["comp_name"].str.contains(r"\bIPL\b", case=False, na=False)]["comp_id"])
    ipl_m = matches[matches["comp_id"].isin(ipl_ids)].copy()
    ipl_m["year"] = pd.to_datetime(ipl_m["match_date"]).dt.year
    po_m = ipl_m[ipl_m["stage"].fillna("").str.strip().str.lower().str.contains("qualifier|eliminator|final", regex=True)]
    po_pairs = set(zip(po_m["home_team_id"], po_m["year"])) | set(zip(po_m["away_team_id"], po_m["year"]))

    ipl_p11 = p11[(p11["match_id"].isin(ipl_m["match_id"])) & (p11["is_played"] == True)].merge(ipl_m[["match_id", "year"]], on="match_id", how="left")
    ts_rows = []
    for (tid, yr), grp in ipl_p11.groupby(["team_id", "year"]):
        top12 = grp["player_id"].value_counts().head(12).index.tolist()
        row = {"team_id": tid, "year": yr, "is_playoff": int((tid, yr) in po_pairs)}
        for sk in SKILL_KEYS:
            row[sk] = agg_squad_skill(U, top12, sk)
        ts_rows.append(row)
    ts_df = pd.DataFrame(ts_rows)

    po_df = ts_df[ts_df["is_playoff"] == 1]
    npo_df = ts_df[ts_df["is_playoff"] == 0]

    # Calibrate concave scale parameter tau_j = 0.75 * Playoff 75th-pct capacity
    # (so reaching Playoff 75th-pct puts you at 1 - exp(-1/0.75) = 73.6% saturation, leaving room for elite upgrades)
    taus = {}
    sep_rows = []
    for sk in SKILL_KEYS:
        m_po, m_npo = float(po_df[sk].mean()), float(npo_df[sk].mean())
        sd_pool = float(np.sqrt(0.5 * (po_df[sk].var(ddof=1) + npo_df[sk].var(ddof=1)))) + 1e-6
        cohen_d = (m_po - m_npo) / sd_pool
        p75_po = float(po_df[sk].quantile(0.75))
        taus[sk] = max(0.75 * p75_po, 1.0)
        sep_rows.append({
            "skill": SKILL_LABELS[sk], "win_weight_pct": round(100 * SKILL_W[sk], 1),
            "playoff_mean": round(m_po, 2), "non_playoff_mean": round(m_npo, 2),
            "cohen_d": round(cohen_d, 2), "playoff_p75": round(p75_po, 2), "tau": round(taus[sk], 2),
        })
    sep_df = pd.DataFrame(sep_rows)
    print("=== STAGE 1B: PLAYOFF vs NON-PLAYOFF SEPARATION (50 IPL TEAM-SEASONS) & CONCAVE TAU ===")
    print(sep_df.to_string(index=False))

    # Stage 3: RR Retained Squad Concave Evaluation & Nonlinear Attention Query Q_RR = w_j * g'_j(S_RR)
    rr_ids = sq["player_id"].tolist()
    base_score, base_det = squad_submod_score(U, rr_ids, taus)

    q_rows = []
    for sk in SKILL_KEYS:
        cap = base_det[sk]["cap"]
        sat = base_det[sk]["sat"]
        # Exact calculus derivative: d/dx [100 * w_j * (1 - exp(-x/tau))] = 100 * w_j / tau * exp(-cap/tau)
        slope = 100.0 * SKILL_W[sk] * (1.0 / taus[sk]) * np.exp(-cap / taus[sk])
        q_rows.append({
            "skill_key": sk, "skill": SKILL_LABELS[sk], "win_wt_pct": round(100 * SKILL_W[sk], 1),
            "rr_cap": round(cap, 2), "playoff_p75": round(taus[sk] / 0.75, 2),
            "rr_saturation_pct": round(100 * sat, 1), "nonlinear_query_slope": round(slope, 3),
        })
    q_df = pd.DataFrame(q_rows).sort_values("nonlinear_query_slope", ascending=False).reset_index(drop=True)
    q_df.to_csv(OUT_DIR / "rr_nonlinear_query_profile.csv", index=False)
    print(f"\n=== STAGE 3: RR RETAINED 19-MAN SQUAD CONCAVE SCORE = {base_score:.2f} / 100 ===")
    print(q_df.to_string(index=False))

    # Stage 4: Score every matched player in player_predictions_2027.csv by EXACT NONLINEAR MARGINAL GAIN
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

    # Compute exact marginal gain Delta_f(p | S_RR) and top skill closed for each candidate
    deltas, top_skills, nmf_styles = [], [], []
    for pid in pool_df["player_id"].values:
        new_sc, new_det = squad_submod_score(U, rr_ids + [int(pid)], taus)
        d_tot = new_sc - base_score
        deltas.append(round(d_tot, 3))
        diffs = {sk: new_det[sk]["w_sat"] - base_det[sk]["w_sat"] for sk in SKILL_KEYS}
        best_sk = max(diffs, key=diffs.get)
        top_skills.append(SKILL_LABELS[best_sk] if diffs[best_sk] > 1e-4 else "Depth / Insurance")
        if pid in bat_dom.index and str(meta_v3.loc[pid, "role"]).startswith("BAT"):
            nmf_styles.append(bat_dom.loc[pid])
        elif pid in bwl_dom.index:
            nmf_styles.append(bwl_dom.loc[pid])
        else:
            nmf_styles.append("Unclassified")

    pool_df["nonlinear_marginal_gain"] = deltas
    pool_df["primary_skill_closed"] = top_skills
    pool_df["nmf_archetype"] = nmf_styles
    pool_df["gain_per_cr_provisional"] = (pool_df["nonlinear_marginal_gain"] / pool_df["eff_price"]).round(3)

    # Helper: find Top 2 NMF Style-Twin Backups inside the auction pool
    pool_ids = set(pool_df["player_id"].tolist())
    name_map = pool_df.set_index("player_id")["name_sim"].to_dict()
    price_map = pool_df.set_index("player_id")["eff_price"].to_dict()
    ov_map = pool_df.set_index("player_id")["overseas"].to_dict()

    def get_style_twins(pid: int, is_bat: bool, exclude_ids: set):
        emb = bat_emb if is_bat else bwl_emb
        if pid not in emb.index:
            return "N/A"
        v = emb.loc[pid].values
        cand_ids = [c for c in pool_ids if c in emb.index and c != pid and c not in exclude_ids]
        if not cand_ids:
            return "N/A"
        M = emb.loc[cand_ids].values
        sims = M @ v
        top_idx = np.argsort(-sims)[:2]
        return "; ".join(f"{name_map[cand_ids[i]]} ({'OS' if ov_map[cand_ids[i]] else 'IND'}, ₹{price_map[cand_ids[i]]:.1f}Cr, sim={sims[i]:.2f})" for i in top_idx)

    # Sort full pool by Price-Free Nonlinear Marginal Gain
    pool_sorted = pool_df.sort_values(["nonlinear_marginal_gain", "rr_best_xii_delta"], ascending=[False, False]).reset_index(drop=True)
    pool_sorted["fit_rank"] = np.arange(1, len(pool_sorted) + 1)
    pool_sorted.to_csv(OUT_DIR / "rr_nonlinear_candidate_rankings.csv", index=False)

    show_cols = ["fit_rank", "name_sim", "role_sim", "pool", "overseas", "eff_price", "p90_cr", "value_per_match", "low80", "rr_best_xii_delta", "nonlinear_marginal_gain", "primary_skill_closed"]
    print("\n=== TOP 18 AUCTION-POOL PLAYERS BY PRICE-FREE NONLINEAR MARGINAL GAIN ===")
    print(pool_sorted[show_cols].head(18).to_string(index=False))

    # --- SEQUENTIAL 6-SLOT SUBMODULAR GREEDY OPTIMIZER ---
    # Portfolio A: Price-Free Pure Cricket Fit (6 slots, max 3 OS, updates squad graph dynamically!)
    # Portfolio B: Provisional ₹27.05 Cr Budget Test (6 slots, max 3 OS, leaves ₹0.30 Cr min per remaining slot)
    def run_sequential_portfolio(use_budget: bool, purse: float = 27.05):
        cur_sq = list(rr_ids)
        cur_sc, _ = squad_submod_score(U, cur_sq, taus)
        chosen_rows = []
        os_used = 0
        spent = 0.0
        taken = set(rr_ids)

        for slot in range(1, 7):
            rem_slots = 6 - slot
            max_afford = purse - spent - 0.30 * rem_slots
            best_row, best_obj, best_gain, best_sk = None, -1e9, 0.0, ""
            _, cur_det = squad_submod_score(U, cur_sq, taus)

            for _, r in pool_sorted.iterrows():
                pid = int(r["player_id"])
                if pid in taken:
                    continue
                is_os = bool(r["overseas"])
                if is_os and os_used >= 3:
                    continue
                # Filter out negative-skill noise traps unless WK backup
                if float(r["value_per_match"]) < -0.50 and r["role_sim"] != "Wicketkeeper":
                    continue
                price = float(r["eff_price"])
                if use_budget and price > max_afford:
                    continue
                new_sc, new_det = squad_submod_score(U, cur_sq + [pid], taus)
                gain = new_sc - cur_sc
                if gain <= 1e-4:
                    continue
                # Objective: pure marginal gain (Price-Free) OR gain adjusted gently for budget feasibility
                obj = gain if not use_budget else gain / (price ** 0.35)
                if obj > best_obj:
                    diffs = {sk: new_det[sk]["w_sat"] - cur_det[sk]["w_sat"] for sk in SKILL_KEYS}
                    best_sk = SKILL_LABELS[max(diffs, key=diffs.get)]
                    best_obj, best_gain, best_row = obj, gain, r

            if best_row is None:
                break
            pid = int(best_row["player_id"])
            cur_sq.append(pid)
            cur_sc += best_gain
            taken.add(pid)
            if bool(best_row["overseas"]):
                os_used += 1
            spent += float(best_row["eff_price"])
            is_bat = str(best_row["role_v3"]).startswith("BAT")
            twins = get_style_twins(pid, is_bat, taken)
            chosen_rows.append({
                "slot": slot, "player_id": pid, "name": best_row["name_sim"],
                "role_sim": best_row["role_sim"], "role_v3": best_row["role_v3"],
                "pool": best_row["pool"], "overseas": bool(best_row["overseas"]),
                "prov_median_cr": round(float(best_row["eff_price"]), 2),
                "prov_p90_cr": round(float(best_row["p90_cr"]), 2),
                "v3_val_match": round(float(best_row["value_per_match"]), 2),
                "rr_xii_delta": round(float(best_row["rr_best_xii_delta"]), 2),
                "seq_marginal_gain": round(best_gain, 3),
                "cum_squad_score": round(cur_sc, 2),
                "gap_closed": best_sk,
                "nmf_style_twins": twins,
            })
        return pd.DataFrame(chosen_rows), cur_sc, spent, os_used

    port_free, sc_free, sp_free, os_free = run_sequential_portfolio(use_budget=False)
    port_budg, sc_budg, sp_budg, os_budg = run_sequential_portfolio(use_budget=True, purse=27.05)

    port_free.to_csv(OUT_DIR / "rr_portfolio_A_price_free.csv", index=False)
    port_budg.to_csv(OUT_DIR / "rr_portfolio_B_provisional_budget.csv", index=False)

    print(f"\n=== PORTFOLIO A: PRICE-FREE PURE CRICKET FIT (Score: {base_score:.2f} -> {sc_free:.2f} [+{sc_free-base_score:.2f}] | OS: {os_free}/3 | Prov Cost: ₹{sp_free:.2f} Cr) ===")
    print(port_free[["slot", "name", "role_sim", "overseas", "prov_median_cr", "v3_val_match", "seq_marginal_gain", "gap_closed", "nmf_style_twins"]].to_string(index=False))

    print(f"\n=== PORTFOLIO B: PROVISIONAL ₹27.05 Cr TEST PORTFOLIO (Score: {base_score:.2f} -> {sc_budg:.2f} [+{sc_budg-base_score:.2f}] | OS: {os_budg}/3 | Prov Cost: ₹{sp_budg:.2f} Cr) ===")
    print(port_budg[["slot", "name", "role_sim", "overseas", "prov_median_cr", "prov_p90_cr", "v3_val_match", "seq_marginal_gain", "gap_closed", "nmf_style_twins"]].to_string(index=False))

    # Save JSON for visual HTML report
    with open(OUT_DIR / "_rr_nonlinear_summary.json", "w") as f:
        json.dump({
            "base_score": round(base_score, 2),
            "sep_table": sep_df.to_dict(orient="records"),
            "query_profile": q_df.to_dict(orient="records"),
            "top15_candidates": pool_sorted[show_cols].head(15).to_dict(orient="records"),
            "port_free": {"final_score": round(sc_free, 2), "cost": round(sp_free, 2), "os": os_free, "rows": port_free.to_dict(orient="records")},
            "port_budg": {"final_score": round(sc_budg, 2), "cost": round(sp_budg, 2), "os": os_budg, "rows": port_budg.to_dict(orient="records")},
        }, f, indent=2)


if __name__ == "__main__":
    main()
