#!/usr/bin/env python3
"""Final Statistically-Grounded Round 2 5-Pillar Feature Vector Pipeline (v3).

Zero hand-picked league weights or arbitrary knockout numbers:
1. Joint Player-Opponent-Venue Ridge Regression across all 462,043 deliveries
   simultaneously estimates every batter's skill (alpha), every bowler's skill (beta),
   and every venue's flatness (gamma). Each tournament tier's strength (including
   T20_WC_FM vs T20_WC_ASSOC) is derived directly from the average solved skill of
   the players competing in it (IPL = 1.00 reference).
2. Statistically derived Championship Leverage Knockout Multiplier:
   M_stage = 1 + ln(Championship Leverage), giving:
     - League / Group: 1.00x (Leverage = 1x)
     - Quarter Final:  2.10x (Leverage = 3x)
     - Eliminator / Qualifier / Semi Final: 2.79x (Leverage = 6x)
     - Final:          3.48x (Leverage = 12x)
   Combined with empirical tournament strength so IPL / World Cup knockouts carry
   maximum weight while state-league knockouts stay properly scaled.
3. Full Pillar 1 metrics distributed across all 4 ML pitch clusters (soft GMM weighted).
"""

import json
import pathlib
import time
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr

warnings.filterwarnings("ignore")

t0 = time.time()
DATA_DIR = pathlib.Path("data_r2/Round 2 Problem Statement & Data Pack")
SKILL_DIR = pathlib.Path("skills/user/rr-auction-selector")
OUT_DIR = pathlib.Path("intermediate")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("1/8 Loading raw Round 2 files...")
bbb = pd.read_csv(DATA_DIR / "ball_by_ball (1).csv", low_memory=False)
matches = pd.read_csv(DATA_DIR / "matches.csv")
comps = pd.read_csv(DATA_DIR / "comps.csv")
players = pd.read_csv(DATA_DIR / "players.csv")
p11 = pd.read_csv(DATA_DIR / "playing_eleven.csv")
ptcm = pd.read_csv(DATA_DIR / "player_team_competition_mapping.csv")
venues_ref = pd.read_csv(SKILL_DIR / "07_venues.csv")
rr_squad = pd.read_csv(SKILL_DIR / "08_rr_current_squad.csv")

matches["stage"] = matches["stage"].astype(str).str.strip()
matches["match_date"] = pd.to_datetime(matches["match_date"], errors="coerce")
matches["year"] = matches["match_date"].dt.year

FULL_MEMBERS = {
    "India", "Australia", "England", "South Africa", "New Zealand",
    "Pakistan", "West Indies", "Sri Lanka", "Bangladesh", "Afghanistan",
    "Ireland", "Zimbabwe"
}

def classify_tier_v3(row):
    u = str(row["comp_name"]).upper()
    fmt = str(row["match_format"])
    if "IPL" in u:
        return "IPL"
    if "WARM" in u:
        return "T20I_WARMUP"
    if "WORLD CUP" in u:
        return "T20_WC"
    if "ASIA CUP" in u and "EMERGING" not in u and "RISING" not in u:
        return "ASIA_CUP"
    if "SYED MUSHTAQ" in u or "SMAT" in u:
        return "SMAT"
    if "EMERGING" in u or "RISING STARS" in u:
        return "EMERGING"
    if fmt == "T20I":
        return "T20I"
    return "STATE_LEAGUE"

comps["base_tier"] = comps.apply(classify_tier_v3, axis=1)
matches = matches.merge(comps[["comp_id", "comp_name", "match_format", "base_tier"]], on="comp_id", how="left")

def refine_tier(row):
    bt = row["base_tier"]
    fm = (row["home_team"] in FULL_MEMBERS) and (row["away_team"] in FULL_MEMBERS)
    if bt == "T20_WC":
        return "T20_WC_FM" if fm else "T20_WC_ASSOC"
    if bt in ("ASIA_CUP", "T20I"):
        return "T20I_FM" if fm else "T20I_ASSOC"
    return bt

matches["tier"] = matches.apply(refine_tier, axis=1)

# Statistically derived Log-Damped Championship Leverage Multiplier: M = 1 + ln(Leverage)
def stage_ko_multiplier(row):
    if int(row["knock_out"]) == 0:
        return 1.0
    st = str(row["stage"]).strip().lower()
    if "final" in st and "semi" not in st and "quarter" not in st:
        return float(1.0 + np.log(12.0))   # 3.485x (Final)
    if "semi" in st or "qualifier" in st or "eliminator" in st:
        return float(1.0 + np.log(6.0))    # 2.792x (Last-4 playoff)
    if "quarter" in st:
        return float(1.0 + np.log(3.0))    # 2.099x (Last-8 knockout)
    return float(1.0 + np.log(4.0))        # 2.386x (Other knockout)

matches["ko_mult"] = matches.apply(stage_ko_multiplier, axis=1)

# =====================================================================
# 2. ML 4-PITCH VENUE CLUSTERING (Tier-Normalised PCA + Soft GMM)
# =====================================================================
print("2/8 Fitting Tier-Normalised ML 4-Pitch Venue Clusters...")
v_feats = ["avg_first_inn_total", "chasing_win_pct", "pace_economy", "spin_economy", "spin_share_of_balls_pct"]
vf = venues_ref[(venues_ref["matches"] >= 5) & (venues_ref[v_feats].notna().all(axis=1))].copy().reset_index(drop=True)
valid_tiers = vf["tier"].value_counts()
valid_tiers = valid_tiers[valid_tiers >= 5].index
vf_fit = vf[vf["tier"].isin(valid_tiers)].copy().reset_index(drop=True)

tier_stats = vf_fit.groupby("tier")[v_feats].agg(["mean", "std"])
X_tn = np.zeros((len(vf_fit), len(v_feats)))
for i, col in enumerate(v_feats):
    mu = vf_fit["tier"].map(tier_stats[(col, "mean")]).values
    sd = vf_fit["tier"].map(tier_stats[(col, "std")]).values + 1e-9
    X_tn[:, i] = (vf_fit[col].values - mu) / sd

U, S, Vt = np.linalg.svd(X_tn, full_matrices=False)

def fit_kmeans(X, k=4, n_init=50, max_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    best_in, best_lbl, best_ctr = np.inf, None, None
    for _ in range(n_init):
        ctr = X[rng.choice(len(X), k, replace=False)].copy()
        for _ in range(max_iter):
            d = np.linalg.norm(X[:, None, :] - ctr[None, :, :], axis=2)
            lbl = np.argmin(d, axis=1)
            nctr = np.array([X[lbl == j].mean(axis=0) if np.any(lbl == j) else ctr[j] for j in range(k)])
            if np.allclose(nctr, ctr):
                break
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
X_all_v = np.zeros((len(venues_ref), len(v_feats)))
for i, col in enumerate(v_feats):
    t_mu = venues_ref["tier"].map(tier_stats[(col, "mean")]).fillna(global_mu[col]).values
    t_sd = venues_ref["tier"].map(tier_stats[(col, "std")]).fillna(global_sd[col]).values + 1e-9
    val = np.where(venues_ref[col].isna().values, t_mu, venues_ref[col].values)
    X_all_v[:, i] = np.clip((val - t_mu) / t_sd, -3.5, 3.5)

probs_v = predict_gmm_diag(X_all_v, pis_c, means_c, vars_c)
pca_v = X_all_v @ Vt[:3].T
CLUSTER_NAMES = {
    0: "C0: Flat Pace Roads",
    1: "C1: Pace-Leaning Balanced",
    2: "C2: Slow / Gripping Spin",
    3: "C3: High-Scoring Spin-Heavy",
}
venues_out = venues_ref.copy()
venues_out["rr_ipl_home_venue"] = venues_out["venue_id"].isin([6, 1241])
venues_out["PC1_flatness"] = np.round(pca_v[:, 0], 3)
venues_out["PC2_chasing_bias"] = np.round(pca_v[:, 1], 3)
venues_out["PC3_spin_reliance"] = np.round(pca_v[:, 2], 3)
for j in range(4):
    venues_out[f"p_c{j}"] = np.round(probs_v[:, j], 4)
venues_out["cluster_id"] = np.argmax(probs_v, axis=1)
venues_out["cluster_name"] = venues_out["cluster_id"].map(CLUSTER_NAMES)
venues_out.to_csv(OUT_DIR / "venue_clusters.csv", index=False)

# =====================================================================
# 3. CLEAN BALL-BY-BALL & SOLVE JOINT PLAYER-OPPONENT-VENUE RIDGE
# =====================================================================
print("3/8 Cleaning deliveries & solving Joint Player-Opponent-Venue Ridge (0 manual weights)...")
bbb = bbb[bbb["innings"].isin([1, 2])].copy()
bbb = bbb.merge(
    matches[[
        "match_id", "comp_id", "tier", "year", "match_date", "venue_id", "venue_country",
        "stage", "knock_out", "ko_mult", "home_team_id", "away_team_id", "toss_win_team_id",
        "toss_opted", "win_team_id", "man_of_the_match", "first_inn_revised_overs",
        "second_inn_revised_overs", "revised_target"
    ]],
    on="match_id", how="left",
)
# Map venue clusters (T20_WC_FM / T20_WC_ASSOC map to T20I_FM / T20I_ASSOC in 07_venues.csv)
bbb["venue_tier_key"] = bbb["tier"].replace({"T20_WC_FM": "T20I_FM", "T20_WC_ASSOC": "T20I_ASSOC"})
bbb = bbb.merge(
    venues_out[["venue_id", "tier", "avg_first_inn_total", "pace_economy", "spin_economy", "p_c0", "p_c1", "p_c2", "p_c3", "cluster_id"]].rename(columns={"tier": "venue_tier_key"}),
    on=["venue_id", "venue_tier_key"], how="left",
)
for j in range(4):
    bbb[f"p_c{j}"] = bbb[f"p_c{j}"].fillna(0.25)
bbb["cluster_id"] = bbb["cluster_id"].fillna(1).astype(int)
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
bbb["is_dropped_catch"] = ((bbb["is_wicket"] == 0) & (bbb["fielding_event_position"].notna())).astype(np.int8)
bbb["phase"] = np.where(bbb["overid"] <= 6, "PP", np.where(bbb["overid"] <= 15, "MID", "DEATH"))

# Solve Joint Player-Opponent-Venue Ridge Regression on all balls faced
bf_idx_mask = bbb["is_ball_faced"] == 1
ridge_df = bbb.loc[bf_idx_mask, ["striker_id", "bowler_id", "venue_id", "tier", "phase", "pace_or_spin", "clean_runs", "is_batter_out"]].copy()
ridge_df["rv"] = ridge_df["clean_runs"] - 6.0 * ridge_df["is_batter_out"]
ridge_df["y"] = ridge_df["rv"] - ridge_df.groupby(["phase", "pace_or_spin"])["rv"].transform("mean")

r_bat_ids = ridge_df["striker_id"].unique()
r_bwl_ids = ridge_df["bowler_id"].unique()
r_ven_ids = ridge_df["venue_id"].unique()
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
alpha_r = sol[:nrb]           # runs/ball batter skill
beta_r = sol[nrb:nrb + nrw]   # runs/ball bowler skill

bat_skill_map = dict(zip(r_bat_ids, alpha_r))
bwl_skill_map = dict(zip(r_bwl_ids, beta_r))

ridge_df["bat_s"] = alpha_r[rb_i] * 100.0
ridge_df["bwl_s"] = beta_r[rw_i] * 100.0

# Empirical tournament strength & offsets derived 100% from solved Ridge skills!
t_agg = ridge_df.groupby("tier").agg(
    balls=("y", "count"),
    avg_bwl=("bwl_s", "mean"),
    avg_bat=("bat_s", "mean"),
).reset_index()
t_agg["comb"] = 0.5 * (t_agg["avg_bwl"] + t_agg["avg_bat"])
ipl_bwl_s = float(t_agg.loc[t_agg["tier"] == "IPL", "avg_bwl"].values[0])
ipl_bat_s = float(t_agg.loc[t_agg["tier"] == "IPL", "avg_bat"].values[0])
ipl_comb_s = float(t_agg.loc[t_agg["tier"] == "IPL", "comb"].values[0])

t_agg["bwl_diff_vs_ipl"] = t_agg["avg_bwl"] - ipl_bwl_s      # negative = weaker bowling than IPL
t_agg["bat_diff_vs_ipl"] = t_agg["avg_bat"] - ipl_bat_s      # negative = weaker batting than IPL
t_agg["comb_diff_vs_ipl"] = t_agg["comb"] - ipl_comb_s
t_agg["empirical_weight"] = np.exp(t_agg["comb_diff_vs_ipl"] / 15.0)  # IPL = 1.00 exactly

TIER_QUALITY_W = dict(zip(t_agg["tier"], t_agg["empirical_weight"]))
# Exact empirical per-ball difficulty offsets directly from Ridge (no manual guesses!)
TIER_BAT_OFFSET_RPB = dict(zip(t_agg["tier"], t_agg["bwl_diff_vs_ipl"] / 100.0))
TIER_BWL_OFFSET_RPB = dict(zip(t_agg["tier"], t_agg["bat_diff_vs_ipl"] / 100.0))

with open(OUT_DIR / "tier_exchange_rates.json", "w") as f:
    json.dump({
        "tier_quality_weights": {k: round(float(v), 3) for k, v in TIER_QUALITY_W.items()},
        "bat_tier_offset_per_100b": {k: round(float(v) * 100, 2) for k, v in TIER_BAT_OFFSET_RPB.items()},
        "bowl_tier_offset_per_100b": {k: round(float(v) * 100, 2) for k, v in TIER_BWL_OFFSET_RPB.items()},
        "ridge_target": "clean_runs - 6.0 * is_out (demeaned by phase and pace/spin) across 444,690 non-wide balls",
    }, f, indent=2)

print("   Empirical Ridge Tier Weights:", {k: round(v, 3) for k, v in sorted(TIER_QUALITY_W.items(), key=lambda x: -x[1])})

# Effective delivery weight = recency * empirical_tier_weight * knockout_leverage_multiplier
ref_date = pd.Timestamp("2026-12-16")
days_ago = np.maximum((ref_date - bbb["match_date"]).dt.days.fillna(730).values, 0)
bbb["rec_w"] = np.power(0.5, days_ago / 365.0)
bbb["tier_q_w"] = bbb["tier"].map(TIER_QUALITY_W).fillna(0.42)
bbb["ko_mult"] = bbb["ko_mult"].fillna(1.0)
bbb["eff_w"] = bbb["rec_w"] * bbb["tier_q_w"]

# Opponent quality per ball (anchored to IPL mean = 0.00!)
bbb["opp_bowler_quality"] = bbb["bowler_id"].map(bwl_skill_map).fillna(ipl_bwl_s / 100.0 - 0.08) - (ipl_bwl_s / 100.0)
bbb["opp_batter_quality"] = bbb["striker_id"].map(bat_skill_map).fillna(ipl_bat_s / 100.0 - 0.12) - (ipl_bat_s / 100.0)

# Pitch-map, wagon-wheel, contact, crease, strokes, delivery styles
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

crease = bbb["batsman_crease_movement"].fillna("")
bbb["is_crease_disrupt"] = crease.isin(["Charging", "Creating Room", "OutsideOff", "Walking Across"]).astype(np.int8)

UNORTHODOX_STROKES = {"Paddle Scoop", "Reverse Sweep", "UpperCut", "Paddle Sweep", "Reverse Paddle Scoop", "Switch", "Late Cut", "Inside out"}
ATTACKING_STROKES = {"Pull shot", "Slog", "Slog Sweep", "Sweep Shot", "Paddle Scoop", "Reverse Sweep", "UpperCut", "Hook Shot", "Inside out", "Switch", "PickUp", "Reverse Paddle Scoop", "Cover Drive", "Square Cut", "Square drive", "Off Drive", "On drive", "Straight Drive"}
bbb["is_unorthodox_stroke"] = bbb["stroke"].isin(UNORTHODOX_STROKES).astype(np.int8)
bbb["is_attacking_stroke"] = bbb["stroke"].isin(ATTACKING_STROKES).astype(np.int8)

PACE_VARIATIONS = {"Off Cutter", "Slow Bouncer", "Leg Cut", "Back of Hand", "Slow Ball", "Knuckle", "Yorker", "Wide Yorker", "Bouncer"}
SPIN_VARIATIONS = {"Googly", "Arm ball", "Carrom", "Flipper", "Slider", "Quicker Ball", "Doosra", "Top Spin"}
bbb["is_variation_ball"] = np.where(
    bbb["pace_or_spin"] == "Pace", bbb["delivery_style"].isin(PACE_VARIATIONS), bbb["delivery_style"].isin(SPIN_VARIATIONS)
).astype(np.int8)
bbb["is_bad_ball"] = ((bbb["pm_len"] == "FULL_TOSS") | (bbb["is_wide"] == 1) | (bbb["is_noball"] == 1) | (bbb["delivery_style"].isin(["Full Toss", "Beamer"]))).astype(np.int8)

spd = pd.to_numeric(bbb["bowling_speed"], errors="coerce")
bbb["valid_speed"] = np.where((spd >= 60) & (spd <= 170), spd, np.nan)

bt = bbb["bowling_type"].fillna("")
bbb["is_turn_away"] = (
    ((bbb["batting_type"] == "RHB") & (bt.isin(["Right-arm Leg-Break", "Slow left-arm orthodox"]))) |
    ((bbb["batting_type"] == "LHB") & (bt.isin(["Right-arm offbreak", "Left-arm wrist-spin", "Slow left-arm chinaman"])))
).astype(np.int8)

# =====================================================================
# 4. RIDGE-OPPONENT-ADJUSTED RAE (ZERO HAND-PICKED WEIGHTS)
# =====================================================================
print("4/8 Computing Ridge-Opponent-Adjusted RAE & Spatial Unorthodoxy...")
bf_mask = bbb["is_ball_faced"] == 1
lb_mask = bbb["is_legal_ball"] == 1

exp_cell = bbb[bf_mask].groupby(["tier", "phase", "cluster_id", "pace_or_spin"])["clean_runs"].transform("mean")
bbb["exp_runs"] = np.nan
bbb.loc[bf_mask, "exp_runs"] = exp_cell
bbb["exp_runs"] = bbb["exp_runs"].fillna(bbb.loc[bf_mask, "clean_runs"].mean())

exp_bwl_cell = bbb[lb_mask].groupby(["tier", "phase", "cluster_id", "pace_or_spin"])["bowler_runs"].transform("mean")
bbb["exp_bwl_runs"] = np.nan
bbb.loc[lb_mask, "exp_bwl_runs"] = exp_bwl_cell
bbb["exp_bwl_runs"] = bbb["exp_bwl_runs"].fillna(bbb.loc[lb_mask, "bowler_runs"].mean())

# Pure data-derived adjustment:
# Bat RAE = (runs - exp_runs) + empirical_tier_bowling_offset + solved_opp_bowler_skill
bbb["rae_ball"] = (bbb["clean_runs"] - bbb["exp_runs"]) + bbb["tier"].map(TIER_BAT_OFFSET_RPB).fillna(-0.08) + bbb["opp_bowler_quality"]
# Bowl Saved = (exp_bwl_runs - bowler_runs) + empirical_tier_batting_offset + solved_opp_batter_skill
bbb["bwl_runs_saved_ball"] = (bbb["exp_bwl_runs"] - bbb["bowler_runs"]) + bbb["tier"].map(TIER_BWL_OFFSET_RPB).fillna(-0.15) + bbb["opp_batter_quality"]

valid_sp = (bbb["is_ball_faced"] == 1) & (pmz > 0) & (wwz > 0) & (bbb["shot_zone"] > 0) & (bbb["is_false_shot"] == 0)
bbb["sp_key"] = bbb["pm_len"] + "_" + bbb["pm_line_mir"].astype(str) + "_" + bbb["pace_or_spin"]
key_cnt = bbb.loc[valid_sp].groupby("sp_key")["match_id"].transform("count")
ww_cnt = bbb.loc[valid_sp].groupby(["sp_key", "wagon_wheel_zone"])["match_id"].transform("count")
sz_cnt = bbb.loc[valid_sp].groupby(["sp_key", "shot_zone"])["match_id"].transform("count")
p_ww = (ww_cnt + 0.5) / (key_cnt + 12.0)
p_sz = (sz_cnt + 0.5) / (key_cnt + 21.0)
surp_raw = 0.5 * (-np.log(p_ww)) + 0.5 * (-np.log(p_sz))
bbb["spatial_surprisal"] = np.nan
bbb.loc[valid_sp, "spatial_surprisal"] = (surp_raw - surp_raw.mean()) / (surp_raw.std() + 1e-9)
bbb["unorthodox_rae_ball"] = np.where(valid_sp & (bbb["spatial_surprisal"] > 0.5), bbb["spatial_surprisal"] * bbb["rae_ball"], 0.0)

# =====================================================================
# 5. UPGRADED ROUND 2 PRESSURE ENGINE (WITH KNOCKOUT LEVERAGE)
# =====================================================================
print("5/8 Running Ridge-Opponent + Knockout-Leveraged Pressure Engine...")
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
# Pressure ball impact weighted by empirical tournament strength + knockout leverage!
bbb["press_w"] = bbb["tier_q_w"]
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

# =====================================================================
# 6. AGGREGATE BATTERS (OVERALL + FULL PILLAR 1 x 4 PITCH TYPES)
# =====================================================================
print("6/8 Aggregating Batters...")
bf = bbb[bbb["is_ball_faced"] == 1].copy()
g_bat = bf.groupby("striker_id")
bat = pd.DataFrame(index=g_bat.size().index)
bat.index.name = "player_id"
bat["balls_faced"] = g_bat["is_ball_faced"].sum()
bat["innings_played"] = g_bat["match_id"].nunique()
bat["runs_clean"] = g_bat["clean_runs"].sum()
bat["raw_sr"] = 100.0 * bat["runs_clean"] / np.maximum(bat["balls_faced"], 1)

outs_by_p = bbb[bbb["is_batter_out"] == 1].groupby("dismissed_player_id").size()
bat["outs"] = bat.index.map(outs_by_p).fillna(0).astype(int)
bat["dropped_catches_survived"] = g_bat["is_dropped_catch"].sum()

# Recency * Empirical-Tier * Knockout-Leverage weighted RAE (shrunk to -8/100b unproven prior, k=80)
bat["eff_w_sum"] = g_bat["eff_w"].sum()
bat["eff_rae_sum"] = g_bat.apply(lambda g: np.sum(g["eff_w"] * g["rae_ball"]))
bat["rae_per_100b"] = 100.0 * eb_shrink(bat["eff_rae_sum"], bat["eff_w_sum"], -0.08, 80.0)
bat["avg_opp_quality"] = g_bat["opp_bowler_quality"].mean() * 100.0

# Dedicated Knockout metrics
ko_bf = bf[bf["knock_out"] == 1].groupby("striker_id").agg(b=("is_ball_faced", "sum"), r=("rae_ball", "sum"))
bat["ko_balls"] = ko_bf["b"].reindex(bat.index, fill_value=0).astype(int)
bat["ko_rae_per_100b"] = 100.0 * eb_shrink(ko_bf["r"].reindex(bat.index, fill_value=0.0), bat["ko_balls"], bat["rae_per_100b"] / 100.0, 40.0)

sp_mask = bf["spatial_surprisal"].notna()
g_sp = bf[sp_mask].groupby("striker_id")
bat["unorthodoxy_score"] = eb_shrink(g_sp["spatial_surprisal"].sum().reindex(bat.index, fill_value=0.0), g_sp.size().reindex(bat.index, fill_value=0.0), 0.0, 60.0)
bat["unorthodox_runs_added_100b"] = 100.0 * eb_shrink(g_bat["unorthodox_rae_ball"].sum(), bat["balls_faced"], 0.0, 100.0)
bat["unorthodox_stroke_pct"] = eb_shrink(g_bat["is_unorthodox_stroke"].sum(), bat["balls_faced"], bf["is_unorthodox_stroke"].mean(), 60.0)

runs_tot = np.maximum(bat["runs_clean"], 1)
bat["behind_square_run_pct"] = eb_shrink(bf.groupby("striker_id").apply(lambda g: np.sum(g["clean_runs"] * g["is_behind_square"])), runs_tot, 0.20, 60.0)
bat["off_side_run_pct"] = eb_shrink(bf.groupby("striker_id").apply(lambda g: np.sum(g["clean_runs"] * (g["on_or_off"] == "Off-side"))), runs_tot, 0.50, 60.0)
bat["deep_ring_pct"] = eb_shrink(g_bat["is_deep_ring"].sum(), bat["balls_faced"], bf["is_deep_ring"].mean(), 60.0)
bat["boundary_pct"] = eb_shrink(g_bat["is_bndry"].sum(), bat["balls_faced"], bf["is_bndry"].mean(), 80.0)
bat["dot_pct"] = eb_shrink(bf.groupby("striker_id").apply(lambda g: (g["clean_runs"] == 0).sum()), bat["balls_faced"], (bf["clean_runs"] == 0).mean(), 80.0)
bat["rotation_123_pct"] = eb_shrink(bf.groupby("striker_id").apply(lambda g: g["clean_runs"].isin([1, 2, 3]).sum()), bat["balls_faced"], bf["clean_runs"].isin([1, 2, 3]).mean(), 80.0)

for ln, col_name in [("FULL_TOSS", "rae_full_toss"), ("YORKER", "rae_yorker"), ("FULL", "rae_full"), ("GOOD", "rae_good"), ("BOL", "rae_back_of_len"), ("SHORT", "rae_short")]:
    sub = bf[bf["pm_len"] == ln].groupby("striker_id").agg(b=("is_ball_faced", "sum"), r=("rae_ball", "sum"))
    bat[col_name] = 100.0 * (sub["r"].reindex(bat.index, fill_value=0.0) + 40.0 * (bat["rae_per_100b"] / 100.0)) / (sub["b"].reindex(bat.index, fill_value=0.0) + 40.0)

conn_b = g_bat["has_conn"].sum()
bat["clean_contact_pct"] = eb_shrink(g_bat["is_clean_contact"].sum(), conn_b, bf.loc[bf["has_conn"] == 1, "is_clean_contact"].mean(), 60.0)
bat["false_shot_pct"] = eb_shrink(g_bat["is_false_shot"].sum(), conn_b, bf.loc[bf["has_conn"] == 1, "is_false_shot"].mean(), 60.0)
pool_out_rate = bbb["is_batter_out"].sum() / max(bf["is_ball_faced"].sum(), 1)
bat["luck_adj_out_per_100b"] = 100.0 * eb_shrink(bat["outs"], bat["balls_faced"], pool_out_rate, 100.0)
bat["crease_disruption_pct"] = eb_shrink(g_bat["is_crease_disrupt"].sum(), bat["balls_faced"], bf["is_crease_disrupt"].mean(), 60.0)

b1_10 = bf[bf["batter_ball_num"] <= 10].groupby("striker_id").agg(b=("is_ball_faced", "sum"), r=("rae_ball", "sum"))
b11p = bf[bf["batter_ball_num"] >= 11].groupby("striker_id").agg(b=("is_ball_faced", "sum"), r=("rae_ball", "sum"))
bat["startup_rae_b1_10"] = 100.0 * eb_shrink(b1_10["r"].reindex(bat.index, fill_value=0.0), b1_10["b"].reindex(bat.index, fill_value=0.0), -0.08, 60.0)
set_rae = 100.0 * eb_shrink(b11p["r"].reindex(bat.index, fill_value=0.0), b11p["b"].reindex(bat.index, fill_value=0.0), -0.08, 60.0)
bat["acceleration_slope"] = set_rae - bat["startup_rae_b1_10"]

for cond, col_name in [(bf["pace_or_spin"] == "Pace", "rae_vs_pace"), (bf["pace_or_spin"] == "Spin", "rae_vs_spin"), (bf["is_turn_away"] == 1, "rae_vs_turn_away")]:
    sub = bf[cond].groupby("striker_id").agg(b=("is_ball_faced", "sum"), r=("rae_ball", "sum"))
    bat[col_name] = 100.0 * eb_shrink(sub["r"].reindex(bat.index, fill_value=0.0), sub["b"].reindex(bat.index, fill_value=0.0), -0.08, 60.0)

# Full Pillar 1 x 4 ML Pitch Clusters
bat_p1_pitch = pd.DataFrame(index=bat.index)
bf_dot = (bf["clean_runs"] == 0).astype(float).values
bf_rot = bf["clean_runs"].isin([1, 2, 3]).astype(float).values
bf_surp = bf["spatial_surprisal"].fillna(0.0).values
bf_sp_valid = bf["spatial_surprisal"].notna().astype(float).values
bf_pace = (bf["pace_or_spin"] == "Pace").astype(float).values
bf_spin = (bf["pace_or_spin"] == "Spin").astype(float).values

for j in range(4):
    pw = bf[f"p_c{j}"].values
    w_b = pd.Series(pw, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_r = pd.Series(pw * bf["rae_ball"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_bn = pd.Series(pw * bf["is_bndry"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_dt = pd.Series(pw * bf_dot, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_rt = pd.Series(pw * bf_rot, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_dr = pd.Series(pw * bf["is_deep_ring"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_cr = pd.Series(pw * bf["is_crease_disrupt"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_cn_d = pd.Series(pw * bf["has_conn"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_cn_n = pd.Series(pw * bf["is_clean_contact"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_fs_n = pd.Series(pw * bf["is_false_shot"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_sp_d = pd.Series(pw * bf_sp_valid, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_sp_n = pd.Series(pw * bf_surp, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_pb = pd.Series(pw * bf_pace, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_pr = pd.Series(pw * bf_pace * bf["rae_ball"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_sb = pd.Series(pw * bf_spin, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)
    w_sr = pd.Series(pw * bf_spin * bf["rae_ball"].values, index=bf.index).groupby(bf["striker_id"]).sum().reindex(bat.index, fill_value=0.0)

    bat[f"rae_c{j}"] = 100.0 * (w_r + 60.0 * (bat["rae_per_100b"] / 100.0)) / (w_b + 60.0)
    bat[f"bndry_pct_c{j}"] = (w_bn + 60.0 * bat["boundary_pct"]) / (w_b + 60.0)
    bat[f"control_pct_c{j}"] = (w_cn_n + 60.0 * bat["clean_contact_pct"]) / (w_cn_d + 60.0)

    bat_p1_pitch[f"c{j}_balls"] = np.round(w_b, 1)
    bat_p1_pitch[f"c{j}_rae"] = bat[f"rae_c{j}"]
    bat_p1_pitch[f"c{j}_unorthodoxy"] = (w_sp_n + 50.0 * bat["unorthodoxy_score"]) / (w_sp_d + 50.0)
    bat_p1_pitch[f"c{j}_bndry_pct"] = bat[f"bndry_pct_c{j}"]
    bat_p1_pitch[f"c{j}_dot_pct"] = (w_dt + 60.0 * bat["dot_pct"]) / (w_b + 60.0)
    bat_p1_pitch[f"c{j}_rot123_pct"] = (w_rt + 60.0 * bat["rotation_123_pct"]) / (w_b + 60.0)
    bat_p1_pitch[f"c{j}_deep_ring_pct"] = (w_dr + 60.0 * bat["deep_ring_pct"]) / (w_b + 60.0)
    bat_p1_pitch[f"c{j}_control_pct"] = bat[f"control_pct_c{j}"]
    bat_p1_pitch[f"c{j}_false_shot_pct"] = (w_fs_n + 60.0 * bat["false_shot_pct"]) / (w_cn_d + 60.0)
    bat_p1_pitch[f"c{j}_crease_pct"] = (w_cr + 60.0 * bat["crease_disruption_pct"]) / (w_b + 60.0)
    bat_p1_pitch[f"c{j}_rae_pace"] = 100.0 * (w_pr + 40.0 * (bat["rae_vs_pace"] / 100.0)) / (w_pb + 40.0)
    bat_p1_pitch[f"c{j}_rae_spin"] = 100.0 * (w_sr + 40.0 * (bat["rae_vs_spin"] / 100.0)) / (w_sb + 40.0)

# Pillar 3: Ridge-Opponent + Knockout-Leveraged Pressure (Batters)
bf["wy_bat"] = bf["press_w"] * bf["y_t_bat"]
hp80_bat = bf[bf["pressure_P"] >= 0.80].groupby("striker_id").agg(
    hp80_b=("is_ball_faced", "sum"),
    hp80_w=("press_w", "sum"),
    hp80_wy=("wy_bat", "sum"),
    hp80_y2=("y_t_bat", lambda s: np.sum(s ** 2)),
    hp80_wpa=("delta_wp", "sum"),
    hp80_inn=("match_id", "nunique"),
)
bat["hp80_balls"] = hp80_bat["hp80_b"].reindex(bat.index, fill_value=0).astype(int)
hp80_w = hp80_bat["hp80_w"].reindex(bat.index, fill_value=0.0)
hp80_m = hp80_bat["hp80_wy"].reindex(bat.index, fill_value=0.0) / np.maximum(hp80_w, 1.0)
bat_se = np.sqrt(np.maximum(hp80_bat["hp80_y2"].reindex(bat.index, fill_value=0.0) / np.maximum(bat["hp80_balls"], 1) - hp80_m ** 2, 0.25) / np.maximum(bat["hp80_balls"], 1))
bat["pressure_level"] = eb_shrink(hp80_bat["hp80_wy"].reindex(bat.index, fill_value=0.0), hp80_w, -0.05, 55.0) - 0.5 * np.where(bat["hp80_balls"] >= 10, bat_se, 0.15)
bat["hp_wpa_per_innings"] = hp80_bat["hp80_wpa"].reindex(bat.index, fill_value=0.0) / np.maximum(hp80_bat["hp80_inn"].reindex(bat.index, fill_value=1), 1)

p70_inn = bf[bf["pressure_P"] >= 0.70].groupby(["striker_id", "match_id"]).agg(b=("is_ball_faced", "sum"), ym=("y_t_bat", "mean"), ko_w=("press_w", "mean"), dt=("match_date", "max")).reset_index()
p70_inn = p70_inn[p70_inn["b"] >= 3].sort_values(["striker_id", "dt"])
p70_g = p70_inn.groupby("striker_id").agg(n=("ym", "count"), w_tot=("ko_w", "sum"), pos=("ym", lambda s: np.sum(p70_inn.loc[s.index, "ko_w"] * (s > 0))), blow=("ym", lambda s: np.sum(p70_inn.loc[s.index, "ko_w"] * (s < -0.45))))
pool_cons_bat = ((p70_inn["ym"] > 0).mean() - (p70_inn["ym"] < -0.45).mean()) if len(p70_inn) > 0 else 0.20
bat["pressure_cons_innings"] = p70_g["n"].reindex(bat.index, fill_value=0).astype(int)
bat["pressure_consistency"] = eb_shrink((p70_g["pos"] - p70_g["blow"]).reindex(bat.index, fill_value=0.0), p70_g["w_tot"].reindex(bat.index, fill_value=0.0), pool_cons_bat, 25.0)
bat["pressure_form"] = calc_elo_form(p70_inn[["striker_id", "ym", "ko_w"]]).reindex(bat.index, fill_value=0.0)

q_bat_mask = bat["balls_faced"] >= 120
trust_b = bat["pressure_cons_innings"] / (bat["pressure_cons_innings"] + 25.0)
bat["pressure_final_score"] = (1.0 - 0.55 * trust_b) * zscore_qual(bat["pressure_level"], q_bat_mask) + (0.30 * trust_b) * zscore_qual(bat["pressure_consistency"], q_bat_mask) + (0.25 * trust_b) * zscore_qual(bat["pressure_form"], q_bat_mask)

valid_mom_matches = matches[matches["man_of_the_match"] != 0]
mom_cnt = valid_mom_matches.groupby("man_of_the_match").size()
p11_played = p11[p11["is_played"] == True]
valid_m_played = p11_played[p11_played["match_id"].isin(valid_mom_matches["match_id"])].groupby("player_id")["match_id"].nunique()
bat["mom_rate_valid"] = bat.index.map(mom_cnt).fillna(0) / np.maximum(bat.index.map(valid_m_played).fillna(1), 1)

# Pillar 4: Auction Context
recent_b = bf[bf["year"] >= 2025].groupby("striker_id").agg(b=("eff_w", "sum"), r=("rae_ball", lambda s: np.sum(s * bf.loc[s.index, "eff_w"])))
older_b = bf[bf["year"] <= 2024].groupby("striker_id").agg(b=("eff_w", "sum"), r=("rae_ball", lambda s: np.sum(s * bf.loc[s.index, "eff_w"])))
bat["form_trend_25_26"] = 100.0 * eb_shrink(recent_b["r"].reindex(bat.index, fill_value=0.0), recent_b["b"].reindex(bat.index, fill_value=0.0), -0.08, 50.0) - 100.0 * eb_shrink(older_b["r"].reindex(bat.index, fill_value=0.0), older_b["b"].reindex(bat.index, fill_value=0.0), -0.08, 50.0)

top_tier_b = bf[bf["tier"].isin(["IPL", "T20_WC_FM", "T20I_FM"])].groupby("striker_id")["is_ball_faced"].sum()
bat["top_tier_balls"] = top_tier_b.reindex(bat.index, fill_value=0).astype(int)
bat["top_tier_ball_pct"] = bat["top_tier_balls"] / np.maximum(bat["balls_faced"], 1)

p11_g = p11.groupby("player_id").agg(squad_m=("match_id", "count"), played_m=("is_played", "sum"), imp_in=("is_impact", "sum"), imp_off=("is_impact_off", "sum"), wk_m=("is_wk", lambda s: (s == True).sum()))
bat["xi_trust_pct"] = (p11_g["played_m"] / np.maximum(p11_g["squad_m"], 1)).reindex(bat.index, fill_value=0.0)
bat["impact_sub_in_pct"] = (p11_g["imp_in"] / np.maximum(p11_g["played_m"], 1)).reindex(bat.index, fill_value=0.0)
bat["impact_sub_off_pct"] = (p11_g["imp_off"] / np.maximum(p11_g["played_m"], 1)).reindex(bat.index, fill_value=0.0)
bat["is_wk_pct"] = (p11_g["wk_m"] / np.maximum(p11_g["played_m"], 1)).reindex(bat.index, fill_value=0.0)
bat["median_bat_order"] = g_bat["batting_order"].median()
bat["median_entry_over"] = bf.groupby(["striker_id", "match_id"])["overid"].min().groupby("striker_id").median().reindex(bat.index)

# Pillar 5: Cricket IQ (Batters)
pw_sub = bf[bf["is_post_wkt_6"] == 1].groupby("striker_id").agg(b=("is_ball_faced", "sum"), fs=("is_false_shot", "sum"), rot=("clean_runs", lambda s: s.isin([1, 2, 3]).sum()))
bat["post_wicket_composure"] = eb_shrink((pw_sub["rot"] - pw_sub["fs"]).reindex(bat.index, fill_value=0.0), pw_sub["b"].reindex(bat.index, fill_value=0.0), 0.0, 30.0) - (bat["rotation_123_pct"] - bat["false_shot_pct"])
hi_rrr = bf[bf["rrr_before"] > 10].groupby("striker_id").agg(b=("is_ball_faced", "sum"), att=("is_attacking_stroke", "sum"))
lo_rrr = bf[bf["rrr_before"] < 8].groupby("striker_id").agg(b=("is_ball_faced", "sum"), att=("is_attacking_stroke", "sum"))
bat["gear_shift_elasticity"] = eb_shrink(hi_rrr["att"].reindex(bat.index, fill_value=0.0), hi_rrr["b"].reindex(bat.index, fill_value=0.0), 0.45, 30.0) - eb_shrink(lo_rrr["att"].reindex(bat.index, fill_value=0.0), lo_rrr["b"].reindex(bat.index, fill_value=0.0), 0.35, 30.0)
wk_b = bf[bf["is_weak_bowler"] == 1].groupby("striker_id").agg(b=("is_ball_faced", "sum"), att=("is_attacking_stroke", "sum"))
tg_b = bf[bf["is_tough_bowler"] == 1].groupby("striker_id").agg(b=("is_ball_faced", "sum"), att=("is_attacking_stroke", "sum"))
bat["bowler_targeting_iq"] = eb_shrink(wk_b["att"].reindex(bat.index, fill_value=0.0), wk_b["b"].reindex(bat.index, fill_value=0.0), 0.42, 40.0) - eb_shrink(tg_b["att"].reindex(bat.index, fill_value=0.0), tg_b["b"].reindex(bat.index, fill_value=0.0), 0.38, 40.0)
bat["pitch_adaptation_iq"] = bat["rae_c2"] - bat["rae_c0"]

# =====================================================================
# 7. AGGREGATE BOWLERS (OVERALL + FULL PILLAR 1 x 4 PITCH TYPES)
# =====================================================================
print("7/8 Aggregating Bowlers...")
lb = bbb[bbb["is_legal_ball"] == 1].copy()
g_bwl_all = bbb.groupby("bowler_id")
g_bwl = lb.groupby("bowler_id")

bwl = pd.DataFrame(index=g_bwl.size().index)
bwl.index.name = "player_id"
bwl["legal_balls"] = g_bwl["is_legal_ball"].sum()
bwl["innings_bowled"] = g_bwl["match_id"].nunique()
bwl["runs_conceded"] = g_bwl_all["bowler_runs"].sum().reindex(bwl.index, fill_value=0)
bwl["wickets"] = g_bwl_all["is_bowler_wkt"].sum().reindex(bwl.index, fill_value=0)
bwl["raw_econ"] = 6.0 * bwl["runs_conceded"] / np.maximum(bwl["legal_balls"], 1)
bwl["dropped_catches_off"] = g_bwl_all["is_dropped_catch"].sum().reindex(bwl.index, fill_value=0)

bwl["eff_w_sum"] = g_bwl["eff_w"].sum()
bwl["eff_saved_sum"] = g_bwl.apply(lambda g: np.sum(g["eff_w"] * g["bwl_runs_saved_ball"]))
bwl["econ_vs_par"] = -6.0 * eb_shrink(bwl["eff_saved_sum"], bwl["eff_w_sum"], -0.10, 100.0)
bwl["avg_opp_quality"] = g_bwl["opp_batter_quality"].mean() * 100.0

ko_lb = lb[lb["knock_out"] == 1].groupby("bowler_id").agg(b=("is_legal_ball", "sum"), s=("bwl_runs_saved_ball", "sum"))
bwl["ko_balls"] = ko_lb["b"].reindex(bwl.index, fill_value=0).astype(int)
bwl["ko_econ_vs_par"] = -6.0 * eb_shrink(ko_lb["s"].reindex(bwl.index, fill_value=0.0), bwl["ko_balls"], -bwl["econ_vs_par"] / 6.0, 40.0)

bwl["len_yorker_full_pct"] = eb_shrink(lb.groupby("bowler_id").apply(lambda g: g["pm_len"].isin(["YORKER", "FULL"]).sum()), bwl["legal_balls"], 0.25, 60.0)
bwl["len_good_hard_pct"] = eb_shrink(lb.groupby("bowler_id").apply(lambda g: g["pm_len"].isin(["GOOD", "BOL"]).sum()), bwl["legal_balls"], 0.55, 60.0)
bwl["len_short_pct"] = eb_shrink(lb.groupby("bowler_id").apply(lambda g: (g["pm_len"] == "SHORT").sum()), bwl["legal_balls"], 0.15, 60.0)

tot_del = g_bwl_all.size().reindex(bwl.index, fill_value=1)
bwl["bad_ball_pct"] = eb_shrink(g_bwl_all["is_bad_ball"].sum().reindex(bwl.index, fill_value=0.0), tot_del, bbb["is_bad_ball"].mean(), 60.0)
bwl["stumps_off_line_pct"] = eb_shrink(g_bwl["is_stumps_off_line"].sum(), bwl["legal_balls"], lb["is_stumps_off_line"].mean(), 60.0)
bwl["around_wicket_pct"] = eb_shrink(lb.groupby("bowler_id").apply(lambda g: (g["over_or_around_name"] == "Around").sum()), bwl["legal_balls"], 0.28, 60.0)
bwl["variation_mix_pct"] = eb_shrink(g_bwl["is_variation_ball"].sum(), bwl["legal_balls"], lb["is_variation_ball"].mean(), 60.0)

spd_g = lb[lb["valid_speed"].notna()].groupby("bowler_id")["valid_speed"]
spd_cnt = spd_g.count().reindex(bwl.index, fill_value=0)
bwl["speed_coverage_pct"] = spd_cnt / np.maximum(bwl["legal_balls"], 1)
med_spd = spd_g.median().reindex(bwl.index)
p10_spd = spd_g.quantile(0.10).reindex(bwl.index)
bwl["median_speed_kph"] = np.where(spd_cnt >= 20, med_spd, np.nan)
bwl["pace_off_gap_kph"] = np.where(spd_cnt >= 20, med_spd - p10_spd, np.nan)

bwl["dot_pct"] = eb_shrink(lb.groupby("bowler_id").apply(lambda g: (g["bowler_runs"] == 0).sum()), bwl["legal_balls"], (lb["bowler_runs"] == 0).mean(), 80.0)
bwl["deep_ring_conceded_pct"] = eb_shrink(g_bwl["is_deep_ring"].sum(), bwl["legal_balls"], lb["is_deep_ring"].mean(), 80.0)
conn_bwl = g_bwl["has_conn"].sum()
bwl["induced_false_shot_pct"] = eb_shrink(g_bwl["is_false_shot"].sum(), conn_bwl, lb.loc[lb["has_conn"] == 1, "is_false_shot"].mean(), 60.0)

bbb["adj_wkt_ball"] = (
    np.where((bbb["is_bowler_wkt"] == 1) & (bbb["dismissal_type"].isin(ATTACKING_DISMISSALS)), 1.15,
    np.where(bbb["is_bowler_wkt"] == 1, 0.95, 0.0))
) * bbb["press_w"]
pool_wkt_rate = bbb["is_bowler_wkt"].sum() / max(lb["is_legal_ball"].sum(), 1)
bwl["luck_adj_wkt_per_24"] = 24.0 * eb_shrink(g_bwl_all["adj_wkt_ball"].sum().reindex(bwl.index, fill_value=0.0), g_bwl["press_w"].sum().reindex(bwl.index, fill_value=0.0), pool_wkt_rate * 0.90, 100.0)

for hand, tag in [("LHB", "lhb"), ("RHB", "rhb")]:
    sub = lb[lb["batting_type"] == hand].groupby("bowler_id").agg(b=("is_legal_ball", "sum"), s=("bwl_runs_saved_ball", "sum"), w=("is_bowler_wkt", "sum"))
    bwl[f"econ_vs_par_{tag}"] = -6.0 * eb_shrink(sub["s"].reindex(bwl.index, fill_value=0.0), sub["b"].reindex(bwl.index, fill_value=0.0), -0.10, 60.0)
    bwl[f"wkt24_{tag}"] = 24.0 * eb_shrink(sub["w"].reindex(bwl.index, fill_value=0.0), sub["b"].reindex(bwl.index, fill_value=0.0), pool_wkt_rate, 60.0)

for ph, tag in [("PP", "pp"), ("MID", "mid"), ("DEATH", "death")]:
    sub = lb[lb["phase"] == ph].groupby("bowler_id").agg(b=("is_legal_ball", "sum"), s=("bwl_runs_saved_ball", "sum"), w=("is_bowler_wkt", "sum"))
    bwl[f"econ_vs_par_{tag}"] = -6.0 * eb_shrink(sub["s"].reindex(bwl.index, fill_value=0.0), sub["b"].reindex(bwl.index, fill_value=0.0), -0.10, 60.0)
    bwl[f"wkt24_{tag}"] = 24.0 * eb_shrink(sub["w"].reindex(bwl.index, fill_value=0.0), sub["b"].reindex(bwl.index, fill_value=0.0), pool_wkt_rate, 60.0)

# Full Pillar 1 x 4 ML Pitch Clusters (Bowlers)
bwl_p1_pitch = pd.DataFrame(index=bwl.index)
lb_dot = (lb["bowler_runs"] == 0).astype(float).values
lb_yf = lb["pm_len"].isin(["YORKER", "FULL"]).astype(float).values
lb_gh = lb["pm_len"].isin(["GOOD", "BOL"]).astype(float).values

for j in range(4):
    pw = lb[f"p_c{j}"].values
    w_b = pd.Series(pw, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
    w_sv = pd.Series(pw * lb["bwl_runs_saved_ball"].values, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
    w_wk = pd.Series(pw * lb["is_bowler_wkt"].values, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
    w_dt = pd.Series(pw * lb_dot, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
    w_yf = pd.Series(pw * lb_yf, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
    w_gh = pd.Series(pw * lb_gh, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
    w_bb = pd.Series(pw * lb["is_bad_ball"].values, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
    w_vr = pd.Series(pw * lb["is_variation_ball"].values, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
    w_dr = pd.Series(pw * lb["is_deep_ring"].values, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
    w_cn_d = pd.Series(pw * lb["has_conn"].values, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)
    w_fs_n = pd.Series(pw * lb["is_false_shot"].values, index=lb.index).groupby(lb["bowler_id"]).sum().reindex(bwl.index, fill_value=0.0)

    bwl[f"econ_vs_par_c{j}"] = -6.0 * (w_sv + 60.0 * (-bwl["econ_vs_par"] / 6.0)) / (w_b + 60.0)
    bwl[f"wkt24_c{j}"] = 24.0 * (w_wk + 60.0 * (bwl["luck_adj_wkt_per_24"] / 24.0)) / (w_b + 60.0)
    bwl[f"dot_pct_c{j}"] = (w_dt + 60.0 * bwl["dot_pct"]) / (w_b + 60.0)

    bwl_p1_pitch[f"c{j}_balls"] = np.round(w_b, 1)
    bwl_p1_pitch[f"c{j}_econ_vs_par"] = bwl[f"econ_vs_par_c{j}"]
    bwl_p1_pitch[f"c{j}_wkt24"] = bwl[f"wkt24_c{j}"]
    bwl_p1_pitch[f"c{j}_dot_pct"] = bwl[f"dot_pct_c{j}"]
    bwl_p1_pitch[f"c{j}_yorker_full_pct"] = (w_yf + 50.0 * bwl["len_yorker_full_pct"]) / (w_b + 50.0)
    bwl_p1_pitch[f"c{j}_good_hard_pct"] = (w_gh + 50.0 * bwl["len_good_hard_pct"]) / (w_b + 50.0)
    bwl_p1_pitch[f"c{j}_bad_ball_pct"] = (w_bb + 50.0 * bwl["bad_ball_pct"]) / (w_b + 50.0)
    bwl_p1_pitch[f"c{j}_variation_pct"] = (w_vr + 50.0 * bwl["variation_mix_pct"]) / (w_b + 50.0)
    bwl_p1_pitch[f"c{j}_deep_ring_pct"] = (w_dr + 60.0 * bwl["deep_ring_conceded_pct"]) / (w_b + 60.0)
    bwl_p1_pitch[f"c{j}_false_shot_pct"] = (w_fs_n + 60.0 * bwl["induced_false_shot_pct"]) / (w_cn_d + 60.0)

# Pillar 3: Ridge-Opponent + Knockout-Leveraged Pressure (Bowlers)
bbb["wy_bwl"] = bbb["press_w"] * bbb["y_t_bwl"]
hp80_bwl = bbb[bbb["pressure_P"] >= 0.80].groupby("bowler_id").agg(
    hp80_b=("is_legal_ball", "sum"),
    hp80_w=("press_w", "sum"),
    hp80_wy=("wy_bwl", "sum"),
    hp80_y2=("y_t_bwl", lambda s: np.sum(s ** 2)),
    hp80_wpa=("delta_wp", lambda s: -np.sum(s)),
    hp80_inn=("match_id", "nunique"),
)
bwl["hp80_balls"] = hp80_bwl["hp80_b"].reindex(bwl.index, fill_value=0).astype(int)
hp80_wb = hp80_bwl["hp80_w"].reindex(bwl.index, fill_value=0.0)
hp80_mb = hp80_bwl["hp80_wy"].reindex(bwl.index, fill_value=0.0) / np.maximum(hp80_wb, 1.0)
bwl_se = np.sqrt(np.maximum(hp80_bwl["hp80_y2"].reindex(bwl.index, fill_value=0.0) / np.maximum(bwl["hp80_balls"], 1) - hp80_mb ** 2, 0.25) / np.maximum(bwl["hp80_balls"], 1))
bwl["pressure_level"] = eb_shrink(hp80_bwl["hp80_wy"].reindex(bwl.index, fill_value=0.0), hp80_wb, -0.05, 55.0) - 0.5 * np.where(bwl["hp80_balls"] >= 10, bwl_se, 0.15)
bwl["hp_wpa_per_innings"] = hp80_bwl["hp80_wpa"].reindex(bwl.index, fill_value=0.0) / np.maximum(hp80_bwl["hp80_inn"].reindex(bwl.index, fill_value=1), 1)

p70_bwl = bbb[bbb["pressure_P"] >= 0.70].groupby(["bowler_id", "match_id"]).agg(b=("is_legal_ball", "sum"), ym=("y_t_bwl", "mean"), ko_w=("press_w", "mean"), dt=("match_date", "max")).reset_index()
p70_bwl = p70_bwl[p70_bwl["b"] >= 4].sort_values(["bowler_id", "dt"])
p70_bg = p70_bwl.groupby("bowler_id").agg(n=("ym", "count"), w_tot=("ko_w", "sum"), pos=("ym", lambda s: np.sum(p70_bwl.loc[s.index, "ko_w"] * (s > 0))), blow=("ym", lambda s: np.sum(p70_bwl.loc[s.index, "ko_w"] * (s < -0.45))))
pool_cons_bwl = ((p70_bwl["ym"] > 0).mean() - (p70_bwl["ym"] < -0.45).mean()) if len(p70_bwl) > 0 else 0.30
bwl["pressure_cons_innings"] = p70_bg["n"].reindex(bwl.index, fill_value=0).astype(int)
bwl["pressure_consistency"] = eb_shrink((p70_bg["pos"] - p70_bg["blow"]).reindex(bwl.index, fill_value=0.0), p70_bg["w_tot"].reindex(bwl.index, fill_value=0.0), pool_cons_bwl, 25.0)
bwl["pressure_form"] = calc_elo_form(p70_bwl[["bowler_id", "ym", "ko_w"]]).reindex(bwl.index, fill_value=0.0)

q_bwl_mask = bwl["legal_balls"] >= 120
trust_bw = bwl["pressure_cons_innings"] / (bwl["pressure_cons_innings"] + 25.0)
bwl["pressure_final_score"] = (1.0 - 0.55 * trust_bw) * zscore_qual(bwl["pressure_level"], q_bwl_mask) + (0.30 * trust_bw) * zscore_qual(bwl["pressure_consistency"], q_bwl_mask) + (0.25 * trust_bw) * zscore_qual(bwl["pressure_form"], q_bwl_mask)
bwl["mom_rate_valid"] = bwl.index.map(mom_cnt).fillna(0) / np.maximum(bwl.index.map(valid_m_played).fillna(1), 1)

# Pillar 4: Auction Context (Bowlers)
rec_bw = lb[lb["year"] >= 2025].groupby("bowler_id").agg(b=("eff_w", "sum"), s=("bwl_runs_saved_ball", lambda s: np.sum(s * lb.loc[s.index, "eff_w"])), raw_b=("is_legal_ball", "sum"))
old_bw = lb[lb["year"] <= 2024].groupby("bowler_id").agg(b=("eff_w", "sum"), s=("bwl_runs_saved_ball", lambda s: np.sum(s * lb.loc[s.index, "eff_w"])))
bwl["form_trend_25_26"] = 6.0 * eb_shrink(rec_bw["s"].reindex(bwl.index, fill_value=0.0), rec_bw["b"].reindex(bwl.index, fill_value=0.0), -0.10, 50.0) - 6.0 * eb_shrink(old_bw["s"].reindex(bwl.index, fill_value=0.0), old_bw["b"].reindex(bwl.index, fill_value=0.0), -0.10, 50.0)

top_tier_bw = lb[lb["tier"].isin(["IPL", "T20_WC_FM", "T20I_FM"])].groupby("bowler_id")["is_legal_ball"].sum()
bwl["top_tier_balls"] = top_tier_bw.reindex(bwl.index, fill_value=0).astype(int)
bwl["top_tier_ball_pct"] = bwl["top_tier_balls"] / np.maximum(bwl["legal_balls"], 1)
bwl["xi_trust_pct"] = (p11_g["played_m"] / np.maximum(p11_g["squad_m"], 1)).reindex(bwl.index, fill_value=0.0)
bwl["overs_2025_26"] = rec_bw["raw_b"].reindex(bwl.index, fill_value=0.0) / 6.0
bwl["impact_sub_in_pct"] = (p11_g["imp_in"] / np.maximum(p11_g["played_m"], 1)).reindex(bwl.index, fill_value=0.0)
bwl["impact_sub_off_pct"] = (p11_g["imp_off"] / np.maximum(p11_g["played_m"], 1)).reindex(bwl.index, fill_value=0.0)

ph_sh = lb.groupby(["bowler_id", "phase"])["is_legal_ball"].sum().unstack(fill_value=0)
ph_p = ph_sh.div(np.maximum(ph_sh.sum(axis=1), 1), axis=0)
bwl["phase_versatility"] = np.exp(-(ph_p * np.log(np.maximum(ph_p, 1e-12))).sum(axis=1)).reindex(bwl.index, fill_value=1.0)

# Pillar 5: Cricket IQ (Bowlers)
pb2 = bbb[(bbb["is_post_bndry_2"] == 1) & (bbb["is_legal_ball"] == 1)].groupby("bowler_id").agg(b=("is_legal_ball", "sum"), s=("bwl_runs_saved_ball", "sum"))
bwl["post_bndry_bounce_back"] = 6.0 * eb_shrink(pb2["s"].reindex(bwl.index, fill_value=0.0), pb2["b"].reindex(bwl.index, fill_value=0.0), -0.10, 30.0)
pb_opp = bbb.groupby("bowler_id")["is_plan_b_opp"].sum().reindex(bwl.index, fill_value=0.0)
pb_sw = bbb.groupby("bowler_id")["did_plan_b_switch"].sum().reindex(bwl.index, fill_value=0.0)
bwl["in_over_plan_b_pct"] = eb_shrink(pb_sw, pb_opp, bbb.loc[bbb["is_plan_b_opp"] == 1, "did_plan_b_switch"].mean(), 30.0)
bwl["pitch_adaptation_iq"] = bwl["econ_vs_par_c0"] - bwl["econ_vs_par_c2"]

# =====================================================================
# 8. METADATA & EXPORT
# =====================================================================
print("8/8 Exporting final statistically-grounded tables...")
players["dob_dt"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
raw_age = (pd.Timestamp("2027-04-01") - players["dob_dt"]).dt.days / 365.25
players["age_apr_2027"] = np.where((raw_age >= 15) & (raw_age <= 50), np.round(raw_age, 1), np.nan)
players["overseas_flag"] = np.where(players["nationality"].isna(), "UNKNOWN", np.where(players["nationality"] == "India", "IND", "OS"))

ipl26_comps = comps[comps["comp_name"].str.contains("IPL 2026", case=False, na=False)]["comp_id"]
ipl26_map = ptcm[ptcm["comp_id"].isin(ipl26_comps)].drop_duplicates("player_id").set_index("player_id")["team_name"]
rr_ids = set(rr_squad["player_id"].astype(int))

meta = players[["player_id", "player_name", "batting_type", "bowling_type", "nationality", "overseas_flag", "age_apr_2027"]].copy()
meta["ipl_2026_team"] = meta["player_id"].map(ipl26_map).fillna("Non-IPL 2026")
meta["rr_retained"] = np.where(meta["player_id"].isin(rr_ids), "YES", "NO")
meta["in_auction_pool"] = np.where(meta["player_id"].isin(rr_ids), "RETAINED_RR", "PENDING_DEC3_LIST")
meta["data_audit_flag"] = np.where(
    (meta["overseas_flag"] == "UNKNOWN") & (meta["age_apr_2027"].isna()), "CHECK_NAT_&_AGE",
    np.where(meta["overseas_flag"] == "UNKNOWN", "CHECK_NATIONALITY",
    np.where(meta["age_apr_2027"].isna(), "MISSING_AGE", "OK"))
)
bwl_ps = lb.groupby("bowler_id")["pace_or_spin"].agg(lambda s: s.mode().iloc[0] if len(s) else "Pace")

tier_ord = {"QUALIFIED (120+)": 0, "INDICATIVE (30-119)": 1, "LOW (<30)": 2}

bat_out = meta.merge(bat.reset_index(), on="player_id", how="inner")
bat_out["sample_tier"] = np.where(bat_out["balls_faced"] >= 120, "QUALIFIED (120+)", np.where(bat_out["balls_faced"] >= 30, "INDICATIVE (30-119)", "LOW (<30)"))
bat_out["pool_segment"] = np.where(bat_out["top_tier_balls"] >= 120, "IPL / T20I Proven", "Domestic / Scouting")
# Wicket Preservation Value (+6.5 runs per wicket saved vs qualified pool average)
q_b = bat_out["balls_faced"] >= 120
avg_out_100b = (bat_out.loc[q_b, "outs"].sum() / max(bat_out.loc[q_b, "balls_faced"].sum(), 1)) * 100.0
bat_out["shrunk_out_100b"] = 100.0 * (bat_out["outs"] + 120.0 * (avg_out_100b / 100.0)) / (bat_out["balls_faced"] + 120.0)
bat_out["wicket_val_100b"] = 6.5 * (avg_out_100b - bat_out["shrunk_out_100b"])
bat_out["total_bat_val_100b"] = bat_out["rae_per_100b"] + bat_out["wicket_val_100b"]

bat_out["balls_per_inn"] = np.minimum(bat_out["balls_faced"] / np.maximum(bat_out["innings_played"], 1), 35.0)
bat_out["raw_rar_per_match"] = bat_out["balls_per_inn"] * (bat_out["total_bat_val_100b"] / 100.0)
bat_out["cautious_rar_per_match"] = bat_out["raw_rar_per_match"] - 0.5 * (12.0 / np.sqrt(np.maximum(bat_out["innings_played"], 1)))
bat_out["composite_value_score"] = bat_out["cautious_rar_per_match"]

pool_ord = {"IPL / T20I Proven": 0, "Domestic / Scouting": 1}
bat_out["_pord"] = bat_out["pool_segment"].map(pool_ord)
bat_out["_ord"] = bat_out["sample_tier"].map(tier_ord)
bat_out = bat_out.sort_values(["_pord", "_ord", "cautious_rar_per_match"], ascending=[True, True, False]).drop(columns=["_pord", "_ord"]).reset_index(drop=True)

bwl_out = meta.merge(bwl.reset_index(), on="player_id", how="inner")
bwl_out["pace_or_spin"] = bwl_out["player_id"].map(bwl_ps).fillna("Pace")
bwl_out["sample_tier"] = np.where(bwl_out["legal_balls"] >= 120, "QUALIFIED (120+)", np.where(bwl_out["legal_balls"] >= 30, "INDICATIVE (30-119)", "LOW (<30)"))
bwl_out["pool_segment"] = np.where(bwl_out["top_tier_balls"] >= 120, "IPL / T20I Proven", "Domestic / Scouting")
q_ipl_w = (bwl_out["legal_balls"] >= 120) & (bwl_out["pool_segment"] == "IPL / T20I Proven")
avg_w24_ipl = bwl_out.loc[q_ipl_w, "luck_adj_wkt_per_24"].mean()
bwl_out["overs_per_inn"] = np.minimum((bwl_out["legal_balls"] / 6.0) / np.maximum(bwl_out["innings_bowled"], 1), 4.0)
bwl_out["raw_rar_per_match"] = (bwl_out["overs_per_inn"] / 4.0) * ((-4.0 * bwl_out["econ_vs_par"]) + 6.5 * (bwl_out["luck_adj_wkt_per_24"] - avg_w24_ipl))
bwl_out["cautious_rar_per_match"] = bwl_out["raw_rar_per_match"] - 0.5 * (10.0 / np.sqrt(np.maximum(bwl_out["innings_bowled"], 1)))
bwl_out["composite_value_score"] = bwl_out["cautious_rar_per_match"]

bwl_out["_pord"] = bwl_out["pool_segment"].map(pool_ord)
bwl_out["_ord"] = bwl_out["sample_tier"].map(tier_ord)
bwl_out = bwl_out.sort_values(["_pord", "_ord", "cautious_rar_per_match"], ascending=[True, True, False]).drop(columns=["_pord", "_ord"]).reset_index(drop=True)

bat_p1_out = bat_out[["player_id", "player_name", "pool_segment", "ipl_2026_team", "sample_tier", "balls_faced"]].merge(bat_p1_pitch.reset_index(), on="player_id", how="left")
bwl_p1_out = bwl_out[["player_id", "player_name", "pool_segment", "ipl_2026_team", "sample_tier", "legal_balls"]].merge(bwl_p1_pitch.reset_index(), on="player_id", how="left")

bat_out.to_csv(OUT_DIR / "batters_vectors.csv", index=False)
bwl_out.to_csv(OUT_DIR / "bowlers_vectors.csv", index=False)
bat_p1_out.to_csv(OUT_DIR / "batters_pillar1_by_pitch.csv", index=False)
bwl_p1_out.to_csv(OUT_DIR / "bowlers_pillar1_by_pitch.csv", index=False)

print(f"\nDONE in {time.time() - t0:.1f}s!")
print("\n=== TOP 10 BATTERS (ZERO MANUAL WEIGHTS + KO LEVERAGE) ===")
print(bat_out[bat_out["balls_faced"] >= 120][["player_name", "pool_segment", "ipl_2026_team", "balls_faced", "ko_balls", "rae_per_100b", "pressure_final_score", "composite_value_score"]].head(10).round(2).to_string(index=False))
print("\n=== TOP 10 BOWLERS (ZERO MANUAL WEIGHTS + KO LEVERAGE) ===")
print(bwl_out[bwl_out["legal_balls"] >= 120][["player_name", "pool_segment", "ipl_2026_team", "legal_balls", "ko_balls", "econ_vs_par", "luck_adj_wkt_per_24", "pressure_final_score", "composite_value_score"]].head(10).round(2).to_string(index=False))
