"""S3 step 2: feature-based prior, empirical-Bayes blend with the engine, leak-free gate, 2027 production.

Prior: RidgeCV(features at cutoff -> engine posterior rate mu at the same cutoff), fitted on well-sampled
players (weighted slice balls >= W_FIT), sample-weighted. Blend: mu_b = (wn*mu + kf*prior) / (wn + kf).
kf is tuned on the OTHER fold only. Evaluation target: realized per-ball slice value in the next IPL season.
Usage: python3 -I s3_02_prior_blend.py <out_dir>
"""
import sys, pickle, json
from pathlib import Path
OUT = Path(sys.argv[1])
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

R = pickle.load(open(OUT / "cache" / "components.pkl", "rb"))
DOB = R["_dob"]
BAT_SK = ["bat_pp", "bat_mid_pace", "bat_mid_spin", "bat_death"]
BWL_SK = ["bowl_pp_pace", "bowl_mid_spin", "bowl_mid_pace", "bowl_death"]
SKILLS9 = ["bowl_death", "bat_death", "bat_pp", "bowl_mid_spin", "bat_mid_spin", "bowl_pp_pace", "bowl_mid_pace", "bat_mid_pace", "wk_depth"]
W_FIT, MIN_T = 150.0, 40
KF_GRID = [0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 1000.0]  # capped: data always keep weight

# ---------- features: cutoff files (display names) and the user's 2027 vectors (snake_case) ----------
MAP_BAT = {"Balls Faced": "balls_faced", "Innings": "innings_played", "Clean Runs": "runs_clean", "HP80 Balls": "hp80_balls", "KO Balls": "ko_balls",
    "Raw SR": "raw_sr", "RAE / 100b": "rae_per_100b", "Wkt Val / 100b": "wicket_val_100b", "Total Bat Val/100b": "total_bat_val_100b",
    "Shrunk Out/100b": "shrunk_out_100b", "Cautious RAR/Match": "cautious_rar_per_match", "Avg Opp Quality": "avg_opp_quality",
    "Boundary %": "boundary_pct", "Dot %": "dot_pct", "Rotation 1-3 %": "rotation_123_pct", "Deep Ring %": "deep_ring_pct",
    "Unorthodoxy": "unorthodoxy_score", "Unorth. Runs/100b": "unorthodox_runs_added_100b", "Unorth. Stroke %": "unorthodox_stroke_pct",
    "Behind Sq %": "behind_square_run_pct", "Off-Side %": "off_side_run_pct", "RAE Full Toss": "rae_full_toss", "RAE Yorker": "rae_yorker",
    "RAE Full": "rae_full", "RAE Good": "rae_good", "RAE Back-Len": "rae_back_of_len", "RAE Short": "rae_short",
    "Clean Contact %": "clean_contact_pct", "False Shot %": "false_shot_pct", "Crease Move %": "crease_disruption_pct",
    "Startup RAE (1-10)": "startup_rae_b1_10", "Accel. Slope (11+)": "acceleration_slope", "RAE vs Pace": "rae_vs_pace",
    "RAE vs Spin": "rae_vs_spin", "RAE Turn Away": "rae_vs_turn_away", "C0 Flat RAE": "rae_c0", "C0 Bndry %": "bndry_pct_c0",
    "C0 Control %": "control_pct_c0", "C1 Bal. RAE": "rae_c1", "C1 Bndry %": "bndry_pct_c1", "C1 Control %": "control_pct_c1",
    "C2 Slow RAE": "rae_c2", "C2 Bndry %": "bndry_pct_c2", "C2 Control %": "control_pct_c2", "C3 SpinHi RAE": "rae_c3",
    "C3 Bndry %": "bndry_pct_c3", "C3 Control %": "control_pct_c3", "Pressure Final": "pressure_final_score", "Press. Level": "pressure_level",
    "Press. Cons.": "pressure_consistency", "Press. Form": "pressure_form", "HP WPA / Inn": "hp_wpa_per_innings", "KO RAE/100b": "ko_rae_per_100b",
    "MoM Rate": "mom_rate_valid", "Form Trend 25-26": "form_trend_25_26", "Top-Tier %": "top_tier_ball_pct", "XI Trust %": "xi_trust_pct",
    "Med Bat Pos": "median_bat_order", "Med Entry Ov": "median_entry_over", "Impact In %": "impact_sub_in_pct", "Impact Off %": "impact_sub_off_pct",
    "WK %": "is_wk_pct", "Post-Wkt Comp.": "post_wicket_composure", "Gear Shift IQ": "gear_shift_elasticity", "Targeting IQ": "bowler_targeting_iq",
    "Pitch Adapt IQ": "pitch_adaptation_iq"}
MAP_BWL = {"Legal Balls": "legal_balls", "Innings": "innings_bowled", "Wickets": "wickets", "HP80 Balls": "hp80_balls", "KO Balls": "ko_balls",
    "Overs 25-26": "overs_2025_26", "Raw Econ": "raw_econ", "Econ vs Par": "econ_vs_par", "Qual-Adj Wkt/24": "luck_adj_wkt_per_24",
    "Cautious RAR/Match": "cautious_rar_per_match", "Avg Opp Quality": "avg_opp_quality", "Yorker/Full %": "len_yorker_full_pct",
    "Good/Hard %": "len_good_hard_pct", "Short %": "len_short_pct", "Bad Ball %": "bad_ball_pct", "Stumps/Off %": "stumps_off_line_pct",
    "Around Wkt %": "around_wicket_pct", "Variation %": "variation_mix_pct", "Med Speed kph": "median_speed_kph", "Pace-Off Gap": "pace_off_gap_kph",
    "Speed Cov %": "speed_coverage_pct", "Dot %": "dot_pct", "Deep Ring %": "deep_ring_conceded_pct", "False Shot %": "induced_false_shot_pct",
    "Econ vs LHB": "econ_vs_par_lhb", "Econ vs RHB": "econ_vs_par_rhb", "Wkt/24 LHB": "wkt24_lhb", "Wkt/24 RHB": "wkt24_rhb",
    "PP Econ vs Par": "econ_vs_par_pp", "Mid Econ vs Par": "econ_vs_par_mid", "Death Econ vs Par": "econ_vs_par_death", "PP Wkt/24": "wkt24_pp",
    "Mid Wkt/24": "wkt24_mid", "Death Wkt/24": "wkt24_death", "C0 Flat Econ": "econ_vs_par_c0", "C0 Wkt/24": "wkt24_c0", "C0 Dot %": "dot_pct_c0",
    "C1 Bal. Econ": "econ_vs_par_c1", "C1 Wkt/24": "wkt24_c1", "C1 Dot %": "dot_pct_c1", "C2 Slow Econ": "econ_vs_par_c2", "C2 Wkt/24": "wkt24_c2",
    "C2 Dot %": "dot_pct_c2", "C3 SpinHi Econ": "econ_vs_par_c3", "C3 Wkt/24": "wkt24_c3", "C3 Dot %": "dot_pct_c3",
    "Pressure Final": "pressure_final_score", "Press. Level": "pressure_level", "Press. Cons.": "pressure_consistency", "Press. Form": "pressure_form",
    "HP WPA / Inn": "hp_wpa_per_innings", "KO Econ/Par": "ko_econ_vs_par", "MoM Rate": "mom_rate_valid", "Form Trend 25-26": "form_trend_25_26",
    "Top-Tier %": "top_tier_ball_pct", "XI Trust %": "xi_trust_pct", "Phase Versat.": "phase_versatility", "Impact In %": "impact_sub_in_pct",
    "Impact Off %": "impact_sub_off_pct", "Bounce-Back": "post_bndry_bounce_back", "Plan-B Switch %": "in_over_plan_b_pct",
    "Pitch Adapt IQ": "pitch_adaptation_iq"}
OUTCOME_SELECTION = {"Clean Runs", "Raw SR", "RAE / 100b", "Wkt Val / 100b", "Total Bat Val/100b", "Shrunk Out/100b", "Cautious RAR/Match",
    "Unorth. Runs/100b", "RAE Full Toss", "RAE Yorker", "RAE Full", "RAE Good", "RAE Back-Len", "RAE Short", "Startup RAE (1-10)",
    "RAE vs Pace", "RAE vs Spin", "RAE Turn Away", "C0 Flat RAE", "C1 Bal. RAE", "C2 Slow RAE", "C3 SpinHi RAE", "Pressure Final",
    "Press. Level", "Press. Cons.", "Press. Form", "HP WPA / Inn", "KO RAE/100b", "MoM Rate", "Form Trend 25-26", "Top-Tier %", "XI Trust %",
    "Impact In %", "Impact Off %", "Wickets", "Raw Econ", "Econ vs Par", "Qual-Adj Wkt/24", "Econ vs LHB", "Econ vs RHB", "Wkt/24 LHB",
    "Wkt/24 RHB", "PP Econ vs Par", "Mid Econ vs Par", "Death Econ vs Par", "PP Wkt/24", "Mid Wkt/24", "Death Wkt/24", "C0 Flat Econ",
    "C0 Wkt/24", "C1 Bal. Econ", "C1 Wkt/24", "C2 Slow Econ", "C2 Wkt/24", "C3 SpinHi Econ", "C3 Wkt/24", "KO Econ/Par", "Bounce-Back",
    "Pitch Adapt IQ"}


def load_feats(kind, tag, season):
    if tag == "prod_2027":
        v = pd.read_csv((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + f"/inputs/feature_vectors/{'batters' if kind == 'bat' else 'bowlers'}_vectors.csv", low_memory=False)
        mp = MAP_BAT if kind == "bat" else MAP_BWL
        f = v[["player_id"] + list(mp.values())].rename(columns={b: a for a, b in mp.items()})
    else:
        f = pd.read_csv((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + f"/inputs/leak_free_cutoffs/features_{kind}_{'2024' if tag == 'fold_train' else '2025'}.csv")
        f = f[["player_id"] + list((MAP_BAT if kind == "bat" else MAP_BWL).keys())]
    f = f.set_index("player_id")
    age = ((pd.Timestamp(f"{season}-04-01") - DOB.reindex(f.index)).dt.days / 365.25)
    f["age_target"] = age.where((age >= 15) & (age <= 50))
    f["log_balls"] = np.log1p(f["Balls Faced" if kind == "bat" else "Legal Balls"])
    return f


def feat_cols(f, variant):
    cols = [c for c in f.columns if c not in ("player_id",)]
    if variant == "MECH":
        cols = [c for c in cols if c not in OUTCOME_SELECTION]
    return cols


def fit_prior(tag, sk, variant):
    C = R[tag]["COMP"][sk]; kind = "bat" if sk.startswith("bat") else "bowl"
    f = load_feats(kind, tag, R[tag]["season"])
    cols = feat_cols(f, variant)
    X_all = f[cols].astype(float)
    med = X_all.median()
    X_all = X_all.fillna(med)
    ids = X_all.index.intersection(C["mu"].index)
    wn = C["wn"].reindex(ids).fillna(0.0)
    fit_ids = ids[wn.values >= W_FIT]
    sc = StandardScaler().fit(X_all.loc[fit_ids])
    m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(sc.transform(X_all.loc[fit_ids]), C["mu"].reindex(fit_ids).values, sample_weight=wn.loc[fit_ids].values)
    lo, hi = np.percentile(C["mu"].reindex(fit_ids), [1, 99])
    prior = pd.Series(np.clip(m.predict(sc.transform(X_all)), lo, hi), index=X_all.index)
    return prior, dict(n_fit=len(fit_ids), alpha=float(m.alpha_), cols=cols, scaler=sc, model=m, med=med, clip=(lo, hi))


def blend(tag, sk, prior, kf):
    C = R[tag]["COMP"][sk]
    mu = C["mu"]; wn = C["wn"]
    pr = prior.reindex(mu.index)
    has = pr.notna()
    mb = mu.copy()
    if kf >= 1e8:
        mb[has] = pr[has]
    elif kf > 0:
        mb[has] = (wn[has] * mu[has] + kf * pr[has]) / (wn[has] + kf)
    return mb


def evaluate(tag, sk, mu_pred, ids_mask=None):
    T = R[tag]["targets"][sk]
    T = T[T["n"] >= MIN_T]
    ids = T.index.intersection(mu_pred.index)
    if ids_mask is not None:
        ids = ids[ids_mask(ids)]
    if len(ids) < 8:
        return dict(n=len(ids), rmse=np.nan, rho=np.nan)
    y = T.loc[ids, "rate"].values; w = T.loc[ids, "n"].values; p = mu_pred.loc[ids].values
    return dict(n=len(ids), rmse=float(np.sqrt(np.sum(w * (y - p) ** 2) / np.sum(w))), rho=float(spearmanr(p, y).correlation))


def arrays(tag, sk, mu_pred):
    T = R[tag]["targets"][sk]; T = T[T["n"] >= MIN_T]
    ids = T.index.intersection(mu_pred.index)
    return T.loc[ids, "rate"].values, T.loc[ids, "n"].values, mu_pred.loc[ids].values


def boot_gain(parts, B=2000, seed=42):
    """Paired bootstrap, stratified by fold: share of resamples where the blend beats the engine (RMSE and Spearman)."""
    rng = np.random.default_rng(seed); win_r = win_s = 0
    for _ in range(B):
        y_all, w_all, a_all, b_all = [], [], [], []
        for y, w, a, b in parts:
            i = rng.integers(0, len(y), len(y)); y_all.append(y[i]); w_all.append(w[i]); a_all.append(a[i]); b_all.append(b[i])
        y, w, a, b = map(np.concatenate, (y_all, w_all, a_all, b_all))
        ra = np.sqrt(np.sum(w * (y - a) ** 2) / np.sum(w)); rb = np.sqrt(np.sum(w * (y - b) ** 2) / np.sum(w))
        win_r += rb < ra; win_s += spearmanr(b, y).correlation > spearmanr(a, y).correlation
    return win_r / B, win_s / B


def age_mask(tag):
    s = R[tag]["season"]
    def f(ids):
        a = (pd.Timestamp(f"{s}-04-01") - DOB.reindex(ids)).dt.days / 365.25
        return (a <= 25).values
    return f


def low_mask(tag, sk):
    wn = R[tag]["COMP"][sk]["wn"]
    return lambda ids: (wn.reindex(ids).fillna(0).values < 120)


rows, tuned = [], {}
for sk in BAT_SK + BWL_SK:
    for variant in ["ALL", "MECH"]:
        # tune kf on one fold, test on the other (cross-fitting); forward direction is primary
        for tune_tag, test_tag, direction in [("fold_train", "fold_test", "forward"), ("fold_test", "fold_train", "reverse")]:
            pr_tune, _ = fit_prior(tune_tag, sk, variant)
            grid = []
            for kf in KF_GRID:
                e = evaluate(tune_tag, sk, blend(tune_tag, sk, pr_tune, kf))
                grid.append((e["rmse"], kf))
            best_kf = min(grid, key=lambda x: (x[0], x[1]))[1]
            pr_test, meta = fit_prior(test_tag, sk, variant)
            eng = R[test_tag]["COMP"][sk]["mu"]
            bl = blend(test_tag, sk, pr_test, best_kf)
            for grp, msk in [("all", None), ("young_le25", age_mask(test_tag)), ("low_sample_lt120", low_mask(test_tag, sk))]:
                e0 = evaluate(test_tag, sk, eng, msk); e1 = evaluate(test_tag, sk, bl, msk)
                rows.append(dict(skill=sk, variant=variant, direction=direction, group=grp, kf=best_kf, ridge_alpha=meta["alpha"], n_fit=meta["n_fit"],
                                 n=e0["n"], rmse_engine=e0["rmse"], rmse_blend=e1["rmse"], rho_engine=e0["rho"], rho_blend=e1["rho"]))
bt = pd.DataFrame(rows)
bt["rmse_gain_pct"] = 100 * (bt.rmse_engine - bt.rmse_blend) / bt.rmse_engine
bt["rho_gain"] = bt.rho_blend - bt.rho_engine
bt.to_csv(OUT / "skills_backtest.csv", index=False)

# ---------- gate: variant chosen on the TUNING fold only (forward direction), then judged on test folds ----------
gates = []
for sk in BAT_SK + BWL_SK:
    # choose variant by tuning-fold in-sample RMSE improvement (no test information)
    choice = {}
    for variant in ["ALL", "MECH"]:
        pr, _ = fit_prior("fold_train", sk, variant)
        e0 = evaluate("fold_train", sk, R["fold_train"]["COMP"][sk]["mu"])
        best = min((evaluate("fold_train", sk, blend("fold_train", sk, pr, kf))["rmse"], kf) for kf in KF_GRID)
        choice[variant] = (e0["rmse"] - best[0])
    variant = max(choice, key=choice.get)
    sub = bt[(bt.skill == sk) & (bt.variant == variant) & (bt.group == "all")]
    fw = sub[sub.direction == "forward"].iloc[0]; rv = sub[sub.direction == "reverse"].iloc[0]
    # pooled (n-weighted) over the two out-of-sample folds
    n_tot = fw.n + rv.n
    rm0 = np.sqrt((fw.n * fw.rmse_engine ** 2 + rv.n * rv.rmse_engine ** 2) / n_tot); rm1 = np.sqrt((fw.n * fw.rmse_blend ** 2 + rv.n * rv.rmse_blend ** 2) / n_tot)
    rho0 = (fw.n * fw.rho_engine + rv.n * rv.rho_engine) / n_tot; rho1 = (fw.n * fw.rho_blend + rv.n * rv.rho_blend) / n_tot
    parts = []
    for tune_tag, test_tag, kf in [("fold_train", "fold_test", fw.kf), ("fold_test", "fold_train", rv.kf)]:
        pr, _ = fit_prior(test_tag, sk, variant)
        y, w, a = arrays(test_tag, sk, R[test_tag]["COMP"][sk]["mu"]); _, _, b = arrays(test_tag, sk, blend(test_tag, sk, pr, kf))
        parts.append((y, w, a, b))
    p_rmse, p_rho = boot_gain(parts)
    adopt = bool((rm1 < rm0 - 1e-9) and (rho1 > rho0 + 1e-9) and (fw.rmse_blend <= fw.rmse_engine + 1e-12)
                 and (fw.rho_blend >= fw.rho_engine - 1e-12) and fw.kf > 0 and p_rmse >= 0.75 and p_rho >= 0.75)
    gates.append(dict(skill=sk, variant=variant, kf_forward=fw.kf, n_forward=int(fw.n), n_reverse=int(rv.n),
                      rmse_engine_fwd=fw.rmse_engine, rmse_blend_fwd=fw.rmse_blend, rho_engine_fwd=fw.rho_engine, rho_blend_fwd=fw.rho_blend,
                      rmse_engine_pooled=rm0, rmse_blend_pooled=rm1, rho_engine_pooled=rho0, rho_blend_pooled=rho1, kf_reverse=rv.kf, p_boot_rmse_better=p_rmse, p_boot_rho_better=p_rho,
                      decision="blend" if adopt else "engine"))
gates.append(dict(skill="wk_depth", variant="-", decision="engine", note="no per-ball outcome target for keeping; engine kept"))
G = pd.DataFrame(gates)
G.to_csv(OUT / "skills_gate_decisions.csv", index=False)
pd.set_option("display.width", 250)
print(G.drop(columns=[c for c in ["note"] if c in G.columns]).round(4).to_string(index=False))
json.dump({"W_FIT": W_FIT, "MIN_T": MIN_T, "KF_GRID": KF_GRID}, open(OUT / "cache" / "s3_settings.json", "w"))
pickle.dump({"gates": G}, open(OUT / "cache" / "gates.pkl", "wb"))
