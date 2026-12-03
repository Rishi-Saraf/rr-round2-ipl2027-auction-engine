#!/usr/bin/env python3
"""Strictly leak-free 2025 -> 2026 backtest of Trait-Based Empirical Bayes Prior
vs. current Flat/Domestic Prior (pure NumPy weighted RidgeCV),
plus 2027 U-23 Indian auction-pool scouting preview.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from rr_v3_engine import (
    load_raw_tables, slice_by_cutoff, measure_w_phase, measure_domestic_translation
)

# 1. Load ball-by-ball and compute actual IPL per-ball value for 2025 and 2026
bbb, matches, comps, players, p11 = load_raw_tables()
b_all, m_all, p_all, _ = slice_by_cutoff(bbb, matches, p11, "2026-12-31")

def compute_ipl_season_targets(b_df, season_year, w_phase):
    df = b_df[(b_df["tier"] == "IPL") & (b_df["year"] == season_year)].copy()
    df["w_val"] = df["phase"].map(w_phase)

    # Batting
    bf = df[df["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby("phase")["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby("phase")["is_bat_out"].transform("mean")
    bf["bval"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])
    bat_y = bf.groupby("striker_id").agg(n=("is_ball_faced", "sum"), v=("bval", "sum"))
    bat_y["y"] = bat_y["v"] / bat_y["n"]

    # Bowling
    df["par_br"] = df.groupby("phase")["bwl_runs"].transform("sum") / np.maximum(
        df.groupby("phase")["is_legal"].transform("sum"), 1
    )
    df["par_bw"] = df.groupby("phase")["is_bwl_wkt"].transform("sum") / np.maximum(
        df.groupby("phase")["is_legal"].transform("sum"), 1
    )
    df["r_saved"] = np.where(df["is_legal"] == 1, df["par_br"], 0.0) - df["bwl_runs"]
    df["w_abv"] = df["is_bwl_wkt"] - np.where(df["is_legal"] == 1, df["par_bw"], 0.0)
    df["wval"] = df["r_saved"] + df["w_val"] * df["w_abv"]
    bwl_y = df.groupby("bowler_id").agg(n=("is_legal", "sum"), v=("wval", "sum"))
    bwl_y = bwl_y[bwl_y["n"] > 0]
    bwl_y["y"] = bwl_y["v"] / bwl_y["n"]
    return bat_y, bwl_y

def compute_prior_ipl_and_dom(b_df, cutoff_year, w_phase, trans):
    df = b_df[b_df["year"] <= cutoff_year].copy()
    df["w_val"] = df["phase"].map(w_phase)

    bf = df[df["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
    bf["bval"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])

    ipl_bf = bf[bf["tier"] == "IPL"]
    dom_bf = bf[bf["tier"] != "IPL"]
    gb_i = ipl_bf.groupby("striker_id").agg(ipl_n=("is_ball_faced", "sum"), ipl_v=("bval", "sum"))
    gb_d = dom_bf.groupby("striker_id").agg(dom_n=("is_ball_faced", "sum"), dom_v=("bval", "sum"))
    dom_b_rate = (gb_d["dom_v"] / np.maximum(gb_d["dom_n"], 1.0)) * (gb_d["dom_n"] / (gb_d["dom_n"] + 150.0))
    dom_b_prior = np.clip((dom_b_rate + trans["bat_offset"]) * trans["bat_slope"], -0.25, 0.25)

    bat_hist = pd.DataFrame(index=gb_i.index.union(gb_d.index))
    bat_hist["ipl_n"] = gb_i["ipl_n"].reindex(bat_hist.index).fillna(0.0)
    bat_hist["ipl_v"] = gb_i["ipl_v"].reindex(bat_hist.index).fillna(0.0)
    bat_hist["dom_prior"] = dom_b_prior.reindex(bat_hist.index).fillna(-0.05)

    df["par_br"] = df.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["par_bw"] = df.groupby(["tier", "year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["r_saved"] = np.where(df["is_legal"] == 1, df["par_br"], 0.0) - df["bwl_runs"]
    df["w_abv"] = df["is_bwl_wkt"] - np.where(df["is_legal"] == 1, df["par_bw"], 0.0)
    df["wval"] = df["r_saved"] + df["w_val"] * df["w_abv"]

    ipl_df = df[df["tier"] == "IPL"]
    dom_df = df[df["tier"] != "IPL"]
    gw_i = ipl_df.groupby("bowler_id").agg(ipl_n=("is_legal", "sum"), ipl_v=("wval", "sum"))
    gw_d = dom_df.groupby("bowler_id").agg(dom_n=("is_legal", "sum"), dom_v=("wval", "sum"))
    dom_w_rate = (gw_d["dom_v"] / np.maximum(gw_d["dom_n"], 1.0)) * (gw_d["dom_n"] / (gw_d["dom_n"] + 150.0))
    dom_w_prior = np.clip(dom_w_rate * max(trans["bwl_slope_wkts"], 0.15), -0.20, 0.20)

    bwl_hist = pd.DataFrame(index=gw_i.index.union(gw_d.index))
    bwl_hist["ipl_n"] = gw_i["ipl_n"].reindex(bwl_hist.index).fillna(0.0)
    bwl_hist["ipl_v"] = gw_i["ipl_v"].reindex(bwl_hist.index).fillna(0.0)
    bwl_hist["dom_prior"] = dom_w_prior.reindex(bwl_hist.index).fillna(-0.05)

    return bat_hist, bwl_hist

class WeightedRidgeCV:
    def __init__(self, alphas=None):
        self.alphas = alphas if alphas is not None else np.logspace(1, 5, 25)

    def fit(self, X_df, y, w):
        self.cols = list(X_df.columns)
        X = X_df.values.astype(float)
        self.medians = np.nanmedian(X, axis=0)
        self.medians = np.where(np.isnan(self.medians), 0.0, self.medians)
        X_imp = np.where(np.isnan(X), self.medians, X)
        self.mean = np.average(X_imp, axis=0, weights=w)
        var = np.average((X_imp - self.mean) ** 2, axis=0, weights=w)
        self.std = np.where(var > 1e-12, np.sqrt(var), 1.0)
        Xs = (X_imp - self.mean) / self.std
        self.y_mean = float(np.average(y, weights=w))
        yc = y - self.y_mean

        # 5-fold CV (deterministic)
        n = len(y)
        rng = np.random.RandomState(42)
        perm = rng.permutation(n)
        folds = np.array_split(perm, 5)

        best_alpha, best_mse = self.alphas[0], np.inf
        p = Xs.shape[1]
        I = np.eye(p)
        for alpha in self.alphas:
            se_sum, w_sum = 0.0, 0.0
            for k in range(5):
                val_idx = folds[k]
                tr_idx = np.concatenate([folds[j] for j in range(5) if j != k])
                Xtr, ytr, wtr = Xs[tr_idx], yc[tr_idx], w[tr_idx]
                Xva, yva, wva = Xs[val_idx], yc[val_idx], w[val_idx]
                Xw = Xtr * wtr[:, None]
                beta = np.linalg.solve(Xw.T @ Xtr + alpha * I, Xw.T @ ytr)
                pred = Xva @ beta
                se_sum += float(np.sum(wva * (yva - pred) ** 2))
                w_sum += float(np.sum(wva))
            mse = se_sum / w_sum
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha

        self.alpha_ = float(best_alpha)
        Xw = Xs * w[:, None]
        self.coef_ = np.linalg.solve(Xw.T @ Xs + self.alpha_ * I, Xw.T @ yc)
        return self

    def predict(self, X_df):
        X = X_df[self.cols].values.astype(float)
        X_imp = np.where(np.isnan(X), self.medians, X)
        Xs = (X_imp - self.mean) / self.std
        return self.y_mean + Xs @ self.coef_

# Strict cutoffs
b_le24 = b_all[b_all["year"] <= 2024]
b_le25 = b_all[b_all["year"] <= 2025]
w_phase_24 = measure_w_phase(b_le24)
w_phase_25 = measure_w_phase(b_le25)
trans_25 = measure_domestic_translation(b_le25, w_phase_25)

bat_y25, bwl_y25 = compute_ipl_season_targets(b_all, 2025, w_phase_24)
bat_y26, bwl_y26 = compute_ipl_season_targets(b_all, 2026, w_phase_25)
bat_h25, bwl_h25 = compute_prior_ipl_and_dom(b_all, 2025, w_phase_25, trans_25)

fb24 = pd.read_csv(ROOT / "leak_free_cutoffs/features_bat_2024.csv").set_index("player_id")
fb25 = pd.read_csv(ROOT / "leak_free_cutoffs/features_bat_2025.csv").set_index("player_id")
fw24 = pd.read_csv(ROOT / "leak_free_cutoffs/features_bowl_2024.csv").set_index("player_id")
fw25 = pd.read_csv(ROOT / "leak_free_cutoffs/features_bowl_2025.csv").set_index("player_id")

BAT_TRAITS = [
    "Avg Opp Quality", "Boundary %", "Dot %", "Rotation 1-3 %",
    "Clean Contact %", "False Shot %", "Crease Move %", "Unorthodoxy",
    "Top-Tier %", "XI Trust %", "Med Bat Pos", "Med Entry Ov",
    "RAE vs Pace", "RAE vs Spin", "Age (Apr 27)"
]
BWL_TRAITS = [
    "Avg Opp Quality", "Yorker/Full %", "Good/Hard %", "Short %",
    "Bad Ball %", "Stumps/Off %", "Around Wkt %", "Variation %",
    "Med Speed kph", "Pace-Off Gap", "Dot %", "False Shot %",
    "Top-Tier %", "XI Trust %", "Phase Versat.", "Age (Apr 27)"
]

def run_backtest(label, f24, f25, y25, y26, h25, trait_cols, k_shrink):
    tr_ids = f24.index.intersection(y25[y25["n"] >= 20].index)
    model = WeightedRidgeCV().fit(f24.loc[tr_ids, trait_cols], y25.loc[tr_ids, "y"].values, y25.loc[tr_ids, "n"].values)
    coefs = pd.Series(model.coef_, index=trait_cols).sort_values(key=abs, ascending=False)

    te_ids = f25.index.intersection(y26[y26["n"] >= 20].index)
    trait_prior = pd.Series(model.predict(f25.loc[te_ids, trait_cols]), index=te_ids).clip(-0.25, 0.25)

    ev = pd.DataFrame(index=te_ids)
    ev["y26"] = y26.loc[te_ids, "y"]
    ev["n26"] = y26.loc[te_ids, "n"]
    ev["ipl_n"] = h25["ipl_n"].reindex(te_ids).fillna(0.0)
    ev["ipl_v"] = h25["ipl_v"].reindex(te_ids).fillna(0.0)
    ev["dom_prior"] = h25["dom_prior"].reindex(te_ids).fillna(-0.05)
    ev["trait_prior"] = trait_prior
    ev["age"] = f25.loc[te_ids, "Age (Apr 27)"]

    ev["pred_baseline"] = (ev["ipl_v"] + k_shrink * ev["dom_prior"]) / (ev["ipl_n"] + k_shrink)
    ev["pred_trait"] = (ev["ipl_v"] + k_shrink * ev["trait_prior"]) / (ev["ipl_n"] + k_shrink)
    ev["pred_blend"] = (ev["ipl_v"] + k_shrink * (0.5 * ev["dom_prior"] + 0.5 * ev["trait_prior"])) / (ev["ipl_n"] + k_shrink)

    def metrics(sub, name):
        if len(sub) < 5:
            return None
        w = sub["n26"].values
        y = sub["y26"].values
        out = {"subset": name, "n": len(sub)}
        for m in ["pred_baseline", "pred_trait", "pred_blend"]:
            p = sub[m].values
            wrmse = float(np.sqrt(np.average((y - p) ** 2, weights=w)))
            rho = float(spearmanr(y, p).statistic)
            out[f"{m.replace('pred_','')}_wrmse"] = round(wrmse, 4)
            out[f"{m.replace('pred_','')}_rho"] = round(rho, 3)
        out["trait_rmse_gain%"] = round((out["baseline_wrmse"] - out["trait_wrmse"]) / out["baseline_wrmse"] * 100, 2)
        out["blend_rmse_gain%"] = round((out["baseline_wrmse"] - out["blend_wrmse"]) / out["baseline_wrmse"] * 100, 2)
        return out

    rows = [
        metrics(ev, "All IPL 2026 (>=20b)"),
        metrics(ev[ev["ipl_n"] <= 120], "Low-IPL Sample (<=120b)"),
        metrics(ev[ev["age"] <= 25.0], "Young (Age <= 25)"),
    ]
    print(f"\n================ {label} (Train n={len(tr_ids)}, alpha={model.alpha_:.1f}) ================")
    print(pd.DataFrame([r for r in rows if r]).to_string(index=False))
    print("Top 6 standardized Ridge trait weights (runs/ball per 1 SD):")
    for k, v in coefs.head(6).items():
        print(f"  {k:20s}: {v:+.4f}")

    # Refit on 2025 -> 2026 for 2027 scouting
    tr26_ids = f25.index.intersection(y26[y26["n"] >= 20].index)
    model_27 = WeightedRidgeCV().fit(f25.loc[tr26_ids, trait_cols], y26.loc[tr26_ids, "y"].values, y26.loc[tr26_ids, "n"].values)
    return model_27

model_bat_27 = run_backtest("BATTING", fb24, fb25, bat_y25, bat_y26, bat_h25, BAT_TRAITS, k_shrink=160.0)
model_bwl_27 = run_backtest("BOWLING", fw24, fw25, bwl_y25, bwl_y26, bwl_h25, BWL_TRAITS, k_shrink=210.0)

# 2. Score active U-23 Indian players in the 352-player 2027 auction pool
pool = pd.read_csv(ROOT.parent / "claude_v4/03_player_personas_pool.csv")
pool = pool[pool["active"] == True].copy(); pool_ids = set(pd.to_numeric(pool["pack_player_id"], errors="coerce").dropna().astype(int))
bv = pd.read_csv(ROOT / "intermediate/batters_vectors.csv")
wv = pd.read_csv(ROOT / "intermediate/bowlers_vectors.csv")

BAT_COL_MAP = {
    "avg_opp_quality": "Avg Opp Quality",
    "boundary_pct": "Boundary %",
    "dot_pct": "Dot %",
    "rotation_1_3_pct": "Rotation 1-3 %",
    "clean_contact_pct": "Clean Contact %",
    "false_shot_pct": "False Shot %",
    "crease_movement_pct": "Crease Move %",
    "unorthodoxy_index": "Unorthodoxy",
    "top_tier_share": "Top-Tier %",
    "xi_trust_pct": "XI Trust %",
    "median_bat_pos": "Med Bat Pos",
    "median_entry_over": "Med Entry Ov",
    "rae_vs_pace": "RAE vs Pace",
    "rae_vs_spin": "RAE vs Spin",
    "age_apr_2027": "Age (Apr 27)",
}
BWL_COL_MAP = {
    "avg_opp_quality": "Avg Opp Quality",
    "len_yorker_full_pct": "Yorker/Full %",
    "len_good_hard_pct": "Good/Hard %",
    "len_short_pct": "Short %",
    "bad_ball_pct": "Bad Ball %",
    "stumps_off_pct": "Stumps/Off %",
    "around_wicket_pct": "Around Wkt %",
    "variation_mix_pct": "Variation %",
    "median_speed_kph": "Med Speed kph",
    "pace_off_gap_kph": "Pace-Off Gap",
    "dot_pct": "Dot %",
    "induced_false_shot_pct": "False Shot %",
    "top_tier_share": "Top-Tier %",
    "xi_trust_pct": "XI Trust %",
    "phase_versatility": "Phase Versat.",
    "age_apr_2027": "Age (Apr 27)",
}

def show_u23_pool(df, col_map, trait_cols, model, balls_col, label):
    X = pd.DataFrame(index=df.index)
    for src, dst in col_map.items():
        if src in df.columns:
            X[dst] = df[src]
        else:
            X[dst] = np.nan
    df = df.copy()
    df["trait_prior_r100"] = (np.clip(model.predict(X[trait_cols]), -0.25, 0.25) * 100.0).round(2)
    u23 = df[
        df["player_id"].isin(pool_ids)
        & (df["overseas_flag"] == "IND")
        & (df["age_apr_2027"] <= 24.5)
        & (df[balls_col] >= 100)
    ].copy()
    u23 = u23.merge(pool.assign(pack_player_id=pd.to_numeric(pool["pack_player_id"], errors="coerce"))[["pack_player_id", "expected_market_price_cr", "active"]].drop_duplicates(), left_on="player_id", right_on="pack_player_id", how="left")
    cols_show = ["player_name", "age_apr_2027", balls_col, "trait_prior_r100", "v3_value_per_match", "v3_low80", "v3_rank", "expected_market_price_cr"]
    print(f"\n================ TOP U-24 INDIAN AUCTION POOL {label} BY TRAIT PRIOR ================")
    print(u23.sort_values("trait_prior_r100", ascending=False)[cols_show].head(10).to_string(index=False))

show_u23_pool(bv, BAT_COL_MAP, BAT_TRAITS, model_bat_27, "balls_faced", "BATTERS")
show_u23_pool(wv, BWL_COL_MAP, BWL_TRAITS, model_bwl_27, "legal_balls", "BOWLERS")
