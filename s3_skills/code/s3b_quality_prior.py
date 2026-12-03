"""S3b: contact-quality prior for the QUALITY lens (thin-sample players). Pre-registered test (fixed before results):
adopt per discipline only if, on the forward fold (cutoff 15.12.2025 -> realised 16.12.2025 to 26.11.2026),
  (1) Spearman(blend, realised) > Spearman(Cautious RAR, realised) for low-sample players (< 300 balls / legal balls at cutoff),
  (2) paired bootstrap: blend better in >= 75% of 1,000 resamples (low-sample players), and
  (3) Spearman over all players is not worse.
Prior: RidgeCV from physical/process features only -> Cautious RAR/Match, fitted on well-sampled players (n >= 300) at the cutoff.
Blend: (n * rar + k * prior) / (n + k); k tuned on the earlier fold only (cutoff 23.11.2024 -> realised to 15.12.2025).
Realised value: tier-weighted runs above par per ball (par by tier and phase within the window), with dismissals / wickets valued
at the user's engine W(phase) measured on data up to the cutoff; tier weights = config.TIER_WEIGHTS (user's measured weights)."""
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/upstream/engine_scripts")
import config  # noqa: E402
from rr_v3_engine import load_raw_tables, measure_w_phase  # noqa: E402

V = (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists())))
OUT = f"{V}/s3_skills/out"
rng = np.random.default_rng(20261202)
TW = config.TIER_WEIGHTS
BAT_MECH = {"Clean Contact %": "clean_contact_pct", "False Shot %": "false_shot_pct", "Crease Move %": "crease_disruption_pct",
            "Unorth. Stroke %": "unorthodox_stroke_pct", "Behind Sq %": "behind_square_run_pct", "Off-Side %": "off_side_run_pct",
            "Deep Ring %": "deep_ring_pct"}
BOWL_MECH = {"Yorker/Full %": "len_yorker_full_pct", "Good/Hard %": "len_good_hard_pct", "Short %": "len_short_pct",
             "Bad Ball %": "bad_ball_pct", "Stumps/Off %": "stumps_off_line_pct", "Around Wkt %": "around_wicket_pct",
             "Variation %": "variation_mix_pct", "Med Speed kph": "median_speed_kph", "Pace-Off Gap": "pace_off_gap_kph",
             "False Shot %": "induced_false_shot_pct", "Deep Ring %": "deep_ring_conceded_pct"}
K_GRID = [0, 25, 50, 100, 200, 400, 800, 1600, 3200]
pd.DataFrame([{"discipline": "batting", "cutoff_file_column": k, "vector_column": v} for k, v in BAT_MECH.items()] +
             [{"discipline": "bowling", "cutoff_file_column": k, "vector_column": v} for k, v in BOWL_MECH.items()] +
             [{"discipline": "bowling", "cutoff_file_column": "(derived) is_spin, speed_imputed", "vector_column": "pace_or_spin, speed missing"}]
             ).to_csv(f"{OUT}/quality_features_used.csv", index=False)

bv = pd.read_csv(f"{V}/inputs/feature_vectors/bowlers_vectors.csv", low_memory=False)
spin_of = dict(zip(bv.player_id, bv.pace_or_spin.eq("Spin")))
pl = pd.read_csv(f"{V}/inputs/data_pack/players.csv")
for p, t in zip(pl.player_id, pl.bowling_type.fillna("").astype(str).str.lower()):
    spin_of.setdefault(p, any(w in t for w in ["spin", "break", "orthodox", "googly", "chinaman", "slow left"]))

print("loading raw tables...", flush=True)
bbb, matches, comps, players, p11 = load_raw_tables()
bbb["tw"] = bbb.tier.map(TW).fillna(TW["STATE_OTHER"])


def realised(lo, hi, cutoff, ipl_only=False, par_keys=("tier", "phase")):
    """User's engine target formula (rr_v3_engine.compute_test_targets): runs and dismissals both centred on par,
    wicket value W(phase) measured on data up to the cutoff. Par by (tier, phase) inside the window; tier-weighted.
    Batting value per innings batted, bowling value per match bowled (same units as Cautious RAR/Match)."""
    W = measure_w_phase(bbb[bbb.match_date <= pd.Timestamp(cutoff)])
    w = bbb[(bbb.match_date > pd.Timestamp(lo)) & (bbb.match_date <= pd.Timestamp(hi))].copy()
    if ipl_only:
        w = w[w.tier == "IPL"].copy()
    assert w.match_date.min() > pd.Timestamp(cutoff)
    w["w_val"] = w.phase.map(W).astype(float)
    f = w[w.is_ball_faced == 1].copy()
    f["par_r"] = f.groupby(list(par_keys)).bat_runs.transform("mean")
    f["par_o"] = f.groupby(list(par_keys)).is_bat_out.transform("mean")
    f["v"] = ((f.bat_runs - f.par_r) - f.w_val * (f.is_bat_out - f.par_o)) * f.tw
    bat = f.groupby("striker_id").agg(v=("v", "sum"), n=("v", "size"), inn=("match_id", "nunique"))
    bat["val"] = bat.v / bat.inn
    g = w.groupby(list(par_keys))
    leg = g.is_legal.transform("sum").clip(lower=1)
    w["par_br"] = g.bwl_runs.transform("sum") / leg; w["par_bw"] = g.is_bwl_wkt.transform("sum") / leg
    w["v"] = ((np.where(w.is_legal == 1, w.par_br, 0.0) - w.bwl_runs) +
              w.w_val * (w.is_bwl_wkt - np.where(w.is_legal == 1, w.par_bw, 0.0))) * w.tw
    bwl = w.groupby("bowler_id").agg(v=("v", "sum"), n=("is_legal", "sum"), inn=("match_id", "nunique"))
    bwl["val"] = bwl.v / bwl.inn
    return bat, bwl, W


def fold(year_tag, cutoff, lo, hi, ipl_only=False, par_keys=("tier", "phase")):
    fb = pd.read_csv(f"{V}/inputs/leak_free_cutoffs/features_bat_{year_tag}.csv")
    fw = pd.read_csv(f"{V}/inputs/leak_free_cutoffs/features_bowl_{year_tag}.csv")
    rb, rw, W = realised(lo, hi, cutoff, ipl_only, par_keys)
    res = {}
    for disc, F, mech, nc, R in [("batting", fb, BAT_MECH, "Balls Faced", rb), ("bowling", fw, BOWL_MECH, "Legal Balls", rw)]:
        X = F[list(mech)].copy()
        if disc == "bowling":
            X["is_spin"] = F.player_id.map(spin_of).fillna(False).astype(float)
            X["speed_imputed"] = (F["Med Speed kph"].isin([132.3, 91.8])).astype(float)
            X["spin_x_speed"] = X.is_spin * F["Med Speed kph"]
        X = X.fillna(X.median())
        n = F[nc].astype(float); rar = F["Cautious RAR/Match"].astype(float)
        tr = n >= 300
        sc = StandardScaler().fit(X[tr]); m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(sc.transform(X[tr]), rar[tr])
        prior = pd.Series(m.predict(sc.transform(X)), index=F.index)
        d = pd.DataFrame({"pid": F.player_id, "n": n, "rar": rar, "prior": prior})
        d = d.merge(R[["val", "n"]].rename(columns={"n": "n_after"}), left_on="pid", right_index=True, how="inner")
        d = d[d.n_after >= 60]
        res[disc] = {"d": d, "alpha": float(m.alpha_), "W": W}
    return res


def blend(d, k):
    return (d.n * d.rar + k * d.prior) / (d.n + k)


print("fold 1 (earlier): cutoff 23.11.2024", flush=True)
F1 = fold("2024", "2024-11-23", "2024-11-23", "2025-12-15")
print("fold 2 (forward): cutoff 15.12.2025", flush=True)
F2 = fold("2025", "2025-12-15", "2025-12-15", "2026-11-26")
print("fold 2, IPL-only secondary check", flush=True)
F2i = fold("2025", "2025-12-15", "2025-12-15", "2026-11-26", ipl_only=True)
print("fold 2, pooled-par secondary check (par by phase only, keeps tier level)", flush=True)
F2p = fold("2025", "2025-12-15", "2025-12-15", "2026-11-26", par_keys=("phase",))
rows, decisions, kstar = [], {}, {}
for disc in ["batting", "bowling"]:
    d1 = F1[disc]["d"]; low1 = d1[d1.n < 300]
    tune = {k: spearmanr(blend(low1, k), low1.val).statistic for k in K_GRID}
    k_best = max(tune, key=tune.get); kstar[disc] = k_best
    d2 = F2[disc]["d"]; low2 = d2[d2.n < 300]
    s_rar_low = spearmanr(low2.rar, low2.val).statistic; s_bl_low = spearmanr(blend(low2, k_best), low2.val).statistic
    s_rar_all = spearmanr(d2.rar, d2.val).statistic; s_bl_all = spearmanr(blend(d2, k_best), d2.val).statistic
    wins = 0
    for _ in range(1000):
        s = low2.sample(len(low2), replace=True, random_state=int(rng.integers(1e9)))
        wins += spearmanr(blend(s, k_best), s.val).statistic > spearmanr(s.rar, s.val).statistic
    win_share = wins / 1000
    s_rar_low1 = spearmanr(low1.rar, low1.val).statistic
    s_prior_low = spearmanr(low2.prior, low2.val).statistic
    di = F2i[disc]["d"]; lowi = di[di.n < 300]
    ipl_low = (len(lowi), spearmanr(lowi.rar, lowi.val).statistic, spearmanr(blend(lowi, k_best), lowi.val).statistic)
    ipl_all = (len(di), spearmanr(di.rar, di.val).statistic, spearmanr(blend(di, k_best), di.val).statistic)
    dp = F2p[disc]["d"]; lowp = dp[dp.n < 300]
    pool_low = (len(lowp), spearmanr(lowp.rar, lowp.val).statistic, spearmanr(blend(lowp, k_best), lowp.val).statistic)
    pool_all = (len(dp), spearmanr(dp.rar, dp.val).statistic, spearmanr(blend(dp, k_best), dp.val).statistic)
    ksens = {k: round(spearmanr(blend(d2, k), d2.val).statistic, 3) for k in [0, 100, 400, 1600, 3200]}
    adopt = bool((s_bl_low > s_rar_low) and (win_share >= 0.75) and (s_bl_all >= s_rar_all - 1e-12))
    decisions[disc] = adopt
    rows.append({"discipline": disc, "k_tuned_on_fold1": k_best, "fold1_low_n": len(low1), "fold1_low_rho_rar": round(s_rar_low1, 3),
                 "fold1_low_rho_blend": round(tune[k_best], 3), "fold2_low_n": len(low2), "fold2_low_rho_rar": round(s_rar_low, 3),
                 "fold2_low_rho_blend": round(s_bl_low, 3), "bootstrap_win_share": round(win_share, 3), "fold2_all_n": len(d2),
                 "fold2_all_rho_rar": round(s_rar_all, 3), "fold2_all_rho_blend": round(s_bl_all, 3), "ridge_alpha_fold2": round(F2[disc]["alpha"], 3),
                 "fold2_low_rho_prior_only": round(s_prior_low, 3),
                 "ipl_only_low_n": ipl_low[0], "ipl_only_low_rho_rar": round(ipl_low[1], 3), "ipl_only_low_rho_blend": round(ipl_low[2], 3),
                 "ipl_only_all_n": ipl_all[0], "ipl_only_all_rho_rar": round(ipl_all[1], 3), "ipl_only_all_rho_blend": round(ipl_all[2], 3),
                 "pooled_par_low_rho_rar": round(pool_low[1], 3), "pooled_par_low_rho_blend": round(pool_low[2], 3),
                 "pooled_par_all_rho_rar": round(pool_all[1], 3), "pooled_par_all_rho_blend": round(pool_all[2], 3),
                 "fold2_all_rho_by_k": json.dumps(ksens),
                 "decision": "ADOPT blend" if adopt else "KEEP Cautious RAR"})
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/quality_test.csv", index=False); print(T.to_string(index=False))

# ---- production 2027
lb = pd.read_csv(f"{V}/s1_features/out/legacy_v3_bat.csv"); lw = pd.read_csv(f"{V}/s1_features/out/legacy_v3_bowl.csv")
B = pd.read_csv(f"{V}/inputs/feature_vectors/batters_vectors.csv", low_memory=False)
Wv = pd.read_csv(f"{V}/inputs/feature_vectors/bowlers_vectors.csv", low_memory=False)
prod = {}
for disc, F, mech, nc in [("batting", B, BAT_MECH, "balls_faced"), ("bowling", Wv, BOWL_MECH, "legal_balls")]:
    X = F[list(mech.values())].copy()
    if disc == "bowling":
        X["is_spin"] = F.pace_or_spin.eq("Spin").astype(float)
        X["speed_imputed"] = F.median_speed_kph.isna().astype(float)
        for c in ["median_speed_kph", "pace_off_gap_kph"]:
            X[c] = X[c].fillna(X.groupby(X.is_spin)[c].transform("median"))
        X["spin_x_speed"] = X.is_spin * X.median_speed_kph
    X = X.fillna(X.median())
    n = F[nc].astype(float); rar = F.cautious_rar_per_match.astype(float); tr = n >= 300
    sc = StandardScaler().fit(X[tr]); m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(sc.transform(X[tr]), rar[tr])
    pr = m.predict(sc.transform(X)); k = kstar[disc]
    bl = (n * rar + k * pr) / (n + k)
    prod[disc] = pd.DataFrame({"pid": F.player_id, f"n_{disc[:4]}": n, f"rar_{disc[:4]}": rar,
                               f"rar_{disc[:4]}_blend": np.where(decisions[disc], bl, rar), f"prior_{disc[:4]}": pr,
                               f"rar_{disc[:4]}_blend_lowonly": np.where(decisions[disc] & (n < 300), bl, rar)})
Q = prod["batting"].rename(columns={"n_batt": "n_bat", "rar_batt": "rar_bat", "rar_batt_blend": "rar_bat_blend", "prior_batt": "prior_bat",
                                       "rar_batt_blend_lowonly": "rar_bat_blend_lowonly"}) \
    .merge(prod["bowling"].rename(columns={"n_bowl": "n_bowl"}), on="pid", how="outer")
Q["adopted_bat"] = decisions["batting"]; Q["adopted_bowl"] = decisions["bowling"]
Q = Q[Q.pid.isin(set(lb.pid) | set(lw.pid))]
Q.to_csv(f"{OUT}/quality_2027.csv", index=False)

# ---- movers in the 2027 active pool (combined bat + bowl, as the three-lens quality lens uses)
pool = pd.read_csv(f"{V}/s0_setup/out/pool_2027.csv")
act = pool[(pool.active_12m == True) & pool.pid.notna()].copy(); act["pid"] = act.pid.astype(int)
a = act.merge(Q, on="pid", how="left")
ub = a.n_bat.fillna(0) >= 60; uw = a.n_bowl.fillna(0) >= 60
a["q_old"] = np.where(ub, a.rar_bat.fillna(0), 0) + np.where(uw, a.rar_bowl.fillna(0), 0)
a["q_new"] = np.where(ub, a.rar_bat_blend.fillna(0), 0) + np.where(uw, a.rar_bowl_blend.fillna(0), 0)
a.loc[~ub & ~uw, ["q_old", "q_new"]] = np.nan
a["pct_old"] = a.q_old.rank(pct=True); a["pct_new"] = a.q_new.rank(pct=True); a["pct_move"] = a.pct_new - a.pct_old
plan6 = ["Matheesha Pathirana", "Tejasvi Singh", "Nehal Wadhera", "Vansh Bedi", "Joshua Little", "Jaydev Unadkat"]
mv = pd.concat([a.reindex(a.pct_move.abs().sort_values(ascending=False).index).head(10), a[a.list_name.isin(plan6)],
                a[a.pool_source.astype(str).str.startswith("domestic")].reindex(a.pct_move.abs().sort_values(ascending=False).index).dropna(subset=["pct_move"]).head(8)]).drop_duplicates("pid")
mv = mv[["list_name", "pool_source", "n_bat", "n_bowl", "q_old", "q_new", "pct_old", "pct_new", "pct_move"]].round(3)
mv.to_csv(f"{OUT}/quality_movers_2027.csv", index=False)

L = ["# S3b validation: contact-quality prior for the quality lens", "",
     "Pre-registered rule (fixed before results): adopt per discipline only if the blend beats Cautious RAR on Spearman for low-sample players (< 300 balls) on the forward fold, the paired bootstrap shows it better in >= 75% of 1,000 resamples, and Spearman over all players is not worse.", "",
     "| Check | Result | Status |", "|---|---|---|",
     f"| Leak: fold 1 targets after 23.11.2024; fold 2 targets after 15.12.2025 | asserted in code (window minimum date > cutoff) | PASS |",
     f"| Leak: priors fitted only on cutoff features | features_*_2024 / features_*_2025 (user's leak-free cutoff files) | PASS |",
     f"| k tuned on fold 1 only | batting k = {kstar['batting']}, bowling k = {kstar['bowling']} | PASS |",
     f"| Wicket values W(phase) from the user's engine, data up to each cutoff | fold 2: {json.dumps({k: round(v, 2) for k, v in F2['batting']['W'].items()})} | PASS |",
     f"| Realised samples | >= 60 balls after the cutoff; low-sample n: batting {T.iloc[0].fold2_low_n}, bowling {T.iloc[1].fold2_low_n} | {'PASS' if min(T.fold2_low_n) >= 40 else 'WARN'} |", "",
     "## Test table (forward fold decides)", "", T.set_index("discipline").T.to_markdown(), "",
     "Primary target = the engine's compute_test_targets formula (runs and dismissals centred on par, W(phase) to the cutoff), all tiers, par by tier and phase, tier-weighted, value per innings (batting) or per match (bowling), at least 60 balls after the cutoff.",
     "Disclosure: the first run used a target that did not centre dismissals on par (an IPL-vs-domestic bias). It was fixed to the engine formula before the decision. First-run result also passed for both: batting low 0.022 -> 0.208 (win 99.5%), all 0.002 -> 0.192; bowling low -0.063 -> 0.284 (win 99.9%), all 0.075 -> 0.342.",
     "",
     "## Caveats (read before use)", "",
     f"1. k tuned on fold 1 sits at the top of the grid (k = {kstar['batting']} batting, {kstar['bowling']} bowling). So the blend is mostly the prior, even for 1,000-ball players (weight on own RAR at 1,000 balls = {1000/(1000+kstar['batting']):.0%}).",
     "2. Secondary check on the engine's own IPL-only target: bowling blend better overall (0.033 -> 0.149, n 76); batting blend WORSE overall (0.162 -> 0.054, n 79). IPL-only low-sample groups are too small to read (n 8 and 12).",
     "3. Pooled-par check (par by phase only, keeps tier level): blend better for both, low and overall.",
     "4. fold-2 overall Spearman by k (diagnostic only, not used to pick k): see the row fold2_all_rho_by_k. Batting peaks near k = 400.",
     "5. Safer option for the parent: column *_blend_lowonly applies the blend only where n < 300 and keeps own Cautious RAR for well-sampled players.",
     "6. Speed: cutoff files carry fill constants (132.3 / 91.8 kph); 2027 vectors are 57% missing. Both handled with a speed_imputed flag and pace/spin medians.",
     "7. Movers count a discipline only where the player has at least 60 balls in it.", "",
     f"Decision: batting {'ADOPT' if decisions['batting'] else 'KEEP Cautious RAR'}; bowling {'ADOPT' if decisions['bowling'] else 'KEEP Cautious RAR'}.", "",
     "## Movers in the 2027 active pool (quality percentile, old -> new)", "", mv.to_markdown(index=False)]
open(f"{OUT}/quality_VALIDATION.md", "w").write("\n".join(L) + "\n")
print("\n".join(L[-3:])); print(mv.to_string(index=False))
