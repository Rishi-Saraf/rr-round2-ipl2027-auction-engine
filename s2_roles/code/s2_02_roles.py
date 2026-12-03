#!/usr/bin/env python3
"""S2.02  Roles and latent space.

Groups: BAT (all batters), PACE and SPIN (bowlers split on the vector's pace_or_spin).
Per group:
  1. style / usage features only (value outcomes excluded), KNN imputation within sample
     tier, standardise on QUALIFIED players
  2. PCA to 80% variance (fit on QUALIFIED), GMM with k chosen by BIC in 3..8 (QUALIFIED)
  3. 200x player bootstrap (scaler + PCA + GMM refit, labels predicted on the original
     QUALIFIED players); per-role ARI = ARI of the binary "in role r" partition after mapping
     each bootstrap component to the reference role it overlaps most; merge the least stable
     role into the role that absorbs most of its members until every role has mean ARI >= 0.60
  4. role probability for every player (all tiers) = sum of component posteriors in the role
  5. latent coordinates (PCA scores, PCA-2, t-SNE) and 5 nearest ACTIVE pool alternatives

Usage: python3 -I s2_02_roles.py            (paths are fixed by PLAN.md)
"""
import json
import sys
import time

sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import rr_common as rc

T0 = time.time()
V5 = rc.V5
OUT = V5 / "s2_roles" / "out"
CODE = V5 / "s2_roles" / "code"
SEED = 20261202
N_BOOT = 200
K_RANGE = range(3, 9)
ARI_MIN = 0.60
VAR_TARGET = 0.80
QUAL = "QUALIFIED (120+)"
COV = "spherical"   # Model choice: full-covariance BIC hit the k=3 floor in every group and left 2 roles
                    # after the stability merge; spherical (soft k-means) keeps parameters low enough for
                    # BIC to choose k freely. Full BIC grid for all four covariance types: bic_selection.csv
COV_TYPES = ["full", "tied", "diag", "spherical"]

# ----------------------------------------------------------------------------------------
# Feature register: (feature, block, source, why)
# ----------------------------------------------------------------------------------------
F_BAT = [
    ("share_pp", "usage", "pack: balls faced in overs 1-6 / balls faced (EB k=30)", "WHEN he bats: powerplay exposure"),
    ("share_death", "usage", "pack: balls faced in overs 16-20 / balls faced (EB k=30)", "WHEN he bats: death exposure (middle share is the remainder)"),
    ("median_entry_over", "usage", "vector", "WHEN he walks in"),
    ("median_bat_order", "usage", "vector", "WHERE he bats in the order"),
    ("balls_per_inn", "usage", "vector", "HOW LONG he bats: anchor vs cameo"),
    ("boundary_pct", "style", "vector", "HOW he scores: boundary reliance (tempo descriptor, not a value rate)"),
    ("dot_pct", "style", "vector", "HOW he scores: dot-ball share (strike rotation is the complement)"),
    ("deep_ring_pct", "style", "vector", "HOW he scores: lofted / outfield scoring share"),
    ("behind_square_run_pct", "style", "vector", "WHERE he scores: behind square (late cuts, ramps, glances)"),
    ("off_side_run_pct", "style", "vector", "WHERE he scores: off-side vs leg-side"),
    ("unorthodox_stroke_pct", "style", "vector", "HOW he scores: reverse / ramp / scoop share"),
    ("crease_disruption_pct", "style", "vector", "HOW he scores: charging, making room, walking across"),
    ("acceleration_slope", "style", "vector", "TEMPO: settled RAE minus first-10-ball RAE (slow starter vs fast starter; a contrast, so level-free)"),
    ("gear_shift_elasticity", "style", "vector", "TEMPO: attacking-shot rate change when required rate is high"),
    ("pace_spin_tilt", "style", "derived: rae_vs_pace - rae_vs_spin", "MATCH-UP lean: pace-hitter vs spin-player (a contrast, so level-free)"),
]
F_PACE = [
    ("share_pp", "usage", "pack: legal balls in overs 1-6 / legal balls (EB k=30, pace prior)", "WHEN he bowls: powerplay"),
    ("share_death", "usage", "pack: legal balls in overs 16-20 / legal balls (EB k=30, pace prior)", "WHEN he bowls: death (middle share is the remainder)"),
    ("overs_per_inn", "usage", "vector", "HOW MUCH he bowls: full quota vs part-timer"),
    ("median_speed_kph", "style", "vector (KNN-imputed where under 20 timed balls)", "HOW: pace through the air"),
    ("pace_off_gap_kph", "style", "vector (KNN-imputed where under 20 timed balls)", "HOW: change of pace (median minus 10th percentile)"),
    ("len_yorker_full_pct", "style", "vector", "HOW: full and yorker length share"),
    ("len_short_pct", "style", "vector", "HOW: short-ball share (good/hard length is the remainder)"),
    ("slower_ball_pct", "style", "pack: cutters, back-of-hand, knuckle, slow ball, slow bouncer / styled legal balls (EB k=30)", "HOW: slower-ball reliance"),
    ("swing_style_pct", "style", "pack: inswing, outswing, reverse swing / styled legal balls (EB k=30)", "HOW: swing bowler vs seam/hit-the-deck"),
    ("bouncer_style_pct", "style", "pack: bouncers / styled legal balls (EB k=30)", "HOW: bouncer use"),
    ("around_wicket_pct", "style", "vector", "HOW: angle of attack"),
    ("stumps_off_line_pct", "style", "vector", "HOW: attacks the stumps vs bowls wide lines"),
]
F_SPIN = [
    ("share_pp", "usage", "pack: legal balls in overs 1-6 / legal balls (EB k=30, spin prior)", "WHEN he bowls: powerplay"),
    ("share_death", "usage", "pack: legal balls in overs 16-20 / legal balls (EB k=30, spin prior)", "WHEN he bowls: death"),
    ("overs_per_inn", "usage", "vector", "HOW MUCH he bowls: full quota vs part-timer"),
    ("wrist_style_pct", "style", "pack: leg-break, googly, flipper, chinaman, top-spinner / styled legal balls (EB k=30)", "HOW: wrist spin vs finger spin (ball-tracked, not the label)"),
    ("wrong_un_pct", "style", "pack: googly, doosra, carrom / styled legal balls (EB k=30)", "HOW: ball that turns the other way"),
    ("arm_ball_pct", "style", "pack: arm ball, slider, quicker ball / styled legal balls (EB k=30)", "HOW: skiddy straight-on variation"),
    ("median_speed_kph", "style", "vector (KNN-imputed where under 20 timed balls)", "HOW: pace through the air (flight vs dart)"),
    ("pace_off_gap_kph", "style", "vector (KNN-imputed where under 20 timed balls)", "HOW: change of pace"),
    ("len_yorker_full_pct", "style", "vector", "HOW: full length share"),
    ("len_short_pct", "style", "vector", "HOW: short length share"),
    ("around_wicket_pct", "style", "vector", "HOW: angle of attack"),
    ("stumps_off_line_pct", "style", "vector", "HOW: attacks the stumps vs bowls wide"),
]
EXCLUDED = [
    ("BAT", "rae_per_100b, rae_* by length / pace / spin / pitch (absolute), startup_rae_b1_10", "value outcome; kept out so roles are not good-vs-bad (only level-free contrasts used)"),
    ("BAT", "clean_contact_pct, false_shot_pct, luck_adj_out_per_100b, shrunk_out_100b, wicket_val_100b, total_bat_val_100b", "execution quality / value"),
    ("BAT", "ko_*, pressure_*, hp_*, mom_rate_valid, form_trend_25_26, unorthodox_runs_added_100b, unorthodoxy_score, post_wicket_composure, bowler_targeting_iq, pitch_adaptation_iq", "value or situational outcome"),
    ("BAT", "rotation_123_pct", "redundant: dot_pct + rotation_123_pct + boundary_pct = 1 per ball faced"),
    ("BAT", "balls_faced, innings_played, avg_opp_quality, top_tier_*, xi_trust_pct, impact_sub_*, is_wk_pct", "sample size / context / selection; is_wk_pct is shown in profiles only"),
    ("BOWL", "econ_vs_par*, wkt24*, luck_adj_wkt_per_24, ko_econ_vs_par, dot_pct*, induced_false_shot_pct, deep_ring_conceded_pct, bad_ball_pct", "value outcome or execution quality"),
    ("BOWL", "pressure_*, hp_*, mom_rate_valid, form_trend_25_26, post_bndry_bounce_back, pitch_adaptation_iq, in_over_plan_b_pct", "value or situational outcome"),
    ("BOWL", "len_good_hard_pct", "redundant: remainder of the length mix"),
    ("BOWL", "variation_mix_pct", "replaced by the finer pack split (slower ball / bouncer for pace; wrong'un / arm ball for spin)"),
    ("BOWL", "speed_coverage_pct, phase_versatility, legal_balls, innings_bowled, top_tier_*, xi_trust_pct, overs_2025_26, impact_sub_*", "sample size / coverage / summary of usage already in the phase shares"),
    ("ALL", "v3_* and composite_value_score", "older model outputs; not features (instruction)"),
]
GROUP_FEATS = {"BAT": F_BAT, "PACE": F_PACE, "SPIN": F_SPIN}
VALUE_COL = {"BAT": "rae_per_100b", "PACE": "econ_vs_par", "SPIN": "econ_vs_par"}

# ----------------------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------------------
bat = pd.read_csv(V5 / "inputs/feature_vectors/batters_vectors.csv")
bwl = pd.read_csv(V5 / "inputs/feature_vectors/bowlers_vectors.csv")
assert bat["player_id"].is_unique and bwl["player_id"].is_unique
ub = pd.read_csv(OUT / "usage_bat_from_pack.csv")
uw = pd.read_csv(OUT / "usage_bowl_from_pack.csv")
bat = bat.merge(ub, left_on="player_id", right_on="pid", how="left", validate="1:1")
bwl = bwl.merge(uw, left_on="player_id", right_on="pid", how="left", validate="1:1")
assert (bat["bf_total"] == bat["balls_faced"]).all()
assert (bwl["lb_total"] == bwl["legal_balls"]).all()
bat["pace_spin_tilt"] = bat["rae_vs_pace"] - bat["rae_vs_spin"]
bwl = bwl.copy()
bwl["left_arm"] = bwl["bowling_type"].fillna("").str.startswith("Left-arm").astype(int)
bwl.loc[bwl["bowling_type"] == "Slow left-arm orthodox", "left_arm"] = 1

pool = pd.read_csv(V5 / "s0_setup/out/pool_2027.csv")
pool = pool[pool["pid"].notna()].copy()
pool["pid"] = pool["pid"].astype(int)
rr = pd.read_csv(V5 / "s0_setup/out/rr_retained.csv")
RR = set(rr["pid"].astype(int))
POOL = set(pool["pid"])
ACTIVE = set(pool.loc[pool["active_12m"] == True, "pid"])  # noqa: E712
pool_meta = pool.set_index("pid")[["list_name", "overseas", "base_cr", "active_12m"]]

GROUP_DF = {
    "BAT": bat.copy(),
    "PACE": bwl[bwl["pace_or_spin"] == "Pace"].copy(),
    "SPIN": bwl[bwl["pace_or_spin"] == "Spin"].copy(),
}


def knn_impute_within_tier(df, feats):
    """KNN (k=10) imputation inside each sample tier, on tier-standardised features."""
    X = df[feats].astype(float).copy()
    nmiss = X.isna().sum(axis=1)
    for tier, idx in df.groupby("sample_tier").groups.items():
        sub = X.loc[idx]
        if not sub.isna().any().any():
            continue
        mu, sd = sub.mean(), sub.std(ddof=0).replace(0, 1.0)
        Z = (sub - mu) / sd
        Zi = KNNImputer(n_neighbors=10).fit_transform(Z.values)
        X.loc[idx] = Zi * sd.values + mu.values
    return X, nmiss


def fit_pipeline(Xq, n_comp, k, seed, n_init):
    sc = StandardScaler().fit(Xq)
    pca = PCA(n_components=n_comp, random_state=seed).fit(sc.transform(Xq))
    P = pca.transform(sc.transform(Xq))
    gmm = GaussianMixture(k, covariance_type=COV, n_init=n_init, random_state=seed, reg_covar=1e-4).fit(P)
    return sc, pca, gmm


def roles_from_post(post, cmap, n_roles):
    rp = np.zeros((post.shape[0], n_roles))
    for c, r in cmap.items():
        rp[:, r] += post[:, c]
    return rp


def boot_role_labels(Lb, ref, n_roles):
    """Map each bootstrap component to the reference role it overlaps most (many-to-one)."""
    out = np.empty_like(Lb)
    for c in np.unique(Lb):
        m = Lb == c
        out[m] = np.bincount(ref[m], minlength=n_roles).argmax()
    return out


def stability(boot_labels, ref, n_roles):
    B = boot_labels.shape[0]
    ari = np.zeros((B, n_roles))
    conf = np.zeros((n_roles, n_roles))
    whole = np.zeros(B)
    for b in range(B):
        br = boot_role_labels(boot_labels[b], ref, n_roles)
        whole[b] = adjusted_rand_score(ref, br)
        for r in range(n_roles):
            ari[b, r] = adjusted_rand_score(ref == r, br == r)
            m = ref == r
            if m.any():
                conf[r] += np.bincount(br[m], minlength=n_roles) / m.sum()
    return ari, conf / B, whole


results = {}
feat_rows, bic_rows, merge_rows = [], [], []
for g, flist in GROUP_FEATS.items():
    df = GROUP_DF[g].reset_index(drop=True)
    feats = [f[0] for f in flist]
    X, nmiss = knn_impute_within_tier(df, feats)
    qmask = (df["sample_tier"] == QUAL).values
    Xq = X.values[qmask]
    nq = int(qmask.sum())

    # PCA dimension (80% variance) on QUALIFIED
    sc0 = StandardScaler().fit(Xq)
    pca_full = PCA(random_state=SEED).fit(sc0.transform(Xq))
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = int(np.searchsorted(cum, VAR_TARGET) + 1)

    # k by BIC
    sc, pca, _ = fit_pipeline(Xq, n_comp, 3, SEED, 1)
    Pq = pca.transform(sc.transform(Xq))
    bics = {}
    for cov in COV_TYPES:
        for k in K_RANGE:
            gm = GaussianMixture(k, covariance_type=cov, n_init=10, random_state=SEED, reg_covar=1e-4).fit(Pq)
            bic = gm.bic(Pq)
            if cov == COV:
                bics[k] = bic
            bic_rows.append({"group": g, "covariance": cov, "k": k, "bic": round(bic, 2), "n_qualified": nq,
                             "n_pcs": n_comp, "used_covariance": cov == COV})
    k_best = min(bics, key=bics.get)
    for r_ in bic_rows:
        if r_["group"] == g:
            r_["chosen"] = (r_["covariance"] == COV and r_["k"] == k_best)
    gmm = GaussianMixture(k_best, covariance_type=COV, n_init=10, random_state=SEED, reg_covar=1e-4).fit(Pq)
    post_q = gmm.predict_proba(Pq)

    # bootstrap
    rng = np.random.default_rng(SEED)
    boot = np.zeros((N_BOOT, nq), dtype=int)
    for b in range(N_BOOT):
        idx = rng.integers(0, nq, nq)
        scb, pcab, gmb = fit_pipeline(Xq[idx], n_comp, k_best, SEED + 1 + b, 3)
        boot[b] = gmb.predict(pcab.transform(scb.transform(Xq)))

    # merge loop
    cmap = {c: c for c in range(k_best)}
    raw_ari = None
    step = 0
    while True:
        n_roles = len(set(cmap.values()))
        ref = roles_from_post(post_q, cmap, n_roles).argmax(axis=1)
        ari, conf, whole = stability(boot, ref, n_roles)
        if raw_ari is None:
            raw_ari = ari.mean(axis=0)
        means = ari.mean(axis=0)
        merge_rows.append({"group": g, "step": step, "n_roles": n_roles,
                           "role_ari_means": json.dumps([round(x, 3) for x in means]),
                           "role_sizes": json.dumps(np.bincount(ref, minlength=n_roles).tolist()),
                           "partition_ari_mean": round(whole.mean(), 3)})
        if means.min() >= ARI_MIN or n_roles <= 1:
            break
        # Merge rule (Model): try every pair of roles and keep the merge that gives the highest
        # minimum per-role ARI afterwards (ties: higher mean ARI). Bootstrap fits are reused.
        best = None
        for a in range(n_roles):
            for b2 in range(a + 1, n_roles):
                trial = {c: (a if r == b2 else r) for c, r in cmap.items()}
                uniq_t = sorted(set(trial.values()))
                trial = {c: uniq_t.index(r) for c, r in trial.items()}
                nr_t = n_roles - 1
                ref_t = roles_from_post(post_q, trial, nr_t).argmax(axis=1)
                if nr_t == 1:
                    score = (1.0, 1.0)
                else:
                    ari_t, _, _ = stability(boot, ref_t, nr_t)
                    mt = ari_t.mean(axis=0)
                    score = (mt.min(), mt.mean())
                if best is None or score > best[0]:
                    best = (score, a, b2, trial)
        (smin, smean), a, b2, trial = best
        merge_rows[-1]["action"] = (f"merge role {b2} (n={int((ref == b2).sum())}, ARI {means[b2]:.3f}) with role {a} "
                                    f"(n={int((ref == a).sum())}, ARI {means[a]:.3f}); min role ARI after merge {smin:.3f}")
        cmap = trial
        step += 1

    # full assignment (all tiers)
    Pall = pca.transform(sc.transform(X.values))
    post_all = gmm.predict_proba(Pall)
    ll_all = gmm.score_samples(Pall)                       # log-density under the fitted mixture
    ll_p01 = float(np.percentile(gmm.score_samples(Pq), 1))  # 1st percentile of QUALIFIED players
    rp_all = roles_from_post(post_all, cmap, n_roles)
    results[g] = dict(ll_all=ll_all, ll_p01=ll_p01, boot=boot, post_q=post_q, df=df, X=X, nmiss=nmiss, qmask=qmask, feats=feats, n_comp=n_comp, k=k_best,
                      cmap=cmap, n_roles=n_roles, ari=ari, whole=whole, raw_ari=raw_ari,
                      Pall=Pall, rp_all=rp_all, ref=ref, sc=sc, pca=pca, cumvar=cum[n_comp - 1])

    # feature register rows (correlation with the value metric among QUALIFIED)
    vcol = VALUE_COL[g]
    for f, block, src, why in flist:
        q = df.loc[qmask]
        feat_rows.append({
            "group": g, "feature": f, "block": block, "source": src, "why_used": why,
            "n_missing_all": int(df[f].isna().sum()), "n_missing_qualified": int(q[f].isna().sum()),
            "imputation": "KNN k=10 within sample tier" if df[f].isna().any() else "none needed",
            f"corr_with_value_qualified": round(float(np.corrcoef(X.loc[qmask, f], q[vcol])[0, 1]), 3),
            "value_metric": vcol,
            "pca_loading_abs_sum_top3": round(float(np.abs(pca.components_[:3, feats.index(f)]).sum()), 3),
        })
    print(f"[{g}] n={len(df)} qualified={nq} pcs={n_comp} (cum var {cum[n_comp-1]:.3f}) k_BIC={k_best} -> roles={n_roles}; "
          f"role ARI means={np.round(ari.mean(axis=0), 3).tolist()} t={time.time()-T0:.0f}s")

pd.DataFrame(feat_rows).to_csv(OUT / "role_features_used.csv", index=False)
pd.DataFrame([{"group": a, "features_excluded": b, "reason": c} for a, b, c in EXCLUDED]).to_csv(OUT / "role_features_excluded.csv", index=False)
pd.DataFrame(bic_rows).to_csv(OUT / "bic_selection.csv", index=False)
pd.DataFrame(merge_rows).to_csv(OUT / "merge_log.csv", index=False)

# ----------------------------------------------------------------------------------------
# Profiles (standardised mean difference, QUALIFIED players, role vs rest of group)
# ----------------------------------------------------------------------------------------
DESCR = {"BAT": ["rae_per_100b", "is_wk_pct", "share_mid", "raw_sr"],
         "PACE": ["econ_vs_par", "left_arm", "share_mid", "econ_vs_par_death"],
         "SPIN": ["econ_vs_par", "left_arm", "share_mid", "variation_mix_pct"]}
SORT_KEY = {"BAT": lambda m: m["median_entry_over"],
            "PACE": lambda m: -(m["share_pp"] - m["share_death"]),
            "SPIN": lambda m: m["wrist_style_pct"] * 10 - m["share_pp"]}
prof_rows = []
for g, R in results.items():
    df, X, qm, feats = R["df"], R["X"], R["qmask"], R["feats"]
    lab_all = R["rp_all"].argmax(axis=1)
    lq = lab_all[qm]
    Xq = X.loc[qm]
    # order roles by a cricket-readable key
    means = {r: Xq[lq == r].mean() for r in range(R["n_roles"])}
    order = sorted(range(R["n_roles"]), key=lambda r: SORT_KEY[g](means[r]))
    letters = "ABCDEFGH"
    R["role_code"] = {r: f"{g}-{letters[i]}" for i, r in enumerate(order)}
    for r in order:
        inr = lq == r
        row = {"group": g, "role_id": R["role_code"][r], "n_qualified": int(inr.sum()), "n_all": int((lab_all == r).sum())}
        smd = {}
        for f in feats:
            a, b_ = Xq.loc[inr, f], Xq.loc[~inr, f]
            sp = np.sqrt((a.var(ddof=1) + b_.var(ddof=1)) / 2)
            smd[f] = (a.mean() - b_.mean()) / sp if sp > 0 else 0.0
            row[f"mean_{f}"] = round(a.mean(), 4)
            row[f"smd_{f}"] = round(smd[f], 3)
        top = sorted(smd, key=lambda f: -abs(smd[f]))[:5]
        row["top_separating"] = "; ".join(f"{f} ({smd[f]:+.2f} sd, mean {Xq.loc[inr, f].mean():.3g})" for f in top)
        dq = df.loc[qm].reset_index(drop=True)
        for d in DESCR[g]:
            row[f"descr_mean_{d}"] = round(float(dq.loc[inr, d].mean()), 4)
        bt = dq.loc[inr, "bowling_type"].fillna("NA").value_counts()
        row["bowling_type_mix"] = "; ".join(f"{k}: {v}" for k, v in bt.head(4).items()) if g != "BAT" else ""
        prof_rows.append(row)
prof = pd.DataFrame(prof_rows)
prof.to_csv(OUT / "_role_profiles_raw.csv", index=False)

import pickle  # noqa: E402
pickle.dump({g: {k: v for k, v in R.items() if k not in ("sc", "pca")} for g, R in results.items()},
            open(OUT / "_s2_state.pkl", "wb"))
print(prof[["group", "role_id", "n_qualified", "n_all", "top_separating"]].to_string())
print(f"done {time.time()-T0:.0f}s")
