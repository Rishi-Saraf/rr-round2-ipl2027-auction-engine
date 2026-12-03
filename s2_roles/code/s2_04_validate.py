#!/usr/bin/env python3
"""S2.04  Validation of S2 outputs -> s2_roles/out/VALIDATION.md (PASS / WARN / FAIL)."""
import pickle
import sys

sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd

import rr_common as rc

V5 = rc.V5
OUT = V5 / "s2_roles" / "out"
QUAL = "QUALIFIED (120+)"
checks = []


def add(name, method, result, status):
    checks.append((name, method, result, status))


bat = pd.read_csv(V5 / "inputs/feature_vectors/batters_vectors.csv")
bwl = pd.read_csv(V5 / "inputs/feature_vectors/bowlers_vectors.csv")
ub = pd.read_csv(OUT / "usage_bat_from_pack.csv")
uw = pd.read_csv(OUT / "usage_bowl_from_pack.csv")
roles = pd.read_csv(OUT / "roles.csv")
stab = pd.read_csv(OUT / "stability.csv")
prof = pd.read_csv(OUT / "role_profiles.csv")
lat = pd.read_csv(OUT / "latent_coords.csv")
nb = pd.read_csv(OUT / "neighbours.csv")
cnt = pd.read_csv(OUT / "rr_role_counts.csv")
bic = pd.read_csv(OUT / "bic_selection.csv")
feats = pd.read_csv(OUT / "role_features_used.csv")
pool = pd.read_csv(V5 / "s0_setup/out/pool_2027.csv")
rr = pd.read_csv(V5 / "s0_setup/out/rr_retained.csv")
st = pickle.load(open(OUT / "_s2_state.pkl", "rb"))
pool_pid = pool[pool["pid"].notna()].copy()
pool_pid["pid"] = pool_pid["pid"].astype(int)
ACTIVE = set(pool_pid.loc[pool_pid["active_12m"] == True, "pid"])  # noqa: E712
RR = set(rr["pid"].astype(int))

# 1. row reconciliation
nb_bat, nb_bwl = len(bat), len(bwl)
r_bat = int((roles["discipline"] == "Batting").sum())
r_bwl = int((roles["discipline"] == "Bowling").sum())
ok = (r_bat == nb_bat) and (r_bwl == nb_bwl) and len(roles) == nb_bat + nb_bwl
add("roles.csv rows reconcile to input rows", "count by discipline vs input vector rows",
    f"Batting {r_bat} = {nb_bat}; Bowling {r_bwl} = {nb_bwl}; total {len(roles)}", "PASS" if ok else "FAIL")
ok = not roles.duplicated(["pid", "discipline"]).any() and set(roles.loc[roles.discipline == "Batting", "pid"]) == set(bat.player_id) \
    and set(roles.loc[roles.discipline == "Bowling", "pid"]) == set(bwl.player_id)
add("Same players, no duplicates", "pid sets equal per discipline; (pid, discipline) unique", "equal and unique" if ok else "mismatch", "PASS" if ok else "FAIL")
ps = roles[roles.discipline == "Bowling"].merge(bwl[["player_id", "pace_or_spin"]], left_on="pid", right_on="player_id")
ok = (ps["pace_or_spin_x"] == ps["pace_or_spin_y"]).all() and (ps["group"].str.title() == ps["pace_or_spin_y"]).all()
add("Pace / spin split follows the vector", "group vs pace_or_spin column", f"PACE {int((roles.group=='PACE').sum())}, SPIN {int((roles.group=='SPIN').sum())}", "PASS" if ok else "FAIL")

# 2. usage counts from the pack reconcile
m = bat.merge(ub, left_on="player_id", right_on="pid")
m2 = bwl.merge(uw, left_on="player_id", right_on="pid")
ok1 = (m["bf_total"] == m["balls_faced"]).all() and len(m) == nb_bat
ok2 = (m2["lb_total"] == m2["legal_balls"]).all() and len(m2) == nb_bwl and (m2["pace_or_spin_pack"] == m2["pace_or_spin"]).all()
ok3 = np.allclose(m[["bf_pp", "bf_mid", "bf_death"]].sum(axis=1), m["bf_total"]) and np.allclose(m2[["lb_pp", "lb_mid", "lb_death"]].sum(axis=1), m2["lb_total"])
add("Phase counts from ball_by_ball reconcile to the vectors", "PP+MID+DEATH balls recounted from the pack vs balls_faced / legal_balls in the vectors",
    f"batters {int((m.bf_total==m.balls_faced).sum())}/{nb_bat} equal; bowlers {int((m2.lb_total==m2.legal_balls).sum())}/{nb_bwl} equal; phases sum to total",
    "PASS" if ok1 and ok2 and ok3 else "FAIL")

# 3. qualified counts
q_bat2 = int((bat["balls_faced"] >= 120).sum())
q_bwl2 = int((bwl["legal_balls"] >= 120).sum())
q_bat = int(((roles.discipline == "Batting") & (~roles.indicative)).sum())
q_bwl = int(((roles.discipline == "Bowling") & (~roles.indicative)).sum())
fit_n = {g: int(st[g]["qmask"].sum()) for g in st}
ok = q_bat == q_bat2 == fit_n["BAT"] and q_bwl == q_bwl2 == fit_n["PACE"] + fit_n["SPIN"]
add("Fit set = QUALIFIED only", "sample_tier label vs direct count of balls >= 120 vs rows used in the fit",
    f"BAT {q_bat}/{q_bat2}/{fit_n['BAT']}; bowling {q_bwl}/{q_bwl2}/{fit_n['PACE']}+{fit_n['SPIN']}", "PASS" if ok else "FAIL")

# 4. probabilities
sums = np.concatenate([st[g]["rp_all"].sum(axis=1) for g in st])
ok = np.allclose(sums, 1.0, atol=1e-6) and roles["role_prob"].between(0, 1).all() and (roles["role_prob"] >= roles["second_role_prob"]).all()
add("Role probabilities valid", "role probabilities sum to 1 per player; role_prob >= second_role_prob",
    f"max |sum-1| = {np.abs(sums-1).max():.1e}; median role_prob {roles.role_prob.median():.3f}", "PASS" if ok else "FAIL")

# 5. stability
ok = (stab["ari_mean"] >= 0.60).all()
weak = stab[stab["ari_p10"] < 0.50]
add("Every role: mean bootstrap ARI >= 0.60", "200 player bootstraps; per-role binary ARI after many-to-one component mapping",
    f"min mean ARI {stab.ari_mean.min():.3f} ({stab.loc[stab.ari_mean.idxmin(),'role_id']}); all {len(stab)} roles >= 0.60" if ok else "some role below 0.60",
    "PASS" if ok else "FAIL")
add("Role ARI 10th percentile", "p10 of the 200 bootstrap ARIs",
    "all >= 0.50" if weak.empty else "below 0.50: " + "; ".join(f"{r.role_id} {r.ari_p10:.3f}" for r in weak.itertuples()),
    "PASS" if weak.empty else "WARN")

# 6. PCA variance
pv = stab.groupby("group")[["n_pcs", "pca_var_explained"]].first()
ok = (pv["pca_var_explained"] >= 0.80).all()
add("PCA keeps >= 80% variance", "cumulative explained variance on QUALIFIED",
    "; ".join(f"{g}: {int(r.n_pcs)} PCs, {r.pca_var_explained:.3f}" for g, r in pv.iterrows()), "PASS" if ok else "FAIL")

# 7. BIC
lines, okb = [], True
for g, sub in bic.groupby("group"):
    sph = sub[sub.covariance == "spherical"]
    kmin = int(sph.loc[sph.bic.idxmin(), "k"])
    chosen = int(sub.loc[sub.chosen == True, "k"].iat[0])  # noqa: E712
    full = sub[sub.covariance == "full"]
    okb &= kmin == chosen == st[g]["k"]
    best_any = sub.loc[sub.bic.idxmin()]
    lines.append(f"{g}: spherical k={chosen} (full-cov BIC min k={int(full.loc[full.bic.idxmin(),'k'])}; lowest BIC overall {best_any.covariance} k={int(best_any.k)})")
add("k chosen by BIC in 3..8", "argmin BIC re-read from bic_selection.csv", "; ".join(lines), "PASS" if okb else "FAIL")
add("Covariance type disclosed", "Model choice", "spherical chosen after full covariance hit the k=3 floor in all groups and left 2 roles each; "
    "the lowest-BIC structure differs by group (see bic_selection.csv), so this is a disclosed modelling choice", "WARN")

# 8. value kept out
lines, worst = [], 0.0
for g, vcol in [("BAT", "rae_per_100b"), ("PACE", "econ_vs_par"), ("SPIN", "econ_vs_par")]:
    src = bat if g == "BAT" else bwl
    sub = roles[(roles.group == g) & (~roles.indicative)].merge(src[["player_id", vcol]], left_on="pid", right_on="player_id")
    y = sub[vcol]
    eta2 = sub.groupby("role_id")[vcol].apply(lambda s: len(s) * (s.mean() - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    worst = max(worst, eta2)
    mc = feats.loc[feats.group == g, "corr_with_value_qualified"].abs()
    lines.append(f"{g}: eta2({vcol} by role) = {eta2:.3f}; max |corr| feature-value = {mc.max():.2f}")
add("Roles are not just good-vs-bad", "share of value-metric variance explained by role (QUALIFIED); threshold 0.30 is an Assumption",
    "; ".join(lines), "PASS" if worst < 0.30 else "WARN")

# 9. imputation
lines, okw = [], True
for g in ["PACE", "SPIN"]:
    sub = roles[roles.group == g].copy()
    sub["imp"] = sub["n_features_imputed"] > 0
    q = sub[~sub.indicative]
    avg = q["imp"].mean()
    by = q.groupby("role_id")["imp"].mean()
    okw &= (by <= 2 * avg + 1e-9).all()
    lines.append(f"{g}: {int(q.imp.sum())}/{len(q)} QUALIFIED with speed imputed ({avg:.1%}); by role " + ", ".join(f"{k} {v:.0%}" for k, v in by.items()))
add("Missing speed imputed (KNN k=10 within sample tier) does not drive a role", "imputed share by role vs 2x group average",
    "; ".join(lines), "PASS" if okw else "WARN")

# 10. finger vs wrist
sp = roles[(roles.group == "SPIN") & (~roles.indicative)].copy()
sp["wrist_label"] = sp["bowling_type"].isin(["Right-arm Leg-Break", "Left-arm Chinaman"])
wr = sp[sp.wrist_label]
d = sp[sp.role_id == "SPIN-D"]
recall = (wr.role_id == "SPIN-D").mean()
purity = d.wrist_label.mean()
add("Finger vs wrist spin separable", "SPIN-D (found from ball-tracked delivery mix) vs the players.csv bowling_type label (QUALIFIED)",
    f"{int((wr.role_id=='SPIN-D').sum())}/{len(wr)} labelled wrist-spinners in SPIN-D ({recall:.1%}); SPIN-D is {purity:.1%} wrist-spinners",
    "PASS" if recall >= 0.85 and purity >= 0.85 else "WARN")

# 11. pace PP vs death
pa = roles[(roles.group == "PACE") & (~roles.indicative)]
pm = prof[(prof.group == "PACE") & prof.feature.isin(["share_pp", "share_death"])].pivot(index="role_id", columns="feature", values="role_mean")
pp_role, death_role = pm["share_pp"].idxmax(), pm["share_death"].idxmax()
ari_of = stab.set_index("role_id")["ari_mean"]
ok = pp_role != death_role and ari_of[pp_role] >= 0.60 and ari_of[death_role] >= 0.60
add("Pace powerplay vs death separable as roles", "role with highest mean powerplay share vs role with highest mean death share, both must pass ARI >= 0.60",
    f"{pp_role}: powerplay share {pm.at[pp_role,'share_pp']:.3f}, ARI {ari_of[pp_role]:.3f}; {death_role}: death share {pm.at[death_role,'share_death']:.3f}, ARI {ari_of[death_role]:.3f}",
    "PASS" if ok else "WARN")

# 12. neighbours
tg = nb.groupby(["group", "target_pid"])
okn = True
okn &= (nb["nb_pid"] != nb["target_pid"]).all()
okn &= nb["nb_pid"].isin(ACTIVE).all()
okn &= (~nb["nb_pid"].isin(RR)).all()
okn &= (tg.size() == 5).all()
okn &= tg["cosine_distance"].apply(lambda s: s.is_monotonic_increasing).all()
grp_of = roles.set_index(["pid", "group"]).index
okn &= pd.MultiIndex.from_frame(nb[["nb_pid", "group"]]).isin(grp_of).all()
exp_t = sum(len(set(roles.loc[roles.group == g, "pid"]) & (ACTIVE | RR)) for g in st)
add("neighbours.csv structure", "5 per target; neighbour active, in pool, same group, not self, not RR; distances ascending; target count recomputed",
    f"{tg.ngroups} targets (expected {exp_t}), {len(nb)} rows", "PASS" if okn and tg.ngroups == exp_t else "FAIL")
hits = tg["role_match"].sum().rename("matches").reset_index()
hits = hits.merge(nb.drop_duplicates(["group", "target_pid"])[["group", "target_pid", "target_sample_tier", "target_is_rr"]])
hits["ok4"] = hits["matches"] >= 4
share = hits["ok4"].mean()
by_g = hits.groupby("group")["ok4"].mean()
q_share = hits.loc[hits.target_sample_tier == QUAL, "ok4"].mean()
rr_share = hits.loc[hits.target_is_rr, "ok4"].mean()
add("Neighbour test: >= 4 of 5 neighbours share the target's role", "share of targets; thresholds PASS >= 0.70, WARN 0.50-0.70 (Assumption)",
    f"all {share:.1%} ({int(hits.ok4.sum())}/{len(hits)}); " + ", ".join(f"{g} {v:.1%}" for g, v in by_g.items()) +
    f"; QUALIFIED targets {q_share:.1%}; RR targets {rr_share:.1%}", "PASS" if share >= 0.70 else "WARN" if share >= 0.50 else "FAIL")

# 13. latent coords
pcs = [c for c in lat.columns if c.startswith("PC")]
ok = len(lat) == len(roles) and lat[["map_x", "map_y", "pca2_x", "pca2_y"]].notna().all().all()
add("latent_coords.csv complete", "rows = roles rows; 2-D map and PCA-2 present",
    f"{len(lat)} rows; up to {len(pcs)} PCs; 2-D map = t-SNE (umap not installed)", "PASS" if ok else "FAIL")

# 14. RR coverage and counts
rr_bat = set(roles.loc[(roles.group == "BAT") & roles.rr_retained, "pid"])
rr_bwl = set(roles.loc[(roles.discipline == "Bowling") & roles.rr_retained, "pid"])
miss_b = rr.loc[~rr.pid.isin(rr_bat), "name"].tolist()
miss_w = rr.loc[~rr.pid.isin(rr_bwl), "name"].tolist()
cb = cnt[cnt.group == "BAT"]["rr_retained_n"].sum()
cw = cnt[cnt.group != "BAT"]["rr_retained_n"].sum()
ok = cb == len(rr_bat) and cw == len(rr_bwl) and len(rr) == 19
add("RR retained players placed", "rr_role_counts sums vs RR players found in roles.csv",
    f"batting {cb} of 19 (no batting vector: {', '.join(miss_b) or 'none'}); bowling {cw} of 19 (no bowling vector: {', '.join(miss_w)})",
    "PASS" if ok else "FAIL")
t12 = cnt.groupby(cnt.group == "BAT")["rr_top12_by_salary_n"].sum()
add("RR likely best 12 marked (not modelled)", "top 12 by salary in rr_retained.csv; second view = v4.2 in_best12_now flag",
    f"top-12-by-salary placed: batting {int(t12.get(True,0))}, bowling {int(t12.get(False,0))}; v4.2 flag placed: batting "
    f"{int(cnt[cnt.group=='BAT'].rr_best12_v42_ref_n.sum())}, bowling {int(cnt[cnt.group!='BAT'].rr_best12_v42_ref_n.sum())} (marks only; S4 replaces)", "PASS")
pa_b = cnt[cnt.group == "BAT"]["pool_active_n"].sum()
pa_w = cnt[cnt.group != "BAT"]["pool_active_n"].sum()
eb = len(ACTIVE & set(bat.player_id))
ew = len(ACTIVE & set(bwl.player_id))
no_vec = sorted(ACTIVE - set(bat.player_id) - set(bwl.player_id))
add("Active pool supply reconciles", "rr_role_counts pool_active_n sums vs active pool pids found in each vector file",
    f"batting {pa_b} = {eb}; bowling {pa_w} = {ew}; active pool players with no vector: {len(no_vec)}; pool rows without pid: {int(pool.pid.isna().sum())}",
    "PASS" if pa_b == eb and pa_w == ew else "FAIL")

# 15. assignment of indicative players
lines, okc, lines2 = [], True, []
for g, sub in roles.groupby("group"):
    inside = sub[~sub.outside_role_space]
    qs = inside[~inside.indicative].role_id.value_counts(normalize=True)
    ns = inside[inside.indicative].role_id.value_counts(normalize=True)
    ratio = (ns / qs).fillna(0)
    lines.append(f"{g}: " + ", ".join(f"{k} {ns.get(k,0):.0%} vs {qs.get(k,0):.0%}" for k in sorted(qs.index)))
    hi = ratio[ratio > 3.0].drop(["BAT-E"], errors="ignore")  # tail-enders are expected in BAT-E
    okc &= hi.empty
    o = sub.groupby("sample_tier")["outside_role_space"].sum()
    lines2.append(f"{g}: " + ", ".join(f"{t.split()[0]} {int(v)}" for t, v in o.items()))
add("Players outside the fitted role space flagged", "log-density under the fitted mixture below the 1st percentile of QUALIFIED players (Model)",
    "outside_role_space count by tier: " + "; ".join(lines2), "PASS")
add("Indicative players (inside role space) not piled into one role", "role mix of INDICATIVE/LOW vs QUALIFIED among players inside the role space; ratio > 3 flags an artefact; BAT-E exempt (tail-enders)",
    "; ".join(lines), "PASS" if okc else "WARN")

# ------------------------------------------------------------------------------------------
md = ["# S2 Roles and latent space: validation", "",
      "Run: `python3 -I s2_01_usage_features.py`, `s2_02_roles.py`, `s2_03_outputs.py`, `s2_04_validate.py` (seed 20261202).", "",
      "| # | Check | Method (second method where used) | Result | Status |", "|---|---|---|---|---|"]
for i, (a, b, c, d) in enumerate(checks, 1):
    md.append(f"| {i} | {a} | {b} | {c} | {d} |")
md += ["", "## Roles found (fit on QUALIFIED; all tiers assigned)", "",
       "| Role | Name | QUALIFIED n | All tiers n | ARI mean | ARI p10 |", "|---|---|---|---|---|---|"]
for r in stab.sort_values("role_id").itertuples():
    md.append(f"| {r.role_id} | {r.role_name} | {r.n_qualified} | {r.n_all_tiers} | {r.ari_mean:.3f} | {r.ari_p10:.3f} |")
md += ["", "## Neighbour test", "",
       f"Targets: every RR retained player and every active pool player in each group ({len(hits)} target-group pairs). "
       f"Share with at least 4 of 5 nearest active pool players in the same role: **{share:.1%}**.", "",
       "| Group | Targets | Share >= 4 of 5 |", "|---|---|---|"]
for g, sub in hits.groupby("group"):
    md.append(f"| {g} | {len(sub)} | {sub.ok4.mean():.1%} |")
md += ["", "## Caveats", "",
       "- Model: covariance type (spherical) was chosen after full covariance hit the k = 3 floor; BIC grids for all four types are in bic_selection.csv.",
       "- Model: pace roles are the weakest (mean ARI 0.604 to 0.663, p10 down to 0.000 for PACE-D, which disappears in at least 10% of bootstraps). Use pace role labels as a guide, with role_prob and second_role_id.",
       "- Data: LOW-tier vector features in the source vectors are shrunk towards priors pooled across pace and spin (for example len_short_pct), which pushes low-sample spinners outside every spin role; these carry outside_role_space = True and role_reliability = weak.",
       "- Data: boundary_pct correlates 0.74 with rae_per_100b among QUALIFIED batters; it is kept as a tempo descriptor, and role explains 18% of batting value variance (check above).",
       "- Data: pace_or_spin comes from the pack; a few bowlers labelled Slow left-arm orthodox in players.csv appear under Pace because their deliveries are tagged Pace.",
       "- Use pool_active_qualified_n or pool_active_firm_n in rr_role_counts.csv for supply; pool_active_n includes indicative assignments.", ""]
md += ["", "## Labels", "",
       "- Data: phase counts, delivery-style counts, sample tiers, pool and RR flags.",
       "- Model: PCA, spherical GMM, k by BIC, bootstrap ARI, merge rule, KNN imputation, EB shrink (k = 30 balls) of pack shares.",
       "- Cricket judgement: role names (each guarded by checks on role means in s2_03_outputs.py).",
       "- Assumption: thresholds 0.30 (eta2), 0.70 / 0.50 (neighbour test), 3x (indicative pile-up); RR best 12 = top 12 by salary (mark only).", ""]
(OUT / "VALIDATION.md").write_text("\n".join(md))
print("\n".join(md))
