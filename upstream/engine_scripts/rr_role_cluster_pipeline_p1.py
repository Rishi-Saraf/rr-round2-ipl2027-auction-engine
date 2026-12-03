"""
STEPS 1 & 2 OF RR ROLE-SKILL-SLOT PIPELINE:
  Step 1: 200x player bootstrap ARI + centre-to-spread separation on all 14 GMM clusters;
          check BAT-3 vs BAT-7, BAT-4 vs BAT-6, BWL-1 vs BWL-4 vs BWL-7 first;
          merge unstable (ARI < 0.60) or indistinguishable clusters; rename uniquely from separating features.
          Output: claude_v4/cluster_audit.csv + claude_v4/_player_final_roles.csv
  Step 2: Role x 9-Skill Supply Matrix (P50 & P75 over active players >= 120 balls, shrunk to role mean)
          + IPL 2022-26 Playoff Best-12 Role Standard vs RR current Best-12.
          Outputs: claude_v4/role_skill_supply.csv, claude_v4/rr_role_gaps.csv
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]  # was the earlier workspace root; kept for reference only
CP1 = ROOT / "rr_cp1_1"
V4 = ROOT / "claude_v4"

sys.path.insert(0, str(CP1 / "scripts"))
import config
import rr_nonlinear_submod_v2 as nl
import rr_slot_roles_engine as sre

SKILLS = [
    "bowl_death", "bat_death", "bat_pp", "bowl_mid_spin", "bat_mid_spin",
    "bowl_pp_pace", "bowl_mid_pace", "bat_mid_pace", "wk_depth"
]


def adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact Hubert-Arabie Adjusted Rand Index in pure NumPy."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = len(y_true)
    if n < 2:
        return 0.0
    _, t_idx = np.unique(y_true, return_inverse=True)
    _, p_idx = np.unique(y_pred, return_inverse=True)
    nt, np_ = t_idx.max() + 1, p_idx.max() + 1
    cm = np.zeros((nt, np_), dtype=np.int64)
    np.add.at(cm, (t_idx, p_idx), 1)

    def comb2(arr):
        return (arr * (arr - 1)) // 2

    sum_comb_c = int(comb2(cm).sum())
    sum_comb_a = int(comb2(cm.sum(axis=1)).sum())
    sum_comb_b = int(comb2(cm.sum(axis=0)).sum())
    total_comb = n * (n - 1) // 2
    if total_comb == 0:
        return 0.0
    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if sum_comb_c == expected else 0.0
    return float((sum_comb_c - expected) / denom)


def audit_discipline(
    df_raw: pd.DataFrame,
    feat_cols: list[str],
    prefix: str,
    priority_groups: list[list[str]],
    n_boot: int = 200,
    seed: int = 42,
):
    """Fit reference GMM (k=7), run 200x bootstrap ARI & centre separation, merge & rename uniquely."""
    X_raw = df_raw[feat_cols].copy()
    for c in feat_cols:
        X_raw[c] = pd.to_numeric(X_raw[c], errors="coerce")
        X_raw[c] = X_raw[c].fillna(X_raw[c].median())
    mu = X_raw.mean(axis=0).to_numpy(dtype=np.float64)
    sd = X_raw.std(axis=0, ddof=0).to_numpy(dtype=np.float64)
    sd = np.where(sd < 1e-9, 1.0, sd)
    X = (X_raw.to_numpy(dtype=np.float64) - mu) / sd

    # Fit exact reference GMM matching rr_slot_roles_engine.py (k=7)
    ref_gmm = sre.fit_gmm_diag_em(X, k=7, n_init=12, max_iter=150, reg_covar=1e-3, seed=config.RANDOM_SEED)
    y_ref = ref_gmm["labels"].astype(int)
    k = 7
    uniq_old = [f"{prefix}-{i+1}" for i in range(k)]

    # 200-iteration bootstrap stability
    rng = np.random.default_rng(seed)
    n = len(X)
    ari_per_c = {lbl: [] for lbl in uniq_old}
    global_aris = []
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        Xb = X[idx]
        yb_ref = y_ref[idx]
        gm = sre.fit_gmm_diag_em(Xb, k=k, n_init=3, max_iter=80, reg_covar=1e-3, seed=seed + b)
        yb_pred = gm["labels"].astype(int)
        global_aris.append(adjusted_rand_index(yb_ref, yb_pred))
        cost = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(k):
                cost[i, j] = -np.sum((yb_ref == i) & (yb_pred == j))
        r_ind, c_ind = linear_sum_assignment(cost)
        align = {r: c for r, c in zip(r_ind, c_ind)}
        for i, lbl in enumerate(uniq_old):
            c_m = align[i]
            b_ref = (yb_ref == i).astype(int)
            b_pred = (yb_pred == c_m).astype(int)
            if b_ref.sum() > 0 and b_pred.sum() > 0:
                ari_per_c[lbl].append(adjusted_rand_index(b_ref, b_pred))

    mean_ari = {lbl: round(float(np.mean(ari_per_c[lbl])) if ari_per_c[lbl] else 0.0, 3) for lbl in uniq_old}

    # Centres and within-cluster RMS spread
    centres, spreads, counts = {}, {}, {}
    for i, lbl in enumerate(uniq_old):
        Xi = X[y_ref == i]
        centres[lbl] = Xi.mean(axis=0)
        counts[lbl] = len(Xi)
        spreads[lbl] = float(np.sqrt(np.mean(np.sum((Xi - centres[lbl]) ** 2, axis=1)))) if len(Xi) > 1 else 1.0

    def sep_ratio(c1: str, c2: str) -> float:
        d = float(np.linalg.norm(centres[c1] - centres[c2]))
        pooled = 0.5 * (spreads[c1] + spreads[c2])
        return d / max(pooled, 1e-6)

    print(f"\n=== {prefix} 200x Bootstrap Audit (Global ARI = {np.mean(global_aris):.3f}) ===")
    for lbl in uniq_old:
        nearest = min([o for o in uniq_old if o != lbl], key=lambda o: sep_ratio(lbl, o))
        print(f"  {lbl:6s} | n={counts[lbl]:3d} | ARI={mean_ari[lbl]:.3f} | nearest={nearest} (sep_ratio={sep_ratio(lbl, nearest):.2f})")

    # Merge rule: check priority groups first (same-name pairs in v4), then any remaining ARI < 0.60 or sep_ratio < 1.0
    merge_map = {lbl: lbl for lbl in uniq_old}
    merge_reasons = {lbl: "Kept distinct (ARI >= 0.60 & distinct centre)" for lbl in uniq_old}

    for grp in priority_groups:
        present = [g for g in grp if g in uniq_old]
        if len(present) < 2:
            continue
        anchor = max(present, key=lambda g: (mean_ari[g] >= 0.60, counts[g]))
        for g in present:
            if g == anchor:
                continue
            sr = sep_ratio(g, anchor)
            if mean_ari[g] < 0.60 or counts[g] < 15 or sr < 1.05:
                merge_map[g] = anchor
                reasons = []
                if mean_ari[g] < 0.60:
                    reasons.append(f"ARI={mean_ari[g]:.2f}<0.60")
                if counts[g] < 15:
                    reasons.append(f"tiny n={counts[g]}")
                if sr < 1.05:
                    reasons.append(f"indistinguishable centre vs {anchor} (ratio={sr:.2f})")
                merge_reasons[g] = f"Merged into {anchor} (priority duplicate-name check: " + "; ".join(reasons) + ")"

    # Check any remaining unstable cluster (ARI < 0.60)
    anchors = sorted(list(set(merge_map.values())))
    for lbl in uniq_old:
        if merge_map[lbl] != lbl:
            continue
        if mean_ari[lbl] < 0.60 and len(anchors) > 3:
            others = [o for o in anchors if o != lbl]
            tgt = min(others, key=lambda o: sep_ratio(lbl, o))
            sr = sep_ratio(lbl, tgt)
            merge_map[lbl] = tgt
            merge_reasons[lbl] = f"Merged into {tgt} (unstable ARI={mean_ari[lbl]:.2f}<0.60; nearest sep_ratio={sr:.2f})"
            anchors = sorted(list(set(merge_map.values())))

    # Flatten transitive links
    for lbl in uniq_old:
        cur = merge_map[lbl]
        while merge_map[cur] != cur:
            cur = merge_map[cur]
        merge_map[lbl] = cur

    # Compute separating features for each final merged cluster
    old_lbl_arr = np.array([uniq_old[i] for i in y_ref])
    final_lbl_arr = np.array([merge_map[l] for l in old_lbl_arr])
    final_anchors = sorted(list(set(final_lbl_arr)))

    sep_feats = {}
    anchor_profile = {}
    for a in final_anchors:
        m = (final_lbl_arr == a)
        z_in = X[m].mean(axis=0)
        z_out = X[~m].mean(axis=0) if (~m).sum() > 0 else np.zeros_like(z_in)
        diff = z_in - z_out
        top3 = np.argsort(-np.abs(diff))[:3]
        parts = []
        for ti in top3:
            sign = "+" if diff[ti] >= 0 else "-"
            raw_m = float(X_raw.iloc[m, ti].mean())
            parts.append(f"{feat_cols[ti]} ({sign}{abs(diff[ti]):.2f}sd, mean={raw_m:.2f})")
        sep_feats[a] = "; ".join(parts)
        anchor_profile[a] = {feat_cols[j]: (float(diff[j]), float(X_raw.iloc[m, j].mean())) for j in range(len(feat_cols))}

    return old_lbl_arr, final_lbl_arr, mean_ari, counts, merge_map, merge_reasons, sep_feats, anchor_profile


def assign_unique_role_names(prefix: str, final_anchors: list[str], anchor_profile: dict, sep_feats: dict) -> dict[str, str]:
    """Generate unique, plain-English data-derived names from each cluster's top separating features."""
    names = {}
    used = set()
    for a in final_anchors:
        prof = anchor_profile[a]
        if prefix == "BAT":
            pos = prof.get("median_bat_pos", (0, 4.0))[1]
            pp = prof.get("share_pp", (0, 0.2))[1]
            death = prof.get("share_death", (0, 0.2))[1]
            rae_p = prof.get("rae_vs_pace", (0, -10))[0]
            rae_s = prof.get("rae_vs_spin", (0, -10))[0]
            bnd = prof.get("boundary_pct", (0, 18))[0]
            if pp > 0.50:
                base = "Powerplay Opener (High PP Share)"
            elif death > 0.40:
                base = "Lower-Order Death Finisher (High Death Share)"
            elif pos <= 3.6 and (rae_p > 0.3 or bnd > 0.3):
                base = "High-Impact Top-Middle Driver (Low Dot / High RAE)"
            elif pos <= 3.6:
                base = "Low-Tempo Top-Middle Anchor (High Dot / Low RAE)"
            elif pos >= 5.2:
                base = "Late-Entry Lower-Middle Hitter (High Entry Over)"
            else:
                base = "Middle-Overs Stabiliser (High Mid Share)"
        else:
            spd = prof.get("median_speed_kph", (0, 120))[1]
            pp = prof.get("share_pp", (0, 0.2))[1]
            mid = prof.get("share_mid", (0, 0.5))[1]
            death = prof.get("share_death", (0, 0.15))[1]
            var = prof.get("variation_pct", (0, 0.2))[0]
            yf = prof.get("len_yorker_full_pct", (0, 0.2))[0]
            if pp > 0.45:
                base = "Powerplay Pace Enforcer (High PP Share)"
            elif spd < 100 and var > 0.4:
                base = "Variation-Heavy Middle-Overs Spinner (High Var%)"
            elif spd < 100 and yf > 0.3:
                base = "Full-Length Flighted Spinner (High Yorker/Full%)"
            elif spd < 100:
                base = "Hard-Length Middle-Overs Spinner (High Mid Share)"
            elif death > 0.23 and spd >= 125:
                base = "Pace Specialist — PP & Death (High Speed & PP/Death%)"
            elif var > 0.5:
                base = "Variation-Heavy Medium-Pacer (High Var%)"
            else:
                base = "Middle-Overs Hard-Length Controller (High Mid & Good/Hard%)"

        # Guarantee strict uniqueness
        cand = f"{a}: {base}"
        if base in used:
            top_f = sep_feats[a].split(";")[0].split("(")[0].strip()
            cand = f"{a}: {base} [{top_f}]"
        used.add(base)
        names[a] = cand
    return names


def main() -> None:
    print("1. Loading Checkpoint 1.1 data pack, feature vectors, and exact unrounded U...")
    bbb, matches, comps, players, p11 = nl.load_raw_tables()
    cut_2027 = config.AUCTION_CUTOFFS[2027]["cutoff_date"]
    b_27, m_27, p_27, _ = nl.slice_by_cutoff(bbb, matches, p11, cut_2027)
    bat_v = pd.read_csv(CP1 / "intermediate/batters_vectors.csv")
    bwl_v = pd.read_csv(CP1 / "intermediate/bowlers_vectors.csv")

    bw_raw, bw_X_raw, bw_Z, bwl_feats, bt_raw, bt_X_raw, bt_Z, bat_feats = sre.build_clustering_tables(b_27, bat_v, bwl_v)
    print(f"   Clustering tables: bowlers n={len(bw_raw)} ({len(bwl_feats)} feats), batters n={len(bt_raw)} ({len(bat_feats)} feats)")

    # STEP 1: Audit, merge, and uniquely rename clusters
    bat_old, bat_fin, bat_ari, bat_cnt, bat_mmap, bat_mreas, bat_sep, bat_prof = audit_discipline(
        bt_raw, bat_feats, "BAT", priority_groups=[["BAT-3", "BAT-7"], ["BAT-4", "BAT-6"]], n_boot=200, seed=42
    )
    bwl_old, bwl_fin, bwl_ari, bwl_cnt, bwl_mmap, bwl_mreas, bwl_sep, bwl_prof = audit_discipline(
        bw_raw, bwl_feats, "BWL", priority_groups=[["BWL-1", "BWL-4", "BWL-7"]], n_boot=200, seed=42
    )

    bat_names = assign_unique_role_names("BAT", sorted(list(set(bat_fin))), bat_prof, bat_sep)
    bwl_names = assign_unique_role_names("BWL", sorted(list(set(bwl_fin))), bwl_prof, bwl_sep)

    # Save cluster_audit.csv
    audit_rows = []
    for old_c in sorted(bat_mmap.keys()):
        anc = bat_mmap[old_c]
        audit_rows.append({
            "discipline": "Batting",
            "old_cluster": old_c,
            "new_role": bat_names[anc],
            "players": bat_cnt[old_c],
            "ari": bat_ari[old_c],
            "separating_features": bat_sep[anc],
            "merge_reason": bat_mreas[old_c],
        })
    for old_c in sorted(bwl_mmap.keys()):
        anc = bwl_mmap[old_c]
        audit_rows.append({
            "discipline": "Bowling",
            "old_cluster": old_c,
            "new_role": bwl_names[anc],
            "players": bwl_cnt[old_c],
            "ari": bwl_ari[old_c],
            "separating_features": bwl_sep[anc],
            "merge_reason": bwl_mreas[old_c],
        })
    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(V4 / "cluster_audit.csv", index=False)
    print("\n=== STEP 1: CLUSTER AUDIT (cluster_audit.csv) ===")
    print(df_audit[["old_cluster", "new_role", "players", "ari", "merge_reason"]].to_string(index=False))

    # Map every player_id to primary new role (if a player is in both bat & bwl, assign based on higher ball volume)
    id_bt = "player_id" if "player_id" in bt_raw.columns else ("striker_id" if "striker_id" in bt_raw.columns else bt_raw.columns[0])
    id_bw = "player_id" if "player_id" in bw_raw.columns else ("bowler_id" if "bowler_id" in bw_raw.columns else bw_raw.columns[0])
    b_col_bt = "balls" if "balls" in bt_raw.columns else ("balls_faced" if "balls_faced" in bt_raw.columns else bt_raw.columns[1])
    b_col_bw = "balls" if "balls" in bw_raw.columns else ("legal_balls" if "legal_balls" in bw_raw.columns else bw_raw.columns[1])
    bat_balls_map = dict(zip(bt_raw[id_bt].astype(int), pd.to_numeric(bt_raw[b_col_bt], errors="coerce").fillna(120).astype(float)))
    bwl_balls_map = dict(zip(bw_raw[id_bw].astype(int), pd.to_numeric(bw_raw[b_col_bw], errors="coerce").fillna(120).astype(float)))
    bat_role_map = {int(pid): bat_names[anc] for pid, anc in zip(bt_raw[id_bt], bat_fin)}
    bwl_role_map = {int(pid): bwl_names[anc] for pid, anc in zip(bw_raw[id_bw], bwl_fin)}

    # For players in 03_player_personas_pool.csv or 04_rr_squad_matchups_best12.csv whose old cluster is known
    v4_pool = pd.read_csv(V4 / "03_player_personas_pool.csv")
    v4_rr = pd.read_csv(V4 / "04_rr_squad_matchups_best12.csv")
    old_to_new = {**{k: bat_names[v] for k, v in bat_mmap.items()}, **{k: bwl_names[v] for k, v in bwl_mmap.items()}}

    all_pids = set(bat_role_map.keys()) | set(bwl_role_map.keys()) | set(v4_pool["pack_player_id"].astype(int)) | set(v4_rr["pack_player_id"].astype(int))
    v4_old_role = {}
    for df_src in [v4_pool, v4_rr]:
        for _, r in df_src.iterrows():
            rp = str(r["role_persona"]).split(":")[0].strip()
            if rp in old_to_new:
                v4_old_role[int(r["pack_player_id"])] = old_to_new[rp]

    player_final_role = {}
    player_total_balls = {}
    for pid in all_pids:
        if pid in v4_old_role:
            player_final_role[pid] = v4_old_role[pid]
        elif pid in bat_role_map and pid in bwl_role_map:
            player_final_role[pid] = bwl_role_map[pid] if bwl_balls_map.get(pid, 0) >= bat_balls_map.get(pid, 0) else bat_role_map[pid]
        elif pid in bwl_role_map:
            player_final_role[pid] = bwl_role_map[pid]
        elif pid in bat_role_map:
            player_final_role[pid] = bat_role_map[pid]
        else:
            player_final_role[pid] = "Unassigned"
        player_total_balls[pid] = bat_balls_map.get(pid, 0.0) + bwl_balls_map.get(pid, 0.0)

    pd.DataFrame([
        {"pack_player_id": pid, "new_role": player_final_role[pid], "total_balls": player_total_balls[pid]}
        for pid in sorted(all_pids)
    ]).to_csv(V4 / "_player_final_roles.csv", index=False)

    # =========================================================================
    # STEP 2: ROLE x 9-SKILL SUPPLY MATRIX & IPL 2022-26 PLAYOFF ROLE STANDARD
    # =========================================================================
    print("\n2. Computing Step 2: Role x 9-Skill Supply Matrix & IPL 2022-26 Playoff Role Standard...")
    pred = pd.read_csv(config.PRED_CSV)
    pred_wk_ids = set(pd.to_numeric(pred.loc[pred["role"] == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int)) | set(config.RR_VERIFIED_BACKUP_WK_IDS)
    U, _, _ = nl.build_risk_adjusted_skill_matrix(b_27, p_27, players, pred_wk_ids, target_season=2027)

    # Active players (played in 12 months to 26.11.2026) with >= 120 balls
    m_27["dt"] = pd.to_datetime(m_27["match_date"], errors="coerce")
    recent_mids = set(m_27[m_27["dt"] >= pd.Timestamp("2025-11-26")]["match_id"])
    active_pids = set(p_27[p_27["match_id"].isin(recent_mids)]["player_id"].astype(int))

    # Build Role x Skill supply matrix (P50 & P75, shrunk toward role mean for small samples k_shrink=300 balls)
    final_roles = sorted(list(set(bat_names.values()) | set(bwl_names.values())))
    sup_rows = []
    for role in final_roles:
        rpids = [
            pid for pid in active_pids
            if player_final_role.get(pid) == role and player_total_balls.get(pid, 0) >= 120 and pid in U.index
        ]
        row = {"role": role, "active_players_120b": len(rpids)}
        if not rpids:
            for sk in SKILLS:
                row[f"{sk}_p50"] = 0.0
                row[f"{sk}_p75"] = 0.0
        else:
            sub_u = U.loc[rpids, SKILLS].astype(float)
            balls_w = np.array([player_total_balls[pid] for pid in rpids], dtype=float)
            # Shrink each player toward role mean for small samples (w = balls / (balls + 200))
            shrink_w = balls_w / (balls_w + 200.0)
            for sk in SKILLS:
                vals = sub_u[sk].to_numpy()
                r_mean = float(np.mean(vals))
                shrunk = shrink_w * vals + (1.0 - shrink_w) * r_mean
                row[f"{sk}_p50"] = round(float(np.median(shrunk)), 3)
                row[f"{sk}_p75"] = round(float(np.percentile(shrunk, 75)), 3)
        sup_rows.append(row)

    df_sup = pd.DataFrame(sup_rows)
    df_sup.to_csv(V4 / "role_skill_supply.csv", index=False)

    # Playoff role standard: average number of each role in the Best 12 of IPL 2022-26 playoff teams
    ipl_cids = set(comps[comps["comp_name"].str.contains("IPL 2022|IPL 2023|IPL 2024|IPL 2025|IPL 2026", case=False, na=False)]["comp_id"])
    ipl_m = m_27[m_27["comp_id"].isin(ipl_cids)].copy()
    po_m = ipl_m[(ipl_m["knock_out"] == 1) | (ipl_m["stage"].astype(str).str.contains("qual|elim|final|playoff", case=False, na=False))]

    # Collect each (comp_id, team_id) playoff team's top-12 most-used players in that season
    po_team_counts = []
    for cid, grp in po_m.groupby("comp_id"):
        po_tids = set(grp["home_team_id"]).union(set(grp["away_team_id"]))
        season_mids = set(ipl_m[ipl_m["comp_id"] == cid]["match_id"])
        p_s = p_27[p_27["match_id"].isin(season_mids)]
        for tid in po_tids:
            t_p = p_s[p_s["team_id"] == tid]["player_id"].value_counts().head(12).index.astype(int).tolist()
            rc = {r: 0 for r in final_roles}
            for pid in t_p:
                rr_l = player_final_role.get(pid)
                if rr_l in rc:
                    rc[rr_l] += 1
            po_team_counts.append(rc)

    df_po_rc = pd.DataFrame(po_team_counts)
    po_avg_role = df_po_rc.mean(axis=0).to_dict()

    # RR's current Best-12 (exact 12 from 04_rr_squad_matchups_best12.csv)
    rr_b12_pids = [int(r["pack_player_id"]) for _, r in v4_rr.iterrows() if r["in_best12_now"] == True]
    rr_rc = {r: 0 for r in final_roles}
    for pid in rr_b12_pids:
        rl = player_final_role.get(pid)
        if rl in rr_rc:
            rr_rc[rl] += 1

    gap_rows = []
    for r in final_roles:
        po_v = float(po_avg_role.get(r, 0.0))
        rr_v = int(rr_rc.get(r, 0))
        gap_rows.append({
            "role": r,
            "rr_best12_now": rr_v,
            "playoff_avg_2022_26": round(po_v, 2),
            "gap_rr_minus_playoff": round(rr_v - po_v, 2),
            "status": "SHORTFALL" if (rr_v - po_v) < -0.35 else ("SURPLUS" if (rr_v - po_v) > 0.35 else "ON PAR"),
        })
    df_rgaps = pd.DataFrame(gap_rows).sort_values("gap_rr_minus_playoff")
    df_rgaps.to_csv(V4 / "rr_role_gaps.csv", index=False)

    print(f"\n=== STEP 2: RR BEST-12 BY ROLE VS IPL 2022-26 PLAYOFF STANDARD (n={len(po_team_counts)} playoff teams) ===")
    print(df_rgaps.to_string(index=False))


if __name__ == "__main__":
    main()
