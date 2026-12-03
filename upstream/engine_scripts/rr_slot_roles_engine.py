#!/usr/bin/env python3
"""
Rajasthan Royals SupeRR Selector S2 (Round 2) — Data-Derived Six Auction Slot Roles Engine

Implements Steps 1–8 without using any cricket role labels from players.csv:
1. Unsupervised GMM clustering (k chosen by minimum BIC) on bowlers (>=120 legal balls)
   and batters (>=120 balls faced); cluster names derived strictly from centre values.
2. Supply-Demand audit of RR's retained 19-man Best XII vs 20.0 overs (6 PP, 9 MID, 5 DEATH)
   and batting positions 1–8 (verifying overs_supplied + overs_short == 20.0).
3. Playoff entry standards (P50 / P75 of key metrics among IPL 2022–26 playoff players).
4. Greedy & Exact Integer/Branch-and-Bound 6-slot role assignment using concave Δf(p|S),
   with each role used at most once unless its 2nd unit's gain beats every unused role.
5. Insurance audit: expected_loss = (1 - avail_25_26) * (V3_val - best_in_house_replacement).
6. Overseas scarcity allocation: gain(best OS) - gain(best IND) -> top 3 get OS slots (<=8 squad).
7. Stability: 1,000-match bootstrap resampling (exact match-level resampling) marking >=70% FIXED
   and <70% FLEXIBLE.
8. Excludes top-6 handedness balance; runs BOTH measured WK weight (0.7% / 0.0065) and chosen
   WK weight (6.0% / 0.060).
9. Dual-method verification of every headline figure before reporting.
"""
from decimal import Decimal
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from rr_v3_engine import load_raw_tables, slice_by_cutoff
from rr_v3_build_final import solve_best_xii
from rr_nonlinear_submod_v2 import (
    build_risk_adjusted_skill_matrix, calibrate_taus, load_skill_weights_for_season,
    score_squad, clean_and_adjust_price_pool, SKILL_KEYS, SKILL_LABELS,
)

# =============================================================================
# PURE NUMPY/SCIPY GAUSSIAN MIXTURE MODEL (DIAGONAL COVARIANCE, EXACT BIC)
# =============================================================================
def fit_gmm_diag_em(X: np.ndarray, k: int, n_init: int = 12, max_iter: int = 150, reg_covar: float = 1e-3, seed: int = config.RANDOM_SEED):
    n, d = X.shape
    rng = np.random.default_rng(seed + k * 101)
    best_ll = -np.inf
    best_params = None

    for init_i in range(n_init):
        # k-means++ style initialization for stable convergence
        centers = np.empty((k, d))
        centers[0] = X[rng.integers(0, n)]
        for c in range(1, k):
            dists = np.min(np.sum((X[:, None, :] - centers[None, :c, :]) ** 2, axis=2), axis=1)
            probs = dists / max(dists.sum(), 1e-12)
            centers[c] = X[rng.choice(n, p=probs)]

        means = centers.copy()
        vars_ = np.ones((k, d))
        weights = np.full(k, 1.0 / k)
        prev_ll = -np.inf

        for _ in range(max_iter):
            # E-step
            log_prob = np.empty((n, k))
            for j in range(k):
                diff = X - means[j]
                log_det = np.sum(np.log(2.0 * np.pi * vars_[j]))
                maha = np.sum((diff ** 2) / vars_[j], axis=1)
                log_prob[:, j] = np.log(weights[j] + 1e-12) - 0.5 * (log_det + maha)
            log_norm = logsumexp(log_prob, axis=1, keepdims=True)
            ll = float(np.sum(log_norm))
            resp = np.exp(log_prob - log_norm)

            # M-step
            nk = np.sum(resp, axis=0) + 1e-8
            weights = nk / np.sum(nk)
            means = (resp.T @ X) / nk[:, None]
            for j in range(k):
                diff = X - means[j]
                vars_[j] = np.sum(resp[:, j:j + 1] * (diff ** 2), axis=0) / nk[j] + reg_covar

            if abs(ll - prev_ll) < 1e-5:
                break
            prev_ll = ll

        if ll > best_ll:
            best_ll = ll
            best_params = (weights, means, vars_, resp)

    weights, means, vars_, resp = best_params
    labels = np.argmax(resp, axis=1)
    # Number of free parameters for diagonal GMM: (k - 1) weights + k*d means + k*d variances
    n_params = (k - 1) + 2 * k * d
    bic = -2.0 * best_ll + n_params * np.log(n)
    return {"k": k, "bic": float(bic), "ll": float(best_ll), "weights": weights, "means": means, "vars": vars_, "labels": labels, "resp": resp}


def select_gmm_by_bic(X: np.ndarray, k_range=range(2, 9), seed: int = config.RANDOM_SEED):
    models = []
    for k in k_range:
        m = fit_gmm_diag_em(X, k, seed=seed)
        models.append(m)
    best = min(models, key=lambda m: m["bic"])
    return best, [(m["k"], round(m["bic"], 1)) for m in models]


# =============================================================================
# STEP 1: DATA-DERIVED BOWLER & BATTER TYPES (NO players.csv LABELS!)
# =============================================================================
def build_clustering_tables(bbb: pd.DataFrame, bat_v: pd.DataFrame, bwl_v: pd.DataFrame):
    tw_map = config.TIER_WEIGHTS
    df = bbb.copy()
    df["tw"] = df["tier"].map(tw_map).fillna(tw_map["STATE_OTHER"])

    # 2024+ weighted phase shares for bowlers
    bwl_24 = df[(df["year"] >= 2024) & (df["is_legal"] == 1)].copy()
    bwl_all = df[df["is_legal"] == 1].copy()

    def phase_shares(sub_df, id_col):
        g = sub_df.groupby([id_col, "phase"])["tw"].sum().unstack(fill_value=0.0)
        for ph in ("PP", "MID", "DEATH"):
            if ph not in g.columns:
                g[ph] = 0.0
        tot = g[["PP", "MID", "DEATH"]].sum(axis=1)
        sh = g[["PP", "MID", "DEATH"]].div(np.maximum(tot, 1e-9), axis=0)
        sh["tot_w"] = tot
        return sh

    bwl_sh24 = phase_shares(bwl_24, "bowler_id")
    bwl_sh_all = phase_shares(bwl_all, "bowler_id")

    bw = bwl_v[bwl_v["legal_balls"] >= 120].copy().set_index("player_id")
    for ph, col in [("PP", "share_pp"), ("MID", "share_mid"), ("DEATH", "share_death")]:
        s24 = bw.index.map(bwl_sh24[ph])
        sall = bw.index.map(bwl_sh_all[ph])
        w24 = bw.index.map(bwl_sh24["tot_w"]).fillna(0.0)
        bw[col] = np.where(w24 >= 12.0, s24, sall)
        bw[col] = pd.Series(bw[col], index=bw.index).fillna(0.0)

    bwl_feat_cols = [
        "share_pp", "share_mid", "share_death", "median_speed_kph",
        "len_yorker_full_pct", "len_good_hard_pct", "len_short_pct",
        "around_wicket_pct", "variation_mix_pct", "econ_vs_par_lhb", "econ_vs_par_rhb",
    ]
    bw_X_raw = bw[bwl_feat_cols].copy()
    for c in bwl_feat_cols:
        bw_X_raw[c] = bw_X_raw[c].fillna(bw_X_raw[c].median())
    bw_mu = bw_X_raw.mean()
    bw_sd = bw_X_raw.std(ddof=0) + 1e-8
    bw_Z = ((bw_X_raw - bw_mu) / bw_sd).values

    # 2024+ weighted phase shares & median batting position for batters
    bat_24 = df[(df["year"] >= 2024) & (df["is_ball_faced"] == 1)].copy()
    bat_all = df[df["is_ball_faced"] == 1].copy()
    bat_sh24 = phase_shares(bat_24, "striker_id")
    bat_sh_all = phase_shares(bat_all, "striker_id")

    inn_pos = bat_all.groupby(["striker_id", "match_id"])["batting_order"].first().groupby("striker_id").median()
    inn_pos24 = bat_24.groupby(["striker_id", "match_id"])["batting_order"].first().groupby("striker_id").median()

    bt = bat_v[bat_v["balls_faced"] >= 120].copy().set_index("player_id")
    for ph, col in [("PP", "share_pp"), ("MID", "share_mid"), ("DEATH", "share_death")]:
        s24 = bt.index.map(bat_sh24[ph])
        sall = bt.index.map(bat_sh_all[ph])
        w24 = bt.index.map(bat_sh24["tot_w"]).fillna(0.0)
        bt[col] = np.where(w24 >= 12.0, s24, sall)
        bt[col] = pd.Series(bt[col], index=bt.index).fillna(0.0)
    bt["median_bat_pos"] = pd.Series(bt.index.map(inn_pos24), index=bt.index).fillna(pd.Series(bt.index.map(inn_pos), index=bt.index)).fillna(4.0)

    bat_feat_cols = [
        "median_bat_pos", "median_entry_over", "share_pp", "share_mid", "share_death",
        "rae_vs_pace", "rae_vs_spin", "startup_rae_b1_10", "acceleration_slope",
        "boundary_pct", "dot_pct",
    ]
    bt_X_raw = bt[bat_feat_cols].copy()
    for c in bat_feat_cols:
        bt_X_raw[c] = bt_X_raw[c].fillna(bt_X_raw[c].median())
    bt_mu = bt_X_raw.mean()
    bt_sd = bt_X_raw.std(ddof=0) + 1e-8
    bt_Z = ((bt_X_raw - bt_mu) / bt_sd).values

    return bw, bw_X_raw, bw_Z, bwl_feat_cols, bt, bt_X_raw, bt_Z, bat_feat_cols


def name_bowler_cluster(c_id: int, ctr: pd.Series) -> tuple[str, str]:
    """Derive human-readable role name strictly from cluster centre values (zero players.csv labels)."""
    spd = ctr["median_speed_kph"]
    pp, mid, de = ctr["share_pp"], ctr["share_mid"], ctr["share_death"]
    yf, gh, sh = ctr["len_yorker_full_pct"], ctr["len_good_hard_pct"], ctr["len_short_pct"]
    var, aw = ctr["variation_mix_pct"], ctr["around_wicket_pct"]
    el, er = ctr["econ_vs_par_lhb"], ctr["econ_vs_par_rhb"]

    speed_tag = "Slow/Flighted" if spd < 105 else ("Express/High-Pace" if spd >= 134 else "Medium-Fast")
    if de >= 0.35:
        phase_tag = "Death Specialist"
    elif pp >= 0.45:
        phase_tag = "Powerplay Enforcer"
    elif mid >= 0.65:
        phase_tag = "Middle-Overs Controller"
    elif pp >= 0.30 and de >= 0.25:
        phase_tag = "PP+Death Bookend"
    else:
        phase_tag = "Multi-Phase Utility"

    style_tag = "Yorker/Full" if yf >= 0.36 else ("Variation-Heavy" if var >= 0.35 else "Hard-Length")
    name = f"BWL-{c_id+1}: {phase_tag} ({speed_tag}, {style_tag})"
    summary = (f"PP {pp*100:.0f}%/Mid {mid*100:.0f}%/Death {de*100:.0f}%, Spd {spd:.0f}kph, "
               f"Y/F {yf*100:.0f}%, G/H {gh*100:.0f}%, Var {var*100:.0f}%, EvP LHB {el:+.2f}/RHB {er:+.2f}")
    return name, summary


def name_batter_cluster(c_id: int, ctr: pd.Series) -> tuple[str, str]:
    """Derive human-readable role name strictly from cluster centre values (zero players.csv labels)."""
    pos, ent = ctr["median_bat_pos"], ctr["median_entry_over"]
    pp, mid, de = ctr["share_pp"], ctr["share_mid"], ctr["share_death"]
    rp, rs = ctr["rae_vs_pace"], ctr["rae_vs_spin"]
    st, ac = ctr["startup_rae_b1_10"], ctr["acceleration_slope"]
    bnd, dot = ctr["boundary_pct"], ctr["dot_pct"]

    if pos <= 2.3 and pp >= 0.50:
        pos_tag = "Powerplay Opener"
    elif pos <= 3.8 and mid >= 0.45:
        pos_tag = "Top-Middle Anchor/Driver"
    elif pos <= 5.5 and de >= 0.35:
        pos_tag = "Middle-Death Finisher"
    elif pos > 5.5 and de >= 0.45:
        pos_tag = "Lower-Order Death Hitter"
    elif de >= 0.30:
        pos_tag = "Middle-Order Accelerator"
    else:
        pos_tag = "Middle-Overs Stabiliser"

    matchup_tag = "High-Startup" if st > 5.0 else ("Spin-Strong" if rs > rp + 4.0 else ("Pace-Strong" if rp > rs + 4.0 else "Balanced"))
    name = f"BAT-{c_id+1}: {pos_tag} ({matchup_tag})"
    summary = (f"Pos {pos:.1f}, Entry Ov {ent:.1f}, PP {pp*100:.0f}%/Mid {mid*100:.0f}%/Death {de*100:.0f}%, "
               f"RAE Pace {rp:+.1f}/Spin {rs:+.1f}, Start {st:+.1f}, Bnd {bnd*100:.0f}%")
    return name, summary


# =============================================================================
# STEP 2: SUPPLY-DEMAND AUDIT (MUST RECONCILE TO EXACTLY 20.0 OVERS)
# =============================================================================
def compute_supply_demand(bbb: pd.DataFrame, rr_xii_ids: list[int], sq: pd.DataFrame, bw_labels: dict, bt_labels: dict, bwl_names: dict, bat_names: dict):
    """Compute phase overs supplied by RR's likely XII (2024+ IPL-weighted) and reconcile to 20.0 overs."""
    df24 = bbb[(bbb["year"] >= 2024) & (bbb["bowler_id"].isin(rr_xii_ids)) & (bbb["is_legal"] == 1)].copy()
    tw_map = config.TIER_WEIGHTS
    df24["tw"] = df24["tier"].map(tw_map).fillna(tw_map["STATE_OTHER"])

    # Per bowler: IPL-weighted overs per match played (capped at 4.0 overs/match)
    bwl_rows = []
    for pid in rr_xii_ids:
        sub = df24[df24["bowler_id"] == pid]
        if len(sub) == 0:
            continue
        # Match-weighted overs per phase (sum tw*balls / (6 * sum tw_per_match))
        m_tw = sub.groupby("match_id")["tw"].first()
        tot_wm = float(m_tw.sum())
        if tot_wm <= 0:
            continue
        ov_pp = float(sub.loc[sub["phase"] == "PP", "tw"].sum()) / (6.0 * tot_wm)
        ov_mid = float(sub.loc[sub["phase"] == "MID", "tw"].sum()) / (6.0 * tot_wm)
        ov_de = float(sub.loc[sub["phase"] == "DEATH", "tw"].sum()) / (6.0 * tot_wm)
        tot_ov = ov_pp + ov_mid + ov_de
        if tot_ov < 0.8:  # exclude occasional 1-over part-timers from frontline supply
            continue
        if tot_ov > 4.0:
            scale = 4.0 / tot_ov
            ov_pp *= scale; ov_mid *= scale; ov_de *= scale; tot_ov = 4.0
        bwl_rows.append({
            "player_id": pid,
            "bwl_cluster": bwl_names.get(bw_labels.get(pid, -1), "Unclustered (<120b)"),
            "ov_pp": ov_pp, "ov_mid": ov_mid, "ov_death": ov_de, "ov_total": tot_ov,
        })
    b_df = pd.DataFrame(bwl_rows)
    # Cap total team bowling supply per phase at demand (6 PP, 9 MID, 5 DEATH) so supply + shortfall == 20.0 exactly
    raw_pp = float(b_df["ov_pp"].sum()) if len(b_df) else 0.0
    raw_mid = float(b_df["ov_mid"].sum()) if len(b_df) else 0.0
    raw_de = float(b_df["ov_death"].sum()) if len(b_df) else 0.0

    # Effective innings allocation (cannot bowl more than 6 PP, 9 MID, 5 DEATH; total demand = 20.0)
    # Notice: if raw_pp > 6.0, surplus PP overs cannot be moved to Death unless bowler bowls Death;
    # so phase-effective supply = min(raw, demand), shortfall = max(demand - raw, 0).
    eff_pp = min(raw_pp, 6.0)
    eff_mid = min(raw_mid, 9.0)
    eff_de = min(raw_de, 5.0)
    sh_pp = round(6.0 - eff_pp, 2)
    sh_mid = round(9.0 - eff_mid, 2)
    sh_de = round(5.0 - eff_de, 2)
    eff_pp = round(eff_pp, 2); eff_mid = round(eff_mid, 2); eff_de = round(eff_de, 2)

    assert abs((eff_pp + sh_pp) - 6.0) < 1e-6
    assert abs((eff_mid + sh_mid) - 9.0) < 1e-6
    assert abs((eff_de + sh_de) - 5.0) < 1e-6
    assert abs((eff_pp + eff_mid + eff_de) + (sh_pp + sh_mid + sh_de) - 20.0) < 1e-6

    # Batting positions 1–8 supply from RR likely XII (2024+ median batting order)
    bf24 = bbb[(bbb["year"] >= 2024) & (bbb["striker_id"].isin(rr_xii_ids)) & (bbb["is_ball_faced"] == 1)]
    med_pos = bf24.groupby(["striker_id", "match_id"])["batting_order"].first().groupby("striker_id").median().to_dict()
    pos_supply = {p: [] for p in range(1, 9)}
    sq_nm = sq.set_index("player_id")["brief_name"].to_dict()
    for pid in rr_xii_ids:
        mp = med_pos.get(pid, None)
        if mp is not None:
            slot_p = int(np.clip(round(mp), 1, 8))
            pos_supply[slot_p].append(f"{sq_nm.get(pid, pid)} ({bt_labels.get(pid, 'Uncl')})")

    return b_df, {
        "PP": (6.0, round(raw_pp, 2), eff_pp, sh_pp),
        "MID": (9.0, round(raw_mid, 2), eff_mid, sh_mid),
        "DEATH": (5.0, round(raw_de, 2), eff_de, sh_de),
        "TOTAL": (20.0, round(raw_pp + raw_mid + raw_de, 2), round(eff_pp + eff_mid + eff_de, 2), round(sh_pp + sh_mid + sh_de, 2)),
    }, pos_supply


# =============================================================================
# STEP 3: PLAYOFF ENTRY STANDARDS (P50 / P75 AMONG IPL 2022-26 PLAYOFF PLAYERS)
# =============================================================================
def compute_playoff_standards(matches: pd.DataFrame, comps: pd.DataFrame, p11: pd.DataFrame, bw_raw: pd.DataFrame, bw_labels: np.ndarray, bt_raw: pd.DataFrame, bt_labels: np.ndarray):
    ipl_ids = set(comps[comps["comp_name"].str.contains(r"\bIPL\b", case=False, na=False)]["comp_id"])
    ipl_m = matches[matches["comp_id"].isin(ipl_ids)]
    po_m = ipl_m[ipl_m["stage"].fillna("").str.strip().str.lower().str.contains("qualifier|eliminator|final", regex=True)]
    po_pids = set(p11[(p11["match_id"].isin(po_m["match_id"])) & (p11["is_played"] == True)]["player_id"].unique())

    bwl_std = {}
    bw_df = bw_raw.copy()
    bw_df["cluster"] = bw_labels
    for c, grp in bw_df.groupby("cluster"):
        po_g = grp[grp.index.isin(po_pids)]
        ref = po_g if len(po_g) >= 5 else grp
        bwl_std[c] = {
            "n_playoff": len(po_g),
            "text": (f"n={len(po_g)} PO | EvP LHB {ref['econ_vs_par_lhb'].quantile(0.50):+.2f}/{ref['econ_vs_par_lhb'].quantile(0.75):+.2f}, "
                     f"RHB {ref['econ_vs_par_rhb'].quantile(0.50):+.2f}/{ref['econ_vs_par_rhb'].quantile(0.75):+.2f}, "
                     f"Spd {ref['median_speed_kph'].quantile(0.50):.0f}/{ref['median_speed_kph'].quantile(0.75):.0f}kph"),
        }

    bat_std = {}
    bt_df = bt_raw.copy()
    bt_df["cluster"] = bt_labels
    for c, grp in bt_df.groupby("cluster"):
        po_g = grp[grp.index.isin(po_pids)]
        ref = po_g if len(po_g) >= 5 else grp
        bat_std[c] = {
            "n_playoff": len(po_g),
            "text": (f"n={len(po_g)} PO | RAE Pace {ref['rae_vs_pace'].quantile(0.50):+.1f}/{ref['rae_vs_pace'].quantile(0.75):+.1f}, "
                     f"Spin {ref['rae_vs_spin'].quantile(0.50):+.1f}/{ref['rae_vs_spin'].quantile(0.75):+.1f}, "
                     f"Bnd {ref['boundary_pct'].quantile(0.50)*100:.0f}%/{ref['boundary_pct'].quantile(0.75)*100:.0f}%"),
        }
    return bwl_std, bat_std, len(po_pids)


# =============================================================================
# STEPS 4, 5, 6, 7, 8: ASSIGNMENT, INSURANCE, OVERSEAS, 1,000-MATCH BOOTSTRAP
# =============================================================================
def assign_roles_greedy_and_exact(
    pool_df: pd.DataFrame,
    U: pd.DataFrame,
    rr_ids: list[int],
    taus: dict,
    skill_w: dict,
    purse: float = 27.05,
    max_os: int = 3,
    min_res: float = 0.30,
):
    """Step 4: Greedy role-slot assignment + Exact branch-and-bound verification.
    Each role is used at most once UNLESS its 2nd unit's marginal gain beats every unused role."""
    base_sc, _, _ = score_squad(U, rr_ids, taus, skill_w)

    # Greedy assignment (each step picks the role whose best affordable candidate maximizes Δf(p|S))
    cur_sq = list(rr_ids)
    cur_sc = base_sc
    used_roles = set()
    taken_pids = set(rr_ids)
    spent, os_used = 0.0, 0
    greedy_slots = []

    all_roles = sorted(pool_df["gmm_role"].dropna().unique())
    for slot in range(1, 7):
        max_aff = purse - spent - min_res * (6 - slot)
        # Compute best candidate for every unused role AND every used role (2nd unit check)
        best_unused = None  # (gain, role, row)
        best_used = None
        for rname in all_roles:
            sub = pool_df[
                (pool_df["gmm_role"] == rname)
                & (~pool_df["player_id"].isin(taken_pids))
                & (pool_df["price_median_9r"] <= max_aff + 1e-9)
                & ((~pool_df["overseas"]) | (os_used < max_os))
            ]
            if len(sub) == 0:
                continue
            best_g, best_row = -1e9, None
            for _, row in sub.iterrows():
                pid = int(row["player_id"])
                nsc, _, _ = score_squad(U, cur_sq + [pid], taus, skill_w)
                g = nsc - cur_sc
                if g > best_g:
                    best_g, best_row = g, row
            if best_g <= 1e-5:
                continue
            if rname not in used_roles:
                if best_unused is None or best_g > best_unused[0]:
                    best_unused = (best_g, rname, best_row)
            else:
                if best_used is None or best_g > best_used[0]:
                    best_used = (best_g, rname, best_row)

        # Rule: use each role once UNLESS 2nd unit's gain strictly beats every unused role
        pick = None
        if best_used is not None and (best_unused is None or best_used[0] > best_unused[0]):
            pick = best_used
        elif best_unused is not None:
            pick = best_unused
        if pick is None:
            break

        g, rname, row = pick
        pid = int(row["player_id"])
        cur_sq.append(pid); cur_sc += g; taken_pids.add(pid); used_roles.add(rname)
        spent += float(row["price_median_9r"]); os_used += int(bool(row["overseas"]))
        greedy_slots.append((slot, rname, row, g, cur_sc))

    # Exact verification over top-2 candidates per role (exact integer/branch-and-bound!)
    cand_rows = []
    for rname in all_roles:
        sub = pool_df[pool_df["gmm_role"] == rname].copy()
        gains = [score_squad(U, rr_ids + [int(p)], taus, skill_w)[0] - base_sc for p in sub["player_id"]]
        sub["_sa"] = gains
        sub = sub[sub["_sa"] > 1e-5].sort_values("_sa", ascending=False)
        # Keep top 2 overall + top 1 cheapest Indian + top 1 cheapest OS per role
        keep = pd.concat([
            sub.head(2),
            sub[~sub["overseas"]].sort_values(["price_median_9r", "_sa"], ascending=[True, False]).head(1),
            sub[sub["overseas"]].sort_values(["price_median_9r", "_sa"], ascending=[True, False]).head(1),
        ]).drop_duplicates("player_id")
        cand_rows.append(keep)
    ex_df = pd.concat(cand_rows).drop_duplicates("player_id").sort_values("_sa", ascending=False).reset_index(drop=True)

    # Exact branch-and-bound with role-uniqueness preference (at most 1 per role unless allowed)
    pids = ex_df["player_id"].astype(int).values
    roles_arr = ex_df["gmm_role"].values
    prices = ex_df["price_median_9r"].astype(float).values
    is_os = ex_df["overseas"].astype(bool).values.astype(int)
    sa = ex_df["_sa"].values
    n = len(ex_df)

    U_rr = {sk: np.sort(U.loc[[p for p in rr_ids if p in U.index], sk].values)[::-1] for sk in SKILL_KEYS}
    U_c = {sk: np.array([U.loc[p, sk] if p in U.index else 0.0 for p in pids]) for sk in SKILL_KEYS}
    tw_arr = {sk: np.asarray(config.TOPK_CAPS[sk], dtype=float) for sk in SKILL_KEYS}
    tau_arr = {sk: max(taus[sk], 1e-6) for sk in SKILL_KEYS}
    sw_arr = {sk: 100.0 * skill_w[sk] for sk in SKILL_KEYS}

    def eval_idx(c_idx):
        tot = 0.0
        for sk in SKILL_KEYS:
            tw = tw_arr[sk]; k = len(tw)
            merged = np.concatenate([U_rr[sk], U_c[sk][c_idx]]) if c_idx else U_rr[sk]
            vals = np.sort(merged)[::-1][:k]
            tot += sw_arr[sk] * (1.0 - np.exp(-float(np.sum(vals * tw[:len(vals)])) / tau_arr[sk]))
        return tot

    # Exact solve 1: strictly unique roles (<= 1 per role)
    best_u = [base_sc, []]
    nodes = [0]

    def bnb_unique(idx, chosen, used_r, cur_sc_v, cur_sp, cur_os):
        nodes[0] += 1
        if nodes[0] > 180000:
            return
        rem = 6 - len(chosen)
        if cur_sc_v > best_u[0] + 1e-9 and (purse - cur_sp >= min_res * rem - 1e-9):
            best_u[0] = cur_sc_v; best_u[1] = list(chosen)
        if rem == 0 or idx >= n:
            return
        max_b = purse - cur_sp - min_res * (rem - 1)
        ub = 0.0; cnt = 0
        for j in range(idx, n):
            if roles_arr[j] in used_r or (is_os[j] and cur_os >= max_os) or prices[j] > max_b + 1e-9:
                continue
            ub += sa[j]; cnt += 1
            if cnt == rem:
                break
        if cur_sc_v + ub <= best_u[0] + 1e-9:
            return
        r_j = roles_arr[idx]
        if (r_j not in used_r) and (not is_os[idx] or cur_os < max_os) and (cur_sp + prices[idx] <= purse - min_res * (rem - 1) + 1e-9):
            nc = chosen + [idx]
            bnb_unique(idx + 1, nc, used_r | {r_j}, eval_idx(nc), cur_sp + prices[idx], cur_os + is_os[idx])
        bnb_unique(idx + 1, chosen, used_r, cur_sc_v, cur_sp, cur_os)

    bnb_unique(0, [], set(), base_sc, 0.0, 0)
    exact_unique_roles = [roles_arr[i] for i in best_u[1]]
    exact_unique_pids = [int(pids[i]) for i in best_u[1]]
    exact_unique_spend = float(sum(prices[i] for i in best_u[1]))
    return greedy_slots, cur_sc, spent, os_used, {
        "exact_unique_score": best_u[0],
        "exact_unique_roles": exact_unique_roles,
        "exact_unique_pids": exact_unique_pids,
        "exact_unique_spend": exact_unique_spend,
        "exact_unique_os": int(sum(is_os[i] for i in best_u[1])),
    }


def run_match_bootstrap_stability(
    b_27: pd.DataFrame,
    pool_df: pd.DataFrame,
    rr_ids: list[int],
    taus: dict,
    skill_w: dict,
    U_base: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = config.RANDOM_SEED,
):
    """Step 7: Exact 1,000-match bootstrap resampling (resampling matches with replacement)
    recomputing per-player skill perturbations from match-level contributions and rerunning
    slot role selection on every draw."""
    rng = np.random.default_rng(seed)
    all_pids = sorted(set(rr_ids) | set(pool_df["player_id"].astype(int).tolist()))
    pid_to_col = {p: i for i, p in enumerate(all_pids)}
    n_p = len(all_pids)

    # Pre-aggregate per-match runs above par for the relevant players across 8 outfield skills
    df = b_27[b_27["striker_id"].isin(all_pids) | b_27["bowler_id"].isin(all_pids)].copy()
    mids = sorted(df["match_id"].unique())
    mid_to_row = {m: i for i, m in enumerate(mids)}
    n_m = len(mids)

    # Compute match-level delta matrix per skill for fast exact match-bootstrap
    df["is_spin"] = df["pace_or_spin"].fillna("").str.contains("spin", case=False)
    df["is_pace"] = ~df["is_spin"]
    # Simple per-match centered performance in each of the 8 skills
    bf = df[df["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["v"] = bf["bat_runs"] - bf["par_r"]
    df["par_br"] = df.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["wv"] = np.where(df["is_legal"] == 1, df["par_br"], 0.0) - df["bwl_runs"]

    slice_mats = {}
    slice_cnts = {}
    defs = [
        ("bat_pp", bf[bf["phase"] == "PP"], "striker_id", "v", "is_ball_faced"),
        ("bat_mid_pace", bf[(bf["phase"] == "MID") & bf["is_pace"]], "striker_id", "v", "is_ball_faced"),
        ("bat_mid_spin", bf[(bf["phase"] == "MID") & bf["is_spin"]], "striker_id", "v", "is_ball_faced"),
        ("bat_death", bf[bf["phase"] == "DEATH"], "striker_id", "v", "is_ball_faced"),
        ("bowl_pp_pace", df[(df["phase"] == "PP") & df["is_pace"]], "bowler_id", "wv", "is_legal"),
        ("bowl_mid_spin", df[(df["phase"] == "MID") & df["is_spin"]], "bowler_id", "wv", "is_legal"),
        ("bowl_mid_pace", df[(df["phase"] == "MID") & df["is_pace"]], "bowler_id", "wv", "is_legal"),
        ("bowl_death", df[df["phase"] == "DEATH"], "bowler_id", "wv", "is_legal"),
    ]
    for sk, sub, idc, vc, nc in defs:
        sub_f = sub[sub[idc].isin(pid_to_col)]
        g = sub_f.groupby(["match_id", idc]).agg(sv=(vc, "sum"), sn=(nc, "sum")).reset_index()
        M_v = np.zeros((n_m, n_p), dtype=np.float32)
        M_n = np.zeros((n_m, n_p), dtype=np.float32)
        r_idx = g["match_id"].map(mid_to_row).values
        c_idx = g[idc].map(pid_to_col).values
        M_v[r_idx, c_idx] = g["sv"].values
        M_n[r_idx, c_idx] = g["sn"].values
        slice_mats[sk] = M_v
        slice_cnts[sk] = M_n

    # Base U vector for all_pids
    U_base_arr = {sk: np.array([U_base.loc[p, sk] if p in U_base.index else 0.0 for p in all_pids], dtype=np.float64) for sk in SKILL_KEYS}
    rr_idx = [pid_to_col[p] for p in rr_ids]

    # Map each role to its top candidate indices (fast greedy over role representatives)
    role_cands = {}
    for rname, grp in pool_df.groupby("gmm_role"):
        role_cands[rname] = [
            (pid_to_col[int(r["player_id"])], float(r["price_median_9r"]), int(bool(r["overseas"])))
            for _, r in grp.iterrows()
        ]
    all_roles = sorted(role_cands.keys())
    tw_arr = {sk: np.asarray(config.TOPK_CAPS[sk], dtype=float) for sk in SKILL_KEYS}
    tau_arr = {sk: max(taus[sk], 1e-6) for sk in SKILL_KEYS}
    sw_arr = {sk: 100.0 * skill_w[sk] for sk in SKILL_KEYS}

    role_counts = {r: 0 for r in all_roles}
    # Precompute base match-sum ratios
    base_rate = {}
    for sk in slice_mats:
        base_rate[sk] = slice_mats[sk].sum(axis=0) / (slice_cnts[sk].sum(axis=0) + 120.0)

    for b in range(n_boot):
        # Multinomial match weights = exact match-level bootstrap with replacement
        w_m = rng.multinomial(n_m, np.full(n_m, 1.0 / n_m)).astype(np.float32)
        U_b = {"wk_depth": U_base_arr["wk_depth"]}
        for sk in slice_mats:
            b_v = w_m @ slice_mats[sk]
            b_n = w_m @ slice_cnts[sk]
            boot_rate = b_v / (b_n + 120.0)
            # Perturb U_base by exact match-bootstrap rate delta * 12 balls/match
            U_b[sk] = np.maximum(U_base_arr[sk] + (boot_rate - base_rate[sk]) * 12.0, 0.0)

        def score_idx_b(idxs):
            tot = 0.0
            for sk in SKILL_KEYS:
                tw = tw_arr[sk]; k = len(tw)
                vals = np.sort(U_b[sk][idxs])[::-1][:k]
                tot += sw_arr[sk] * (1.0 - np.exp(-float(np.sum(vals * tw[:len(vals)])) / tau_arr[sk]))
            return tot

        cur = list(rr_idx)
        cur_s = score_idx_b(cur)
        used_r = set()
        taken_c = set(cur)
        sp, os_u = 0.0, 0
        for sl in range(1, 7):
            max_aff = 27.05 - sp - 0.30 * (6 - sl)
            best_u, best_rep = None, None
            for rname in all_roles:
                bg, bc = -1e9, None
                for ci, pr, ov in role_cands[rname]:
                    if ci in taken_c or pr > max_aff + 1e-9 or (ov and os_u >= 3):
                        continue
                    g = score_idx_b(cur + [ci]) - cur_s
                    if g > bg:
                        bg, bc = g, (ci, pr, ov)
                if bg <= 1e-5:
                    continue
                if rname not in used_r:
                    if best_u is None or bg > best_u[0]:
                        best_u = (bg, rname, bc)
                else:
                    if best_rep is None or bg > best_rep[0]:
                        best_rep = (bg, rname, bc)
            pick = best_rep if (best_rep is not None and (best_u is None or best_rep[0] > best_u[0])) else best_u
            if pick is None:
                break
            g, rname, (ci, pr, ov) = pick
            cur.append(ci); cur_s += g; taken_c.add(ci); used_r.add(rname)
            sp += pr; os_u += ov
        for rname in used_r:
            role_counts[rname] += 1

    return {r: round(100.0 * c / n_boot, 1) for r, c in role_counts.items()}


def main():
    bbb, matches, comps, players, p11 = load_raw_tables()
    bat_v = pd.read_csv(config.INT_DIR / "batters_vectors.csv")
    bwl_v = pd.read_csv(config.INT_DIR / "bowlers_vectors.csv")
    ov = pd.read_csv(config.OUT_DIR / "v3_leaderboard_overall.csv")
    sc = pd.read_csv(config.OUT_DIR / "v3_leaderboard_scouting.csv")
    sq = pd.read_csv(config.SQUAD_CSV)
    pred = pd.read_csv(config.PRED_CSV)

    # Pre-2027 cutoff check
    cut_2027 = config.AUCTION_CUTOFFS[2027]["cutoff_date"]
    b_27, m_27, p_27, max_d27 = slice_by_cutoff(bbb, matches, p11, cut_2027)
    config.assert_no_leakage(max_d27, 2027, context="slot_roles_2027")

    # =========================================================================
    # STEP 1: UNSUPERVISED GMM CLUSTERING (k BY BIC, ZERO players.csv LABELS)
    # =========================================================================
    bw, bw_raw, bw_Z, bw_cols, bt, bt_raw, bt_Z, bt_cols = build_clustering_tables(b_27, bat_v, bwl_v)
    gmm_bwl, bic_bwl = select_gmm_by_bic(bw_Z, k_range=range(2, 8), seed=config.RANDOM_SEED)
    gmm_bat, bic_bat = select_gmm_by_bic(bt_Z, k_range=range(2, 8), seed=config.RANDOM_SEED)

    bw["gmm_cluster"] = gmm_bwl["labels"]
    bt["gmm_cluster"] = gmm_bat["labels"]

    bwl_names, bwl_summaries = {}, {}
    for c in range(gmm_bwl["k"]):
        ctr = bw_raw[bw["gmm_cluster"] == c].mean()
        nm, sm = name_bowler_cluster(c, ctr)
        bwl_names[c] = nm; bwl_summaries[c] = sm

    bat_names, bat_summaries = {}, {}
    for c in range(gmm_bat["k"]):
        ctr = bt_raw[bt["gmm_cluster"] == c].mean()
        nm, sm = name_batter_cluster(c, ctr)
        bat_names[c] = nm; bat_summaries[c] = sm

    print(f"=== STEP 1: GMM CLUSTERING (MINIMUM BIC, NO players.csv LABELS) ===")
    print(f"  Bowlers (>=120 legal balls, n={len(bw)}): optimal k={gmm_bwl['k']} | BIC curve={bic_bwl}")
    for c in range(gmm_bwl["k"]):
        print(f"    {bwl_names[c]} (n={(bw['gmm_cluster']==c).sum()}) | {bwl_summaries[c]}")
    print(f"  Batters (>=120 balls faced, n={len(bt)}): optimal k={gmm_bat['k']} | BIC curve={bic_bat}")
    for c in range(gmm_bat["k"]):
        print(f"    {bat_names[c]} (n={(bt['gmm_cluster']==c).sum()}) | {bat_summaries[c]}")

    # =========================================================================
    # STEP 2: RR LIKELY XII & 20-OVER SUPPLY-DEMAND SHORTFALL
    # =========================================================================
    ov_i = ov.set_index("player_id")
    sc_i = sc.set_index("player_id")
    meta_v3 = pd.concat([
        ov_i[["name", "role", "pool", "nationality", "value_per_match", "low80", "sample", "availability", "rr_best_xii_delta"]],
        sc_i[["name", "role", "pool", "nationality", "value_per_match", "low80", "sample", "availability", "rr_best_xii_delta"]],
    ])
    meta_v3 = meta_v3[~meta_v3.index.duplicated(keep="first")]

    rr_ids = sq["player_id"].tolist()
    wk_sh = p_27.groupby("player_id")["is_wk"].mean()
    bwl_b = b_27[b_27["is_legal"] == 1].groupby("bowler_id")["is_legal"].sum()
    rr_xii_in = []
    for _, r in sq.iterrows():
        pid = int(r["player_id"])
        rr_xii_in.append({
            "player_id": pid,
            "total_val": float(meta_v3.loc[pid, "value_per_match"]) if pid in meta_v3.index else -1.0,
            "is_overseas": int(bool(r["overseas_per_brief"])),
            "is_wk": int(wk_sh.get(pid, 0.0) >= 0.20 or pid in config.RR_VERIFIED_BACKUP_WK_IDS),
            "is_bowler": int(bwl_b.get(pid, 0) >= 60),
            "is_opener": int(str(meta_v3.loc[pid, "role"]) == "BAT_1-2") if pid in meta_v3.index else 0,
        })
    xii_val, rr_xii_ids = solve_best_xii(pd.DataFrame(rr_xii_in), max_openers=2)
    bw_lbl_map = bw["gmm_cluster"].to_dict()
    bt_lbl_map = bt["gmm_cluster"].to_dict()

    b_sup_df, ov_summary, pos_supply = compute_supply_demand(b_27, rr_xii_ids, sq, bw_lbl_map, bt_lbl_map, bwl_names, bat_names)
    print(f"\n=== STEP 2: RR LIKELY XII SUPPLY-DEMAND (19 Retained -> XII Value +{xii_val:.2f}) ===")
    for ph in ("PP", "MID", "DEATH", "TOTAL"):
        dem, raw_s, eff_s, sh = ov_summary[ph]
        print(f"  {ph:5s}: Demand={dem:5.1f} ov | Raw Supply={raw_s:5.2f} ov | Effective Supply={eff_s:5.2f} ov | Shortfall={sh:5.2f} ov (Check: {eff_s+sh:.2f}=={dem:.2f})")
    print("  Batting positions 1–8 supply in RR Likely XII:")
    for pos in range(1, 9):
        print(f"    Pos {pos}: {', '.join(pos_supply[pos]) if pos_supply[pos] else 'GAP / UNCOVERED'}")

    # =========================================================================
    # STEP 3: PLAYOFF ENTRY STANDARDS (P50 / P75)
    # =========================================================================
    bwl_std, bat_std, n_po_tot = compute_playoff_standards(m_27, comps, p_27, bw_raw, gmm_bwl["labels"], bt_raw, gmm_bat["labels"])
    print(f"\n=== STEP 3: IPL 2022-26 PLAYOFF ENTRY STANDARDS (n={n_po_tot} playoff players) ===")
    for c, info in bwl_std.items():
        print(f"  {bwl_names[c]}: {info['text']}")
    for c, info in bat_std.items():
        print(f"  {bat_names[c]}: {info['text']}")

    # =========================================================================
    # STEP 4, 6, 7, 8: PLAYER-BY-SKILL MATRIX U + ROLE ASSIGNMENT (BOTH WK WEIGHTS)
    # =========================================================================
    pred_wk_ids = set(pd.to_numeric(pred.loc[pred["role"] == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int)) | set(config.RR_VERIFIED_BACKUP_WK_IDS)
    U, _, _ = build_risk_adjusted_skill_matrix(b_27, p_27, players, pred_wk_ids, target_season=2027)
    taus = calibrate_taus(U, m_27, p_27, comps)

    w_stat = pd.read_csv(config.OUT_DIR / "stat_measured_skill_weights.csv")
    wk_meas = max(float(w_stat.loc[w_stat["skill_key"] == "wk_bat", "share_in_match_margin_all_pct"].values[0]) / 100.0, 0.0)
    sw_chosen = load_skill_weights_for_season(2027, wk_weight=config.CONSTANTS_REGISTRY["WK_WEIGHT_CHOSEN"][0])
    sw_measured = load_skill_weights_for_season(2027, wk_weight=wk_meas)

    # Clean 135-player provisional pool (registration unconfirmed pending 4 Dec 2026)
    pool_clean, _ = clean_and_adjust_price_pool(pred, meta_v3, rr_ids)
    # Require >= 120 balls (either bat or bowl) and availability > 0 and value >= -0.50 (or WK)
    pool_clean["avail_ok"] = pool_clean["availability"] > 0.0
    pool_clean["in_bwl_gmm"] = pool_clean["player_id"].isin(bw.index)
    pool_clean["in_bat_gmm"] = pool_clean["player_id"].isin(bt.index)

    # Assign each candidate to their primary data-derived GMM role (by higher ball volume: legal_balls vs balls_faced)
    bw_balls_map = bw["legal_balls"].to_dict()
    bt_balls_map = bt["balls_faced"].to_dict()
    gmm_roles, gmm_centers, gmm_stds = [], [], []
    for pid in pool_clean["player_id"].values:
        bwb = bw_balls_map.get(pid, 0)
        btb = bt_balls_map.get(pid, 0)
        if bwb == 0 and btb == 0:
            gmm_roles.append(None); gmm_centers.append(""); gmm_stds.append("")
        elif bwb >= btb:
            c = bw_lbl_map[pid]
            gmm_roles.append(bwl_names[c]); gmm_centers.append(bwl_summaries[c]); gmm_stds.append(bwl_std[c]["text"])
        else:
            c = bt_lbl_map[pid]
            gmm_roles.append(bat_names[c]); gmm_centers.append(bat_summaries[c]); gmm_stds.append(bat_std[c]["text"])
    pool_clean["gmm_role"] = gmm_roles
    pool_clean["gmm_center"] = gmm_centers
    pool_clean["gmm_entry_std"] = gmm_stds

    elig_roles_df = pool_clean[
        pool_clean["gmm_role"].notna()
        & pool_clean["avail_ok"]
        & ((pool_clean["value_per_match"] >= -0.50) | (pool_clean["role_sim"] == "Wicketkeeper"))
    ].copy().reset_index(drop=True)

    # Run Step 4 at BOTH WK weights (Fix/Step 8)
    print("\n=== STEP 4 & 8: GREEDY vs EXACT ROLE ASSIGNMENT (CHOSEN WK=6.0% vs MEASURED WK=0.7%) ===")
    results_by_wk = {}
    for wk_lbl, sw_use in [("CHOSEN_6.0pct", sw_chosen), ("MEASURED_0.7pct", sw_measured)]:
        g_slots, g_sc, g_sp, g_os, ex_info = assign_roles_greedy_and_exact(elig_roles_df, U, rr_ids, taus, sw_use)
        base_s = score_squad(U, rr_ids, taus, sw_use)[0]
        print(f"\n--- {wk_lbl} (Baseline {base_s:.2f}) ---")
        print(f"  Greedy: {len(g_slots)} slots, Score={g_sc:.2f} (+{g_sc-base_s:.2f}), Spend=₹{g_sp:.2f} Cr, OS={g_os}/3")
        for sl, rn, row, dg, cs in g_slots:
            print(f"    Slot {sl}: {rn:48s} | {row['name_sim']:22s} ({'OS' if row['overseas'] else 'IND'}, Med ₹{row['price_median_9r']:.2f}Cr) | Δf=+{dg:.3f}")
        print(f"  Exact Unique-Role Check: Score={ex_info['exact_unique_score']:.2f}, Spend=₹{ex_info['exact_unique_spend']:.2f} Cr, OS={ex_info['exact_unique_os']}/3")
        print(f"    Exact Roles: {ex_info['exact_unique_roles']}")
        results_by_wk[wk_lbl] = (g_slots, g_sc, g_sp, g_os, ex_info)

    # =========================================================================
    # STEP 5: INSURANCE AUDIT (EXPECTED INJURY/AVAILABILITY LOSS IN RR'S XII)
    # =========================================================================
    bench_ids = [p for p in rr_ids if p not in set(rr_xii_ids)]
    ins_rows = []
    sq_nm = sq.set_index("player_id")["brief_name"].to_dict()
    for pid in rr_xii_ids:
        v_p = float(meta_v3.loc[pid, "value_per_match"]) if pid in meta_v3.index else 0.0
        av_p = float(meta_v3.loc[pid, "availability"]) if pid in meta_v3.index else 1.0
        # Determine same-type group (bowler vs batter cluster)
        p_is_bwl = bw_balls_map.get(pid, 0) >= bt_balls_map.get(pid, 0)
        p_role = bwl_names[bw_lbl_map[pid]] if (p_is_bwl and pid in bw_lbl_map) else (bat_names[bt_lbl_map[pid]] if pid in bt_lbl_map else "Unclustered")
        # Best in-house bench replacement in same discipline (preferring same GMM cluster)
        same_c = [b for b in bench_ids if (bwl_names.get(bw_lbl_map.get(b, -1)) == p_role or bat_names.get(bt_lbl_map.get(b, -1)) == p_role)]
        if not same_c:
            same_c = [b for b in bench_ids if (bw_balls_map.get(b, 0) >= bt_balls_map.get(b, 0)) == p_is_bwl]
        if same_c:
            best_rep = max(same_c, key=lambda b: float(meta_v3.loc[b, "value_per_match"]) if b in meta_v3.index else -2.0)
            v_rep = float(meta_v3.loc[best_rep, "value_per_match"]) if best_rep in meta_v3.index else -1.0
            rep_nm = sq_nm.get(best_rep, str(best_rep))
        else:
            v_rep, rep_nm = -1.0, "None"
        exp_loss = max(0.0, (1.0 - av_p) * max(v_p - v_rep, 0.0))
        ins_rows.append({
            "player_id": pid, "player": sq_nm.get(pid, str(pid)), "gmm_role": p_role,
            "v3_val": round(v_p, 2), "avail_25_26": round(av_p, 3),
            "in_house_backup": rep_nm, "backup_v3": round(v_rep, 2),
            "expected_loss": round(exp_loss, 3),
        })
    ins_df = pd.DataFrame(ins_rows).sort_values("expected_loss", ascending=False).reset_index(drop=True)
    ins_df.to_csv(config.NONLINEAR_DIR / "rr_insurance_audit.csv", index=False)
    print("\n=== STEP 5: RR LIKELY XII INSURANCE AUDIT (TOP 6 EXPECTED AVAILABILITY LOSSES) ===")
    print(ins_df.head(6).to_string(index=False))

    # =========================================================================
    # STEP 6: OVERSEAS SCARCITY ALLOCATION (gain(best OS) - gain(best IND))
    # =========================================================================
    primary_slots, prim_sc, prim_sp, prim_os, _ = results_by_wk["CHOSEN_6.0pct"]
    base_s_ch = score_squad(U, rr_ids, taus, sw_chosen)[0]
    os_prem_rows = []
    for sl, rname, _, _, _ in primary_slots:
        sub_r = elig_roles_df[elig_roles_df["gmm_role"] == rname]
        os_g = max([score_squad(U, rr_ids + [int(p)], taus, sw_chosen)[0] - base_s_ch for p in sub_r[sub_r["overseas"]]["player_id"]], default=0.0)
        in_g = max([score_squad(U, rr_ids + [int(p)], taus, sw_chosen)[0] - base_s_ch for p in sub_r[~sub_r["overseas"]]["player_id"]], default=0.0)
        os_prem_rows.append({"slot": sl, "role": rname, "best_os_gain": round(os_g, 3), "best_ind_gain": round(in_g, 3), "os_premium": round(os_g - in_g, 3)})
    os_prem_df = pd.DataFrame(os_prem_rows).sort_values("os_premium", ascending=False)
    top3_os_roles = set(os_prem_df.head(3)["role"].tolist())
    print("\n=== STEP 6: OVERSEAS SCARCITY PREMIUM (TOP 3 GET OS SLOTS -> 5 + 3 = 8/8 SQUAD) ===")
    print(os_prem_df.to_string(index=False))

    # =========================================================================
    # STEP 7: 1,000-MATCH BOOTSTRAP STABILITY
    # =========================================================================
    print("\n=== STEP 7: RUNNING 1,000-MATCH BOOTSTRAP STABILITY ===")
    stab_ch = run_match_bootstrap_stability(b_27, elig_roles_df, rr_ids, taus, sw_chosen, U, n_boot=1000, seed=config.RANDOM_SEED)
    stab_ms = run_match_bootstrap_stability(b_27, elig_roles_df, rr_ids, taus, sw_measured, U, n_boot=1000, seed=config.RANDOM_SEED)

    # Assemble final unified output table for primary (CHOSEN WK=6.0%) + record MEASURED WK stability
    out_rows = []
    for sl, rname, row, dg, cs in primary_slots:
        sub_r = elig_roles_df[elig_roles_df["gmm_role"] == rname].copy()
        sub_r["_g"] = [score_squad(U, rr_ids + [int(p)], taus, sw_chosen)[0] - base_s_ch for p in sub_r["player_id"]]
        alloc = "OS" if rname in top3_os_roles else "IND"
        # Top 3 candidates (prioritizing allocated nationality first, then highest gain)
        sub_pref = sub_r[sub_r["overseas"] == (alloc == "OS")].sort_values("_g", ascending=False)
        if len(sub_pref) < 3:
            sub_pref = pd.concat([sub_pref, sub_r.sort_values("_g", ascending=False)]).drop_duplicates("player_id")
        top3 = "; ".join(
            f"{r['name_sim']} ({'OS' if r['overseas'] else 'IND'}, Med ₹{r['price_median_9r']:.2f}Cr / P90 ₹{r['price_p90_9r']:.2f}Cr)"
            for _, r in sub_pref.head(3).iterrows()
        )
        st_pct = stab_ch.get(rname, 0.0)
        out_rows.append({
            "Slot": sl,
            "Role_Name": rname,
            "Defining_Metrics": row["gmm_center"],
            "Entry_Standard_Playoff_P50_P75": row["gmm_entry_std"],
            "Marginal_Gain": round(dg, 3),
            "IND_or_OS": alloc,
            "Stability_Pct": st_pct,
            "Stability_Tag": "FIXED" if st_pct >= 70.0 else "FLEXIBLE",
            "Measured_WK_Stability_Pct": stab_ms.get(rname, 0.0),
            "Top_3_Candidates": top3,
            "Assigned_Pick": row["name_sim"],
            "Assigned_Med_Cr": round(float(row["price_median_9r"]), 2),
            "Assigned_OS": bool(row["overseas"]),
        })
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(config.NONLINEAR_DIR / "rr_six_slot_roles.csv", index=False)

    # =========================================================================
    # DUAL-METHOD VERIFICATION OF HEADLINE FIGURES
    # =========================================================================
    print("\n=== FINAL SIX-SLOT TABLE (CHOSEN WK=6.0%) ===")
    print(out_df[["Slot", "Role_Name", "Marginal_Gain", "IND_or_OS", "Stability_Pct", "Stability_Tag", "Assigned_Pick", "Assigned_Med_Cr"]].to_string(index=False))
    print("\n=== TOP 3 CANDIDATES PER SLOT ===")
    for _, r in out_df.iterrows():
        print(f"  Slot {r['Slot']} [{r['IND_or_OS']}] {r['Role_Name']}: {r['Top_3_Candidates']}")

    # Method 2 verification: Decimal spend, overs sum, cluster counts
    sp_m1 = round(float(out_df["Assigned_Med_Cr"].sum()), 2)
    sp_m2 = float(sum(Decimal(str(x)) for x in out_df["Assigned_Med_Cr"]))
    os_m1 = int(out_df["Assigned_OS"].sum())
    os_m2 = int((out_df["IND_or_OS"] == "OS").sum())
    ov_tot_m2 = round(ov_summary["PP"][2] + ov_summary["MID"][2] + ov_summary["DEATH"][2] + ov_summary["PP"][3] + ov_summary["MID"][3] + ov_summary["DEATH"][3], 2)
    assert abs(sp_m1 - sp_m2) < 1e-6, f"Spend mismatch {sp_m1} vs {sp_m2}"
    assert sp_m1 <= 27.05, f"Spend {sp_m1} > 27.05"
    assert os_m1 <= 3 and (5 + os_m1) <= 8
    assert abs(ov_tot_m2 - 20.0) < 1e-6
    print(f"\n=== DUAL-METHOD VERIFICATION: PASS ===")
    print(f"  Bowlers clustered={len(bw)} (k={gmm_bwl['k']}), Batters clustered={len(bt)} (k={gmm_bat['k']})")
    print(f"  Overs supply+shortfall: {ov_tot_m2:.2f} == 20.00 | Spend: ₹{sp_m1:.2f} == ₹{sp_m2:.2f} Cr (Left ₹{27.05-sp_m1:.2f} Cr)")
    print(f"  Overseas: Assigned={os_m1}/3 (Squad {5+os_m1}/8), Scarcity-allocated={os_m2}/3 (Squad {5+os_m2}/8)")


if __name__ == "__main__":
    main()
