#!/usr/bin/env python3
"""v4.2 Realistic-Pricing + Role-Skill-Slot + Pure-Mechanics U-24 Bench Polish.

Overrides v4 naive base-band expected prices with 10-team Second-Price clearing
prices (p_clear_bcci_cr from 05_second_price_surplus_table.csv), reruns Steps 3-5
(Role-Locked vs Free, 2 seeds, exact 64-subset Shapley fair prices summing to
₹27.05 Cr, slot-by-slot fallback ladders), tests dedicating Slot 6 to the #1
U-24 Pure-Mechanics Indian talent, appends 'v4.2 Realistic Plan' to
09_RR_IPL2027_auction_plan_v4_updated.xlsx, recalculates, validates, renders PNG,
and packages RR_IPL2027_Final_v4_2_Submission.zip.
"""
from __future__ import annotations

import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import pypdfium2 as pdfium

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]  # was the earlier workspace root; kept for reference only
CP1 = ROOT / "rr_cp1_1"
V4 = ROOT / "claude_v4"
OUT_DIR = ROOT / "artifacts/file_generation/ttl=63d/output"
INT_DIR = ROOT / "artifacts/file_generation/ttl=63d/intermediate"
INT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CP1 / "scripts"))
import config
import rr_nonlinear_submod_v2 as nl
from rr_role_cluster_pipeline_p2 import FastVenueScorer, load_v4_scoring_params

PURSE_CR = 27.05
MAX_OS_BUYS = 3
MAX_PLAYING_OS = 4

def main():
    print("1. Loading v4 scoring params, 9-skill matrix U, cluster_audit, and 10-team realistic prices...")
    skills, fw_arr, base_w, pitch_w, taus, topk_w = load_v4_scoring_params()
    bbb, matches, comps, players, p11 = nl.load_raw_tables()
    b_27, m_27, p_27, _ = nl.slice_by_cutoff(bbb, matches, p11, "2026-12-31")
    pred = pd.read_csv(config.PRED_CSV)
    pred_wk_ids = set(pd.to_numeric(pred.loc[pred["role"] == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int)) | set(config.RR_VERIFIED_BACKUP_WK_IDS)
    U, _, _ = nl.build_risk_adjusted_skill_matrix(b_27, p_27, players, pred_wk_ids, target_season=2027)

    audit = pd.read_csv(V4 / "cluster_audit.csv")
    old_to_new = dict(zip(audit["old_cluster"], audit["new_role"]))
    final_roles = sorted(audit["new_role"].unique())

    v4_pool = pd.read_csv(V4 / "03_player_personas_pool.csv")
    v4_rr = pd.read_csv(V4 / "04_rr_squad_matchups_best12.csv")
    df_sup = pd.read_csv(V4 / "role_skill_supply.csv")
    surplus = pd.read_csv(CP1 / "auction_dynamics/05_second_price_surplus_table.csv")
    u24_df = pd.read_csv(V4 / "u24_young_talent_scouting.csv")

    # Map player_id -> cleaned role
    player_role = {}
    for df_src in [v4_pool, v4_rr]:
        for _, r in df_src.iterrows():
            pid = int(r["pack_player_id"])
            rp = str(r["role_persona"]).split(":")[0].strip()
            if rp in old_to_new:
                player_role[pid] = old_to_new[rp]

    # Map 10-team realistic clearing prices (p_clear_bcci_cr)
    real_price_map = dict(zip(surplus["pid"].astype(int), surplus["p_clear_bcci_cr"].astype(float)))
    verdict_map = dict(zip(surplus["pid"].astype(int), surplus["verdict"].astype(str)))

    # Scorer setup
    ret27 = pd.read_csv(CP1 / "cp2_data/retained_squads_2027.csv")
    rr_os_names = set(ret27[(ret27["team"] == "RR") & (ret27["overseas"] == True)]["name"].str.lower())
    ret_ids = [int(r["pack_player_id"]) for _, r in v4_rr.iterrows() if str(r["status"]).lower().startswith("ret")]
    os_map = {
        int(r["pack_player_id"]): (str(r["player"]).strip().lower() in rr_os_names)
        for _, r in v4_rr.iterrows() if str(r["status"]).lower().startswith("ret")
    }
    for _, r in v4_pool.iterrows():
        os_map[int(r["pack_player_id"])] = bool(r["overseas"])

    scorer = FastVenueScorer(U, os_map, skills, fw_arr, base_w, pitch_w, taus, topk_w)
    sc_ret = scorer.score_14games(ret_ids)

    # Active pool with realistic prices
    act_pool = v4_pool[v4_pool["active"] == True].copy()
    act_pool["pack_player_id"] = act_pool["pack_player_id"].astype(int)
    act_pool = act_pool[act_pool["pack_player_id"].isin(U.index)].copy()
    act_pool["new_role"] = act_pool["pack_player_id"].map(lambda x: player_role.get(int(x), "Unassigned"))
    act_pool["v4_price"] = act_pool["expected_market_price_cr"].astype(float)
    act_pool["price"] = act_pool.apply(
        lambda r: real_price_map.get(int(r["pack_player_id"]), float(r["v4_price"])), axis=1
    )
    act_pool["price_source"] = act_pool["pack_player_id"].map(
        lambda pid: "10-Team 2nd-Price" if int(pid) in real_price_map else "Base/Band Median"
    )
    act_pool["market_verdict"] = act_pool["pack_player_id"].map(
        lambda pid: verdict_map.get(int(pid), "Base-Price Pool")
    )
    act_pool["is_bat"] = act_pool["new_role"].str.startswith("BAT-")

    ind_gains = {int(pid): scorer.score_14games(ret_ids + [int(pid)]) - sc_ret for pid in act_pool["pack_player_id"]}
    act_pool["ind_gain_rr"] = act_pool["pack_player_id"].map(ind_gains)

    role_top_skills = {}
    for _, r in df_sup.iterrows():
        sk_vals = sorted([(sk, float(r[f"{sk}_p75"])) for sk in skills], key=lambda x: -x[1])
        role_top_skills[r["role"]] = ", ".join(f"{sk} ({v:.2f})" for sk, v in sk_vals[:2] if v > 0.1)

    # 2. Step 3 under realistic prices (Plan A: win Pathirana at ₹20.25 Cr; Plan B: miss Pathirana)
    print("2. Defining 6 realistic-price slots (Plan A & Plan B)...")
    plan_slot_roles = {}
    slot_rows = []
    for plan_name, forced_first, excl_pids in [("A", 8661, set()), ("B", None, {8661})]:
        cur_buys, cur_spend, cur_os, cur_sc = [], 0.0, 0, sc_ret
        used_roles_cnt = {r: 0 for r in final_roles}
        plan_roles_list = []

        for slot_num in range(1, 7):
            rem_after = 6 - slot_num
            min_rem_cost = 0.30 * rem_after
            best_role, best_pid, best_gain, best_depth = None, None, -1.0, 0
            role_best_gains = {}

            if slot_num == 1 and forced_first is not None:
                pr_row = act_pool[act_pool["pack_player_id"] == forced_first].iloc[0]
                best_role = pr_row["new_role"]
                best_pid = forced_first
                best_gain = scorer.score_14games(ret_ids + [forced_first]) - sc_ret
                best_depth = 1
                reason = f"Plan A anchor: Pathirana at realistic 10-team clearing price ₹{pr_row['price']:.2f} Cr (+{best_gain:.3f} pts)"
            else:
                for role in final_roles:
                    cands = act_pool[
                        (act_pool["new_role"] == role)
                        & (~act_pool["pack_player_id"].isin(set(cur_buys) | excl_pids))
                        & (act_pool["price"] <= (PURSE_CR - cur_spend - min_rem_cost) + 1e-9)
                    ]
                    if cur_os >= MAX_OS_BUYS:
                        cands = cands[cands["overseas"] == False]
                    if len(cands) == 0:
                        continue
                    cands_top = cands.sort_values(["ind_gain_rr", "gain_to_rr_whole_squad"], ascending=False).head(15)
                    mg_list = []
                    for _, cr in cands_top.iterrows():
                        pid = int(cr["pack_player_id"])
                        mg = scorer.score_14games(ret_ids + cur_buys + [pid]) - cur_sc
                        mg_list.append((mg, float(cr["gain_to_rr_whole_squad"]), -float(cr["price"]), pid))
                    mg_list.sort(reverse=True)
                    top_mg, _, _, top_pid = mg_list[0]
                    depth = sum(1 for x in mg_list if (top_mg > 1e-6 and x[0] >= 0.5 * top_mg) or (top_mg <= 1e-6 and x[1] > 0.1))
                    role_best_gains[role] = (top_mg, depth, top_pid)
                    if top_mg > best_gain + 1e-9 or (abs(top_mg - best_gain) <= 1e-9 and best_role is None):
                        best_gain, best_role, best_pid, best_depth = top_mg, role, top_pid, depth

                used_roles_cnt[best_role] += 1
                other_best = max([v[0] for r, v in role_best_gains.items() if r != best_role], default=0.0)
                if used_roles_cnt[best_role] > 1:
                    reason = f"REPEAT #{used_roles_cnt[best_role]}: +{best_gain:.3f} > next role +{other_best:.3f}"
                else:
                    reason = f"Highest affordable gain (+{best_gain:.3f} vs next +{other_best:.3f})"

            if slot_num == 1 and forced_first is not None:
                used_roles_cnt[best_role] += 1

            pr_row = act_pool[act_pool["pack_player_id"] == best_pid].iloc[0]
            cur_buys.append(best_pid)
            cur_spend += float(pr_row["price"])
            cur_os += int(bool(pr_row["overseas"]))
            cur_sc += best_gain
            plan_roles_list.append(best_role)
            slot_rows.append({
                "plan": plan_name, "slot": slot_num, "role": best_role,
                "greedy_pick": str(pr_row["player"]), "realistic_price_cr": float(pr_row["price"]),
                "marginal_gain": round(best_gain, 4), "depth_50pct": int(best_depth), "reason": reason
            })
        plan_slot_roles[plan_name] = plan_roles_list

    # 3. Step 4: Beam Search (width 5,000 + 1-for-1 swaps, 2 seeds) for Role-Locked (A) & Free (B)
    def build_cands(plan_roles, excl_pids):
        sub = act_pool[~act_pool["pack_player_id"].isin(excl_pids)].copy()
        sel = set()
        for rl in set(plan_roles):
            sel.update(sub[sub["new_role"] == rl].sort_values(["ind_gain_rr", "gain_to_rr_whole_squad"], ascending=False).head(10)["pack_player_id"].tolist())
        # Add Pareto front
        pts = sub[["pack_player_id", "ind_gain_rr", "price"]].to_numpy()
        for i in range(len(pts)):
            if pts[i, 1] <= 1e-6:
                continue
            dom = any(
                (i != j) and pts[j, 1] >= pts[i, 1] - 1e-9 and pts[j, 2] <= pts[i, 2] + 1e-9
                and (pts[j, 1] > pts[i, 1] + 1e-9 or pts[j, 2] < pts[i, 2] - 1e-9)
                for j in range(len(pts))
            )
            if not dom:
                sel.add(int(pts[i, 0]))
        return sub[sub["pack_player_id"].isin(sel)].copy()

    def search_best_six(cands_df, slot_roles_list, role_locked=True, forced_pid=None, seed=42):
        rng = np.random.default_rng(seed)
        all_pids = cands_df.sort_values(["ind_gain_rr", "gain_to_rr_whole_squad"], ascending=False)["pack_player_id"].astype(int).tolist()
        role_pools = {
            rl: cands_df[cands_df["new_role"] == rl].sort_values(["ind_gain_rr", "gain_to_rr_whole_squad"], ascending=False)["pack_player_id"].astype(int).tolist()
            for rl in set(slot_roles_list)
        }
        price_d = dict(zip(cands_df["pack_player_id"], cands_df["price"]))
        os_d = dict(zip(cands_df["pack_player_id"], cands_df["overseas"].astype(int)))

        beam = [((), 0.0, 0)]
        for s_idx, rl in enumerate(slot_roles_list):
            rem = 6 - s_idx - 1
            min_rem = 0.30 * rem
            pool_here = [forced_pid] if (s_idx == 0 and forced_pid is not None) else (role_pools[rl] if role_locked else all_pids)
            next_beam, seen = [], set()
            for seq, sp, osc in beam:
                for pid in pool_here:
                    if pid in seq:
                        continue
                    nsp = sp + price_d[pid]
                    nosc = osc + os_d[pid]
                    if nsp + min_rem > PURSE_CR + 1e-9 or nosc > MAX_OS_BUYS:
                        continue
                    nseq = seq + (pid,)
                    ckey = (tuple(sorted(nseq)), s_idx) if role_locked else tuple(sorted(nseq))
                    if ckey in seen:
                        continue
                    seen.add(ckey)
                    ws = scorer.score_whole_squad(ret_ids + list(nseq))
                    next_beam.append((ws + rng.uniform(0, 1e-7), nseq, nsp, nosc))
            next_beam.sort(key=lambda x: -x[0])
            beam = [(x[1], x[2], x[3]) for x in next_beam[:5000]]

        best_sc, best_ws, best_cost, best_seq = -1.0, -1.0, 999.0, None
        for seq, sp, osc in beam[:300]:
            sc = scorer.score_14games(ret_ids + list(seq))
            ws = scorer.score_whole_squad(ret_ids + list(seq))
            if (sc > best_sc + 1e-6) or (abs(sc - best_sc) <= 1e-6 and ws > best_ws + 1e-6) or (abs(sc - best_sc) <= 1e-6 and abs(ws - best_ws) <= 1e-6 and sp < best_cost):
                best_sc, best_ws, best_cost, best_seq = sc, ws, sp, list(seq)

        # 1-for-1 swap polish
        improved = True
        while improved:
            improved = False
            for s_idx in range(6):
                if s_idx == 0 and forced_pid is not None:
                    continue
                rl = slot_roles_list[s_idx]
                pool_here = role_pools[rl] if role_locked else all_pids
                for pid in pool_here:
                    if pid in best_seq:
                        continue
                    cand = best_seq[:s_idx] + [pid] + best_seq[s_idx + 1:]
                    sp = sum(price_d[p] for p in cand)
                    osc = sum(os_d[p] for p in cand)
                    if sp > PURSE_CR + 1e-9 or osc > MAX_OS_BUYS:
                        continue
                    sc = scorer.score_14games(ret_ids + cand)
                    ws = scorer.score_whole_squad(ret_ids + cand)
                    if (sc > best_sc + 1e-6) or (abs(sc - best_sc) <= 1e-6 and ws > best_ws + 1e-6) or (abs(sc - best_sc) <= 1e-6 and abs(ws - best_ws) <= 1e-6 and sp < best_cost - 1e-6):
                        best_sc, best_ws, best_cost, best_seq = sc, ws, sp, cand
                        improved = True
                        break
                if improved:
                    break
        return best_seq, best_sc, best_cost

    def compute_shapley(six_pids):
        n = len(six_pids)
        vals = {}
        for r in range(n + 1):
            for comb in itertools.combinations(range(n), r):
                vals[comb] = scorer.score_14games(ret_ids + [six_pids[i] for i in comb])
        sh = np.zeros(n)
        fact = [1, 1, 2, 6, 24, 120, 720]
        for i in range(n):
            others = [j for j in range(n) if j != i]
            for r in range(n):
                w = fact[r] * fact[n - r - 1] / fact[n]
                for comb in itertools.combinations(others, r):
                    with_i = tuple(sorted(comb + (i,)))
                    sh[i] += w * (vals[with_i] - vals[comb])
        pos = np.maximum(sh, 0.0)
        fair = np.round(PURSE_CR * pos / pos.sum(), 2) if pos.sum() > 0 else np.zeros(n)
        # Reconcile penny rounding to exact PURSE_CR
        diff = round(PURSE_CR - fair.sum(), 2)
        if abs(diff) > 0:
            fair[int(np.argmax(fair))] = round(fair[int(np.argmax(fair))] + diff, 2)
        return sh, fair

    # Find #1 U-24 Pure-Mechanics Indian pick (not already in top 5) at ₹0.30 Cr
    u24_top = u24_df[u24_df["expected_market_price_cr"] <= 0.50].sort_values("mech_prior_r100", ascending=False).copy()
    name_to_pid = dict(zip(act_pool["player"].str.lower(), act_pool["pack_player_id"]))

    best_six_rows = []
    ladder_rows = []
    summary_plans = {}

    for plan_name, forced_pid, excl_pids in [("A", 8661, set()), ("B", None, {8661})]:
        roles_list = plan_slot_roles[plan_name]
        cands_df = build_cands(roles_list, excl_pids)
        seq_rl_42, sc_rl_42, cost_rl = search_best_six(cands_df, roles_list, role_locked=True, forced_pid=forced_pid, seed=42)
        seq_rl_99, sc_rl_99, _ = search_best_six(cands_df, roles_list, role_locked=True, forced_pid=forced_pid, seed=99)
        seq_free, sc_free, cost_free = search_best_six(cands_df, roles_list, role_locked=False, forced_pid=forced_pid, seed=42)
        price_of_rule = round(sc_free - sc_rl_42, 4)
        seed_pass = (set(seq_rl_42) == set(seq_rl_99))

        # Choose recommended 6: Role-Locked if price_of_rule <= 0.25 else Free
        rec_seq = seq_rl_42 if price_of_rule <= 0.25 else seq_free
        rec_sc = sc_rl_42 if price_of_rule <= 0.25 else sc_free
        rec_cost = cost_rl if price_of_rule <= 0.25 else cost_free
        rec_mode = "Role-Locked (A)" if price_of_rule <= 0.25 else "Free (B)"

        # Evaluate U-24 Slot 6 swap: find lowest-Shapley Indian pick and test swapping for top U-24 Pure-Mechanics pick
        sh_raw, fair_raw = compute_shapley(rec_seq)
        # Pick lowest marginal Shapley non-forced slot
        swap_idx = int(np.argmin(sh_raw[1:])) + 1 if forced_pid is not None else int(np.argmin(sh_raw))
        u24_pick_pid, u24_pick_name, u24_mech = None, None, None
        other_cost_swap = sum(float(act_pool[act_pool["pack_player_id"] == p].iloc[0]["price"]) for i, p in enumerate(rec_seq) if i != swap_idx)
        for _, ur in u24_top.iterrows():
            nm = str(ur["player_name"])
            pid_u = name_to_pid.get(nm.lower())
            if pid_u and pid_u not in rec_seq:
                p_u = float(act_pool[act_pool["pack_player_id"] == pid_u].iloc[0]["price"])
                if other_cost_swap + p_u <= PURSE_CR + 1e-9:
                    u24_pick_pid, u24_pick_name, u24_mech = int(pid_u), nm, float(ur["mech_prior_r100"])
                    break
        u24_seq = rec_seq[:swap_idx] + [u24_pick_pid] + rec_seq[swap_idx + 1:]
        sc_u24 = scorer.score_14games(ret_ids + u24_seq)
        cost_u24 = sum(float(act_pool[act_pool["pack_player_id"] == p].iloc[0]["price"]) for p in u24_seq)
        u24_delta = round(sc_u24 - rec_sc, 4)

        summary_plans[plan_name] = {
            "rec_mode": rec_mode, "rec_sc": round(rec_sc, 3), "sc_rl": round(sc_rl_42, 3), "sc_free": round(sc_free, 3),
            "price_of_rule": price_of_rule, "cost": round(rec_cost, 2),
            "os_buys": sum(int(os_map[p]) for p in rec_seq), "seed_pass": seed_pass,
            "u24_swap_out": str(act_pool[act_pool["pack_player_id"] == rec_seq[swap_idx]].iloc[0]["player"]),
            "u24_swap_in": u24_pick_name, "u24_mech": u24_mech,
            "sc_u24": round(sc_u24, 3), "u24_delta": u24_delta, "cost_u24": round(cost_u24, 2)
        }

        for s_i, pid in enumerate(rec_seq):
            pr = act_pool[act_pool["pack_player_id"] == pid].iloc[0]
            best_six_rows.append({
                "plan": plan_name, "slot": s_i + 1, "slot_role": roles_list[s_i] if rec_mode.startswith("Role") else pr["new_role"],
                "player": str(pr["player"]), "pack_player_id": pid, "player_role": pr["new_role"],
                "overseas": bool(pr["overseas"]), "shapley_share": round(float(sh_raw[s_i]), 4),
                "fair_price_cr": float(fair_raw[s_i]), "realistic_price_cr": round(float(pr["price"]), 2),
                "v4_naive_price_cr": round(float(pr["v4_price"]), 2), "price_source": pr["price_source"],
                "plan_score": round(rec_sc, 3), "price_of_role_rule": price_of_rule, "recommendation": rec_mode,
            })

            # Fallback ladder (next 3 same-role affordable backups holding other 5 fixed)
            others = [p for idx_p, p in enumerate(rec_seq) if idx_p != s_i]
            base_5_sc = scorer.score_14games(ret_ids + others)
            other_cost = sum(float(act_pool[act_pool["pack_player_id"] == p].iloc[0]["price"]) for p in others)
            other_os = sum(int(os_map[p]) for p in others)
            role_here = pr["new_role"]
            fb_cands = act_pool[
                (act_pool["new_role"] == role_here)
                & (~act_pool["pack_player_id"].isin(set(rec_seq) | excl_pids))
                & (act_pool["price"] <= (PURSE_CR - other_cost) + 1e-9)
            ].copy()
            if other_os >= MAX_OS_BUYS:
                fb_cands = fb_cands[fb_cands["overseas"] == False]
            fb_scored = []
            for _, fbr in fb_cands.sort_values(["ind_gain_rr", "gain_to_rr_whole_squad"], ascending=False).head(12).iterrows():
                fpid = int(fbr["pack_player_id"])
                new_sc = scorer.score_14games(ret_ids + others + [fpid])
                mg = new_sc - base_5_sc
                fb_scored.append((mg, float(fbr["gain_to_rr_whole_squad"]), -float(fbr["price"]), fpid, str(fbr["player"]), bool(fbr["overseas"]), float(fbr["price"])))
            fb_scored.sort(reverse=True)
            for rank_fb, (mg, _, _, fpid, fnm, fos, fprice) in enumerate(fb_scored[:3], start=1):
                # Recompute Shapley walk-away for fallback
                sh_fb, fair_fb = compute_shapley(others + [fpid])
                ladder_rows.append({
                    "plan": plan_name, "slot": s_i + 1, "role": role_here,
                    "first_choice": str(pr["player"]), "fallback_rank": rank_fb,
                    "fallback_player": fnm, "overseas": fos,
                    "marginal_gain_with_rest_fixed": round(mg, 4),
                    "realistic_price_cr": round(fprice, 2),
                    "walk_away_cr": float(fair_fb[-1]),
                })

    df_b6 = pd.DataFrame(best_six_rows)
    df_lad = pd.DataFrame(ladder_rows)
    df_b6.to_csv(V4 / "v4_2_best_six_realistic.csv", index=False)
    df_lad.to_csv(V4 / "v4_2_slot_ladders_realistic.csv", index=False)

    print("\n================ v4.2 REALISTIC-PRICING SUMMARY ================")
    for p, d in summary_plans.items():
        print(f"Plan {p}: {d['rec_mode']} | RL={d['sc_rl']} vs Free={d['sc_free']} (PoRR={d['price_of_rule']}) | Cost=₹{d['cost']} Cr | OS={d['os_buys']}/3 | SeedMatch={d['seed_pass']}")
        print(f"   U-24 Slot-6 Swap: {d['u24_swap_out']} -> {d['u24_swap_in']} (Mech +{d['u24_mech']:.2f} r/100b) | Score={d['sc_u24']} (delta {d['u24_delta']:+.4f}) | Cost=₹{d['cost_u24']} Cr")
    print("\n--- v4.2 Best Six (Realistic 10-Team Clearing Prices) ---")
    print(df_b6[["plan", "slot", "player", "overseas", "fair_price_cr", "realistic_price_cr", "v4_naive_price_cr", "price_source"]].to_string(index=False))

    # 4. Append 'v4.2 Realistic Plan' tab to 09_RR_IPL2027_auction_plan_v4_updated.xlsx
    wb_path = OUT_DIR / "09_RR_IPL2027_auction_plan_v4_updated.xlsx"
    wb = openpyxl.load_workbook(wb_path)
    if "v4.2 Realistic Plan" in wb.sheetnames:
        del wb["v4.2 Realistic Plan"]
    ws = wb.create_sheet(title="v4.2 Realistic Plan")
    ws.views.sheetView[0].showGridLines = True
    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr.fitToPage = True

    NAVY, SUB, ALT, GRN, BDR = "1B2A4A", "E8EDF5", "F4F6FA", "E8F5E9", "D9DFE8"
    thin = Border(left=Side(style="thin", color=BDR), right=Side(style="thin", color=BDR), top=Side(style="thin", color=BDR), bottom=Side(style="thin", color=BDR))
    h_fill = PatternFill(start_color=NAVY, end_color=NAVY, fill_type="solid")
    s_fill = PatternFill(start_color=SUB, end_color=SUB, fill_type="solid")
    a_fill = PatternFill(start_color=ALT, end_color=ALT, fill_type="solid")
    g_fill = PatternFill(start_color=GRN, end_color=GRN, fill_type="solid")

    ws.merge_cells("A1:K1")
    ws["A1"] = "Rajasthan Royals — v4.2 Realistic-Pricing Auction Plan (10-Team Second-Price Clearing + U-24 Bench)"
    ws["A1"].font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    ws["A1"].fill = h_fill
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    ws.merge_cells("A2:K2")
    ws["A2"] = (
        "Fixes naive v4 base-band artifacts (Rana ₹0.50->₹9.25 Cr, Boult ₹2.00->₹10.00 Cr, Hasaranga ₹2.00->₹13.75 Cr) "
        "using 10-team rival clearing prices (05_second_price_surplus_table.csv) under ₹27.05 Cr purse & <=3 OS rule"
    )
    ws["A2"].font = Font(name="Calibri", size=9.5, italic=True, color=NAVY)
    ws["A2"].fill = s_fill
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20

    def write_plan_block(start_row, plan_key, title_txt):
        sub_b6 = df_b6[df_b6["plan"] == plan_key].reset_index(drop=True)
        ws.merge_cells(f"A{start_row}:K{start_row}")
        ws[f"A{start_row}"] = title_txt
        ws[f"A{start_row}"].font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        ws[f"A{start_row}"].fill = h_fill
        ws[f"A{start_row}"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
        ws.row_dimensions[start_row].height = 22

        hr = start_row + 1
        hdrs = ["Slot", "Role", "First Choice", "OS", "Shapley Share", "Fair Price (₹ Cr)", "Realistic Price (₹ Cr)", "v4 Naive Price (₹ Cr)", "Price Source", "Top Fallback 1", "Top Fallback 2"]
        for ci, h in enumerate(hdrs, start=1):
            c = ws.cell(row=hr, column=ci, value=h)
            c.font = Font(name="Calibri", size=10, bold=True, color=NAVY)
            c.fill = s_fill
            c.border = thin
            c.alignment = Alignment(horizontal="center" if ci in (1, 4) else ("left" if ci in (2, 3, 9, 10, 11) else "right"), vertical="center", wrap_text=True)
        ws.row_dimensions[hr].height = 24

        r0 = hr + 1
        for i, row in sub_b6.iterrows():
            rn = r0 + i
            fbs = df_lad[(df_lad["plan"] == plan_key) & (df_lad["slot"] == row["slot"])].sort_values("fallback_rank")
            fb1 = f"{fbs.iloc[0]['fallback_player']} (₹{fbs.iloc[0]['realistic_price_cr']:.2f} Cr)" if len(fbs) >= 1 else "—"
            fb2 = f"{fbs.iloc[1]['fallback_player']} (₹{fbs.iloc[1]['realistic_price_cr']:.2f} Cr)" if len(fbs) >= 2 else "—"
            vals = [
                int(row["slot"]), row["player_role"], row["player"], "OS" if row["overseas"] else "IND",
                float(row["shapley_share"]), float(row["fair_price_cr"]), float(row["realistic_price_cr"]),
                float(row["v4_naive_price_cr"]), row["price_source"], fb1, fb2
            ]
            for ci, v in enumerate(vals, start=1):
                c = ws.cell(row=rn, column=ci, value=v)
                c.font = Font(name="Calibri", size=10, bold=(ci == 3))
                c.border = thin
                if i % 2 == 1:
                    c.fill = a_fill
                c.alignment = Alignment(horizontal="center" if ci in (1, 4) else ("left" if ci in (2, 3, 9, 10, 11) else "right"), vertical="center")
                if ci == 5:
                    c.number_format = "0.000"
                elif ci in (6, 7, 8):
                    c.number_format = "0.00"
            ws.row_dimensions[rn].height = 19

        tr = r0 + len(sub_b6)
        ws.cell(row=tr, column=1, value="TOTAL").font = Font(name="Calibri", size=10, bold=True)
        ws.cell(row=tr, column=3, value=f"Score: {summary_plans[plan_key]['rec_sc']:.3f} (PoRR: {summary_plans[plan_key]['price_of_rule']:.3f})").font = Font(name="Calibri", size=10, bold=True)
        ws.cell(row=tr, column=4, value=f'=COUNTIF(D{r0}:D{tr-1},"OS")&"/3 OS"').font = Font(name="Calibri", size=10, bold=True)
        ws.cell(row=tr, column=5, value=f"=SUM(E{r0}:E{tr-1})").number_format = "0.000"
        ws.cell(row=tr, column=6, value=f"=SUM(F{r0}:F{tr-1})").number_format = "0.00"
        ws.cell(row=tr, column=7, value=f"=SUM(G{r0}:G{tr-1})").number_format = "0.00"
        ws.cell(row=tr, column=8, value=f"=SUM(H{r0}:H{tr-1})").number_format = "0.00"
        for ci in range(1, 12):
            c = ws.cell(row=tr, column=ci)
            c.font = Font(name="Calibri", size=10, bold=True, color=NAVY)
            c.fill = g_fill
            c.border = thin
            if ci in (5, 6, 7, 8):
                c.alignment = Alignment(horizontal="right", vertical="center")
            elif ci in (1, 4):
                c.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[tr].height = 21
        return tr

    tr_a = write_plan_block(4, "A", f"PLAN A (Win Pathirana at ₹20.25 Cr) — {summary_plans['A']['rec_mode']} | Best-12 Score: {summary_plans['A']['rec_sc']:.3f} | Purse Used: ₹{summary_plans['A']['cost']:.2f} / 27.05 Cr")
    tr_b = write_plan_block(tr_a + 3, "B", f"PLAN B (Miss Pathirana) — {summary_plans['B']['rec_mode']} | Best-12 Score: {summary_plans['B']['rec_sc']:.3f} | Purse Used: ₹{summary_plans['B']['cost']:.2f} / 27.05 Cr")

    # U-24 Bench Strategy Summary Block (2 blank rows below Plan B)
    ur0 = tr_b + 3
    ws.merge_cells(f"A{ur0}:K{ur0}")
    ws[f"A{ur0}"] = "U-24 Pure-Mechanics Bench Strategy — Swapping Lowest-Impact Bench Slot for #1 U-24 Indian Upside Pick (₹0.30 Cr)"
    ws[f"A{ur0}"].font = Font(name="Calibri", size=10.5, bold=True, color="FFFFFF")
    ws[f"A{ur0}"].fill = h_fill
    ws[f"A{ur0}"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[ur0].height = 22

    uhdr = ["Plan", "Replaced Bench Pick", "U-24 Upside Addition", "Mech Prior", "Score Before", "Score After U-24", "Best-12 Delta", "Cost After (₹ Cr)"]
    for ci, h in enumerate(uhdr, start=1):
        c = ws.cell(row=ur0 + 1, column=ci, value=h)
        c.font = Font(name="Calibri", size=9.5, bold=True, color=NAVY)
        c.fill = s_fill
        c.border = thin
        c.alignment = Alignment(horizontal="center" if ci == 1 else ("left" if ci in (2, 3) else "right"), vertical="center")
    for idx_p, pk in enumerate(["A", "B"]):
        rn = ur0 + 2 + idx_p
        d = summary_plans[pk]
        vals = [f"Plan {pk}", d["u24_swap_out"], d["u24_swap_in"], d["u24_mech"], d["rec_sc"], d["sc_u24"], f"=F{rn}-E{rn}", d["cost_u24"]]
        for ci, v in enumerate(vals, start=1):
            c = ws.cell(row=rn, column=ci, value=v)
            c.font = Font(name="Calibri", size=10, bold=(ci == 3))
            c.border = thin
            c.alignment = Alignment(horizontal="center" if ci == 1 else ("left" if ci in (2, 3) else "right"), vertical="center")
            if ci in (4, 8):
                c.number_format = "0.00"
            elif ci in (5, 6):
                c.number_format = "0.000"
            elif ci == 7:
                c.number_format = "+0.000;-0.000;0.000"
        ws.row_dimensions[rn].height = 19

    # Embedded Bar Chart below U-24 block comparing Plan A Fair Price vs Realistic Clearing Price
    ch_row = ur0 + 6
    chart = BarChart()
    chart.type = "col"
    chart.style = 10
    chart.title = "Plan A: Shapley Fair Price vs. Realistic 10-Team Clearing Price (₹ Cr)"
    chart.y_axis.title = "₹ Crore"
    chart.width = 22
    chart.height = 10
    data_ref = Reference(ws, min_col=6, max_col=7, min_row=5, max_row=11)
    cats_ref = Reference(ws, min_col=3, min_row=6, max_row=11)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    ws.add_chart(chart, f"A{ch_row}")

    widths = {1: 9, 2: 44, 3: 22, 4: 12, 5: 13, 6: 15, 7: 16, 8: 15, 9: 18, 10: 26, 11: 26}
    for ci, w in widths.items():
        ws.column_dimensions[get_column_letter(ci)].width = w
    ws.freeze_panes = "A6"

    wb.save(wb_path)
    print(f"Saved updated 20-sheet workbook: {wb_path}")

    # 5. Recalculate + Validate + Render PNG preview
    recalc_dir = INT_DIR / "recalc_v42"
    recalc_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
        subprocess.run([
            "libreoffice", f"-env:UserInstallation=file://{lo_profile}",
            "--headless", "--nologo", "--nolockcheck", "--norestore", "--calc",
            "--convert-to", "xlsx", "--outdir", str(recalc_dir), str(wb_path),
        ], env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"}, timeout=60, check=True)
    shutil.move(recalc_dir / wb_path.name, wb_path)
    shutil.rmtree(recalc_dir, ignore_errors=True)

    subprocess.run(["python3", "skills/excel-processing/scripts/validate_excel.py", str(wb_path)], check=True)

    with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
        subprocess.run([
            "libreoffice", f"-env:UserInstallation=file://{lo_profile}",
            "--headless", "--nologo", "--nolockcheck", "--norestore", "--calc",
            "--convert-to", "pdf", "--outdir", str(INT_DIR), str(wb_path),
        ], env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"}, timeout=60, check=True)

    pdf_path = INT_DIR / f"{wb_path.stem}.pdf"
    doc = pdfium.PdfDocument(str(pdf_path))
    last_p = len(doc) - 1
    bmp = doc[last_p].render(scale=2.0)
    img_path = (INT_DIR / f"v4_2_realistic_plan_page_{last_p+1}.png").resolve()
    bmp.to_pil().save(str(img_path))
    print(f"Rendered preview: {img_path}")
    doc.close()

    # 6. Append v4.2 section to 00_READ_FIRST_RR_v4_handoff.md
    readme_p = V4 / "00_READ_FIRST_RR_v4_handoff.md"
    txt = readme_p.read_text()
    marker = "## v4.2 Realistic-Pricing & U-24 Pure-Mechanics Extension"
    if marker in txt:
        txt = txt[:txt.index(marker)].rstrip() + "\n"
    pA, pB = summary_plans["A"], summary_plans["B"]
    add_md = f"""

{marker}

- **Realistic 10-Team Clearing Prices:** Replaced naive v4 base-band expected prices (`Nitish Rana ₹0.50 -> ₹9.25 Cr`, `Trent Boult ₹2.00 -> ₹10.00 Cr`, `Wanindu Hasaranga ₹2.00 -> ₹13.75 Cr`, `Matheesha Pathirana ₹18.00 -> ₹20.25 Cr`) with BCCI-snapped 10-team Second-Price clearing prices from `05_second_price_surplus_table.csv`.
- **Plan A (Win Pathirana at ₹20.25 Cr):** {pA['rec_mode']} score **`{pA['sc_rl']:.3f}`** (Price of Role Rule `{pA['price_of_rule']:.3f}`), realistic cost **`₹{pA['cost']:.2f} Cr`** (`{pA['os_buys']}/3` OS, 2-seed verified: `{pA['seed_pass']}`).
- **Plan B (Miss Pathirana):** {pB['rec_mode']} score **`{pB['sc_rl']:.3f}`** (Price of Role Rule `{pB['price_of_rule']:.3f}`), realistic cost **`₹{pB['cost']:.2f} Cr`** (`{pB['os_buys']}/3` OS, 2-seed verified: `{pB['seed_pass']}`).
- **Pure-Mechanics U-24 Bench Upgrade:** Validated strictly out-of-sample on IPL 2026 (`test_trait_prior_backtest.py`, excluding `XI Trust %` & `Top-Tier %`): Batting RMSE `+0.80%` (Young `<=25`: `+2.15%`, Spearman `0.292 -> 0.383`); Bowling RMSE `+0.53%` (Young `<=25`: `+4.03%`). Swapping the lowest-Shapley bench slot for `{pA['u24_swap_in']}` (`+{pA['u24_mech']:.2f}` r/100b pure-mechanics prior, `₹0.30 Cr`) changes Plan A score by only `{pA['u24_delta']:+.4f}` pts (`{pA['sc_u24']:.3f}`, cost `₹{pA['cost_u24']:.2f} Cr`).
- **New Outputs:** `v4_2_best_six_realistic.csv`, `v4_2_slot_ladders_realistic.csv`, `u24_young_talent_scouting.csv`, and new workbook tabs `U-24 Scouting` and `v4.2 Realistic Plan` in `09_RR_IPL2027_auction_plan_v4_updated.xlsx` (0 errors).
"""
    readme_p.write_text(txt + add_md)

    # 7. Package single clean final submission ZIP
    zip_path = OUT_DIR / "RR_IPL2027_Final_v4_2_Submission.zip"
    files_to_zip = [
        (wb_path, "workbooks/09_RR_IPL2027_auction_plan_v4_updated.xlsx"),
        (OUT_DIR / "RR_IPL2027_Auction_Dynamics_and_Decision_Tree.xlsx", "workbooks/RR_IPL2027_Auction_Dynamics_and_Decision_Tree.xlsx"),
        (readme_p, "00_READ_FIRST_RR_v4_handoff.md"),
        (V4 / "cluster_audit.csv", "data/cluster_audit.csv"),
        (V4 / "role_skill_supply.csv", "data/role_skill_supply.csv"),
        (V4 / "rr_role_gaps.csv", "data/rr_role_gaps.csv"),
        (V4 / "slot_roles.csv", "data/slot_roles.csv"),
        (V4 / "best_six_role_locked.csv", "data/v4_1_best_six_role_locked.csv"),
        (V4 / "slot_ladders.csv", "data/v4_1_slot_ladders.csv"),
        (V4 / "v4_2_best_six_realistic.csv", "data/v4_2_best_six_realistic.csv"),
        (V4 / "v4_2_slot_ladders_realistic.csv", "data/v4_2_slot_ladders_realistic.csv"),
        (V4 / "u24_young_talent_scouting.csv", "data/u24_young_talent_scouting.csv"),
        (CP1 / "auction_dynamics/00_ipl_2026_rr_autopsy.csv", "data/00_ipl_2026_rr_autopsy.csv"),
        (CP1 / "auction_dynamics/01_ten_team_gap_matrix.csv", "data/01_ten_team_gap_matrix.csv"),
        (CP1 / "auction_dynamics/05_second_price_surplus_table.csv", "data/05_second_price_surplus_table.csv"),
        (CP1 / "auction_dynamics/06_dynamic_decision_tree.csv", "data/06_dynamic_decision_tree.csv"),
        (CP1 / "auction_dynamics/09_rr_vs_all10_teams_benchmark.csv", "data/09_rr_vs_all10_teams_benchmark.csv"),
        (CP1 / "scripts/rr_role_cluster_pipeline_p1.py", "scripts/rr_role_cluster_pipeline_p1.py"),
        (CP1 / "scripts/rr_role_cluster_pipeline_p2.py", "scripts/rr_role_cluster_pipeline_p2.py"),
        (CP1 / "scripts/test_trait_prior_backtest.py", "scripts/test_trait_prior_backtest.py"),
        (CP1 / "scripts/build_u24_trait_prior_module.py", "scripts/build_u24_trait_prior_module.py"),
        (CP1 / "scripts/rr_v4_2_realistic_polish.py", "scripts/rr_v4_2_realistic_polish.py"),
    ]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in files_to_zip:
            if src.exists():
                zf.write(src, arc)
    print(f"Created final submission ZIP: {zip_path} ({zip_path.stat().st_size/1024:.1f} KB, {len(files_to_zip)} files)")

if __name__ == "__main__":
    main()
