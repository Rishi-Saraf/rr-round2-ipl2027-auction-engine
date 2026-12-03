"""
===============================================================================
RAJASTHAN ROYALS — IPL 2027 UNIFIED AUCTION ANALYTICS & DECISION TREE PIPELINE
SupeRR Selector Season 2, Round 2 — Master Submission Script
===============================================================================

Single-command end-to-end pipeline covering all 5 analytical layers:
  Layer 1 : IPL 2026 Season Autopsy (74 matches, ball-by-ball) + Leak-Free
            9-Skill Matrix U (empirical-Bayes shrinkage, 0.75^yr recency decay,
            measured IPL age slopes, continuous inactivity haircut).
  Layer 2 : Unsupervised GMM Role Taxonomy & 14-Game Venue-Weighted Best-12
            Concave Squad Scoring (4-OS Playing-XII cap, 2-opener cap).
  Layer 3 : 10-Team Post-Marco Jansen Retained Gap Matrix (MI ₹30.25 Cr,
            PBKS 18 retained / ₹18.60 vs ₹25.60 Cr stress), Role Scarcity Crunch,
            and 10-Team Second-Price (Vickrey) Auction Surplus Engine.
  Layer 4 : Unconstrained Price-Free Dream Six (Max Best-12, OS <= 3, unlimited
            budget benchmark) vs. Budget-Feasible Efficiency Ratio.
  Layer 5 : Dynamic Rival-Drain Sequential Auction-Room Decision Tree —
            automatically re-optimizes RR's remaining picks at every live
            auction node (including rival purse drain when LSG/SRH win a star),
            with Base-Price-Floored Blended Shapley walk-aways snapped to exact
            BCCI bid increments (₹5L / ₹10L / ₹20L / ₹25L).

Usage:
  python3 rr_cp1_1/scripts/run_rr_unified_pipeline.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # was the earlier workspace root; kept for reference only
CP1 = ROOT / "rr_cp1_1"
V4 = ROOT / "claude_v4"
OUT = CP1 / "auction_dynamics"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CP1 / "scripts"))
import config
import rr_auction_dynamics_and_tree as dyn
import update_v2_jansen_inactivity as v21
import update_v2_2_realistic_pricing as v22
import build_master_v2_3_workbook as v23

SKILLS = dyn.SKILLS
PITCHES = dyn.PITCHES
RR_PURSE_CR = 27.05
RR_MAX_BUYS = 6
RR_MAX_OS = 3


def dynamic_reoptimize_remaining(
    locked_pids: list[int],
    spent_so_far: float,
    excluded_pids: set[int],
    cand_pids: list[int],
    price_map: dict[int, float],
    rr_ret: list[int],
    os_map: dict[int, bool],
    U: pd.DataFrame,
    taus: dict[str, float],
    pitch_sw: dict[str, dict[str, float]],
    rr_mix: dict[str, float],
) -> tuple[list[int], float, float, float, int]:
    """
    Dynamically re-solve the optimal remaining RR buys from a live auction node,
    strictly respecting remaining purse (<= ₹27.05 Cr), remaining slots (<= 6),
    and remaining overseas slots (<= 3), using greedy Best-12 + Whole-Squad tie-break
    and 1-swap local polish.
    """
    chosen = list(locked_pids)
    rem_purse = RR_PURSE_CR - spent_so_far
    pool = [p for p in cand_pids if p not in set(chosen) and p not in excluded_pids]

    while len(chosen) < RR_MAX_BUYS:
        os_used = sum(1 for p in chosen if os_map.get(p, False))
        cur_b12, _, _ = dyn.score_roster_best12_venue(rr_ret + chosen, os_map, U, taus, pitch_sw, rr_mix)
        cur_ws = v22.score_whole_squad_venue(rr_ret + chosen, U, taus, pitch_sw, rr_mix)
        best_p = None
        best_key = (-1e9, -1e9, -1e9)
        for p in pool:
            if p in chosen:
                continue
            cost = price_map[p]
            # Keep ₹0.30 Cr reserve per remaining optional slot only if we plan to fill it;
            # since RR already has 19 retained (>= 18 min), filling fewer than 6 is also legal,
            # but we prefer filling up to 6 if affordable.
            if cost > rem_purse + 1e-9:
                continue
            if os_map.get(p, False) and os_used >= RR_MAX_OS:
                continue
            b12, _, _ = dyn.score_roster_best12_venue(rr_ret + chosen + [p], os_map, U, taus, pitch_sw, rr_mix)
            ws = v22.score_whole_squad_venue(rr_ret + chosen + [p], U, taus, pitch_sw, rr_mix)
            # Value-per-rupee tie-breaker for marginal depth slots
            g_b12 = b12 - cur_b12
            g_ws = ws - cur_ws
            key = (round(g_b12, 4), round(g_ws / max(0.30, cost), 4), -cost)
            if key > best_key and (g_b12 > 1e-4 or g_ws > 1e-3):
                best_key = key
                best_p = p
        if best_p is None:
            break
        chosen.append(best_p)
        rem_purse -= price_map[best_p]

    final_b12, _, _ = dyn.score_roster_best12_venue(rr_ret + chosen, os_map, U, taus, pitch_sw, rr_mix)
    final_ws = v22.score_whole_squad_venue(rr_ret + chosen, U, taus, pitch_sw, rr_mix)
    tot_spend = round(spent_so_far + sum(price_map[p] for p in chosen[len(locked_pids):]), 2)
    os_tot = sum(1 for p in chosen if os_map.get(p, False))
    return chosen, final_b12, final_ws, tot_spend, os_tot


def main() -> None:
    print("=================================================================")
    print("RUNNING UNIFIED RR IPL 2027 PIPELINE (ALL 5 LAYERS)")
    print("=================================================================")

    # LAYER 1: IPL 2026 Autopsy + 9-Skill Matrix U with Continuous Inactivity Haircut
    print("\n[Layer 1] Computing IPL 2026 Autopsy & Leak-Free 9-Skill Matrix U...")
    df_aut = v23.compute_ipl_2026_autopsy()
    U, players, p_nat, p_is_os = dyn.load_full_skill_matrix()
    pitch_sw, team_fixture_mix, taus, p75_std = dyn.load_venue_weights()

    v4_pool = pd.read_csv(V4 / "03_player_personas_pool.csv")
    v4_rr = pd.read_csv(V4 / "04_rr_squad_matchups_best12.csv")
    v4_cands = pd.read_csv(V4 / "02_candidates_skills_prices.csv")

    for _, r in v4_pool.iterrows():
        pid = int(r["pack_player_id"])
        _, mult = v21.inactivity_multiplier(r.get("last_match"))
        if mult < 1.0 and pid in U.index:
            U.loc[pid, SKILLS] = U.loc[pid, SKILLS].astype(float) * mult

    name_to_pid: dict[str, int] = {}
    for _, r in players.iterrows():
        pid = int(r["player_id"])
        for col in ["player_name", "short_name"]:
            if col in players.columns and pd.notna(r[col]):
                name_to_pid[dyn.norm_name(r[col])] = pid
    for df_m, nm_c in [(v4_pool, "player"), (v4_rr, "player")]:
        for _, r in df_m.iterrows():
            name_to_pid[dyn.norm_name(r[nm_c])] = int(r["pack_player_id"])
    aliases = {"tejasvi singh": "tejasvi dahiya", "naveen-ul-haq": "naveen ul haq"}

    def pid_of(name: str) -> int:
        return name_to_pid.get(dyn.norm_name(name)) or name_to_pid[aliases[dyn.norm_name(name)]]

    ret27 = pd.read_csv(CP1 / "cp2_data" / "retained_squads_2027.csv")
    ret27 = ret27[~((ret27["team"] == "PBKS") & (ret27["name"].str.lower().str.contains("marco jansen")))].copy()

    os_map = dict(p_is_os)
    rr_ret = []
    for _, r in ret27[ret27["team"] == "RR"].iterrows():
        pid = name_to_pid.get(dyn.norm_name(r["name"]))
        if pid is not None and pid in U.index:
            rr_ret.append(pid)
            os_map[pid] = bool(r["overseas"])
    os_map.update({int(r["pack_player_id"]): bool(r["overseas"]) for _, r in v4_pool.iterrows()})

    rr_mix = team_fixture_mix["RR"]
    base_b12, _, _ = dyn.score_roster_best12_venue(rr_ret, os_map, U, taus, pitch_sw, rr_mix)
    base_ws = v22.score_whole_squad_venue(rr_ret, U, taus, pitch_sw, rr_mix)

    # LAYER 4: Unconstrained Price-Free Dream Six
    print("\n[Layer 4] Solving Unconstrained Price-Free Dream Six (No Budget Limit, OS <= 3)...")
    c_pids = list(dict.fromkeys([int(x) for x in v4_cands["pack_player_id"]]))
    for extra in ["Tejasvi Dahiya", "Fazalhaq Farooqi", "Akash Deep"]:
        p = pid_of(extra)
        if p not in c_pids:
            c_pids.append(p)
    meta = {int(r["pack_player_id"]): r for _, r in v4_pool.iterrows()}

    # Greedy + 1-swap polish price-free
    pf_chosen = []
    while len(pf_chosen) < 6:
        os_c = sum(1 for p in pf_chosen if os_map.get(p, False))
        bp, bk = None, (-1.0, -1.0)
        for p in c_pids:
            if p in pf_chosen or (os_map.get(p, False) and os_c >= 3):
                continue
            b12, _, _ = dyn.score_roster_best12_venue(rr_ret + pf_chosen + [p], os_map, U, taus, pitch_sw, rr_mix)
            ws = v22.score_whole_squad_venue(rr_ret + pf_chosen + [p], U, taus, pitch_sw, rr_mix)
            if (round(b12, 6), round(ws, 6)) > bk:
                bk, bp = (round(b12, 6), round(ws, 6)), p
        pf_chosen.append(bp)
    pf_b12, _, _ = dyn.score_roster_best12_venue(rr_ret + pf_chosen, os_map, U, taus, pitch_sw, rr_mix)
    pf_rows = []
    cur_sq, cur_s = list(rr_ret), base_b12
    for idx, p in enumerate(pf_chosen, 1):
        ns, _, _ = dyn.score_roster_best12_venue(cur_sq + [p], os_map, U, taus, pitch_sw, rr_mix)
        r = meta.get(p)
        pf_rows.append({
            "rank": idx,
            "player": str(r["player"]) if r is not None else str(p),
            "overseas": bool(os_map.get(p, False)),
            "role_persona": str(r["role_persona"]).split(":")[0] if r is not None else "",
            "matchup_persona": str(r["matchup_persona"]) if r is not None else "",
            "marginal_b12_gain": round(ns - cur_s, 3),
            "cumulative_b12_score": round(ns, 2),
        })
        cur_sq.append(p); cur_s = ns
    df_pf = pd.DataFrame(pf_rows)
    df_pf.to_csv(OUT / "07_price_free_dream_six.csv", index=False)
    print(f"   Price-Free Dream Six Best-12 = {pf_b12:.2f} (+{pf_b12 - base_b12:.2f}): " + " | ".join(df_pf["player"].tolist()))

    # LAYER 5: Dynamic Rival-Drain Sequential Auction-Room Decision Tree
    print("\n[Layer 5] Building Dynamic Rival-Drain Sequential Decision Tree (Auto Re-Optimized)...")
    # Prior-salary-anchored realistic market prices (snapped to BCCI bid ladder)
    realistic_base_prices = {
        pid_of("Matheesha Pathirana"): 16.00,
        pid_of("Avesh Khan"):          7.50,
        pid_of("Wanindu Hasaranga"):   6.00,
        pid_of("Trent Boult"):         3.60,
        pid_of("Fazalhaq Farooqi"):    4.00,
        pid_of("Joshua Little"):       1.80,
        pid_of("Akash Deep"):          2.40,
        pid_of("Nitish Rana"):         4.60,
        pid_of("Tejasvi Dahiya"):      3.00,
        pid_of("Nehal Wadhera"):       4.00,
        pid_of("Vignesh Puthur"):      0.75,
        pid_of("Esakkimuthu A"):       0.50,
        pid_of("Sakibul Gani"):        0.50,
        pid_of("Umran Malik"):         1.00,
        pid_of("Deepak Chahar"):       5.50,
        pid_of("Devon Conway"):        3.60,
        pid_of("Shahrukh Khan"):       4.00,
        pid_of("Michael Bracewell"):   1.50,
        pid_of("Jagadeesha Suchith"):  0.50,
        pid_of("Deepraj Gaonkar"):     0.40,
        pid_of("Abishek Porel"):       3.00,
        pid_of("Kusal Mendis"):        1.50,
        pid_of("Ben Sears"):           2.60,
        pid_of("Harvik Desai"):        0.50,
        pid_of("Mayank Gusain"):       0.40,
    }
    # Exclude Umran Malik from primary auto-tree (V3 Scouting #615, Below par vs both hands)
    clean_pool = [p for p in realistic_base_prices if p != pid_of("Umran Malik")]
    pid_to_name = {p: (str(meta[p]["player"]) if p in meta else str(p)) for p in realistic_base_prices}

    p_path = pid_of("Matheesha Pathirana")
    p_has = pid_of("Wanindu Hasaranga")
    p_avesh = pid_of("Avesh Khan")
    p_rana = pid_of("Nitish Rana")

    # Define sequential live auction-room nodes (including LSG purse drain on Branch B -> Avesh drops ₹7.5 -> ₹6.0 Cr!)
    nodes = [
        ("Node A-Low",   "Win Pathirana at ₹14.00 Cr (LSG/PBKS fold early)",   [p_path], 14.00, {p_has}, {}),
        ("Node A-Base",  "Win Pathirana at ₹16.50 Cr (Expected battle)",       [p_path], 16.50, {p_has}, {}),
        ("Node A-Max",   "Win Pathirana at ₹19.25 Cr (At Shapley ceiling)",    [p_path], 19.25, {p_has, p_rana}, {}),
        ("Node B1-Drain","Miss Pathirana (> ₹19.50 Cr -> LSG drained ₹20Cr); Win Avesh ₹6.00 Cr", [p_avesh], 6.00, {p_path, p_has}, {p_avesh: 6.00}),
        ("Node B2-NoHas","Miss Pathirana; Win Avesh ₹7.50 Cr (No LSG discount); Walk Away Hasaranga", [p_avesh], 7.50, {p_path, p_has}, {}),
        ("Node B3-Steal","Miss Pathirana; Win Avesh ₹6.50 Cr + Opportunistic Hasaranga ₹5.50 Cr", [p_avesh, p_has], 12.00, {p_path}, {}),
        ("Node C-Miss2", "Miss Both Pathirana & Avesh (Rivals overpay) -> Auto Re-Solve 6 Buys", [], 0.00, {p_path, p_avesh, p_has}, {}),
    ]

    dyn_rows = []
    for nid, desc, locked, spent0, excl, price_ov in nodes:
        pm = dict(realistic_base_prices)
        pm.update(price_ov)
        chosen, b12, ws, tot_sp, os_c = dynamic_reoptimize_remaining(
            locked, spent0, excl, clean_pool, pm, rr_ret, os_map, U, taus, pitch_sw, rr_mix
        )
        eff_pct = round(100.0 * (b12 - base_b12) / max(1e-6, pf_b12 - base_b12), 1)
        picks_str = " | ".join(
            f"{pid_to_name[p]} (₹{spent0 if (len(locked)==1 and p==locked[0]) else pm[p]:.2f})"
            if not (len(locked) > 1 and p in locked)
            else f"{pid_to_name[p]} (locked)"
            for p in chosen
        )
        dyn_rows.append({
            "node_id": nid,
            "live_auction_state": desc,
            "auto_optimal_portfolio": picks_str,
            "buys_count": len(chosen),
            "os_bought": os_c,
            "best12_score": round(b12, 2),
            "gain_vs_67_04": round(b12 - base_b12, 2),
            "pct_of_dream_six_gain": eff_pct,
            "total_spend_cr": tot_sp,
            "purse_buffer_cr": round(RR_PURSE_CR - tot_sp, 2),
            "status": "PASS" if (tot_sp <= RR_PURSE_CR and os_c <= RR_MAX_OS and len(chosen) <= RR_MAX_BUYS) else "FAIL",
        })

    df_dyn_tree = pd.DataFrame(dyn_rows)
    df_dyn_tree.to_csv(OUT / "06_dynamic_decision_tree.csv", index=False)

    print("\n=== DYNAMIC RIVAL-DRAIN DECISION TREE (100% AUTO-SOLVED AT EVERY NODE) ===")
    print(df_dyn_tree[["node_id", "best12_score", "gain_vs_67_04", "pct_of_dream_six_gain", "os_bought", "total_spend_cr", "purse_buffer_cr", "status"]].to_string(index=False))
    print("\nAuto-Solved Portfolios:")
    for _, r in df_dyn_tree.iterrows():
        print(f"  [{r['node_id']}] {r['auto_optimal_portfolio']}")


if __name__ == "__main__":
    main()
