"""
Layer 3 + Layer 5: 10-Team Auction Dynamics, Role Scarcity, Rival Threat Analysis,
and Quantified Sequential Auction-Room Decision Tree for Rajasthan Royals (IPL 2027).

Uses:
  - Checkpoint 1.1 9-skill risk-adjusted matrix U (rr_nonlinear_submod_v2.py)
  - Claude v4 4-pitch venue & 14-game fixture weights (05_venues_fixture_and_skill_weights.csv)
  - Claude v4 playoff P75 standards & taus (06_rr_gaps.csv)
  - 2027 10-team retained rosters (retained_squads_2027.csv)
  - 2027 10-team purses & open slots (auction_teams_2027.csv, MI updated to verified ₹30.25 Cr)
  - 2027 available pool + activity & persona flags (03_player_personas_pool.csv, auction_players_2027.csv)
"""

from __future__ import annotations

import itertools
import re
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
import rr_nonlinear_submod_v2 as nl

SKILLS = [
    "bowl_death",
    "bat_death",
    "bat_pp",
    "bowl_mid_spin",
    "bat_mid_spin",
    "bowl_pp_pace",
    "bowl_mid_pace",
    "bat_mid_pace",
    "wk_depth",
]

PITCHES = [
    "C0 Flat pace roads",
    "C1 Pace-leaning balanced",
    "C2 Slow, gripping spin",
    "C3 High-scoring spin-heavy",
]


def norm_name(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def load_full_skill_matrix() -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str], dict[int, bool]]:
    """Build the full 9-skill matrix U across all players in the Checkpoint 1.1 data pack."""
    bbb, matches, comps, players, p11 = nl.load_raw_tables()
    cut_2027 = config.AUCTION_CUTOFFS[2027]["cutoff_date"]
    b_27, m_27, p_27, max_d27 = nl.slice_by_cutoff(bbb, matches, p11, cut_2027)
    config.assert_no_leakage(max_d27, 2027, context="auction_dynamics_2027")

    # Load verified WK IDs (include retained RR backup WKs Ferreira 8182 & Pretorius 43798)
    pred_wk_ids = set(config.RR_VERIFIED_BACKUP_WK_IDS)
    p27 = pd.read_csv(CP1 / "cp2_data" / "auction_players_2027.csv")
    ret27 = pd.read_csv(CP1 / "cp2_data" / "retained_squads_2027.csv")

    name_to_pid: dict[str, int] = {}
    for _, r in players.iterrows():
        pid = int(r["player_id"])
        for col in ["player_name", "short_name"]:
            if col in players.columns and pd.notna(r[col]):
                name_to_pid[norm_name(r[col])] = pid

    for df_src, nm_col in [(ret27, "name"), (p27, "name")]:
        for _, r in df_src.iterrows():
            if str(r.get("role", "")).strip().lower() == "wicketkeeper":
                pid = name_to_pid.get(norm_name(r[nm_col]))
                if pid is not None:
                    pred_wk_ids.add(pid)

    U, _, _ = nl.build_risk_adjusted_skill_matrix(b_27, p_27, players, pred_wk_ids, target_season=2027)

    # Override/overlay exact Claude v4 skill rows for RR squad & 22 active candidates where available
    # so RR's baseline and candidate gains match Claude v4's exact scale cleanly
    v4_rr = pd.read_csv(V4 / "04_rr_squad_matchups_best12.csv")
    v4_cands = pd.read_csv(V4 / "02_candidates_skills_prices.csv")
    for df_ov in [v4_rr, v4_cands]:
        for _, r in df_ov.iterrows():
            pid = int(r["pack_player_id"])
            if pid not in U.index:
                U.loc[pid] = 0.0
            for s in SKILLS:
                U.at[pid, s] = float(r[s])

    p_nat = {
        int(r["player_id"]): str(r.get("country", r.get("nationality", "Unknown"))).strip()
        for _, r in players.iterrows()
    }
    p_is_os = {
        pid: (nat.lower() not in {"india", "ind", ""})
        for pid, nat in p_nat.items()
    }
    return U, players, p_nat, p_is_os


def load_venue_weights() -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, float], dict[str, float]]:
    """Load pitch skill weights, each team's 14-game pitch mix, taus, and playoff P75 standards."""
    vdf = pd.read_csv(V4 / "05_venues_fixture_and_skill_weights.csv")
    gdf = pd.read_csv(V4 / "06_rr_gaps.csv")

    taus = {r["skill"]: float(r["tau"]) for _, r in gdf.iterrows()}
    p75_std = {r["skill"]: float(r["playoff_standard_p75"]) for _, r in gdf.iterrows()}

    # Pitch -> skill weights
    pitch_sw: dict[str, dict[str, float]] = {p: {} for p in PITCHES}
    for _, r in vdf.iterrows():
        item = str(r["item"])
        if item.startswith("Skill weight: "):
            sk = item.split("Skill weight: ")[1].split(" ")[0].strip()
            for p in PITCHES:
                pitch_sw[p][sk] = float(r[p])

    # Average away mix
    away_row = vdf[vdf["item"] == "Average away-ground mix"].iloc[0]
    away_mix = {p: float(away_row[p]) for p in PITCHES}

    # Team 14-game fixture weights = 0.5 * home_mix + 0.5 * away_mix
    team_fixture_mix: dict[str, dict[str, float]] = {}
    for _, r in vdf.iterrows():
        item = str(r["item"])
        if item.startswith("Home-ground mix: "):
            tm = item.split("Home-ground mix: ")[1].strip()
            team_fixture_mix[tm] = {
                p: 0.5 * float(r[p]) + 0.5 * away_mix[p] for p in PITCHES
            }
    return pitch_sw, team_fixture_mix, taus, p75_std


def score_roster_best12_venue(
    roster_ids: list[int],
    os_map: dict[int, bool],
    U: pd.DataFrame,
    taus: dict[str, float],
    pitch_sw: dict[str, dict[str, float]],
    fixture_mix: dict[str, float],
) -> tuple[float, dict[str, float], list[int]]:
    """
    Pick Best-12 (max 4 OS) per pitch type and return:
      - 14-game venue-weighted score (0-100)
      - venue-weighted skill capacities
      - Best-12 player IDs on the team's primary pitch
    Uses greedy + 1-swap local search over the 4-OS constraint (exact for small OS rosters).
    """
    uniq_ids = [pid for pid in dict.fromkeys(roster_ids) if pid in U.index]
    ind_ids = [pid for pid in uniq_ids if not os_map.get(pid, False)]
    os_ids = [pid for pid in uniq_ids if os_map.get(pid, False)]

    # Pre-extract skill matrix for this roster
    mat = U.loc[uniq_ids, SKILLS].to_numpy(dtype=np.float64)
    idx_of = {pid: i for i, pid in enumerate(uniq_ids)}
    tau_arr = np.array([taus[s] for s in SKILLS], dtype=np.float64)

    # Top-k decay weights matching Checkpoint 1.1 / Claude v4 (diminishing depth weights)
    # Using exact nl.TOPK_W if available, else standard [1.0, 0.7, 0.45, 0.25]
    topk_w = config.TOPK_CAPS

    def eval_subset(sub_ids: list[int], sw_arr: np.ndarray) -> tuple[float, np.ndarray]:
        if not sub_ids:
            return 0.0, np.zeros(len(SKILLS))
        rows = [idx_of[pid] for pid in sub_ids]
        sub_m = mat[rows]
        caps = np.zeros(len(SKILLS), dtype=np.float64)
        for j, sk in enumerate(SKILLS):
            vals = np.sort(sub_m[:, j])[::-1]
            if isinstance(topk_w, dict) and sk in topk_w:
                w = np.asarray(topk_w[sk], dtype=np.float64)
                k = min(len(vals), len(w))
                caps[j] = float(np.dot(vals[:k], w[:k]))
            else:
                # Fallback: top-4 for bat/bowl, top-2 for wk
                w = np.array([1.0, 0.65, 0.35, 0.15]) if sk != "wk_depth" else np.array([1.0, 0.50])
                k = min(len(vals), len(w))
                caps[j] = float(np.dot(vals[:k], w[:k]))
        sat = 1.0 - np.exp(-caps / tau_arr)
        return float(100.0 * np.dot(sw_arr, sat)), caps

    def best12_for_pitch(sw_arr: np.ndarray) -> tuple[float, np.ndarray, list[int]]:
        # Greedy build up to 12 players respecting max 4 OS
        chosen: list[int] = []
        os_cnt = 0
        rem = list(uniq_ids)
        while len(chosen) < min(12, len(uniq_ids)) and rem:
            best_p = None
            best_sc = -1.0
            for p in rem:
                if os_map.get(p, False) and os_cnt >= 4:
                    continue
                sc, _ = eval_subset(chosen + [p], sw_arr)
                if sc > best_sc:
                    best_sc = sc
                    best_p = p
            if best_p is None:
                break
            chosen.append(best_p)
            if os_map.get(best_p, False):
                os_cnt += 1
            rem.remove(best_p)

        # 1-swap polish
        cur_sc, cur_caps = eval_subset(chosen, sw_arr)
        improved = True
        while improved:
            improved = False
            chosen_set = set(chosen)
            os_cnt = sum(1 for p in chosen if os_map.get(p, False))
            for i_out, p_out in enumerate(list(chosen)):
                out_is_os = os_map.get(p_out, False)
                for p_in in uniq_ids:
                    if p_in in chosen_set:
                        continue
                    in_is_os = os_map.get(p_in, False)
                    if os_cnt - int(out_is_os) + int(in_is_os) > 4:
                        continue
                    cand = chosen[:i_out] + [p_in] + chosen[i_out + 1 :]
                    sc, caps = eval_subset(cand, sw_arr)
                    if sc > cur_sc + 1e-9:
                        chosen, cur_sc, cur_caps = cand, sc, caps
                        improved = True
                        break
                if improved:
                    break
        return cur_sc, cur_caps, chosen

    total_score = 0.0
    weighted_caps = np.zeros(len(SKILLS), dtype=np.float64)
    primary_pitch = max(PITCHES, key=lambda p: fixture_mix[p])
    primary_b12: list[int] = []
    for p in PITCHES:
        sw_arr = np.array([pitch_sw[p][s] for s in SKILLS], dtype=np.float64)
        sc, caps, b12 = best12_for_pitch(sw_arr)
        w = fixture_mix[p]
        total_score += w * sc
        weighted_caps += w * caps
        if p == primary_pitch:
            primary_b12 = b12

    return total_score, {s: float(weighted_caps[i]) for i, s in enumerate(SKILLS)}, primary_b12


def main() -> None:
    print("1. Loading Checkpoint 1.1 full 9-skill matrix U & venue weights...")
    U, players, p_nat, p_is_os = load_full_skill_matrix()
    pitch_sw, team_fixture_mix, taus, p75_std = load_venue_weights()

    # Build comprehensive name -> pack_player_id lookup
    name_to_pid: dict[str, int] = {}
    for _, r in players.iterrows():
        pid = int(r["player_id"])
        for col in ["player_name", "short_name"]:
            if col in players.columns and pd.notna(r[col]):
                name_to_pid[norm_name(r[col])] = pid

    # Also add mappings from v4 files
    v4_pool = pd.read_csv(V4 / "03_player_personas_pool.csv")
    v4_rr = pd.read_csv(V4 / "04_rr_squad_matchups_best12.csv")
    for df_m, nm_c in [(v4_pool, "player"), (v4_rr, "player")]:
        for _, r in df_m.iterrows():
            name_to_pid[norm_name(r[nm_c])] = int(r["pack_player_id"])

    # Manual alias fixes for common spelling differences in retained_squads_2027.csv
    aliases = {
        "vyshak vijay kumar": "vijaykumar vyshak",
        "phil salt": "philip salt",
        "varun chakravarthy": "varun chakaravarthy",
        "rasikh dar": "rasikh salam",
        "suyash sharma": "suyash sharma",
        "digvesh rathi": "digvesh singh",
        "t natarajan": "thangarasu natarajan",
        "kl rahul": "lokesh rahul",
        "ms dhoni": "mahendra singh dhoni",
        "tejasvi singh": "tejasvi dahiya",
    }

    ret27 = pd.read_csv(CP1 / "cp2_data" / "retained_squads_2027.csv")
    teams27 = pd.read_csv(CP1 / "cp2_data" / "auction_teams_2027.csv")
    # Update MI purse to verified 27 Nov 2026 official figure (₹30.25 Cr)
    teams27.loc[teams27["team"] == "MI", "purse_before_cr"] = 30.25

    # Map every retained player to pack_player_id
    team_rosters: dict[str, list[int]] = {}
    os_map: dict[int, bool] = dict(p_is_os)
    matched_ret = 0
    unmatched_ret = []
    for tm, grp in ret27.groupby("team"):
        pids = []
        for _, r in grp.iterrows():
            nm = norm_name(r["name"])
            pid = name_to_pid.get(nm) or name_to_pid.get(aliases.get(nm, ""))
            if pid is None:
                # Substring last-name fallback if unique
                parts = nm.split()
                if len(parts) >= 2:
                    cands = [p for k, p in name_to_pid.items() if parts[-1] in k.split() and parts[0][:3] in k]
                    if len(set(cands)) == 1:
                        pid = cands[0]
            if pid is not None and pid in U.index:
                pids.append(pid)
                os_map[pid] = bool(r["overseas"])
                matched_ret += 1
            else:
                unmatched_ret.append((tm, r["name"]))
        team_rosters[tm] = pids

    print(f"   Matched {matched_ret}/{len(ret27)} retained players to 9-skill matrix U (unmatched: {len(unmatched_ret)}).")

    # =========================================================================
    # MODULE 1: 10-TEAM × 9-SKILL RETAINED GAP MATRIX
    # =========================================================================
    print("2. Computing 10-Team × 9-Skill Retained Gap Matrix...")
    team_rows = []
    team_base_scores: dict[str, float] = {}
    team_caps: dict[str, dict[str, float]] = {}
    team_os_in_b12: dict[str, int] = {}

    for _, tr in teams27.sort_values("purse_before_cr", ascending=False).iterrows():
        tm = str(tr["team"])
        sc, caps, b12 = score_roster_best12_venue(
            team_rosters[tm], os_map, U, taus, pitch_sw, team_fixture_mix[tm]
        )
        team_base_scores[tm] = sc
        team_caps[tm] = caps
        os_b12 = sum(1 for p in b12 if os_map.get(p, False))
        team_os_in_b12[tm] = os_b12

        # Compute gap below playoff P75 and marginal value of +1 unit per skill
        sw_avg = {
            s: sum(team_fixture_mix[tm][p] * pitch_sw[p][s] for p in PITCHES)
            for s in SKILLS
        }
        marg_unit = {
            s: 100.0 * sw_avg[s] * (np.exp(-caps[s] / taus[s]) - np.exp(-(caps[s] + 1.0) / taus[s]))
            for s in SKILLS
        }
        top3 = sorted(SKILLS, key=lambda s: -marg_unit[s])[:3]

        row = {
            "team": tm,
            "purse_cr": round(float(tr["purse_before_cr"]), 2),
            "open_slots": int(tr["slots_before"]),
            "purse_per_slot_cr": round(float(tr["purse_before_cr"]) / max(1, int(tr["slots_before"])), 2),
            "open_os_slots": int(tr["overseas_slots_open"]),
            "os_in_best12_now": os_b12,
            "best12_score_now": round(sc, 2),
            "top_need_1": top3[0],
            "top_need_2": top3[1],
            "top_need_3": top3[2],
        }
        for s in SKILLS:
            row[f"gap_{s}"] = round(max(0.0, p75_std[s] - caps[s]), 2)
        team_rows.append(row)

    df_team_gaps = pd.DataFrame(team_rows)
    df_team_gaps.to_csv(OUT / "01_ten_team_gap_matrix.csv", index=False)

    # =========================================================================
    # MODULE 2: ROLE SUPPLY-VS-DEMAND SCARCITY CRUNCH
    # =========================================================================
    print("3. Computing Role Supply-vs-Demand Scarcity Crunch...")
    active_pool = v4_pool[v4_pool["active"] == True].copy()
    scarcity_rows = []
    for s in SKILLS:
        needy_teams = [
            r["team"] for _, r in df_team_gaps.iterrows() if float(r[f"gap_{s}"]) > 0.25
        ]
        needy_purse = float(
            df_team_gaps[df_team_gaps["team"].isin(needy_teams)]["purse_cr"].sum()
        )
        # Count active pool players with strong skill capacity (>= 1.0 unit; >= 1.5 for WK/PP)
        thresh = 1.5 if s in {"wk_depth", "bat_pp", "bowl_pp_pace"} else 1.0
        pool_pids = [int(x) for x in active_pool["pack_player_id"] if int(x) in U.index]
        supply_total = sum(1 for pid in pool_pids if float(U.at[pid, s]) >= thresh)
        supply_ind = sum(
            1 for pid in pool_pids
            if float(U.at[pid, s]) >= thresh and not os_map.get(pid, False)
        )
        ratio = len(needy_teams) / max(1, supply_total)
        regime = "BIDDING WAR" if ratio >= 1.5 else ("BALANCED" if ratio >= 0.75 else "BUYER'S MARKET")
        scarcity_rows.append({
            "skill": s,
            "teams_below_p75": len(needy_teams),
            "needy_teams": ", ".join(needy_teams),
            "chasing_purse_cr": round(needy_purse, 2),
            "playoff_grade_supply_total": supply_total,
            "playoff_grade_supply_ind": supply_ind,
            "demand_to_supply_ratio": round(ratio, 2),
            "market_regime": regime,
        })
    df_scarcity = pd.DataFrame(scarcity_rows).sort_values("demand_to_supply_ratio", ascending=False)
    df_scarcity.to_csv(OUT / "02_role_scarcity_crunch.csv", index=False)

    # =========================================================================
    # MODULE 3: SECOND-PRICE RIVAL THREAT & RR ARBITRAGE TABLE
    # =========================================================================
    print("4. Computing 9-Rival Structural WTP & Contested-Target Scores...")
    v4_cands = pd.read_csv(V4 / "02_candidates_skills_prices.csv")
    # Augment shortlist with key 2027 active pool players (Tejasvi Dahiya, Fazalhaq Farooqi, Rachin Ravindra, Akash Deep)
    extra_names = ["Tejasvi Dahiya", "Tejasvi Singh", "Fazalhaq Farooqi", "Rachin Ravindra", "Akash Deep", "Naman Tiwari"]
    shortlist_pids = list(dict.fromkeys([int(x) for x in v4_cands["pack_player_id"]]))
    for en in extra_names:
        pid = name_to_pid.get(norm_name(en))
        if pid is not None and pid in U.index and pid not in shortlist_pids:
            # Verify not retained
            if not any(pid in rlist for rlist in team_rosters.values()):
                shortlist_pids.append(pid)

    # Map pool metadata
    pool_meta = {int(r["pack_player_id"]): r for _, r in v4_pool.iterrows()}
    cands_meta = {int(r["pack_player_id"]): r for _, r in v4_cands.iterrows()}
    p27_df = pd.read_csv(CP1 / "cp2_data" / "auction_players_2027.csv")
    p27_by_name = {norm_name(r["name"]): r for _, r in p27_df.iterrows()}

    threat_rows = []
    for pid in shortlist_pids:
        if pid not in U.index:
            continue
        cm = cands_meta.get(pid)
        pm = pool_meta.get(pid)
        pname = str(cm["player"]) if cm is not None else (str(pm["player"]) if pm is not None else str(players.loc[players["player_id"] == pid, "player_name"].iloc[0]))
        is_os = bool(cm["overseas"]) if cm is not None else (bool(pm["overseas"]) if pm is not None else os_map.get(pid, False))
        os_map[pid] = is_os
        base_cr = float(cm["base_price_cr"]) if cm is not None else (float(pm["base_price_cr"]) if pm is not None else float(p27_by_name.get(norm_name(pname), {}).get("base_cr", 0.30)))
        if norm_name(pname) == "nitish rana":
            base_cr = 0.50
        role_p = str(cm["role_persona"]) if cm is not None else (str(pm["role_persona"]) if pm is not None else "Unassigned")
        match_p = str(cm["matchup_persona"]) if cm is not None else (str(pm["matchup_persona"]) if pm is not None else "Unassigned")

        # Compute marginal Best-12 gain for ALL 10 teams
        team_gains: dict[str, float] = {}
        rival_wtps: list[tuple[str, float, float, float]] = []  # (team, gain, purse, wtp_index)
        for _, tr in teams27.iterrows():
            tm = str(tr["team"])
            if is_os and int(tr["overseas_slots_open"]) <= 0:
                team_gains[tm] = 0.0
                continue
            new_sc, _, _ = score_roster_best12_venue(
                team_rosters[tm] + [pid], os_map, U, taus, pitch_sw, team_fixture_mix[tm]
            )
            gain = max(0.0, new_sc - team_base_scores[tm])
            team_gains[tm] = gain
            if tm != "RR" and gain > 0.05:
                pps = float(tr["purse_before_cr"]) / max(1, int(tr["slots_before"]))
                # Structural WTP index = gain * purse_per_slot (normalized)
                rival_wtps.append((tm, gain, float(tr["purse_before_cr"]), gain * pps))

        rr_gain = team_gains["RR"]
        rival_wtps.sort(key=lambda x: -x[3])
        top3_rivals = [f"{t} (+{g:.2f}, ₹{p:.1f}Cr)" for t, g, p, _ in rival_wtps[:3]]
        richest_rivals = sum(1 for t, g, p, _ in rival_wtps if p > 27.05 and g >= 0.40)
        max_rival_wtp = rival_wtps[0][3] if rival_wtps else 0.0
        rr_wtp = rr_gain * (27.05 / 6.0)

        if richest_rivals >= 2 or max_rival_wtp > rr_wtp * 1.4:
            pressure = "HIGH"
        elif richest_rivals == 1 or max_rival_wtp > rr_wtp * 0.7:
            pressure = "MEDIUM"
        else:
            pressure = "LOW"

        arbitrage = "YES (RR Edge)" if (rr_gain >= 0.25 and rr_wtp >= max_rival_wtp) else ("CONTESTED" if rr_gain >= 0.25 else "DEPTH")

        threat_rows.append({
            "player": pname,
            "overseas": is_os,
            "base_cr": round(base_cr, 2),
            "role_persona": role_p.split(":")[0],
            "matchup_persona": match_p,
            "rr_gain_b12": round(rr_gain, 3),
            "top_rival_1": top3_rivals[0] if len(top3_rivals) > 0 else "None",
            "top_rival_2": top3_rivals[1] if len(top3_rivals) > 1 else "None",
            "top_rival_3": top3_rivals[2] if len(top3_rivals) > 2 else "None",
            "richer_rivals_chasing": richest_rivals,
            "rival_pressure": pressure,
            "rr_arbitrage_flag": arbitrage,
        })

    df_threats = pd.DataFrame(threat_rows).sort_values("rr_gain_b12", ascending=False)
    df_threats.to_csv(OUT / "03_rival_threat_and_arbitrage.csv", index=False)

    # =========================================================================
    # MODULE 4: QUANTIFIED SEQUENTIAL AUCTION-ROOM DECISION TREE
    # =========================================================================
    print("5. Evaluating Quantified RR Auction-Room Decision Tree Branches...")
    rr_base = team_base_scores["RR"]
    rr_mix = team_fixture_mix["RR"]
    rr_ret = team_rosters["RR"]

    def get_pid(name: str) -> int:
        pid = name_to_pid.get(norm_name(name)) or name_to_pid.get(aliases.get(norm_name(name), ""))
        if pid is None:
            raise KeyError(f"Player not found: {name}")
        return pid

    # Realistic rival-pressure price bands (Low / Stress-Base / High) in ₹ Cr (ASSUMPTION anchored to base + last sale + rival pressure)
    price_bands: dict[str, tuple[float, float, float]] = {
        "Matheesha Pathirana": (12.00, 16.00, 19.00),
        "Avesh Khan":          (5.50,  7.50,  9.30),
        "Wanindu Hasaranga":   (3.50,  6.00,  10.00),
        "Trent Boult":         (2.00,  3.50,  6.00),
        "Fazalhaq Farooqi":    (2.00,  4.00,  6.50),
        "Joshua Little":       (1.00,  1.75,  3.00),
        "Akash Deep":          (1.00,  2.00,  3.50),
        "Nitish Rana":         (0.50,  1.50,  3.00),
        "Tejasvi Dahiya":      (1.00,  2.50,  4.00),
        "Vignesh Puthur":      (0.30,  0.50,  1.25),
        "Esakkimuthu A":       (0.30,  0.30,  0.75),
        "Nehal Wadhera":       (1.00,  2.50,  4.00),
        "Umran Malik":         (0.75,  1.00,  1.75),
    }

    branches = [
        (
            "A1",
            "Win Pathirana <= ₹19.2 Cr AND Hasaranga <= ₹6.0 Cr",
            ["Matheesha Pathirana", "Wanindu Hasaranga", "Trent Boult", "Nitish Rana", "Tejasvi Dahiya", "Esakkimuthu A"],
        ),
        (
            "A2-Lite (Primary)",
            "Win Pathirana <= ₹18.5 Cr; Walk Away on Hasaranga (SRH war)",
            ["Matheesha Pathirana", "Trent Boult", "Vignesh Puthur", "Esakkimuthu A", "Nitish Rana", "Tejasvi Dahiya"],
        ),
        (
            "A3-Lite (Balanced)",
            "Win Pathirana <= ₹18.5 Cr; >=3 Batters + IND Pace Depth",
            ["Matheesha Pathirana", "Trent Boult", "Esakkimuthu A", "Nitish Rana", "Tejasvi Dahiya", "Nehal Wadhera"],
        ),
        (
            "B1",
            "Miss Pathirana (> ₹19.2 Cr) -> Win Avesh <= ₹9.3 Cr + Hasaranga",
            ["Avesh Khan", "Wanindu Hasaranga", "Trent Boult", "Joshua Little", "Nitish Rana", "Tejasvi Dahiya"],
        ),
        (
            "B2",
            "Miss Pathirana (> ₹19.2 Cr) -> Win Avesh; Walk Away on Hasaranga",
            ["Avesh Khan", "Trent Boult", "Fazalhaq Farooqi", "Vignesh Puthur", "Nitish Rana", "Tejasvi Dahiya"],
        ),
        (
            "C1",
            "Miss Both Pathirana & Avesh -> 2-OS Pace + Hasaranga Pivot",
            ["Trent Boult", "Fazalhaq Farooqi", "Wanindu Hasaranga", "Akash Deep", "Nitish Rana", "Tejasvi Dahiya"],
        ),
    ]

    tree_rows = []
    for bid, trigger, plist in branches:
        pids = [get_pid(nm) for nm in plist]
        os_cnt = sum(1 for p in pids if os_map.get(p, False))
        new_sc, _, _ = score_roster_best12_venue(rr_ret + pids, os_map, U, taus, pitch_sw, rr_mix)
        delta = new_sc - rr_base

        # Exact Shapley share for the 6 picks (2^6 = 64 subsets — instant!)
        n = len(pids)
        subset_scores: dict[int, float] = {}
        for mask in range(1 << n):
            sub = [pids[i] for i in range(n) if (mask >> i) & 1]
            s_val, _, _ = score_roster_best12_venue(rr_ret + sub, os_map, U, taus, pitch_sw, rr_mix)
            subset_scores[mask] = s_val - rr_base

        shapley = np.zeros(n)
        fact = [1]
        for k in range(1, n + 1):
            fact.append(fact[-1] * k)
        for i in range(n):
            for mask in range(1 << n):
                if (mask >> i) & 1:
                    continue
                k = bin(mask).count("1")
                w = fact[k] * fact[n - k - 1] / fact[n]
                shapley[i] += w * (subset_scores[mask | (1 << i)] - subset_scores[mask])
        pos_sh = np.maximum(shapley, 0.0)
        tot_sh = float(pos_sh.sum())
        fair_prices = [round(27.05 * (float(pos_sh[i]) / tot_sh), 2) if tot_sh > 0 else 0.0 for i in range(n)]

        low_cost = sum(price_bands[nm][0] for nm in plist)
        base_cost = sum(price_bands[nm][1] for nm in plist)
        high_cost = sum(price_bands[nm][2] for nm in plist)

        feas = "PASS" if (os_cnt <= 3 and len(pids) <= 6 and base_cost <= 27.05) else "WARN (Tight at Base)"
        if high_cost > 27.05 and feas == "PASS":
            feas = "PASS (Stress High > ₹27.05 Cr)"

        tree_rows.append({
            "branch": bid,
            "trigger_condition": trigger,
            "six_picks": " | ".join(plist),
            "shapley_walkaways_cr": " | ".join(f"{nm.split()[-1]}: ₹{fp:.2f}" for nm, fp in zip(plist, fair_prices)),
            "best12_score": round(new_sc, 2),
            "gain_vs_retained": round(delta, 2),
            "os_bought": os_cnt,
            "spend_low_cr": round(low_cost, 2),
            "spend_base_cr": round(base_cost, 2),
            "spend_high_cr": round(high_cost, 2),
            "feasibility_status": feas,
        })

    df_tree = pd.DataFrame(tree_rows)
    df_tree.to_csv(OUT / "04_rr_decision_tree_branches.csv", index=False)

    # Print crisp summaries
    print("\n================ 10-TEAM GAP MATRIX ================")
    print(df_team_gaps[["team", "purse_cr", "open_slots", "open_os_slots", "os_in_best12_now", "best12_score_now", "top_need_1", "top_need_2"]].to_string(index=False))

    print("\n================ ROLE SCARCITY CRUNCH ================")
    print(df_scarcity[["skill", "teams_below_p75", "chasing_purse_cr", "playoff_grade_supply_total", "playoff_grade_supply_ind", "demand_to_supply_ratio", "market_regime"]].to_string(index=False))

    print("\n================ TOP 15 RR SHORTLIST: RIVAL THREAT & ARBITRAGE ================")
    print(df_threats.head(15)[["player", "overseas", "base_cr", "rr_gain_b12", "rival_pressure", "rr_arbitrage_flag", "top_rival_1", "top_rival_2"]].to_string(index=False))

    print("\n================ QUANTIFIED RR DECISION TREE ================")
    print(df_tree[["branch", "best12_score", "gain_vs_retained", "os_bought", "spend_low_cr", "spend_base_cr", "spend_high_cr", "feasibility_status"]].to_string(index=False))
    print("\nBranch Picks & Shapley Walk-Aways:")
    for _, r in df_tree.iterrows():
        print(f"  [{r['branch']}] {r['trigger_condition']}")
        print(f"       Picks: {r['six_picks']}")
        print(f"       Shapley Walk-Aways: {r['shapley_walkaways_cr']}")


if __name__ == "__main__":
    main()
