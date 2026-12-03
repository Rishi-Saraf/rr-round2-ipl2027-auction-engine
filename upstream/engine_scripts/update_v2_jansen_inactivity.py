"""
Update Layer 3 + Layer 5 engine and Executive Workbook with:
  1. Marco Jansen removed from PBKS retained roster (30 Nov 2026 IPL retirement),
     modeling both PBKS ₹18.60 Cr (no refund) and ₹25.60 Cr (₹7 Cr BCCI refund) scenarios.
  2. Continuous inactivity haircut replacing the hard 12-month cliff:
       <= 12m: 1.00x | 12-18m: 0.80x | 18-24m: 0.60x | > 24m: 0.00x
     Evaluates Naveen-ul-Haq (0.60x) and Jonny Bairstow (0.80x) cleanly while keeping
     Ben Stokes (2023-04-03, >24m -> 0.00x) excluded on public T20 data.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # was the earlier workspace root; kept for reference only
CP1 = ROOT / "rr_cp1_1"
V4 = ROOT / "claude_v4"
OUT_DYN = CP1 / "auction_dynamics"
OUT_XLSX = ROOT / "artifacts/file_generation/ttl=63d/output/RR_IPL2027_Auction_Dynamics_and_Decision_Tree.xlsx"

sys.path.insert(0, str(CP1 / "scripts"))
import rr_auction_dynamics_and_tree as dyn

SKILLS = dyn.SKILLS
PITCHES = dyn.PITCHES
REF_DATE = pd.Timestamp("2026-11-26")


def inactivity_multiplier(last_match_str: str | float | None) -> tuple[float, float]:
    """Return (months_inactive, continuous_haircut_multiplier)."""
    if pd.isna(last_match_str) or not str(last_match_str).strip():
        return 99.0, 0.0
    dt = pd.to_datetime(str(last_match_str), errors="coerce")
    if pd.isna(dt):
        return 99.0, 0.0
    months = max(0.0, (REF_DATE - dt).days / 30.4375)
    if months <= 12.0:
        return round(months, 1), 1.00
    if months <= 18.0:
        return round(months, 1), 0.80
    if months <= 24.0:
        return round(months, 1), 0.60
    return round(months, 1), 0.00


def main() -> None:
    print("1. Loading full 9-skill matrix U & venue weights...")
    U, players, p_nat, p_is_os = dyn.load_full_skill_matrix()
    pitch_sw, team_fixture_mix, taus, p75_std = dyn.load_venue_weights()

    v4_pool = pd.read_csv(V4 / "03_player_personas_pool.csv")
    v4_rr = pd.read_csv(V4 / "04_rr_squad_matchups_best12.csv")
    v4_cands = pd.read_csv(V4 / "02_candidates_skills_prices.csv")

    # Apply continuous inactivity haircut to pool players' rows in U
    haircut_log = []
    pool_haircut: dict[int, tuple[float, float]] = {}
    for _, r in v4_pool.iterrows():
        pid = int(r["pack_player_id"])
        m_inact, mult = inactivity_multiplier(r.get("last_match"))
        pool_haircut[pid] = (m_inact, mult)
        if mult < 1.0 and pid in U.index:
            U.loc[pid, SKILLS] = U.loc[pid, SKILLS].astype(float) * mult
            if str(r["player"]) in {"Naveen Ul Haq", "Jonny Bairstow", "Ben Stokes", "Kuldeep Sen", "David Warner"}:
                haircut_log.append((str(r["player"]), str(r["last_match"]), m_inact, mult))

    print("   Continuous Inactivity Haircut applied (key players):")
    for nm, lm, mo, mu in haircut_log:
        print(f"     - {nm:18s} | last_match={lm} | {mo:4.1f}m | mult={mu:.2f}x")

    # Name -> pid map
    name_to_pid: dict[str, int] = {}
    for _, r in players.iterrows():
        pid = int(r["player_id"])
        for col in ["player_name", "short_name"]:
            if col in players.columns and pd.notna(r[col]):
                name_to_pid[dyn.norm_name(r[col])] = pid
    for df_m, nm_c in [(v4_pool, "player"), (v4_rr, "player")]:
        for _, r in df_m.iterrows():
            name_to_pid[dyn.norm_name(r[nm_c])] = int(r["pack_player_id"])

    aliases = {
        "vyshak vijay kumar": "vijaykumar vyshak",
        "phil salt": "philip salt",
        "varun chakravarthy": "varun chakaravarthy",
        "rasikh dar": "rasikh salam",
        "digvesh rathi": "digvesh singh",
        "t natarajan": "thangarasu natarajan",
        "kl rahul": "lokesh rahul",
        "ms dhoni": "mahendra singh dhoni",
        "tejasvi singh": "tejasvi dahiya",
        "naveen-ul-haq": "naveen ul haq",
    }

    # Load retained squads and REMOVE MARCO JANSEN from PBKS (retired 30 Nov 2026)
    ret27 = pd.read_csv(CP1 / "cp2_data" / "retained_squads_2027.csv")
    jansen_mask = (ret27["team"] == "PBKS") & (ret27["name"].str.lower().str.contains("marco jansen"))
    removed_n = int(jansen_mask.sum())
    ret27 = ret27[~jansen_mask].copy()
    print(f"2. Removed Marco Jansen from PBKS retained roster (rows removed: {removed_n}; total retained now: {len(ret27)}).")

    teams27 = pd.read_csv(CP1 / "cp2_data" / "auction_teams_2027.csv")
    # Verified 27 Nov MI purse = ₹30.25 Cr
    teams27.loc[teams27["team"] == "MI", "purse_before_cr"] = 30.25
    # Update PBKS slot counts after Marco Jansen exit (18 retained, 7 open slots, 5 OS, 3 open OS)
    teams27.loc[teams27["team"] == "PBKS", "squad_before"] = 18
    teams27.loc[teams27["team"] == "PBKS", "slots_before"] = 7
    teams27.loc[teams27["team"] == "PBKS", "overseas_before"] = 5
    teams27.loc[teams27["team"] == "PBKS", "overseas_slots_open"] = 3

    team_rosters: dict[str, list[int]] = {}
    os_map: dict[int, bool] = dict(p_is_os)
    for tm, grp in ret27.groupby("team"):
        pids = []
        for _, r in grp.iterrows():
            nm = dyn.norm_name(r["name"])
            pid = name_to_pid.get(nm) or name_to_pid.get(aliases.get(nm, ""))
            if pid is None:
                parts = nm.split()
                if len(parts) >= 2:
                    cands = [p for k, p in name_to_pid.items() if parts[-1] in k.split() and parts[0][:3] in k]
                    if len(set(cands)) == 1:
                        pid = cands[0]
            if pid is not None and pid in U.index:
                pids.append(pid)
                os_map[pid] = bool(r["overseas"])
        team_rosters[tm] = pids

    # =========================================================================
    # MODULE 1: 10-TEAM GAP MATRIX (POST-JANSEN)
    # =========================================================================
    team_rows = []
    team_base_scores: dict[str, float] = {}
    for _, tr in teams27.sort_values("purse_before_cr", ascending=False).iterrows():
        tm = str(tr["team"])
        sc, caps, b12 = dyn.score_roster_best12_venue(
            team_rosters[tm], os_map, U, taus, pitch_sw, team_fixture_mix[tm]
        )
        team_base_scores[tm] = sc
        os_b12 = sum(1 for p in b12 if os_map.get(p, False))
        sw_avg = {s: sum(team_fixture_mix[tm][p] * pitch_sw[p][s] for p in PITCHES) for s in SKILLS}
        marg_unit = {
            s: 100.0 * sw_avg[s] * (np.exp(-caps[s] / taus[s]) - np.exp(-(caps[s] + 1.0) / taus[s]))
            for s in SKILLS
        }
        top3 = sorted(SKILLS, key=lambda s: -marg_unit[s])[:3]
        purse_val = float(tr["purse_before_cr"])
        pbks_stress = 25.60 if tm == "PBKS" else purse_val
        row = {
            "team": tm,
            "purse_cr": round(purse_val, 2),
            "purse_pbks_refund_cr": round(pbks_stress, 2),
            "open_slots": int(tr["slots_before"]),
            "purse_per_slot_cr": round(purse_val / max(1, int(tr["slots_before"])), 2),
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

    df_gaps = pd.DataFrame(team_rows)
    df_gaps.to_csv(OUT_DYN / "01_ten_team_gap_matrix.csv", index=False)

    # =========================================================================
    # MODULE 2: ROLE SCARCITY CRUNCH (WITH CONTINUOUS INACTIVITY HAIRCUT)
    # =========================================================================
    eligible_pool_pids = [
        int(r["pack_player_id"])
        for _, r in v4_pool.iterrows()
        if int(r["pack_player_id"]) in U.index and pool_haircut.get(int(r["pack_player_id"]), (99, 0.0))[1] > 0.0
    ]
    scarcity_rows = []
    for s in SKILLS:
        needy = [r["team"] for _, r in df_gaps.iterrows() if float(r[f"gap_{s}"]) > 0.25]
        needy_purse = float(df_gaps[df_gaps["team"].isin(needy)]["purse_cr"].sum())
        thresh = 1.5 if s in {"wk_depth", "bat_pp", "bowl_pp_pace"} else 1.0
        sup_tot = sum(1 for pid in eligible_pool_pids if float(U.at[pid, s]) >= thresh)
        sup_ind = sum(1 for pid in eligible_pool_pids if float(U.at[pid, s]) >= thresh and not os_map.get(pid, False))
        ratio = len(needy) / max(1, sup_tot)
        regime = "BIDDING WAR" if ratio >= 1.5 else ("BALANCED" if ratio >= 0.75 else "BUYER'S MARKET")
        scarcity_rows.append({
            "skill": s,
            "teams_below_p75": len(needy),
            "chasing_purse_cr": round(needy_purse, 2),
            "playoff_grade_supply_total": sup_tot,
            "playoff_grade_supply_ind": sup_ind,
            "demand_to_supply_ratio": round(ratio, 2),
            "market_regime": regime,
            "needy_teams": ", ".join(needy),
        })
    df_scar = pd.DataFrame(scarcity_rows).sort_values("demand_to_supply_ratio", ascending=False)
    df_scar.to_csv(OUT_DYN / "02_role_scarcity_crunch.csv", index=False)

    # =========================================================================
    # MODULE 3: 9-RIVAL THREAT TABLE (BASE + PBKS ₹25.60 CR STRESS + HAIRCUT)
    # =========================================================================
    extra_names = ["Naveen Ul Haq", "Jonny Bairstow", "Tejasvi Dahiya", "Fazalhaq Farooqi", "Rachin Ravindra", "Akash Deep"]
    shortlist_pids = list(dict.fromkeys([int(x) for x in v4_cands["pack_player_id"]]))
    for en in extra_names:
        pid = name_to_pid.get(dyn.norm_name(en))
        if pid is not None and pid in U.index and pid not in shortlist_pids:
            if not any(pid in rlist for rlist in team_rosters.values()):
                shortlist_pids.append(pid)

    pool_meta = {int(r["pack_player_id"]): r for _, r in v4_pool.iterrows()}
    cands_meta = {int(r["pack_player_id"]): r for _, r in v4_cands.iterrows()}
    p27_df = pd.read_csv(CP1 / "cp2_data" / "auction_players_2027.csv")
    p27_by_name = {dyn.norm_name(r["name"]): r for _, r in p27_df.iterrows()}

    threat_rows = []
    for pid in shortlist_pids:
        cm = cands_meta.get(pid)
        pm = pool_meta.get(pid)
        pname = str(cm["player"]) if cm is not None else (str(pm["player"]) if pm is not None else str(players.loc[players["player_id"] == pid, "player_name"].iloc[0]))
        is_os = bool(cm["overseas"]) if cm is not None else (bool(pm["overseas"]) if pm is not None else os_map.get(pid, False))
        os_map[pid] = is_os
        base_cr = float(cm["base_price_cr"]) if cm is not None else (float(pm["base_price_cr"]) if pm is not None else float(p27_by_name.get(dyn.norm_name(pname), {}).get("base_cr", 0.30)))
        if dyn.norm_name(pname) == "nitish rana":
            base_cr = 0.50
        role_p = str(cm["role_persona"]) if cm is not None else (str(pm["role_persona"]) if pm is not None else "Unassigned")
        match_p = str(cm["matchup_persona"]) if cm is not None else (str(pm["matchup_persona"]) if pm is not None else "Unassigned")
        m_inact, mult = pool_haircut.get(pid, (0.0, 1.0))

        team_gains: dict[str, float] = {}
        rivals_base, rivals_stress = [], []
        for _, tr in teams27.iterrows():
            tm = str(tr["team"])
            if is_os and int(tr["overseas_slots_open"]) <= 0:
                team_gains[tm] = 0.0
                continue
            new_sc, _, _ = dyn.score_roster_best12_venue(
                team_rosters[tm] + [pid], os_map, U, taus, pitch_sw, team_fixture_mix[tm]
            )
            gain = max(0.0, new_sc - team_base_scores[tm])
            team_gains[tm] = gain
            if tm != "RR" and gain > 0.05:
                p_base = float(tr["purse_before_cr"])
                p_str = 25.60 if tm == "PBKS" else p_base
                slots = max(1, int(tr["slots_before"]))
                rivals_base.append((tm, gain, p_base, gain * (p_base / slots)))
                rivals_stress.append((tm, gain, p_str, gain * (p_str / slots)))

        rr_gain = team_gains["RR"]
        rivals_base.sort(key=lambda x: -x[3])
        rivals_stress.sort(key=lambda x: -x[3])
        pbks_gain = team_gains.get("PBKS", 0.0)
        pbks_alert = f"PBKS +{pbks_gain:.2f} (₹25.6Cr)" if pbks_gain >= 1.0 else "Low PBKS Threat"

        top3_b = [f"{t} (+{g:.2f}, ₹{p:.1f}Cr)" for t, g, p, _ in rivals_base[:3]]
        richest = sum(1 for t, g, p, _ in rivals_base if p > 27.05 and g >= 0.40)
        max_rw = rivals_base[0][3] if rivals_base else 0.0
        rr_wtp = rr_gain * (27.05 / 6.0)
        pressure = "HIGH" if (richest >= 2 or max_rw > rr_wtp * 1.4) else ("MEDIUM" if (richest == 1 or max_rw > rr_wtp * 0.7) else "LOW")

        threat_rows.append({
            "player": pname,
            "overseas": is_os,
            "base_cr": round(base_cr, 2),
            "activity_mult": f"{mult:.2f}x ({m_inact:.0f}m)" if mult < 1.0 else "1.00x (Active)",
            "role_persona": role_p.split(":")[0],
            "matchup_persona": match_p,
            "rr_gain_b12": round(rr_gain, 3),
            "top_rival_1": top3_b[0] if len(top3_b) > 0 else "None",
            "top_rival_2": top3_b[1] if len(top3_b) > 1 else "None",
            "top_rival_3": top3_b[2] if len(top3_b) > 2 else "None",
            "pbks_refund_stress": pbks_alert,
            "rival_pressure": pressure,
        })

    df_thr = pd.DataFrame(threat_rows).sort_values("rr_gain_b12", ascending=False)
    df_thr.to_csv(OUT_DYN / "03_rival_threat_and_arbitrage.csv", index=False)

    # =========================================================================
    # MODULE 4: QUANTIFIED DECISION TREE (INCLUDING NAVEEEN 0.60x SENSITIVITY)
    # =========================================================================
    rr_base = team_base_scores["RR"]
    rr_mix = team_fixture_mix["RR"]
    rr_ret = team_rosters["RR"]

    def get_pid(name: str) -> int:
        pid = name_to_pid.get(dyn.norm_name(name)) or name_to_pid.get(aliases.get(dyn.norm_name(name), ""))
        if pid is None:
            raise KeyError(f"Not found: {name}")
        return pid

    price_bands = {
        "Matheesha Pathirana": (12.00, 16.00, 19.00),
        "Avesh Khan":          (5.50,  7.50,  9.30),
        "Wanindu Hasaranga":   (3.50,  6.00,  10.00),
        "Trent Boult":         (2.00,  3.50,  6.00),
        "Fazalhaq Farooqi":    (2.00,  4.00,  6.50),
        "Joshua Little":       (1.00,  1.75,  3.00),
        "Naveen Ul Haq":       (2.00,  3.50,  6.00),
        "Akash Deep":          (1.00,  2.00,  3.50),
        "Nitish Rana":         (0.50,  1.50,  3.00),
        "Tejasvi Dahiya":      (1.00,  2.50,  4.00),
        "Vignesh Puthur":      (0.30,  0.50,  1.25),
        "Esakkimuthu A":       (0.30,  0.30,  0.75),
        "Nehal Wadhera":       (1.00,  2.50,  4.00),
    }

    branches = [
        ("A1 (Stretch)",       "Win Pathirana <= ₹19.2 Cr AND Hasaranga <= ₹6.0 Cr",
         ["Matheesha Pathirana", "Wanindu Hasaranga", "Trent Boult", "Nitish Rana", "Tejasvi Dahiya", "Esakkimuthu A"]),
        ("A2-Lite (Primary)",  "Win Pathirana <= ₹18.5 Cr; Walk Away on Hasaranga (SRH war)",
         ["Matheesha Pathirana", "Trent Boult", "Vignesh Puthur", "Esakkimuthu A", "Nitish Rana", "Tejasvi Dahiya"]),
        ("A3-Lite (Balanced)", "Win Pathirana <= ₹18.5 Cr; >=3 Batters + IND Pace Depth",
         ["Matheesha Pathirana", "Trent Boult", "Esakkimuthu A", "Nitish Rana", "Tejasvi Dahiya", "Nehal Wadhera"]),
        ("B1 (Primary Pivot)", "Miss Pathirana (> ₹19.2 Cr) -> Win Avesh <= ₹10.2 Cr + Hasaranga",
         ["Avesh Khan", "Wanindu Hasaranga", "Trent Boult", "Joshua Little", "Nitish Rana", "Tejasvi Dahiya"]),
        ("B1-Naveen (0.60x)",  "Miss Pathirana -> Avesh + Naveen-ul-Haq (if fit & on 4 Dec list)",
         ["Avesh Khan", "Naveen Ul Haq", "Wanindu Hasaranga", "Trent Boult", "Nitish Rana", "Tejasvi Dahiya"]),
        ("B2 (Conservative)",  "Miss Pathirana -> Win Avesh; Walk Away on Hasaranga",
         ["Avesh Khan", "Trent Boult", "Fazalhaq Farooqi", "Vignesh Puthur", "Nitish Rana", "Tejasvi Dahiya"]),
        ("C1 (Double Miss)",   "Miss Both Pathirana & Avesh -> 2-OS Pace + Hasaranga Pivot",
         ["Trent Boult", "Fazalhaq Farooqi", "Wanindu Hasaranga", "Akash Deep", "Nitish Rana", "Tejasvi Dahiya"]),
    ]

    tree_rows = []
    for bid, trigger, plist in branches:
        pids = [get_pid(nm) for nm in plist]
        os_cnt = sum(1 for p in pids if os_map.get(p, False))
        new_sc, _, _ = dyn.score_roster_best12_venue(rr_ret + pids, os_map, U, taus, pitch_sw, rr_mix)
        delta = new_sc - rr_base

        n = len(pids)
        sub_sc = {}
        for mask in range(1 << n):
            sub = [pids[i] for i in range(n) if (mask >> i) & 1]
            sv, _, _ = dyn.score_roster_best12_venue(rr_ret + sub, os_map, U, taus, pitch_sw, rr_mix)
            sub_sc[mask] = sv - rr_base
        shap = np.zeros(n)
        fact = [1]
        for k in range(1, n + 1):
            fact.append(fact[-1] * k)
        for i in range(n):
            for mask in range(1 << n):
                if (mask >> i) & 1:
                    continue
                k = bin(mask).count("1")
                shap[i] += (fact[k] * fact[n - k - 1] / fact[n]) * (sub_sc[mask | (1 << i)] - sub_sc[mask])
        pos_sh = np.maximum(shap, 0.0)
        tot_sh = float(pos_sh.sum())
        fps = [round(27.05 * (float(pos_sh[i]) / tot_sh), 2) if tot_sh > 0 else 0.0 for i in range(n)]

        lo = sum(price_bands[nm][0] for nm in plist)
        ba = sum(price_bands[nm][1] for nm in plist)
        hi = sum(price_bands[nm][2] for nm in plist)
        feas = "PASS" if (os_cnt <= 3 and len(pids) <= 6 and ba <= 27.05) else "WARN (Tight at Base)"
        tree_rows.append({
            "branch": bid,
            "trigger_condition": trigger,
            "six_picks": " | ".join(plist),
            "shapley_walkaways_cr": " | ".join(f"{nm.split()[-1]}: ₹{fp:.2f}" for nm, fp in zip(plist, fps)),
            "best12_score": round(new_sc, 2),
            "gain_vs_retained": round(delta, 2),
            "os_bought": os_cnt,
            "spend_low_cr": round(lo, 2),
            "spend_base_cr": round(ba, 2),
            "spend_high_cr": round(hi, 2),
            "feasibility_status": feas,
        })

    df_tree = pd.DataFrame(tree_rows)
    df_tree.to_csv(OUT_DYN / "04_rr_decision_tree_branches.csv", index=False)

    print("\n=== PBKS POST-JANSEN ROW ===")
    print(df_gaps[df_gaps["team"].isin(["PBKS", "RR", "LSG", "SRH"])][["team", "purse_cr", "purse_pbks_refund_cr", "open_slots", "open_os_slots", "os_in_best12_now", "best12_score_now", "top_need_1", "top_need_2"]].to_string(index=False))
    print("\n=== TOP 10 RIVAL THREATS (POST-JANSEN + HAIRCUT) ===")
    print(df_thr.head(10)[["player", "activity_mult", "rr_gain_b12", "top_rival_1", "top_rival_2", "pbks_refund_stress"]].to_string(index=False))
    print("\n=== UPDATED DECISION TREE (7 BRANCHES) ===")
    print(df_tree[["branch", "best12_score", "gain_vs_retained", "os_bought", "spend_low_cr", "spend_base_cr", "feasibility_status"]].to_string(index=False))

    # =========================================================================
    # REBUILD POLISHED EXCEL WORKBOOK
    # =========================================================================
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    NAVY, SUB_BG, ZEBRA = "1B2A4A", "EEF2F8", "F9FAFC"
    PASS_BG, PASS_FG = "E8F5E9", "1B5E20"
    WARN_BG, WARN_FG = "FFF8E1", "E65100"
    RED_BG, RED_FG = "FFEBEE", "B71C1C"
    thin = Side(border_style="thin", color="D0D7E2")
    med_navy = Side(border_style="medium", color=NAVY)
    b_cell = Border(left=thin, right=thin, top=thin, bottom=thin)
    b_tot = Border(top=med_navy, bottom=med_navy, left=thin, right=thin)

    f_title = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    f_sub = Font(name="Calibri", size=10, italic=True, color="E0E6F0")
    f_sec = Font(name="Calibri", size=11, bold=True, color=NAVY)
    f_hdr = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    f_body = Font(name="Calibri", size=10, color="1F2937")
    f_bold = Font(name="Calibri", size=10, bold=True, color="1F2937")
    f_note = Font(name="Calibri", size=9, italic=True, color="4B5563")

    fill_navy = PatternFill("solid", fgColor=NAVY)
    fill_sub = PatternFill("solid", fgColor=SUB_BG)
    fill_zebra = PatternFill("solid", fgColor=ZEBRA)
    fill_pass = PatternFill("solid", fgColor=PASS_BG)
    fill_warn = PatternFill("solid", fgColor=WARN_BG)
    fill_red = PatternFill("solid", fgColor=RED_BG)

    def banner(ws, max_c, t, s):
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_c)
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max_c)
        c1, c2 = ws.cell(1, 1, t), ws.cell(2, 1, s)
        c1.font, c2.font = f_title, f_sub
        c1.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        c2.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        for col in range(1, max_c + 1):
            ws.cell(1, col).fill = fill_navy
            ws.cell(2, col).fill = fill_navy
        ws.row_dimensions[1].height, ws.row_dimensions[2].height = 28, 19
        ws.views.sheetView[0].showGridLines = True

    def tbl_hdr(ws, row, headers):
        ws.row_dimensions[row].height = 24
        for idx, h in enumerate(headers, 1):
            c = ws.cell(row, idx, h)
            c.font, c.fill, c.border = f_hdr, fill_navy, b_cell
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # Sheet 1: Executive_Summary
    ws1 = wb.create_sheet("Executive_Summary")
    banner(ws1, 9, "RAJASTHAN ROYALS — IPL 2027 AUCTION DYNAMICS & DECISION TREE (v2.1)",
           "Updated 1 Dec 2026: Marco Jansen Removed from PBKS (₹18.6 vs ₹25.6 Cr Sensitivity) + Continuous Inactivity Haircut | Purse: ₹27.05 Cr | Max 3 OS")
    ws1.cell(4, 1, "1. KEY STRATEGIC TAKEAWAYS (POST-MARCO JANSEN RETIREMENT)").font = f_sec
    takeaways = [
        ("PBKS Shock (30 Nov 2026 DATA)", "Marco Jansen retired from IPL after ₹7 Cr PBKS retention. PBKS drops to 18 retained (5 OS, 7 open slots, 3 open OS) and now joins RR & SRH as the ONLY 3 teams with an open 4th OS starter spot in Best-12."),
        ("PBKS Purse Sensitivity (MODEL)", "Without BCCI refund (₹18.60 Cr), RR out-purses PBKS by ₹8.45 Cr. If BCCI refunds ₹7 Cr (₹25.60 Cr), RR's cushion shrinks to ₹1.45 Cr on Pathirana, Boult, and Avesh Khan."),
        ("Continuous Inactivity Haircut (MODEL)", "Replaces hard 12m cliff: <=12m 1.00x, 12-18m 0.80x (Bairstow), 18-24m 0.60x (Naveen-ul-Haq), >24m 0.00x (Ben Stokes 2023-04-03 stays 0.00x)."),
        ("Primary Plan A2-Lite (MODEL)", "Win Pathirana <= ₹18.5 Cr, walk away on Hasaranga vs SRH (₹40.15 Cr), sign Boult + Vignesh Puthur + Esakkimuthu A + Nitish Rana + Tejasvi Dahiya -> 74.05 (+7.00) at ₹24.30 Cr base (PASS)."),
        ("Contingency Pivot B1 / B1-Naveen", "If LSG/PBKS push Pathirana > ₹19.2 Cr, walk away -> B1 (Avesh + Hasaranga + Boult + Little + Rana + Dahiya = 70.91, ₹22.75 Cr) or B1-Naveen (if Naveen clears fitness & 4 Dec list = 71.15, ₹24.50 Cr)."),
    ]
    tbl_hdr(ws1, 5, ["Insight Pillar", "Verified Finding (Grounded in 10-Team Retained Rosters & Checkpoint 1.1 9-Skill Engine)"])
    ws1.merge_cells("B5:I5")
    for i, (k, v) in enumerate(takeaways, start=6):
        ws1.merge_cells(start_row=i, start_column=2, end_row=i, end_column=9)
        ws1.cell(i, 1, k).font = f_bold
        ws1.cell(i, 2, v).font = f_body
        ws1.cell(i, 1).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws1.cell(i, 2).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        for col in range(1, 10):
            ws1.cell(i, col).border = b_cell
            if i % 2 == 0:
                ws1.cell(i, col).fill = fill_zebra
        ws1.row_dimensions[i].height = 28

    ws1.cell(12, 1, "2. DECISION TREE BRANCH COMPARISON (LIVE-LINKED TO RR_Decision_Tree)").font = f_sec
    tbl_hdr(ws1, 13, ["Branch", "Trigger Condition", "Best-12 Score", "Gain vs 67.04", "OS Bought", "Low Spend (₹ Cr)", "Base Spend (₹ Cr)", "Purse Left at Base", "Base Feasibility"])
    for idx in range(len(df_tree)):
        ro, rs = 14 + idx, 5 + idx
        ws1.cell(ro, 1, f"=RR_Decision_Tree!A{rs}").font = f_bold
        ws1.cell(ro, 2, f"=RR_Decision_Tree!B{rs}").font = f_body
        ws1.cell(ro, 3, f"=RR_Decision_Tree!E{rs}").number_format = "0.00"
        ws1.cell(ro, 4, f"=RR_Decision_Tree!F{rs}").number_format = "+0.00;-0.00;0.00"
        ws1.cell(ro, 5, f"=RR_Decision_Tree!G{rs}").number_format = "0"
        ws1.cell(ro, 6, f"=RR_Decision_Tree!H{rs}").number_format = "₹#,##0.00"
        ws1.cell(ro, 7, f"=RR_Decision_Tree!I{rs}").number_format = "₹#,##0.00"
        ws1.cell(ro, 8, f"=RR_Decision_Tree!K{rs}").number_format = "₹#,##0.00"
        ws1.cell(ro, 9, f"=RR_Decision_Tree!L{rs}")
        for col in range(1, 10):
            c = ws1.cell(ro, col)
            c.border = b_cell
            c.alignment = Alignment(horizontal="center" if col >= 3 else "left", vertical="center", wrap_text=(col <= 2))
        ok = float(df_tree.iloc[idx]["spend_base_cr"]) <= 27.05 and int(df_tree.iloc[idx]["os_bought"]) <= 3
        ws1.cell(ro, 9).fill = fill_pass if ok else fill_warn
        ws1.cell(ro, 9).font = Font(name="Calibri", size=10, bold=True, color=PASS_FG if ok else WARN_FG)
        ws1.row_dimensions[ro].height = 24
    ws1.cell(22, 1, "Provisional until official BCCI IPL 2027 Auction List (expected 4 Dec 2026) and BCCI ruling on PBKS's ₹7 Cr Marco Jansen purse refund request.").font = f_note
    for col, w in enumerate([26, 44, 14, 14, 11, 15, 16, 17, 17], 1):
        ws1.column_dimensions[get_column_letter(col)].width = w

    # Sheet 2: 10_Team_Gap_Matrix
    ws2 = wb.create_sheet("10_Team_Gap_Matrix")
    gcols = ["Team", "Purse Base (₹ Cr)", "Purse w/ PBKS Refund", "Open Slots", "Purse / Slot", "Open OS", "OS in Best-12", "Best-12 Score", "#1 Need", "#2 Need",
             "Gap: Death Bwl", "Gap: Mid Pace", "Gap: Mid Bat v Pace", "Gap: Death Bat", "Gap: Mid Bat v Spin", "Gap: Mid Spin", "Gap: WK Depth", "Gap: PP Pace", "Gap: PP Bat"]
    banner(ws2, len(gcols), "10-TEAM RETAINED SQUAD GAP MATRIX (POST-MARCO JANSEN RETIREMENT)", "177/183 retained players matched to Checkpoint 1.1 9-skill matrix U | PBKS updated to 18 retained, 7 open slots, 3 open OS")
    tbl_hdr(ws2, 4, gcols)
    skeys = ["bowl_death", "bowl_mid_pace", "bat_mid_pace", "bat_death", "bat_mid_spin", "bowl_mid_spin", "wk_depth", "bowl_pp_pace", "bat_pp"]
    for i, (_, r) in enumerate(df_gaps.iterrows(), start=5):
        vals = [r["team"], float(r["purse_cr"]), float(r["purse_pbks_refund_cr"]), int(r["open_slots"]), f"=B{i}/D{i}",
                int(r["open_os_slots"]), int(r["os_in_best12_now"]), float(r["best12_score_now"]), r["top_need_1"], r["top_need_2"]] + [float(r[f"gap_{s}"]) for s in skeys]
        hi_tm = r["team"] in {"RR", "PBKS"}
        for col, val in enumerate(vals, 1):
            c = ws2.cell(i, col, val)
            c.font = f_bold if (col == 1 or hi_tm) else f_body
            c.border = b_cell
            c.alignment = Alignment(horizontal="left" if col == 1 else "center", vertical="center")
            if r["team"] == "RR":
                c.fill = fill_sub
            elif r["team"] == "PBKS":
                c.fill = fill_warn
            elif i % 2 == 0:
                c.fill = fill_zebra
            if col in {2, 3, 5}:
                c.number_format = "₹#,##0.00"
            elif col == 8 or col >= 11:
                c.number_format = "0.00"
            if col >= 11 and isinstance(val, float) and val >= 1.25:
                c.fill = fill_red
                c.font = Font(name="Calibri", size=10, bold=True, color=RED_FG)
        ws2.row_dimensions[i].height = 20
    tr_i = 5 + len(df_gaps)
    ws2.cell(tr_i, 1, "LEAGUE TOTAL / AVG").font = f_bold
    ws2.cell(tr_i, 2, f"=SUM(B5:B{tr_i-1})").number_format = "₹#,##0.00"
    ws2.cell(tr_i, 3, f"=SUM(C5:C{tr_i-1})").number_format = "₹#,##0.00"
    ws2.cell(tr_i, 4, f"=SUM(D5:D{tr_i-1})").number_format = "0"
    ws2.cell(tr_i, 5, f"=B{tr_i}/D{tr_i}").number_format = "₹#,##0.00"
    ws2.cell(tr_i, 6, f"=SUM(F5:F{tr_i-1})").number_format = "0"
    ws2.cell(tr_i, 7, f"=AVERAGE(G5:G{tr_i-1})").number_format = "0.0"
    ws2.cell(tr_i, 8, f"=AVERAGE(H5:H{tr_i-1})").number_format = "0.00"
    for col in range(11, 20):
        cl = get_column_letter(col)
        ws2.cell(tr_i, col, f"=AVERAGE({cl}5:{cl}{tr_i-1})").number_format = "0.00"
    for col in range(1, len(gcols) + 1):
        c = ws2.cell(tr_i, col)
        c.font, c.fill, c.border = f_bold, fill_sub, b_tot
        c.alignment = Alignment(horizontal="center" if col > 1 else "left", vertical="center")
    ws2.row_dimensions[tr_i].height = 22
    for col, w in enumerate([16, 15, 17, 11, 13, 10, 13, 13, 15, 15] + [13]*9, 1):
        ws2.column_dimensions[get_column_letter(col)].width = w

    # Sheet 3: Role_Scarcity_Crunch
    ws3 = wb.create_sheet("Role_Scarcity_Crunch")
    sch = ["Skill", "Teams Below P75", "Chasing Purse (₹ Cr)", "Playoff-Grade Supply (Total)", "Playoff-Grade Supply (IND)", "Demand / Supply Ratio", "Market Regime", "Needy Franchises"]
    banner(ws3, len(sch), "ROLE SUPPLY-VS-DEMAND SCARCITY CRUNCH (POST-JANSEN + INACTIVITY HAIRCUT)", "Active & haircut-adjusted 2027 pool supply vs 10-team demand below Playoff P75")
    tbl_hdr(ws3, 4, sch)
    for i, (_, r) in enumerate(df_scar.iterrows(), start=5):
        vals = [r["skill"], int(r["teams_below_p75"]), float(r["chasing_purse_cr"]), int(r["playoff_grade_supply_total"]),
                int(r["playoff_grade_supply_ind"]), f"=B{i}/MAX(1,D{i})", r["market_regime"], r["needy_teams"]]
        for col, val in enumerate(vals, 1):
            c = ws3.cell(i, col, val)
            c.font = f_bold if col in {1, 7} else f_body
            c.border = b_cell
            c.alignment = Alignment(horizontal="left" if col in {1, 8} else "center", vertical="center")
            if col == 3:
                c.number_format = "₹#,##0.00"
            elif col == 6:
                c.number_format = "0.00"
            if col == 7:
                c.fill = fill_red if val == "BIDDING WAR" else (fill_warn if val == "BALANCED" else fill_pass)
                c.font = Font(name="Calibri", size=10, bold=True, color=RED_FG if val == "BIDDING WAR" else (WARN_FG if val == "BALANCED" else PASS_FG))
        ws3.row_dimensions[i].height = 21
    for col, w in enumerate([18, 16, 18, 22, 22, 18, 18, 42], 1):
        ws3.column_dimensions[get_column_letter(col)].width = w

    # Sheet 4: Rival_Threat_Shortlist
    ws4 = wb.create_sheet("Rival_Threat_Shortlist")
    thh = ["Player", "OS", "Base (₹ Cr)", "Activity Haircut", "Role Persona", "Matchup Persona", "RR Best-12 Gain", "Top Rival 1", "Top Rival 2", "Top Rival 3", "PBKS ₹25.6Cr Stress", "Rival Pressure"]
    banner(ws4, len(thh), "RR SHORTLIST — 9-RIVAL THREAT, CONTINUOUS INACTIVITY HAIRCUT & PBKS REFUND STRESS", "Includes Naveen-ul-Haq (0.60x) & Jonny Bairstow (0.80x) under continuous haircut + PBKS post-Jansen pace threat")
    tbl_hdr(ws4, 4, thh)
    for i, (_, r) in enumerate(df_thr.head(24).iterrows(), start=5):
        vals = [r["player"], "Yes" if bool(r["overseas"]) else "No", float(r["base_cr"]), r["activity_mult"],
                r["role_persona"], r["matchup_persona"], float(r["rr_gain_b12"]), r["top_rival_1"], r["top_rival_2"],
                r["top_rival_3"], r["pbks_refund_stress"], r["rival_pressure"]]
        for col, val in enumerate(vals, 1):
            c = ws4.cell(i, col, val)
            c.font = f_bold if col in {1, 7, 12} else f_body
            c.border = b_cell
            c.alignment = Alignment(horizontal="left" if col in {1, 6, 8, 9, 10, 11} else "center", vertical="center")
            if i % 2 == 0:
                c.fill = fill_zebra
            if col == 3:
                c.number_format = "₹#,##0.00"
            elif col == 7:
                c.number_format = "+0.000"
            if col == 12:
                c.fill = fill_red if val == "HIGH" else (fill_warn if val == "MEDIUM" else fill_pass)
                c.font = Font(name="Calibri", size=10, bold=True, color=RED_FG if val == "HIGH" else (WARN_FG if val == "MEDIUM" else PASS_FG))
        ws4.row_dimensions[i].height = 20
    for col, w in enumerate([22, 6, 11, 16, 12, 26, 14, 23, 23, 23, 22, 14], 1):
        ws4.column_dimensions[get_column_letter(col)].width = w

    # Sheet 5: RR_Decision_Tree
    ws5 = wb.create_sheet("RR_Decision_Tree")
    trh = ["Branch", "Live Auction Trigger", "6-Player Portfolio", "Shapley Walk-Away Ceilings (Sum = ₹27.05 Cr)",
           "Best-12 Score", "Gain vs 67.04", "OS Bought", "Low Spend (₹ Cr)", "Base Spend (₹ Cr)", "High Stress (₹ Cr)", "Purse Left at Base", "Base Feasibility"]
    banner(ws5, len(trh), "RR SEQUENTIAL AUCTION-ROOM DECISION TREE (7 BRANCHES INCL. NAVEEN 0.60x)", "Exact 64-subset Shapley fair walk-away ceilings + realistic rival-pressure Low / Base / High spend bands | Purse Cap: ₹27.05 Cr | Max 3 OS")
    tbl_hdr(ws5, 4, trh)
    for i, (_, r) in enumerate(df_tree.iterrows(), start=5):
        vals = [r["branch"], r["trigger_condition"], r["six_picks"], r["shapley_walkaways_cr"],
                float(r["best12_score"]), f"=E{i}-67.04", int(r["os_bought"]), float(r["spend_low_cr"]),
                float(r["spend_base_cr"]), float(r["spend_high_cr"]), f"=27.05-I{i}",
                f'=IF(AND(G{i}<=3,I{i}<=27.05),"PASS","WARN (Over Purse)")']
        for col, val in enumerate(vals, 1):
            c = ws5.cell(i, col, val)
            c.font = f_bold if col in {1, 5, 12} else f_body
            c.border = b_cell
            c.alignment = Alignment(horizontal="left" if col <= 4 else "center", vertical="center", wrap_text=(col <= 4))
            if col in {5, 6}:
                c.number_format = "0.00" if col == 5 else "+0.00;-0.00;0.00"
            elif col in {8, 9, 10, 11}:
                c.number_format = "₹#,##0.00"
        ok = float(r["spend_base_cr"]) <= 27.05 and int(r["os_bought"]) <= 3
        ws5.cell(i, 12).fill = fill_pass if ok else fill_warn
        ws5.cell(i, 12).font = Font(name="Calibri", size=10, bold=True, color=PASS_FG if ok else WARN_FG)
        ws5.row_dimensions[i].height = 40
    for col, w in enumerate([19, 34, 42, 46, 13, 13, 10, 14, 15, 15, 16, 18], 1):
        ws5.column_dimensions[get_column_letter(col)].width = w

    for ws in wb.worksheets:
        ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
        ws.page_setup.paperSize = ws.PAPERSIZE_A4
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0

    wb.save(OUT_XLSX)
    tmp_dir = CP1 / "intermediate" / "xlsx_recalc"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["soffice", "--headless", "--convert-to", "xlsx", "--outdir", str(tmp_dir), str(OUT_XLSX)], check=True, capture_output=True)
    recalc_p = tmp_dir / OUT_XLSX.name
    if recalc_p.exists():
        OUT_XLSX.write_bytes(recalc_p.read_bytes())

    val = subprocess.run([sys.executable, str(CP1 / "scripts/validate_excel.py"), str(OUT_XLSX)], capture_output=True, text=True)
    print("\n=== validate_excel.py ===")
    for line in val.stdout.splitlines():
        if any(k in line for k in ["Sheet:", "Errors:", "Warnings:", "EXCEL VALIDATION"]):
            print(line)
    if val.returncode != 0:
        sys.exit(val.returncode)


if __name__ == "__main__":
    main()
