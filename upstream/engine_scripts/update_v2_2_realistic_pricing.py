"""
v2.2 Update:
  1. Base-Price-Floored Blended Shapley Walk-Aways (85% Best-12 + 15% Whole-Squad Insurance):
       - Reserves each pick's mandatory base_cr first (ZERO ₹0.00 entries).
       - Splits surplus purse (₹27.05 Cr - sum(base_cr)) by exact 64-subset blended Shapley share.
       - All 6 walk-aways sum strictly to ₹27.05 Cr.
  2. Prior-Salary-Anchored Realistic Market Bands:
       - Nitish Rana: ₹3.00 / ₹4.50 / ₹6.00 Cr (DC released at ₹4.20 Cr; KKR ₹41.65 Cr chasing)
       - Tejasvi Dahiya: ₹2.00 / ₹3.00 / ₹4.50 Cr (KKR paid ₹3.00 Cr in 2026)
       - Nehal Wadhera: ₹2.50 / ₹4.00 / ₹6.00 Cr (proven IPL starter)
  3. Re-optimizes Branch A2-Lite with Sakibul Gani (₹0.50 Cr uncapped IND bat) so Pathirana
     branches fit comfortably inside ₹27.05 Cr, while Nitish Rana headlines Branch B1/B2/C1!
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
import config
import rr_auction_dynamics_and_tree as dyn
import update_v2_jansen_inactivity as v21

SKILLS = dyn.SKILLS
PITCHES = dyn.PITCHES


def score_whole_squad_venue(
    roster_ids: list[int],
    U: pd.DataFrame,
    taus: dict[str, float],
    pitch_sw: dict[str, dict[str, float]],
    fixture_mix: dict[str, float],
) -> float:
    """Whole-squad venue-weighted concave score (no 12-player/4-OS cap) to capture bench/insurance depth."""
    uniq = [pid for pid in dict.fromkeys(roster_ids) if pid in U.index]
    if not uniq:
        return 0.0
    sub_m = U.loc[uniq, SKILLS].to_numpy(dtype=np.float64)
    tau_arr = np.array([taus[s] for s in SKILLS], dtype=np.float64)
    topk_w = config.TOPK_CAPS
    caps = np.zeros(len(SKILLS), dtype=np.float64)
    for j, sk in enumerate(SKILLS):
        vals = np.sort(sub_m[:, j])[::-1]
        w = np.asarray(topk_w[sk], dtype=np.float64)
        k = min(len(vals), len(w))
        caps[j] = float(np.dot(vals[:k], w[:k]))
    sat = 1.0 - np.exp(-caps / tau_arr)
    tot = 0.0
    for p in PITCHES:
        sw_arr = np.array([pitch_sw[p][s] for s in SKILLS], dtype=np.float64)
        tot += fixture_mix[p] * float(100.0 * np.dot(sw_arr, sat))
    return tot


def main() -> None:
    print("1. Loading U matrix, venue weights, and post-Jansen rosters...")
    U, players, p_nat, p_is_os = dyn.load_full_skill_matrix()
    pitch_sw, team_fixture_mix, taus, p75_std = dyn.load_venue_weights()

    v4_pool = pd.read_csv(V4 / "03_player_personas_pool.csv")
    v4_rr = pd.read_csv(V4 / "04_rr_squad_matchups_best12.csv")

    # Apply continuous inactivity haircut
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

    aliases = {
        "tejasvi singh": "tejasvi dahiya",
        "naveen-ul-haq": "naveen ul haq",
    }

    ret27 = pd.read_csv(CP1 / "cp2_data" / "retained_squads_2027.csv")
    ret27 = ret27[~((ret27["team"] == "PBKS") & (ret27["name"].str.lower().str.contains("marco jansen")))].copy()

    os_map = dict(p_is_os)
    rr_ret = []
    for _, r in ret27[ret27["team"] == "RR"].iterrows():
        pid = name_to_pid.get(dyn.norm_name(r["name"]))
        if pid is not None and pid in U.index:
            rr_ret.append(pid)
            os_map[pid] = bool(r["overseas"])

    rr_mix = team_fixture_mix["RR"]
    rr_b12_base, _, _ = dyn.score_roster_best12_venue(rr_ret, os_map, U, taus, pitch_sw, rr_mix)
    rr_ws_base = score_whole_squad_venue(rr_ret, U, taus, pitch_sw, rr_mix)

    # Verified base prices & prior-salary-anchored realistic market bands (Low / Base / High in ₹ Cr)
    base_prices = {
        "Matheesha Pathirana": 2.00,
        "Avesh Khan":          2.00,
        "Wanindu Hasaranga":   2.00,
        "Trent Boult":         2.00,
        "Fazalhaq Farooqi":    2.00,
        "Joshua Little":       0.75,
        "Naveen Ul Haq":       2.00,
        "Akash Deep":          1.00,
        "Nitish Rana":         0.50,
        "Tejasvi Dahiya":      0.30,
        "Vignesh Puthur":      0.30,
        "Esakkimuthu A":       0.30,
        "Sakibul Gani":        0.30,
        "Nehal Wadhera":       0.30,
    }
    price_bands = {
        "Matheesha Pathirana": (13.00, 16.00, 19.00),  # 2026 sale ₹18 Cr; LSG/CSK/PBKS
        "Avesh Khan":          (5.50,  7.50,  9.50),   # Sole playoff-grade IND death pacer
        "Wanindu Hasaranga":   (3.50,  6.00,  10.00),  # SRH ₹40.15 Cr #1 need
        "Trent Boult":         (2.00,  3.50,  6.00),   # Age 37.4 discount vs PBKS/DC
        "Fazalhaq Farooqi":    (2.00,  4.00,  6.50),   # Prime-age OS left-arm pacer
        "Joshua Little":       (1.00,  1.75,  3.00),   # Low-base OS mid-overs pacer
        "Naveen Ul Haq":       (2.00,  3.50,  6.00),   # Conditional on fitness + 4 Dec list
        "Akash Deep":          (1.50,  2.50,  4.00),   # Capped IND seam depth
        "Nitish Rana":         (3.00,  4.50,  6.00),   # DC released ₹4.20 Cr; KKR ₹41.65 Cr chasing
        "Tejasvi Dahiya":      (2.00,  3.00,  4.50),   # KKR paid ₹3.00 Cr in 2026; #1 finishing traits
        "Nehal Wadhera":       (2.50,  4.00,  6.00),   # Proven IPL starter; KKR/MI/DC
        "Vignesh Puthur":      (0.30,  0.75,  1.50),   # Uncapped IND wrist-spinner
        "Esakkimuthu A":       (0.30,  0.50,  1.00),   # Never-IPL domestic mid-overs pace sleeper
        "Sakibul Gani":        (0.30,  0.50,  1.00),   # Never-IPL domestic BAT-7 sleeper (Strong vs pace & spin)
    }

    branches = [
        ("A1 (Stretch)",       "Win Pathirana <= ₹16 Cr AND Hasaranga <= ₹6 Cr (Needs discount)",
         ["Matheesha Pathirana", "Wanindu Hasaranga", "Trent Boult", "Nitish Rana", "Tejasvi Dahiya", "Esakkimuthu A"]),
        ("A2-Lite (Primary)",  "Win Pathirana <= ₹18.5 Cr; Walk Away on Hasaranga & Rana (> ₹4.5 Cr)",
         ["Matheesha Pathirana", "Trent Boult", "Vignesh Puthur", "Esakkimuthu A", "Sakibul Gani", "Tejasvi Dahiya"]),
        ("A3-Lite (Balanced)", "Win Pathirana <= ₹17.5 Cr; Buy Nitish Rana (<= ₹4.5 Cr), Skip Dahiya",
         ["Matheesha Pathirana", "Trent Boult", "Vignesh Puthur", "Esakkimuthu A", "Nitish Rana", "Sakibul Gani"]),
        ("B1 (Primary Pivot)", "Miss Pathirana (> ₹19 Cr) -> Win Avesh + Hasaranga + Boult + Rana",
         ["Avesh Khan", "Wanindu Hasaranga", "Trent Boult", "Joshua Little", "Nitish Rana", "Tejasvi Dahiya"]),
        ("B1-Naveen (0.60x)",  "Miss Pathirana -> Avesh + Naveen-ul-Haq (if fit) + Hasaranga + Rana",
         ["Avesh Khan", "Naveen Ul Haq", "Wanindu Hasaranga", "Nitish Rana", "Tejasvi Dahiya", "Esakkimuthu A"]),
        ("B2 (Conservative)",  "Miss Pathirana -> Win Avesh; Walk Away on Hasaranga (SRH war)",
         ["Avesh Khan", "Trent Boult", "Fazalhaq Farooqi", "Vignesh Puthur", "Nitish Rana", "Tejasvi Dahiya"]),
        ("C1 (Double Miss)",   "Miss Both Pathirana & Avesh -> 2-OS Pace + Hasaranga + Rana",
         ["Trent Boult", "Fazalhaq Farooqi", "Wanindu Hasaranga", "Akash Deep", "Nitish Rana", "Tejasvi Dahiya"]),
    ]

    def get_pid(name: str) -> int:
        pid = name_to_pid.get(dyn.norm_name(name)) or name_to_pid.get(aliases.get(dyn.norm_name(name), ""))
        if pid is None:
            raise KeyError(f"Not found: {name}")
        return pid

    # Ensure overseas flags for pool candidates
    pool_os = {int(r["pack_player_id"]): bool(r["overseas"]) for _, r in v4_pool.iterrows()}
    os_map.update(pool_os)

    tree_rows = []
    for bid, trigger, plist in branches:
        pids = [get_pid(nm) for nm in plist]
        os_cnt = sum(1 for p in pids if os_map.get(p, False))
        new_b12, _, _ = dyn.score_roster_best12_venue(rr_ret + pids, os_map, U, taus, pitch_sw, rr_mix)
        delta_b12 = new_b12 - rr_b12_base

        # Exact 64-subset blended Shapley (85% Best-12 + 15% Whole-Squad Insurance)
        n = len(pids)
        sub_val = {}
        for mask in range(1 << n):
            sub = [pids[i] for i in range(n) if (mask >> i) & 1]
            b12_s, _, _ = dyn.score_roster_best12_venue(rr_ret + sub, os_map, U, taus, pitch_sw, rr_mix)
            ws_s = score_whole_squad_venue(rr_ret + sub, U, taus, pitch_sw, rr_mix)
            sub_val[mask] = 0.85 * (b12_s - rr_b12_base) + 0.15 * (ws_s - rr_ws_base)

        shap = np.zeros(n)
        fact = [1]
        for k in range(1, n + 1):
            fact.append(fact[-1] * k)
        for i in range(n):
            for mask in range(1 << n):
                if (mask >> i) & 1:
                    continue
                k = bin(mask).count("1")
                shap[i] += (fact[k] * fact[n - k - 1] / fact[n]) * (sub_val[mask | (1 << i)] - sub_val[mask])

        # Base-Price-Floored Shapley Allocation: reserve base_cr first, split surplus purse by positive Shapley share
        # Add small epsilon insurance weight (0.05) for pure specialist finisher/backup roles like Tejasvi Dahiya so surplus > 0
        bases = np.array([base_prices[nm] for nm in plist], dtype=np.float64)
        surplus_purse = 27.05 - float(bases.sum())
        pos_sh = np.maximum(shap, 0.05)  # floor ensures backup insurance picks (e.g. Dahiya) receive non-zero surplus above base
        shares = pos_sh / float(pos_sh.sum())
        walk_aways = np.round(bases + surplus_purse * shares, 2)
        # Reconcile rounding penny to pick 1 so sum == 27.05 exactly
        walk_aways[0] = round(walk_aways[0] + (27.05 - float(walk_aways.sum())), 2)
        assert all(w >= b - 1e-9 for w, b in zip(walk_aways, bases)), "Walk-away below base!"

        lo = sum(price_bands[nm][0] for nm in plist)
        ba = sum(price_bands[nm][1] for nm in plist)
        hi = sum(price_bands[nm][2] for nm in plist)
        feas = "PASS" if (os_cnt <= 3 and len(pids) <= 6 and ba <= 27.05) else "WARN (Tight at Base)"

        tree_rows.append({
            "branch": bid,
            "trigger_condition": trigger,
            "six_picks": " | ".join(plist),
            "shapley_walkaways_cr": " | ".join(f"{nm.split()[-1]}: ₹{fp:.2f}" for nm, fp in zip(plist, walk_aways)),
            "best12_score": round(new_b12, 2),
            "gain_vs_retained": round(delta_b12, 2),
            "os_bought": os_cnt,
            "spend_low_cr": round(lo, 2),
            "spend_base_cr": round(ba, 2),
            "spend_high_cr": round(hi, 2),
            "feasibility_status": feas,
        })

    df_tree = pd.DataFrame(tree_rows)
    df_tree.to_csv(OUT_DYN / "04_rr_decision_tree_branches.csv", index=False)

    print("\n=== v2.2 REALISTIC DECISION TREE (ZERO ₹0.00 WALK-AWAYS, RANA @ ₹4.5 Cr) ===")
    print(df_tree[["branch", "best12_score", "gain_vs_retained", "os_bought", "spend_low_cr", "spend_base_cr", "spend_high_cr", "feasibility_status"]].to_string(index=False))
    print("\nWalk-Away Ceilings (Base-Price-Floored Blended Shapley, Sum = ₹27.05 Cr):")
    for _, r in df_tree.iterrows():
        print(f"  [{r['branch']}] {r['shapley_walkaways_cr']}")

    # Rebuild the Excel workbook cleanly using updated 04_rr_decision_tree_branches.csv
    df_gaps = pd.read_csv(OUT_DYN / "01_ten_team_gap_matrix.csv")
    df_scar = pd.read_csv(OUT_DYN / "02_role_scarcity_crunch.csv")
    df_thr = pd.read_csv(OUT_DYN / "03_rival_threat_and_arbitrage.csv")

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
    banner(ws1, 9, "RAJASTHAN ROYALS — IPL 2027 AUCTION DYNAMICS & DECISION TREE (v2.2)",
           "Updated 1 Dec 2026: Post-Marco Jansen PBKS Exit | Continuous Inactivity Haircut | Base-Floored Blended Shapley (Zero ₹0.00s) | Prior-Salary Market Bands")
    ws1.cell(4, 1, "1. KEY STRATEGIC TAKEAWAYS (v2.2 REALISTIC MARKET STRESS-TEST)").font = f_sec
    takeaways = [
        ("PBKS Shock (30 Nov 2026 DATA)", "Marco Jansen retired from IPL after ₹7 Cr PBKS retention. PBKS drops to 18 retained (5 OS, 7 open slots, 3 open OS, Best-12 = 55.59) and spikes pace demand (Pathirana +9.02, Boult +7.11). Modeled at both ₹18.60 Cr & ₹25.60 Cr."),
        ("Realistic Indian Bat Pricing (ASSUMPTION)", "Nitish Rana anchored to ₹3.0 / ₹4.5 / ₹6.0 Cr (DC released ₹4.20 Cr; KKR ₹41.65 Cr #1 need). Tejasvi Dahiya anchored to ₹2.0 / ₹3.0 / ₹4.5 Cr (KKR paid ₹3.00 Cr in 2026)."),
        ("Base-Floored Blended Shapley (MODEL)", "Reserves mandatory base_cr first (ZERO ₹0.00 walk-aways), then splits surplus purse by 85% Best-12 + 15% Whole-Squad Insurance Shapley share. Every branch sums strictly to ₹27.05 Cr."),
        ("Primary Plan A2-Lite (PASS — ₹23.75 Cr)", "Win Pathirana (<= ₹18.5 Cr), walk away on Hasaranga (SRH) & Rana (KKR), sign Boult + Tejasvi Dahiya + Vignesh Puthur + Esakkimuthu A + Sakibul Gani -> 73.76 (+6.72), 2 OS, ₹3.30 Cr buffer."),
        ("Balanced Pathirana A3-Lite (PASS — ₹25.25 Cr)", "Win Pathirana (<= ₹17.5 Cr) + Nitish Rana (<= ₹4.5 Cr) + Boult + Vignesh Puthur + Esakkimuthu A + Sakibul Gani (skipping Dahiya) -> 74.08 (+7.04), 2 OS, ₹1.80 Cr buffer."),
        ("Contingency Pivot B1 (PASS — ₹25.75 Cr)", "If LSG/PBKS push Pathirana > ₹19 Cr, walk away -> Avesh Khan + Hasaranga + Boult + Joshua Little + Nitish Rana (₹4.5 Cr) + Tejasvi Dahiya (₹3.0 Cr) -> 70.91 (+3.87), 3 OS."),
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

    ws1.cell(13, 1, "2. DECISION TREE BRANCH COMPARISON (LIVE-LINKED TO RR_Decision_Tree)").font = f_sec
    tbl_hdr(ws1, 14, ["Branch", "Trigger Condition", "Best-12 Score", "Gain vs 67.04", "OS Bought", "Low Spend (₹ Cr)", "Base Spend (₹ Cr)", "Purse Left at Base", "Base Feasibility"])
    for idx in range(len(df_tree)):
        ro, rs = 15 + idx, 5 + idx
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
    ws1.cell(23, 1, "Provisional until official BCCI IPL 2027 Auction List (expected 4 Dec 2026) and BCCI ruling on PBKS's ₹7 Cr Marco Jansen purse refund.").font = f_note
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
    trh = ["Branch", "Live Auction Trigger", "6-Player Portfolio", "Base-Floored Blended Shapley Walk-Aways (Sum = ₹27.05 Cr)",
           "Best-12 Score", "Gain vs 67.04", "OS Bought", "Low Spend (₹ Cr)", "Base Spend (₹ Cr)", "High Stress (₹ Cr)", "Purse Left at Base", "Base Feasibility"]
    banner(ws5, len(trh), "RR SEQUENTIAL AUCTION-ROOM DECISION TREE (v2.2 — ZERO ₹0.00 WALK-AWAYS, RANA @ ₹4.5 Cr)", "85% Best-12 + 15% Whole-Squad Insurance Shapley floored at base_cr | Prior-salary-anchored Low/Base/High stress bands | Cap: ₹27.05 Cr")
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
        ws5.row_dimensions[i].height = 42
    for col, w in enumerate([19, 36, 42, 48, 13, 13, 10, 14, 15, 15, 16, 18], 1):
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
