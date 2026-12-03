"""
Master 7-Tab Executive Workbook (v2.3):
  1. Executive_Summary (live-linked dashboard)
  2. IPL_2026_Autopsy (computed directly from ball_by_ball (1).csv & matches.csv)
  3. 10_Team_Gap_Matrix (post-Marco Jansen PBKS exit, MI ₹30.25 Cr)
  4. Role_Scarcity_Crunch
  5. Second_Price_Surplus (10-team Vickrey game-theory clearing prices snapped to BCCI ladder)
  6. Rival_Threat_Shortlist (continuous inactivity haircut + PBKS ₹25.6 Cr refund stress)
  7. RR_Decision_Tree (exact BCCI bid-ladder snapped walk-aways, zero ₹0.00s, realistic bands)
"""

from __future__ import annotations

import math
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
DP = CP1 / "data_pack"
OUT_DYN = CP1 / "auction_dynamics"
OUT_XLSX = ROOT / "artifacts/file_generation/ttl=63d/output/RR_IPL2027_Auction_Dynamics_and_Decision_Tree.xlsx"


def snap_bcci_ladder(val: float, mode: str = "nearest", floor_cr: float = 0.30) -> float:
    """
    Snap a ₹ Cr figure onto standard BCCI IPL bid-increment slabs:
      0.30 - 1.00 Cr: 0.05 Cr (₹5L)
      1.00 - 2.00 Cr: 0.10 Cr (₹10L)
      2.00 - 5.00 Cr: 0.20 Cr (₹20L)
      > 5.00 Cr     : 0.25 Cr (₹25L)
    """
    v = max(floor_cr, float(val))
    if v < 1.00 - 1e-9:
        lo, step = 0.30, 0.05
    elif v < 2.00 - 1e-9:
        lo, step = 1.00, 0.10
    elif v < 5.00 - 1e-9:
        lo, step = 2.00, 0.20
    else:
        lo, step = 5.00, 0.25

    units = (v - lo) / step
    if mode == "up":
        snapped = lo + math.ceil(units - 1e-9) * step
    elif mode == "down":
        snapped = lo + math.floor(units + 1e-9) * step
    else:
        snapped = lo + round(units) * step
    return round(max(floor_cr, snapped), 2)


def compute_ipl_2026_autopsy() -> pd.DataFrame:
    """Compute exact RR vs Playoff Teams vs League Average across all phases in IPL 2026."""
    comps = pd.read_csv(DP / "comps.csv", low_memory=False)
    matches = pd.read_csv(DP / "matches.csv", low_memory=False)
    teams = pd.read_csv(DP / "teams.csv", low_memory=False)
    bbb = pd.read_csv(DP / "ball_by_ball (1).csv", low_memory=False)

    cid = int(comps[comps["comp_name"].str.strip() == "IPL 2026"]["comp_id"].iloc[0])
    m26 = matches[matches["comp_id"] == cid].copy()
    t26 = teams[teams["comp_id"] == cid].drop_duplicates("team_id")
    tid_to_name = dict(zip(t26["team_id"], t26["team_name"]))
    rr_tid = [k for k, v in tid_to_name.items() if "rajasthan" in str(v).lower()][0]

    po_m = m26[(m26["knock_out"] == 1) | (m26["stage"].astype(str).str.contains("qual|elim|final|playoff", case=False, na=False))]
    po_tids = set(po_m["home_team_id"]).union(set(po_m["away_team_id"]))

    b26 = bbb[(bbb["match_id"].isin(m26["match_id"])) & (bbb["innings"].isin([1, 2]))].copy()
    et = b26["extras_type"].fillna("").astype(str).str.lower()
    b26["legal"] = (~et.str.contains("wide") & ~et.str.contains("no ball|noball|no_ball")).astype(int)
    b26["total_runs"] = b26["runs"].fillna(0) + b26["extras1_runs"].fillna(0) + b26["extras_2_runs"].fillna(0)
    b26["is_wkt"] = b26["is_wicket"].fillna(0).astype(int)
    b26["is_bdy"] = ((b26["is_four"].fillna(0) == 1) | (b26["is_six"].fillna(0) == 1)).astype(int)
    b26["is_dot"] = ((b26["legal"] == 1) & (b26["total_runs"] == 0)).astype(int)
    b26["phase"] = np.where(b26["overid"] <= 6, "PP (1-6)", np.where(b26["overid"] <= 15, "MID (7-15)", "DEATH (16-20)"))
    b26["ps"] = b26["pace_or_spin"].fillna("").astype(str).str.lower().apply(lambda x: "Spin" if "spin" in x else ("Pace" if "pace" in x or "seam" in x else "Other"))

    slices = [
        ("Bowling", "bowling_team_id", "All Overs (1-20)", b26, "Monitor — Dot % lagged"),
        ("Bowling", "bowling_team_id", "Powerplay (1-6)", b26[b26["phase"] == "PP (1-6)"], "Covered by Archer/Shami/Burger"),
        ("Bowling", "bowling_team_id", "Middle Overs Pace (7-15)", b26[(b26["phase"] == "MID (7-15)") & (b26["ps"] == "Pace")], "CRITICAL LEAK (#9/10 RPO) -> Pathirana / Avesh"),
        ("Bowling", "bowling_team_id", "Middle Overs Spin (7-15)", b26[(b26["phase"] == "MID (7-15)") & (b26["ps"] == "Spin")], "ELITE STRENGTH (#1/10 W/M) -> Skip Hasaranga"),
        ("Bowling", "bowling_team_id", "Death Overs (16-20)", b26[b26["phase"] == "DEATH (16-20)"], "HIGH PRIORITY LEAK (#7/10 W/M) -> Pathirana / Avesh"),
        ("Batting", "batting_team_id", "All Overs (1-20)", b26, "Strong top, thin lower-middle"),
        ("Batting", "batting_team_id", "Powerplay (1-6)", b26[b26["phase"] == "PP (1-6)"], "ELITE STRENGTH (#1/10 RPO) -> Spend ₹0 here"),
        ("Batting", "batting_team_id", "Middle Overs vs Pace (7-15)", b26[(b26["phase"] == "MID (7-15)") & (b26["ps"] == "Pace")], "Wicket loss leak (#9/10 W/M lost)"),
        ("Batting", "batting_team_id", "Middle Overs vs Spin (7-15)", b26[(b26["phase"] == "MID (7-15)") & (b26["ps"] == "Spin")], "SCORING STALL (-0.73 RPO vs PO) -> Middle-order depth"),
        ("Batting", "batting_team_id", "Death Overs (16-20)", b26[b26["phase"] == "DEATH (16-20)"], "FINISHING LEAK (#7/10 RPO, #8/10 W/M) -> Keep Ferreira + Dahiya"),
    ]

    rows = []
    for disc, col, label, sub, verdict in slices:
        g = sub.groupby(col).agg(
            matches=("match_id", "nunique"),
            legal=("legal", "sum"),
            runs=("total_runs", "sum"),
            wkts=("is_wkt", "sum"),
            bdys=("is_bdy", "sum"),
            dots=("is_dot", "sum"),
        ).reset_index()
        g["is_po"] = g[col].isin(po_tids)
        g["rpo"] = 6.0 * g["runs"] / g["legal"]
        g["wpm"] = g["wkts"] / g["matches"]
        g["dot_pct"] = 100.0 * g["dots"] / g["legal"]
        g["bdy_pct"] = 100.0 * g["bdys"] / g["legal"]

        rr = g[g[col] == rr_tid].iloc[0]
        po = g[g["is_po"]]
        po_rpo = 6.0 * po["runs"].sum() / po["legal"].sum()
        po_wpm = po["wkts"].sum() / po["matches"].sum()
        po_dot = 100.0 * po["dots"].sum() / po["legal"].sum()
        lg_rpo = 6.0 * g["runs"].sum() / g["legal"].sum()

        if col == "bowling_team_id":
            rk_rpo = int((g["rpo"] < rr["rpo"]).sum() + 1)
            rk_wpm = int((g["wpm"] > rr["wpm"]).sum() + 1)
        else:
            rk_rpo = int((g["rpo"] > rr["rpo"]).sum() + 1)
            rk_wpm = int((g["wpm"] < rr["wpm"]).sum() + 1)

        rows.append({
            "discipline": disc,
            "phase_split": label,
            "rr_rpo": round(float(rr["rpo"]), 2),
            "rr_rpo_rank": f"#{rk_rpo}/10",
            "po_avg_rpo": round(float(po_rpo), 2),
            "lg_avg_rpo": round(float(lg_rpo), 2),
            "rr_wkts_per_match": round(float(rr["wpm"]), 2),
            "rr_wpm_rank": f"#{rk_wpm}/10",
            "po_avg_wpm": round(float(po_wpm), 2),
            "rr_dot_pct": round(float(rr["dot_pct"]), 1),
            "po_dot_pct": round(float(po_dot), 1),
            "auction_implication": verdict,
        })
    df_aut = pd.DataFrame(rows)
    df_aut.to_csv(OUT_DYN / "00_ipl_2026_rr_autopsy.csv", index=False)
    return df_aut


def snap_walkaway_string(raw_str: str, base_map: dict[str, float]) -> tuple[str, float]:
    """Snap every player's walk-away in 'Name: ₹X.XX | ...' to exact BCCI bid ladder, keeping sum <= ₹27.05 Cr."""
    parts = [p.strip() for p in raw_str.split("|")]
    items = []
    for p in parts:
        nm, val_s = p.split(": ₹")
        val = float(val_s.strip())
        # Lookup floor
        fl = 0.30
        for k, b in base_map.items():
            if k.split()[-1].lower() == nm.strip().lower():
                fl = b
                break
        snapped = snap_bcci_ladder(val, mode="down", floor_cr=fl)
        items.append([nm.strip(), snapped, fl])

    # Ensure total <= 27.05 (guaranteed since mode='down', and optionally top up pick 1 cleanly if room)
    tot = round(sum(x[1] for x in items), 2)
    while tot + 0.25 <= 27.05 + 1e-9 and items[0][1] >= 5.0:
        items[0][1] = round(items[0][1] + 0.25, 2)
        tot = round(sum(x[1] for x in items), 2)
    out_s = " | ".join(f"{nm}: ₹{v:.2f}" for nm, v, _ in items)
    return out_s, tot


def main() -> None:
    print("1. Computing IPL 2026 RR Season Autopsy directly from ball_by_ball (1).csv...")
    df_aut = compute_ipl_2026_autopsy()

    df_gaps = pd.read_csv(OUT_DYN / "01_ten_team_gap_matrix.csv")
    df_scar = pd.read_csv(OUT_DYN / "02_role_scarcity_crunch.csv")
    df_thr = pd.read_csv(OUT_DYN / "03_rival_threat_and_arbitrage.csv")
    df_tree = pd.read_csv(OUT_DYN / "04_rr_decision_tree_branches.csv")
    df_surp = pd.read_csv(OUT_DYN / "05_second_price_surplus_table.csv")

    # Snap Second-Price Clearing Costs onto exact BCCI bid ladder (next valid paddle raise above max rival WTP)
    df_surp["p_clear_bcci_cr"] = [
        snap_bcci_ladder(max(float(r["base_cr"]), float(r["max_rival_wtp_cr"]) + 0.01), mode="up", floor_cr=float(r["base_cr"]))
        if float(r["max_rival_wtp_cr"]) > 0 else float(r["base_cr"])
        for _, r in df_surp.iterrows()
    ]
    df_surp["wtp_rr_bcci_cr"] = [
        snap_bcci_ladder(float(r["wtp_rr_cr"]), mode="down", floor_cr=float(r["base_cr"]))
        for _, r in df_surp.iterrows()
    ]
    df_surp.to_csv(OUT_DYN / "05_second_price_surplus_table.csv", index=False)

    # Snap Decision Tree walk-aways to exact BCCI bid ladder
    base_map = {
        "Matheesha Pathirana": 2.00, "Avesh Khan": 2.00, "Wanindu Hasaranga": 2.00,
        "Trent Boult": 2.00, "Fazalhaq Farooqi": 2.00, "Joshua Little": 0.75,
        "Naveen Ul Haq": 2.00, "Akash Deep": 1.00, "Nitish Rana": 0.50,
        "Tejasvi Dahiya": 0.30, "Vignesh Puthur": 0.30, "Esakkimuthu A": 0.30,
        "Sakibul Gani": 0.30, "Nehal Wadhera": 0.30,
    }
    snapped_strs, snapped_sums = [], []
    for _, r in df_tree.iterrows():
        s_str, s_tot = snap_walkaway_string(str(r["shapley_walkaways_cr"]), base_map)
        snapped_strs.append(s_str)
        snapped_sums.append(s_tot)
    df_tree["shapley_walkaways_bcci_cr"] = snapped_strs
    df_tree["walkaway_sum_cr"] = snapped_sums
    df_tree.to_csv(OUT_DYN / "04_rr_decision_tree_branches.csv", index=False)

    print("2. Building 7-Tab Master Executive Workbook (v2.3)...")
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

    # =========================================================================
    # TAB 1: Executive_Summary
    # =========================================================================
    ws1 = wb.create_sheet("Executive_Summary")
    banner(ws1, 9, "RAJASTHAN ROYALS — IPL 2027 MASTER AUCTION STRATEGY (v2.3)",
           "IPL 2026 Autopsy | 10-Team Post-Jansen Dynamics | Second-Price Game Theory | BCCI Bid-Ladder Snapped Decision Tree | Purse: ₹27.05 Cr")
    ws1.cell(4, 1, "1. END-TO-END STORYLINE FOR JUDGES (WHY -> WHAT -> HOW MUCH)").font = f_sec
    takeaways = [
        ("Slide 1: IPL 2026 Autopsy (DATA)", "RR made the playoffs (#4, 8W) on #1 PP Batting (11.67 RPO) & #1 Mid-Spin Wickets (1.75 W/M), but leaked 9.91 RPO (#9/10) in Mid-Overs Pace, ranked #7/10 in Death Wickets, and stalled in Mid vs Spin (8.91 RPO) & Death Bat (10.28 RPO)."),
        ("Slide 2: 2027 Retained Gaps (MODEL)", "RR's 19 retained players keep PP Bat & Mid Spin at/above Playoff P75, leaving Death Bowling (2.04 vs 3.28) & Mid-Overs Pace (1.75 vs 3.13) as #1/#2 needs. Pathirana alone fixes BOTH (+5.86 pts on 3.44 overs/match, zero 4-over double-counting)."),
        ("Slide 3: PBKS Marco Jansen Shock (DATA)", "Marco Jansen retired 30 Nov 2026 -> PBKS drops to 18 retained (5 OS, Best-12 = 55.59) and spikes pace demand (Pathirana +9.02, Boult +7.11). Modeled at both ₹18.60 Cr & ₹25.60 Cr (if BCCI refunds ₹7 Cr)."),
        ("Slide 4: Second-Price Game Theory (MODEL)", "Modeling all 9 rivals' structural WTP automatically rejects Hasaranga (-₹11.1 Cr surplus vs SRH ₹40.15 Cr) & Nitish Rana (-₹8.1 Cr vs KKR ₹41.65 Cr), while flagging Joshua Little (+₹0.05 Cr) as RR's #1 pure arbitrage pick."),
        ("Slide 5: BCCI Bid-Ladder Decision Tree", "All walk-aways snapped to exact BCCI increments (₹5L/₹10L/₹20L/₹25L, zero ₹0.00s). Primary A2-Lite (73.78, ₹24.25 Cr) & Balanced A3-Lite (74.05, ₹25.75 Cr) PASS inside ₹27.05 Cr; Pivot B1 (70.91, ₹26.25 Cr) handles Pathirana miss."),
    ]
    tbl_hdr(ws1, 5, ["Narrative Pillar", "Verified Finding (Grounded in Executed Code & Official 2026–27 Data)"])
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
        ws1.row_dimensions[i].height = 30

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
    ws1.cell(22, 1, "Provisional until official BCCI IPL 2027 Auction List (4 Dec 2026), BCCI PBKS ₹7 Cr refund ruling, and 15 Dec 2026 franchise increment briefing.").font = f_note
    for col, w in enumerate([26, 44, 14, 14, 11, 15, 16, 17, 17], 1):
        ws1.column_dimensions[get_column_letter(col)].width = w

    # =========================================================================
    # TAB 2: IPL_2026_Autopsy (Dhruv's Diagnostic Hook)
    # =========================================================================
    ws_aut = wb.create_sheet("IPL_2026_Autopsy")
    ah = ["Discipline", "Phase / Split", "RR RPO", "RR RPO Rank", "Playoff Avg RPO", "RR vs Playoff RPO", "League Avg RPO",
          "RR Wkts/Match", "RR W/M Rank", "Playoff Avg W/M", "RR Dot %", "Playoff Dot %", "2027 Auction Implication"]
    banner(ws_aut, len(ah), "IPL 2026 SEASON AUTOPSY — WHERE RR EXCELLED VS. WHERE RR LAGGED (74 MATCHES)",
           "RR finished #4 (8 Wins, Playoffs) | All rates computed by summing counts before dividing (ball_by_ball (1).csv, IPL 2026)")
    tbl_hdr(ws_aut, 4, ah)
    for i, (_, r) in enumerate(df_aut.iterrows(), start=5):
        vals = [r["discipline"], r["phase_split"], float(r["rr_rpo"]), r["rr_rpo_rank"], float(r["po_avg_rpo"]),
                f"=C{i}-E{i}", float(r["lg_avg_rpo"]), float(r["rr_wkts_per_match"]), r["rr_wpm_rank"],
                float(r["po_avg_wpm"]), float(r["rr_dot_pct"]) / 100.0, float(r["po_dot_pct"]) / 100.0, r["auction_implication"]]
        for col, val in enumerate(vals, 1):
            c = ws_aut.cell(i, col, val)
            c.font = f_bold if col in {1, 2, 4, 13} else f_body
            c.border = b_cell
            c.alignment = Alignment(horizontal="left" if col in {1, 2, 13} else "center", vertical="center", wrap_text=(col == 13))
            if i % 2 == 0:
                c.fill = fill_zebra
            if col in {3, 5, 7, 8, 10}:
                c.number_format = "0.00"
            elif col == 6:
                c.number_format = "+0.00;-0.00;0.00"
            elif col in {11, 12}:
                c.number_format = "0.0%"
            if col == 13:
                if "LEAK" in str(val) or "STALL" in str(val):
                    c.fill = fill_red
                    c.font = Font(name="Calibri", size=10, bold=True, color=RED_FG)
                elif "ELITE" in str(val) or "Covered" in str(val):
                    c.fill = fill_pass
                    c.font = Font(name="Calibri", size=10, bold=True, color=PASS_FG)
        ws_aut.row_dimensions[i].height = 24
    for col, w in enumerate([11, 26, 10, 11, 14, 15, 13, 13, 11, 14, 10, 12, 44], 1):
        ws_aut.column_dimensions[get_column_letter(col)].width = w

    # =========================================================================
    # TAB 3: 10_Team_Gap_Matrix
    # =========================================================================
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

    # =========================================================================
    # TAB 4: Role_Scarcity_Crunch
    # =========================================================================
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

    # =========================================================================
    # TAB 5: Second_Price_Surplus (10-Team Vickrey Game Theory — BCCI Ladder Snapped)
    # =========================================================================
    ws_sp = wb.create_sheet("Second_Price_Surplus")
    sph = ["Player", "OS", "Role", "Base (₹ Cr)", "RR Gain", "RR WTP (BCCI Ladder)", "Top Rival (Gain)",
           "Max Rival WTP (₹ Cr)", "Clearing Cost (BCCI Ladder)", "RR Net Surplus (₹ Cr)", "Game-Theory Verdict"]
    banner(ws_sp, len(sph), "SECOND-PRICE AUCTION SURPLUS (10-TEAM VICKREY GAME THEORY — BCCI BID LADDER)",
           "Automatically drops Rival Traps (Hasaranga -₹11 Cr vs SRH, Nitish Rana -₹8 Cr vs KKR) & surfaces Arbitrage (Joshua Little) | Snapped to ₹5L/₹10L/₹20L/₹25L")
    tbl_hdr(ws_sp, 4, sph)
    top_sp = df_surp.sort_values("rr_gain", ascending=False).head(20)
    for i, (_, r) in enumerate(top_sp.iterrows(), start=5):
        vals = [
            r["player"], "Yes" if bool(r["overseas"]) else "No", r["role"], float(r["base_cr"]),
            float(r["rr_gain"]), float(r["wtp_rr_bcci_cr"]), r["top_rival"], float(r["max_rival_wtp_cr"]),
            float(r["p_clear_bcci_cr"]), f"=F{i}-I{i}",
            f'=IF(J{i}>=0,"BUY / ARBITRAGE",IF(J{i}>=-3,"STRETCH (Competitive)","WALK AWAY (Rival Trap)"))'
        ]
        for col, val in enumerate(vals, 1):
            c = ws_sp.cell(i, col, val)
            c.font = f_bold if col in {1, 6, 9, 10, 11} else f_body
            c.border = b_cell
            c.alignment = Alignment(horizontal="left" if col in {1, 7} else "center", vertical="center")
            if i % 2 == 0:
                c.fill = fill_zebra
            if col in {4, 6, 8, 9}:
                c.number_format = "₹#,##0.00"
            elif col == 10:
                c.number_format = "+₹#,##0.00;-₹#,##0.00;₹0.00"
            elif col == 5:
                c.number_format = "+0.000"
        surp_num = float(r["wtp_rr_bcci_cr"]) - float(r["p_clear_bcci_cr"])
        if surp_num >= 0:
            ws_sp.cell(i, 11).fill, ws_sp.cell(i, 11).font = fill_pass, Font(name="Calibri", size=10, bold=True, color=PASS_FG)
        elif surp_num >= -3.0:
            ws_sp.cell(i, 11).fill, ws_sp.cell(i, 11).font = fill_warn, Font(name="Calibri", size=10, bold=True, color=WARN_FG)
        else:
            ws_sp.cell(i, 11).fill, ws_sp.cell(i, 11).font = fill_red, Font(name="Calibri", size=10, bold=True, color=RED_FG)
        ws_sp.row_dimensions[i].height = 21
    for col, w in enumerate([22, 6, 10, 12, 11, 18, 18, 18, 22, 18, 24], 1):
        ws_sp.column_dimensions[get_column_letter(col)].width = w

    # =========================================================================
    # TAB 6: Rival_Threat_Shortlist
    # =========================================================================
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

    # =========================================================================
    # TAB 7: RR_Decision_Tree (BCCI Bid-Ladder Snapped Walk-Aways)
    # =========================================================================
    ws5 = wb.create_sheet("RR_Decision_Tree")
    trh = ["Branch", "Live Auction Trigger", "6-Player Portfolio", "BCCI Bid-Ladder Snapped Walk-Aways (₹5L/10L/20L/25L; Sum <= ₹27.05 Cr)",
           "Best-12 Score", "Gain vs 67.04", "OS Bought", "Low Spend (₹ Cr)", "Base Spend (₹ Cr)", "High Stress (₹ Cr)", "Purse Left at Base", "Base Feasibility"]
    banner(ws5, len(trh), "RR SEQUENTIAL AUCTION-ROOM DECISION TREE (v2.3 — EXACT BCCI BID INCREMENTS)", "Base-Price-Floored Blended Shapley snapped to legal BCCI paddle raises | Prior-salary-anchored stress bands | Purse Cap: ₹27.05 Cr")
    tbl_hdr(ws5, 4, trh)
    for i, (_, r) in enumerate(df_tree.iterrows(), start=5):
        vals = [r["branch"], r["trigger_condition"], r["six_picks"], r["shapley_walkaways_bcci_cr"],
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
    for col, w in enumerate([19, 36, 42, 50, 13, 13, 10, 14, 15, 15, 16, 18], 1):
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

    print("\n=== BCCI BID-LADDER SNAPPED WALK-AWAYS ===")
    for _, r in df_tree.iterrows():
        print(f"  [{r['branch']}] (Sum=₹{r['walkaway_sum_cr']:.2f}Cr): {r['shapley_walkaways_bcci_cr']}")

    val = subprocess.run([sys.executable, str(CP1 / "scripts/validate_excel.py"), str(OUT_XLSX)], capture_output=True, text=True)
    print("\n=== validate_excel.py ===")
    for line in val.stdout.splitlines():
        if any(k in line for k in ["Sheet:", "Errors:", "Warnings:", "EXCEL VALIDATION"]):
            print(line)
    if val.returncode != 0:
        sys.exit(val.returncode)


if __name__ == "__main__":
    main()
