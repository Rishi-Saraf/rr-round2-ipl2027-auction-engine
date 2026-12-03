"""
Update RR decision tree with PASS-verified A2-Lite & A3-Lite branches,
and build the judge-ready Excel Executive Workbook:
  RR_IPL2027_Auction_Dynamics_and_Decision_Tree.xlsx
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
OUT_DYN = CP1 / "auction_dynamics"
OUT_XLSX = ROOT / "artifacts/file_generation/ttl=63d/output/RR_IPL2027_Auction_Dynamics_and_Decision_Tree.xlsx"
OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)

# 1. Patch branches in rr_auction_dynamics_and_tree.py to include PASS-verified A2-Lite & A3-Lite
script_p = CP1 / "scripts/rr_auction_dynamics_and_tree.py"
txt = script_p.read_text(encoding="utf-8")

old_branches = '''        (
            "A2",
            "Win Pathirana <= ₹19.2 Cr; Walk Away on Hasaranga (> ₹6 Cr)",
            ["Matheesha Pathirana", "Trent Boult", "Fazalhaq Farooqi", "Vignesh Puthur", "Nitish Rana", "Tejasvi Dahiya"],
        ),
        (
            "A3",
            "Win Pathirana <= ₹19.2 Cr (Balanced >=3 Batters + IND Pace)",
            ["Matheesha Pathirana", "Trent Boult", "Akash Deep", "Nitish Rana", "Tejasvi Dahiya", "Nehal Wadhera"],
        ),'''

new_branches = '''        (
            "A2-Lite (Primary)",
            "Win Pathirana <= ₹18.5 Cr; Walk Away on Hasaranga (SRH war)",
            ["Matheesha Pathirana", "Trent Boult", "Vignesh Puthur", "Esakkimuthu A", "Nitish Rana", "Tejasvi Dahiya"],
        ),
        (
            "A3-Lite (Balanced)",
            "Win Pathirana <= ₹18.5 Cr; >=3 Batters + IND Pace Depth",
            ["Matheesha Pathirana", "Trent Boult", "Esakkimuthu A", "Nitish Rana", "Tejasvi Dahiya", "Nehal Wadhera"],
        ),'''

if old_branches in txt:
    txt = txt.replace(old_branches, new_branches)
    script_p.write_text(txt, encoding="utf-8")
    print("Updated A2-Lite and A3-Lite branches in rr_auction_dynamics_and_tree.py")

# 2. Re-run rr_auction_dynamics_and_tree.py to refresh CSVs with exact Shapley & Best-12 scores
res = subprocess.run([sys.executable, str(script_p)], capture_output=True, text=True, check=True)
print(res.stdout[-2200:])

# 3. Load refreshed CSVs
df_gaps = pd.read_csv(OUT_DYN / "01_ten_team_gap_matrix.csv")
df_scar = pd.read_csv(OUT_DYN / "02_role_scarcity_crunch.csv")
df_thr = pd.read_csv(OUT_DYN / "03_rival_threat_and_arbitrage.csv")
df_tree = pd.read_csv(OUT_DYN / "04_rr_decision_tree_branches.csv")

# 4. Build polished Excel workbook with live formulas
wb = openpyxl.Workbook()
wb.remove(wb.active)

# RR Pink / Navy executive palette
NAVY = "1B2A4A"
PINK = "E91E63"
SUB_BG = "EEF2F8"
ZEBRA = "F9FAFC"
PASS_BG = "E8F5E9"
PASS_FG = "1B5E20"
WARN_BG = "FFF8E1"
WARN_FG = "E65100"
RED_BG = "FFEBEE"
RED_FG = "B71C1C"
BORDER_CLR = "D0D7E2"

thin = Side(border_style="thin", color=BORDER_CLR)
med_navy = Side(border_style="medium", color=NAVY)
border_cell = Border(left=thin, right=thin, top=thin, bottom=thin)
border_total = Border(top=med_navy, bottom=med_navy, left=thin, right=thin)

f_title = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
f_sub = Font(name="Calibri", size=10, italic=True, color="E0E6F0")
f_sec = Font(name="Calibri", size=11, bold=True, color=NAVY)
f_hdr = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
f_body = Font(name="Calibri", size=10, color="1F2937")
f_bold = Font(name="Calibri", size=10, bold=True, color="1F2937")
f_note = Font(name="Calibri", size=9, italic=True, color="4B5563")

fill_navy = PatternFill("solid", fgColor=NAVY)
fill_pink = PatternFill("solid", fgColor=PINK)
fill_sub = PatternFill("solid", fgColor=SUB_BG)
fill_zebra = PatternFill("solid", fgColor=ZEBRA)
fill_pass = PatternFill("solid", fgColor=PASS_BG)
fill_warn = PatternFill("solid", fgColor=WARN_BG)
fill_red = PatternFill("solid", fgColor=RED_BG)


def style_banner(ws, max_col: int, title: str, subtitle: str) -> None:
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max_col)
    c1 = ws.cell(1, 1, title)
    c2 = ws.cell(2, 1, subtitle)
    c1.font = f_title
    c2.font = f_sub
    c1.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    c2.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    for col in range(1, max_col + 1):
        ws.cell(1, col).fill = fill_navy
        ws.cell(2, col).fill = fill_navy
    ws.row_dimensions[1].height = 28
    ws.row_dimensions[2].height = 19
    ws.views.sheetView[0].showGridLines = True


def style_table_header(ws, row: int, headers: list[str], fill=fill_navy) -> None:
    ws.row_dimensions[row].height = 24
    for idx, h in enumerate(headers, 1):
        c = ws.cell(row, idx, h)
        c.font = f_hdr
        c.fill = fill
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border_cell


# =========================================================================
# SHEET 1: Executive_Summary
# =========================================================================
ws1 = wb.create_sheet("Executive_Summary")
style_banner(
    ws1, 9,
    "RAJASTHAN ROYALS — IPL 2027 AUCTION DYNAMICS & DECISION TREE",
    "SupeRR Selector S2 Round 2 | Provisional Pre-4 Dec List | Purse: ₹27.05 Cr | 6 Open Slots (Max 3 OS) | All Figures Grounded in Executed Code"
)

ws1.cell(4, 1, "1. STRATEGIC AUCTION-ROOM TAKEAWAYS (LAYER 3 + LAYER 5)").font = f_sec
takeaways = [
    ("4-OS Playing-XII Leverage (DATA/MODEL)", "8 of 10 franchises already have 4 overseas starters in their retained Best-12. Only RR (3 OS) and SRH (3 OS) have an open Playing-XII OS slot without benching a retained starter."),
    ("Exact Rival Threats (MODEL)", "LSG (₹47.45 Cr, #1 need: Death Bowling) is RR's #1 threat on Pathirana (+4.08) & Avesh (+1.72). SRH (₹40.15 Cr, open OS XI slot) is the #1 threat on Hasaranga (+4.83). KKR (₹41.65 Cr) leads on Nitish Rana (+1.87)."),
    ("Purse Leverage vs. PBKS (DATA/MODEL)", "PBKS (₹18.60 Cr, weakest Best-12 at 56.84) chases the exact same pacers (Pathirana, Boult, Avesh), but RR out-purses PBKS by ₹8.45 Cr."),
    ("Market Regimes (MODEL)", "BIDDING WAR: Death Pace (1.67 ratio, 1 IND), Mid Pace (1.50), Middle/Death Bat (3.5–8.0). BUYER'S MARKET: PP Pace (0.64) & Backup WK (0.25, 20 IND). Never overpay early for PP pace or backup WK."),
    ("Primary Recommendation (MODEL)", "Branch A2-Lite (Win Pathirana <= ₹18.5 Cr, walk away on Hasaranga vs SRH, sign Boult + Vignesh Puthur + Esakkimuthu A + Nitish Rana + Tejasvi Dahiya): Best-12 jumps 67.04 -> 74.08 (+7.04) within ₹27.05 Cr."),
    ("Contingency Pivot (MODEL)", "Branch B1 (If LSG pushes Pathirana > ₹19.2 Cr, walk away & drain LSG): Win Avesh Khan (<= ₹10.17 Cr) + Hasaranga + Boult + Joshua Little + Nitish Rana + Tejasvi Dahiya -> 70.91 (+3.87) at ₹22.75 Cr base."),
]
style_table_header(ws1, 5, ["Insight Pillar", "Verified Finding (Grounded in 10-Team Retained Rosters & Checkpoint 1.1 9-Skill Engine)"])
ws1.merge_cells("B5:I5")
for i, (k, v) in enumerate(takeaways, start=6):
    ws1.merge_cells(start_row=i, start_column=2, end_row=i, end_column=9)
    c_k = ws1.cell(i, 1, k)
    c_v = ws1.cell(i, 2, v)
    c_k.font = f_bold
    c_v.font = f_body
    c_k.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    c_v.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    fill_r = fill_zebra if i % 2 == 0 else PatternFill(fill_type=None)
    for col in range(1, 10):
        cell = ws1.cell(i, col)
        cell.border = border_cell
        if fill_r.fill_type:
            cell.fill = fill_r
    ws1.row_dimensions[i].height = 28

# Live-linked Decision Tree Overview Table on Executive Summary
ws1.cell(13, 1, "2. DECISION TREE BRANCH COMPARISON (LIVE-LINKED TO RR_Decision_Tree)").font = f_sec
sum_headers = ["Branch", "Trigger Condition", "Best-12 Score", "Gain vs 67.04", "OS Bought", "Low Spend (₹ Cr)", "Base Spend (₹ Cr)", "Purse Left at Base", "Base Feasibility"]
style_table_header(ws1, 14, sum_headers)
for idx in range(len(df_tree)):
    r_out = 15 + idx
    r_src = 5 + idx
    ws1.cell(r_out, 1, f"=RR_Decision_Tree!A{r_src}").font = f_bold
    ws1.cell(r_out, 2, f"=RR_Decision_Tree!B{r_src}").font = f_body
    ws1.cell(r_out, 3, f"=RR_Decision_Tree!E{r_src}").number_format = "0.00"
    ws1.cell(r_out, 4, f"=RR_Decision_Tree!F{r_src}").number_format = "+0.00;-0.00;0.00"
    ws1.cell(r_out, 5, f"=RR_Decision_Tree!G{r_src}").number_format = "0"
    ws1.cell(r_out, 6, f"=RR_Decision_Tree!H{r_src}").number_format = "₹#,##0.00"
    ws1.cell(r_out, 7, f"=RR_Decision_Tree!I{r_src}").number_format = "₹#,##0.00"
    ws1.cell(r_out, 8, f"=RR_Decision_Tree!K{r_src}").number_format = "₹#,##0.00"
    ws1.cell(r_out, 9, f"=RR_Decision_Tree!L{r_src}").font = f_bold
    for col in range(1, 10):
        c = ws1.cell(r_out, col)
        c.border = border_cell
        if col >= 3:
            c.alignment = Alignment(horizontal="center", vertical="center")
        else:
            c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    is_pass = float(df_tree.iloc[idx]["spend_base_cr"]) <= 27.05 and int(df_tree.iloc[idx]["os_bought"]) <= 3
    ws1.cell(r_out, 9).fill = fill_pass if is_pass else fill_warn
    ws1.cell(r_out, 9).font = Font(name="Calibri", size=10, bold=True, color=PASS_FG if is_pass else WARN_FG)
    ws1.row_dimensions[r_out].height = 24

ws1.cell(22, 1, "Note: Provisional until official BCCI IPL 2027 Auction List (expected 4 Dec 2026). MI purse updated to ₹30.25 Cr (27 Nov 2026 BCCI register; ₹295.60 Cr league total).").font = f_note
for col, w in enumerate([26, 44, 14, 14, 11, 15, 16, 17, 17], 1):
    ws1.column_dimensions[get_column_letter(col)].width = w

# =========================================================================
# SHEET 2: 10_Team_Gap_Matrix
# =========================================================================
ws2 = wb.create_sheet("10_Team_Gap_Matrix")
gap_cols = [
    "Team", "Purse (₹ Cr)", "Open Slots", "Purse / Slot", "Open OS", "OS in Best-12",
    "Best-12 Score", "#1 Need", "#2 Need",
    "Gap: Death Bwl", "Gap: Mid Pace", "Gap: Mid Bat v Pace", "Gap: Death Bat",
    "Gap: Mid Bat v Spin", "Gap: Mid Spin", "Gap: WK Depth", "Gap: PP Pace", "Gap: PP Bat"
]
style_banner(ws2, len(gap_cols), "10-TEAM RETAINED SQUAD GAP MATRIX (14-GAME VENUE-WEIGHTED BEST-12)", "178/184 retained players matched to Checkpoint 1.1 9-skill matrix U | Gaps measured below IPL 2022–26 Playoff P75 standard")
style_table_header(ws2, 4, gap_cols)

skill_keys = ["bowl_death", "bowl_mid_pace", "bat_mid_pace", "bat_death", "bat_mid_spin", "bowl_mid_spin", "wk_depth", "bowl_pp_pace", "bat_pp"]
for i, (_, r) in enumerate(df_gaps.iterrows(), start=5):
    vals = [
        r["team"], float(r["purse_cr"]), int(r["open_slots"]), f"=B{i}/C{i}",
        int(r["open_os_slots"]), int(r["os_in_best12_now"]), float(r["best12_score_now"]),
        r["top_need_1"], r["top_need_2"],
    ] + [float(r[f"gap_{s}"]) for s in skill_keys]
    is_rr = r["team"] == "RR"
    for col, val in enumerate(vals, 1):
        c = ws2.cell(i, col, val)
        c.font = f_bold if (col == 1 or is_rr) else f_body
        c.border = border_cell
        c.alignment = Alignment(horizontal="center" if col != 1 else "left", vertical="center")
        if is_rr:
            c.fill = fill_sub
        elif i % 2 == 0:
            c.fill = fill_zebra
        if col in {2, 4}:
            c.number_format = "₹#,##0.00"
        elif col == 7 or col >= 10:
            c.number_format = "0.00"
        if col >= 10 and isinstance(val, float) and val >= 1.25:
            c.fill = fill_red
            c.font = Font(name="Calibri", size=10, bold=True, color=RED_FG)
    ws2.row_dimensions[i].height = 20

# Totals / Averages row
tot_r = 5 + len(df_gaps)
ws2.cell(tot_r, 1, "LEAGUE TOTAL / AVG").font = f_bold
ws2.cell(tot_r, 2, f"=SUM(B5:B{tot_r-1})").number_format = "₹#,##0.00"
ws2.cell(tot_r, 3, f"=SUM(C5:C{tot_r-1})").number_format = "0"
ws2.cell(tot_r, 4, f"=B{tot_r}/C{tot_r}").number_format = "₹#,##0.00"
ws2.cell(tot_r, 5, f"=SUM(E5:E{tot_r-1})").number_format = "0"
ws2.cell(tot_r, 6, f"=AVERAGE(F5:F{tot_r-1})").number_format = "0.0"
ws2.cell(tot_r, 7, f"=AVERAGE(G5:G{tot_r-1})").number_format = "0.00"
for col in range(10, 19):
    col_l = get_column_letter(col)
    ws2.cell(tot_r, col, f"=AVERAGE({col_l}5:{col_l}{tot_r-1})").number_format = "0.00"
for col in range(1, len(gap_cols) + 1):
    c = ws2.cell(tot_r, col)
    c.font = f_bold
    c.fill = fill_sub
    c.border = border_total
    c.alignment = Alignment(horizontal="center" if col > 1 else "left", vertical="center")
ws2.row_dimensions[tot_r].height = 22
for col, w in enumerate([16, 13, 11, 13, 10, 13, 13, 15, 15] + [13]*9, 1):
    ws2.column_dimensions[get_column_letter(col)].width = w

# =========================================================================
# SHEET 3: Role_Scarcity_Crunch
# =========================================================================
ws3 = wb.create_sheet("Role_Scarcity_Crunch")
sc_headers = ["Skill", "Teams Below P75", "Chasing Purse (₹ Cr)", "Playoff-Grade Supply (Total)", "Playoff-Grade Supply (IND)", "Demand / Supply Ratio", "Market Regime", "Needy Franchises"]
style_banner(ws3, len(sc_headers), "ROLE SUPPLY-VS-DEMAND SCARCITY CRUNCH (2027 ACTIVE POOL)", "Compares teams below playoff P75 against active available playoff-grade supply in the 2027 auction pool")
style_table_header(ws3, 4, sc_headers)
for i, (_, r) in enumerate(df_scar.iterrows(), start=5):
    vals = [
        r["skill"], int(r["teams_below_p75"]), float(r["chasing_purse_cr"]),
        int(r["playoff_grade_supply_total"]), int(r["playoff_grade_supply_ind"]),
        f"=B{i}/MAX(1,D{i})", r["market_regime"], r["needy_teams"]
    ]
    for col, val in enumerate(vals, 1):
        c = ws3.cell(i, col, val)
        c.font = f_bold if col in {1, 7} else f_body
        c.border = border_cell
        c.alignment = Alignment(horizontal="left" if col in {1, 8} else "center", vertical="center")
        if col == 3:
            c.number_format = "₹#,##0.00"
        elif col == 6:
            c.number_format = "0.00"
        if col == 7:
            if val == "BIDDING WAR":
                c.fill = fill_red
                c.font = Font(name="Calibri", size=10, bold=True, color=RED_FG)
            elif val == "BALANCED":
                c.fill = fill_warn
                c.font = Font(name="Calibri", size=10, bold=True, color=WARN_FG)
            else:
                c.fill = fill_pass
                c.font = Font(name="Calibri", size=10, bold=True, color=PASS_FG)
    ws3.row_dimensions[i].height = 21
for col, w in enumerate([18, 16, 18, 22, 22, 18, 18, 42], 1):
    ws3.column_dimensions[get_column_letter(col)].width = w

# =========================================================================
# SHEET 4: Rival_Threat_Shortlist
# =========================================================================
ws4 = wb.create_sheet("Rival_Threat_Shortlist")
th_headers = ["Player", "OS", "Base (₹ Cr)", "Role Persona", "Matchup Persona", "RR Best-12 Gain", "Top Rival 1 (Gain, Purse)", "Top Rival 2 (Gain, Purse)", "Top Rival 3 (Gain, Purse)", "Richer Rivals Chasing", "Rival Pressure", "RR Tag"]
style_banner(ws4, len(th_headers), "RR SHORTLIST — 9-RIVAL THREAT & SECOND-PRICE CONTESTEDNESS", "Marginal Best-12 gain computed identically across all 10 franchises under each team's 4-OS XI cap and 14-game pitch mix")
style_table_header(ws4, 4, th_headers)
for i, (_, r) in enumerate(df_thr.head(22).iterrows(), start=5):
    vals = [
        r["player"], "Yes" if bool(r["overseas"]) else "No", float(r["base_cr"]),
        r["role_persona"], r["matchup_persona"], float(r["rr_gain_b12"]),
        r["top_rival_1"], r["top_rival_2"], r["top_rival_3"],
        int(r["richer_rivals_chasing"]), r["rival_pressure"], r["rr_arbitrage_flag"]
    ]
    for col, val in enumerate(vals, 1):
        c = ws4.cell(i, col, val)
        c.font = f_bold if col in {1, 6, 11} else f_body
        c.border = border_cell
        c.alignment = Alignment(horizontal="left" if col in {1, 5, 7, 8, 9} else "center", vertical="center")
        if i % 2 == 0:
            c.fill = fill_zebra
        if col == 3:
            c.number_format = "₹#,##0.00"
        elif col == 6:
            c.number_format = "+0.000"
        if col == 11:
            if val == "HIGH":
                c.fill = fill_red
                c.font = Font(name="Calibri", size=10, bold=True, color=RED_FG)
            elif val == "MEDIUM":
                c.fill = fill_warn
                c.font = Font(name="Calibri", size=10, bold=True, color=WARN_FG)
            else:
                c.fill = fill_pass
                c.font = Font(name="Calibri", size=10, bold=True, color=PASS_FG)
    ws4.row_dimensions[i].height = 20
for col, w in enumerate([22, 6, 11, 12, 28, 15, 24, 24, 24, 16, 14, 14], 1):
    ws4.column_dimensions[get_column_letter(col)].width = w

# =========================================================================
# SHEET 5: RR_Decision_Tree
# =========================================================================
ws5 = wb.create_sheet("RR_Decision_Tree")
tr_headers = [
    "Branch", "Live Auction Trigger", "6-Player Portfolio", "Shapley Walk-Away Ceilings (Sum = ₹27.05 Cr)",
    "Best-12 Score", "Gain vs 67.04", "OS Bought", "Low Spend (₹ Cr)", "Base Spend (₹ Cr)",
    "High Stress (₹ Cr)", "Purse Left at Base", "Base Feasibility"
]
style_banner(ws5, len(tr_headers), "RR SEQUENTIAL AUCTION-ROOM DECISION TREE (GOA, 16 DEC 2026)", "Exact 64-subset Shapley fair walk-away prices + realistic rival-pressure Low / Base / High spend stress bands | Purse Cap: ₹27.05 Cr | Max 3 OS")
style_table_header(ws5, 4, tr_headers)
for i, (_, r) in enumerate(df_tree.iterrows(), start=5):
    vals = [
        r["branch"], r["trigger_condition"], r["six_picks"], r["shapley_walkaways_cr"],
        float(r["best12_score"]), f"=E{i}-67.04", int(r["os_bought"]),
        float(r["spend_low_cr"]), float(r["spend_base_cr"]), float(r["spend_high_cr"]),
        f"=27.05-I{i}", f'=IF(AND(G{i}<=3,I{i}<=27.05),"PASS","WARN (Over Purse)")'
    ]
    for col, val in enumerate(vals, 1):
        c = ws5.cell(i, col, val)
        c.font = f_bold if col in {1, 5, 12} else f_body
        c.border = border_cell
        c.alignment = Alignment(horizontal="left" if col <= 4 else "center", vertical="center", wrap_text=(col <= 4))
        if col in {5, 6}:
            c.number_format = "0.00" if col == 5 else "+0.00;-0.00;0.00"
        elif col in {8, 9, 10, 11}:
            c.number_format = "₹#,##0.00"
    is_pass = float(r["spend_base_cr"]) <= 27.05 and int(r["os_bought"]) <= 3
    ws5.cell(i, 12).fill = fill_pass if is_pass else fill_warn
    ws5.cell(i, 12).font = Font(name="Calibri", size=10, bold=True, color=PASS_FG if is_pass else WARN_FG)
    ws5.row_dimensions[i].height = 40

for col, w in enumerate([19, 34, 42, 46, 13, 13, 10, 14, 15, 15, 16, 18], 1):
    ws5.column_dimensions[get_column_letter(col)].width = w

# Page setup for clean PDF/print export
for ws in wb.worksheets:
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

wb.save(OUT_XLSX)
print(f"\nSaved workbook: {OUT_XLSX}")

# 5. Recalculate via headless LibreOffice and validate with validate_excel.py
tmp_dir = CP1 / "intermediate" / "xlsx_recalc"
tmp_dir.mkdir(parents=True, exist_ok=True)
subprocess.run(
    ["soffice", "--headless", "--convert-to", "xlsx", "--outdir", str(tmp_dir), str(OUT_XLSX)],
    check=True, capture_output=True
)
recalc_p = tmp_dir / OUT_XLSX.name
if recalc_p.exists():
    OUT_XLSX.write_bytes(recalc_p.read_bytes())
    print("Recalculated formulas via headless LibreOffice.")

val_res = subprocess.run(
    [sys.executable, str(CP1 / "scripts/validate_excel.py"), str(OUT_XLSX)],
    capture_output=True, text=True
)
print("\n=== validate_excel.py ===")
print(val_res.stdout)
if val_res.returncode != 0:
    print("STDERR:", val_res.stderr)
    sys.exit(val_res.returncode)
