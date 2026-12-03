#!/usr/bin/env python3
"""Build upgraded 8-tab Excel workbook RR_Player_Feature_Vectors.xlsx.

Includes:
1. Executive_Dashboard (KPIs, Top 10 Tournament/Opponent-Adjusted Batters & Bowlers, ML 4-Pitch Clusters, 2 Charts)
2. RR_Squad_Audit (19 retained RR players + live purse reconciliation)
3. Batters_Full_Vector (All 2,816 batters, 5 pillars + Tournament/Opponent adjustment)
4. Batters_Pillar1_By_Pitch (All 2,816 batters: 12 Pillar 1 metrics x all 4 ML pitch types)
5. Bowlers_Full_Vector (All 1,995 bowlers, 5 pillars + Tournament/Opponent adjustment)
6. Bowlers_Pillar1_By_Pitch (All 1,995 bowlers: 10 Pillar 1 metrics x all 4 ML pitch types)
7. Venue_Clusters (All 178 venue-tier rows with 3 PCA axes + soft GMM probabilities)
8. Feature_Dictionary (Plain-English guide + Tournament Quality calibration table)
"""

import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.cell import range_boundaries
import pypdfium2 as pdfium

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import config
INT_DIR = config.INT_DIR
SKILL_DIR = config.AUCTION_SIM_DIR
OUT_DIR = config.WORKBOOK_DIR
PREV_DIR = config.ROOT_DIR / "_excel_previews"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

bat = pd.read_csv(INT_DIR / "batters_vectors.csv")
bwl = pd.read_csv(INT_DIR / "bowlers_vectors.csv")
bat_p1 = pd.read_csv(INT_DIR / "batters_pillar1_by_pitch.csv")
bwl_p1 = pd.read_csv(INT_DIR / "bowlers_pillar1_by_pitch.csv")
ven = pd.read_csv(INT_DIR / "venue_clusters.csv")
rr_sq = pd.read_csv(SKILL_DIR / "08_rr_current_squad.csv")
with open(INT_DIR / "tier_exchange_rates.json") as f:
    tier_cal = json.load(f)

NAVY = "1B2A4A"
ROYAL_BLUE = "254E8C"
MAGENTA = "C2185B"
TEAL = "00695C"
SLATE = "455A64"
AMBER = "B26A00"
PURPLE = "5E35B1"
ALT_ROW = "F4F6FA"
LIGHT_BG = "EDF2F8"
BORDER_CLR = "D0D7DE"

thin_side = Side(style="thin", color=BORDER_CLR)
thin_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
double_bottom = Border(top=Side(style="thin", color=NAVY), bottom=Side(style="double", color=NAVY))

def style_range(ws, rng, font=None, fill=None, alignment=None, border=None):
    c1, r1, c2, r2 = range_boundaries(rng)
    for row in ws.iter_rows(min_row=r1, max_row=r2, min_col=c1, max_col=c2):
        for cell in row:
            if font: cell.font = font
            if fill: cell.fill = fill
            if alignment: cell.alignment = alignment
            if border: cell.border = border

def clean_val(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v) or np.isinf(v):
            return None
        return float(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, str):
        return v.strip()
    return v

wb = openpyxl.Workbook()

# =====================================================================
# SHEET 1: EXECUTIVE DASHBOARD
# =====================================================================
ws_dash = wb.active
ws_dash.title = "Executive_Dashboard"
ws_dash.views.sheetView[0].showGridLines = True

ws_dash.merge_cells("A1:H1")
ws_dash["A1"] = "Rajasthan Royals IPL 2027 — 5-Pillar Player Feature Vectors (Ranked by Version 3 System)"
style_range(ws_dash, "A1:H1", font=Font(name="Calibri", size=15, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=NAVY), alignment=Alignment(horizontal="left", vertical="center", indent=1))
ws_dash.row_dimensions[1].height = 30

ws_dash.merge_cells("A2:H2")
ws_dash["A2"] = "Full-Dataset Benchmark (Pre-3rd Dec Auction List) | Joint Ridge Tier Weights | Knockouts kept separate | Real RR Homes: Jaipur (6) & Guwahati (1241)"
style_range(ws_dash, "A2:H2", font=Font(name="Calibri", size=10, italic=True, color="334155"), fill=PatternFill("solid", fgColor=LIGHT_BG), alignment=Alignment(horizontal="left", vertical="center", indent=1))
ws_dash.row_dimensions[2].height = 20

# KPIs (Batters Sample Tier = Col K; Bowlers Sample Tier = Col L)
kpis = [
    ("A4:B4", "TOTAL BATTERS SCORED", "A5:B5", f"=COUNTA(Batters_Full_Vector!A5:A{len(bat)+4})", "#,##0", "A6:B6", f'=COUNTIF(Batters_Full_Vector!M5:M{len(bat)+4},"QUALIFIED (120+)")&" Qualified (120+ balls)"'),
    ("C4:D4", "TOTAL BOWLERS SCORED", "C5:D5", f"=COUNTA(Bowlers_Full_Vector!A5:A{len(bwl)+4})", "#,##0", "C6:D6", f'=COUNTIF(Bowlers_Full_Vector!N5:N{len(bwl)+4},"QUALIFIED (120+)")&" Qualified (120+ balls)"'),
    ("E4:F4", "RR RETAINED PAYROLL", "E5:F5", "=SUM(RR_Squad_Audit!D5:D23)", '₹#,##0.00" Cr"', "E6:F6", '="19 Retained | "&COUNTIF(RR_Squad_Audit!E5:E23,"YES")&" Overseas"'),
    ("G4:H4", "RR REMAINING PURSE", "G5:H5", "=130-SUM(RR_Squad_Audit!D5:D23)", '₹#,##0.00" Cr"', "G6:H6", "6 Open Slots (Max 3 Overseas)"),
]
for hr, ht, vr, vf_val, vfmt, sr, st in kpis:
    ws_dash.merge_cells(hr)
    ws_dash[hr.split(":")[0]] = ht
    style_range(ws_dash, hr, font=Font(name="Calibri", size=9, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=ROYAL_BLUE), alignment=Alignment(horizontal="center", vertical="center"))
    ws_dash.merge_cells(vr)
    ws_dash[vr.split(":")[0]] = vf_val
    ws_dash[vr.split(":")[0]].number_format = vfmt
    style_range(ws_dash, vr, font=Font(name="Calibri", size=15, bold=True, color=NAVY), fill=PatternFill("solid", fgColor="FFFFFF"), alignment=Alignment(horizontal="center", vertical="center"), border=thin_border)
    ws_dash.merge_cells(sr)
    ws_dash[sr.split(":")[0]] = st
    style_range(ws_dash, sr, font=Font(name="Calibri", size=9, color="475569"), fill=PatternFill("solid", fgColor=ALT_ROW), alignment=Alignment(horizontal="center", vertical="center"), border=thin_border)
ws_dash.row_dimensions[4].height = 18
ws_dash.row_dimensions[5].height = 26
ws_dash.row_dimensions[6].height = 18

ws_dash.merge_cells("A9:D9")
ws_dash["A9"] = "Top 10 Proven Batters — V3 Consensus (Filter to 3 Dec Pool)"
style_range(ws_dash, "A9:D9", font=Font(name="Calibri", size=11, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=NAVY), alignment=Alignment(horizontal="left", vertical="center", indent=1))

ws_dash.merge_cells("E9:H9")
ws_dash["E9"] = "Top 10 Proven Bowlers — V3 Consensus (Filter to 3 Dec Pool)"
style_range(ws_dash, "E9:H9", font=Font(name="Calibri", size=11, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=MAGENTA), alignment=Alignment(horizontal="left", vertical="center", indent=1))
ws_dash.row_dimensions[9].height = 22

hdrs_dash = ["Batter", "V3 Role", "V3 Consensus", "V3 Val/Match", "Bowler", "V3 Role", "V3 Consensus", "V3 Val/Match"]
for ci, h in enumerate(hdrs_dash, 1):
    c = ws_dash.cell(10, ci, h)
    c.font = Font(name="Calibri", size=10, bold=True, color=NAVY)
    c.fill = PatternFill("solid", fgColor=LIGHT_BG)
    c.alignment = Alignment(horizontal="left" if ci in (1, 5) else "right", vertical="center")
    c.border = thin_border
ws_dash.row_dimensions[10].height = 20

# Populate placeholder formulas (updated below once exact col letters are known)
for i in range(10):
    r = 11 + i
    for ci in range(1, 9):
        c = ws_dash.cell(r, ci, "")
        c.font = Font(name="Calibri", size=10)
        c.border = thin_border
        if i % 2 == 1:
            c.fill = PatternFill("solid", fgColor=ALT_ROW)
        c.alignment = Alignment(horizontal="left" if ci in (1, 5) else "right", vertical="center")
        if ci not in (1, 5):
            c.number_format = "0.00"
    ws_dash.row_dimensions[r].height = 19

ws_dash.merge_cells("A23:H23")
ws_dash["A23"] = "ML 4-Pitch Venue Clusters (Tier-Normalised PCA + Soft GMM on 07_venues.csv)"
style_range(ws_dash, "A23:H23", font=Font(name="Calibri", size=11, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=TEAL), alignment=Alignment(horizontal="left", vertical="center", indent=1))
ws_dash.row_dimensions[23].height = 22

vhdrs = ["Cluster", "Venues (All Tiers)", "IPL Home Venues", "Avg 1st Inn (IPL)", "Pace Econ (IPL)", "Spin Econ (IPL)", "Spin Share (IPL)", "Chasing Win (IPL)"]
for ci, h in enumerate(vhdrs, 1):
    c = ws_dash.cell(24, ci, h)
    c.font = Font(name="Calibri", size=10, bold=True, color=NAVY)
    c.fill = PatternFill("solid", fgColor=LIGHT_BG)
    c.alignment = Alignment(horizontal="left" if ci in (1, 3) else "right", vertical="center")
    c.border = thin_border
ws_dash.row_dimensions[24].height = 20

cluster_ipl_labels = {
    "C0: Flat Pace Roads": "SRH (10), PBKS Alt (48)",
    "C1: Pace-Leaning Balanced": "MI (3), PBKS (3692), GT (49)",
    "C2: Slow / Gripping Spin": "CSK (1), LSG (3272), RR Guwahati (1241)",
    "C3: High-Scoring Spin-Heavy": "RR Jaipur (6), KKR (8), DC (7), RCB (2)",
}
v_end = len(ven) + 4
for idx, (cname, teams_lbl) in enumerate(cluster_ipl_labels.items()):
    r = 25 + idx
    row_vals = [
        cname,
        f'=COUNTIF(Venue_Clusters!$O$5:$O${v_end},A{r})',
        teams_lbl,
        f'=AVERAGEIFS(Venue_Clusters!$E$5:$E${v_end},Venue_Clusters!$C$5:$C${v_end},"IPL",Venue_Clusters!$O$5:$O${v_end},A{r})',
        f'=AVERAGEIFS(Venue_Clusters!$G$5:$G${v_end},Venue_Clusters!$C$5:$C${v_end},"IPL",Venue_Clusters!$O$5:$O${v_end},A{r})',
        f'=AVERAGEIFS(Venue_Clusters!$H$5:$H${v_end},Venue_Clusters!$C$5:$C${v_end},"IPL",Venue_Clusters!$O$5:$O${v_end},A{r})',
        f'=AVERAGEIFS(Venue_Clusters!$I$5:$I${v_end},Venue_Clusters!$C$5:$C${v_end},"IPL",Venue_Clusters!$O$5:$O${v_end},A{r})/100',
        f'=AVERAGEIFS(Venue_Clusters!$F$5:$F${v_end},Venue_Clusters!$C$5:$C${v_end},"IPL",Venue_Clusters!$O$5:$O${v_end},A{r})/100',
    ]
    fmts = [None, "#,##0", None, "0.0", "0.00", "0.00", "0.0%", "0.0%"]
    for ci, (val, fmt) in enumerate(zip(row_vals, fmts), 1):
        c = ws_dash.cell(r, ci, val)
        c.font = Font(name="Calibri", size=10)
        c.border = thin_border
        if idx % 2 == 1:
            c.fill = PatternFill("solid", fgColor=ALT_ROW)
        c.alignment = Alignment(horizontal="left" if ci in (1, 3) else "right", vertical="center")
        if fmt:
            c.number_format = fmt
    ws_dash.row_dimensions[r].height = 19

ch1 = BarChart()
ch1.type = "bar"
ch1.style = 10
ch1.title = "Top 10 Proven IPL Batters — V3 Value / Match (Runs)"
ch1.x_axis.title = "Batter"
ch1.y_axis.title = "V3 Value / Match (Runs)"
ch1.legend = None
ch1.width = 16
ch1.height = 10
ch1.add_data(Reference(ws_dash, min_col=4, min_row=10, max_row=20), titles_from_data=True)
ch1.set_categories(Reference(ws_dash, min_col=1, min_row=11, max_row=20))
ws_dash.add_chart(ch1, "A31")

ch2 = BarChart()
ch2.type = "bar"
ch2.style = 11
ch2.title = "Top 10 Proven IPL Bowlers — V3 Value / Match (Runs)"
ch2.x_axis.title = "Bowler"
ch2.y_axis.title = "V3 Value / Match (Runs)"
ch2.legend = None
ch2.width = 16
ch2.height = 10
ch2.add_data(Reference(ws_dash, min_col=8, min_row=10, max_row=20), titles_from_data=True)
ch2.set_categories(Reference(ws_dash, min_col=5, min_row=11, max_row=20))
ws_dash.add_chart(ch2, "E31")

for col_i, w in {1: 26, 2: 14, 3: 32, 4: 15, 5: 24, 6: 15, 7: 15, 8: 16}.items():
    ws_dash.column_dimensions[get_column_letter(col_i)].width = w
ws_dash.page_setup.orientation = "landscape"
ws_dash.sheet_properties.pageSetUpPr.fitToPage = True
ws_dash.page_setup.fitToWidth = 1
ws_dash.page_setup.fitToHeight = 1

# =====================================================================
# SHEET 2: RR_SQUAD_AUDIT
# =====================================================================
ws_rr = wb.create_sheet("RR_Squad_Audit")
ws_rr.views.sheetView[0].showGridLines = True
ws_rr.merge_cells("A1:N1")
ws_rr["A1"] = "Rajasthan Royals Retained Squad Audit (19 Players | ₹102.95 Cr Committed | ₹27.05 Cr Purse Left)"
style_range(ws_rr, "A1:N1", font=Font(name="Calibri", size=14, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=NAVY), alignment=Alignment(horizontal="left", vertical="center", indent=1))
ws_rr.row_dimensions[1].height = 28

ws_rr.merge_cells("A2:N2")
ws_rr["A2"] = "Joined strictly on player_id (67 batting & 63 bowling features) | Grey italic = <120 balls (indicative) | TOTAL rates are ball-weighted"
style_range(ws_rr, "A2:N2", font=Font(name="Calibri", size=10, italic=True, color="334155"), fill=PatternFill("solid", fgColor=LIGHT_BG), alignment=Alignment(horizontal="left", vertical="center", indent=1))
ws_rr.row_dimensions[2].height = 19

rr_cols = [
    ("Player ID", "0", "right"), ("Player Name", None, "left"), ("Role / Hand", None, "left"),
    ("Salary (₹ Cr)", "0.00", "right"), ("Overseas", None, "center"),
    ("Bat Balls", "#,##0", "right"), ("Bat RAE/100b", "0.00", "right"), ("Unorthodoxy", "0.00", "right"), ("Bat Pressure", "0.00", "right"),
    ("Bowl Balls", "#,##0", "right"), ("Econ vs Par", "0.00", "right"), ("Qual-Adj Wkt/24", "0.00", "right"), ("Bowl Pressure", "0.00", "right"),
    ("Sample Note", None, "left"),
]
for ci, (h, _, al) in enumerate(rr_cols, 1):
    c = ws_rr.cell(4, ci, h)
    c.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor=ROYAL_BLUE)
    c.alignment = Alignment(horizontal=al, vertical="center")
    c.border = thin_border
ws_rr.row_dimensions[4].height = 22

bat_idx = bat.set_index("player_id")
bwl_idx = bwl.set_index("player_id")
rr_sorted = rr_sq.sort_values("salary_crore", ascending=False).reset_index(drop=True)

for i, row in rr_sorted.iterrows():
    r = 5 + i
    pid = int(row["player_id"])
    b_row = bat_idx.loc[pid] if pid in bat_idx.index else None
    w_row = bwl_idx.loc[pid] if pid in bwl_idx.index else None
    hand = b_row["batting_type"] if b_row is not None else (w_row["batting_type"] if w_row is not None else "")
    bstyle = w_row["bowling_type"] if w_row is not None else ""
    role_str = f"{hand}" + (f" | {bstyle}" if isinstance(bstyle, str) and bstyle else "")
    bat_b_v = clean_val(b_row["balls_faced"]) if b_row is not None else None
    bwl_b_v = clean_val(w_row["legal_balls"]) if w_row is not None else None
    bat_low = (bat_b_v is not None) and (bat_b_v < 120)
    bwl_low = (bwl_b_v is not None) and (bwl_b_v < 120)
    notes = []
    if bat_low:
        notes.append(f"indicative (bat {int(bat_b_v)}b <120)")
    if bwl_low:
        notes.append(f"indicative (bowl {int(bwl_b_v)}b <120)")
    sample_note = "; ".join(notes) if notes else "OK (>=120b)"

    vals = [
        pid, str(row["brief_name"]).strip(), role_str.strip(), float(row["salary_crore"]),
        "YES" if bool(row["overseas_per_brief"]) else "NO",
        bat_b_v,
        clean_val(b_row["rae_per_100b"]) if b_row is not None else None,
        clean_val(b_row["unorthodoxy_score"]) if b_row is not None else None,
        clean_val(b_row["pressure_final_score"]) if b_row is not None else None,
        bwl_b_v,
        clean_val(w_row["econ_vs_par"]) if w_row is not None else None,
        clean_val(w_row["luck_adj_wkt_per_24"]) if w_row is not None else None,
        clean_val(w_row["pressure_final_score"]) if w_row is not None else None,
        sample_note,
    ]
    grey_font = Font(name="Calibri", size=10, italic=True, color="7A869A")
    norm_font = Font(name="Calibri", size=10)
    for ci, (val, (_, fmt, al)) in enumerate(zip(vals, rr_cols), 1):
        c = ws_rr.cell(r, ci, val)
        if (bat_low and ci in (6, 7, 8, 9)) or (bwl_low and ci in (10, 11, 12, 13)) or ((bat_low or bwl_low) and ci == 14):
            c.font = grey_font
        else:
            c.font = norm_font
        c.border = thin_border
        if i % 2 == 1:
            c.fill = PatternFill("solid", fgColor=ALT_ROW)
        c.alignment = Alignment(horizontal=al, vertical="center")
        if fmt and val is not None:
            c.number_format = fmt
    ws_rr.row_dimensions[r].height = 19

tot_r = 24
ws_rr.cell(tot_r, 1, "TOTAL").alignment = Alignment(horizontal="left", vertical="center")
ws_rr.cell(tot_r, 2, '=COUNTA(B5:B23)&" Players Retained"')
ws_rr.cell(tot_r, 3, "Purse Left: ₹27.05 Cr | 6 Slots (Max 3 OS)")
ws_rr.cell(tot_r, 4, "=SUM(D5:D23)").number_format = "0.00"
ws_rr.cell(tot_r, 5, '=COUNTIF(E5:E23,"YES")').number_format = "#,##0"
ws_rr.cell(tot_r, 6, "=SUM(F5:F23)").number_format = "#,##0"
ws_rr.cell(tot_r, 7, "=SUMPRODUCT(G5:G23,F5:F23)/SUM(F5:F23)").number_format = "0.00"
ws_rr.cell(tot_r, 8, "=SUMPRODUCT(H5:H23,F5:F23)/SUM(F5:F23)").number_format = "0.00"
ws_rr.cell(tot_r, 9, "=SUMPRODUCT(I5:I23,F5:F23)/SUM(F5:F23)").number_format = "0.00"
ws_rr.cell(tot_r, 10, "=SUM(J5:J23)").number_format = "#,##0"
ws_rr.cell(tot_r, 11, "=SUMPRODUCT(K5:K23,J5:J23)/SUM(J5:J23)").number_format = "0.00"
ws_rr.cell(tot_r, 12, "=SUMPRODUCT(L5:L23,J5:J23)/SUM(J5:J23)").number_format = "0.00"
ws_rr.cell(tot_r, 13, "=SUMPRODUCT(M5:M23,J5:J23)/SUM(J5:J23)").number_format = "0.00"
ws_rr.cell(tot_r, 14, "Ball-weighted TOTALs")
for ci in range(1, 15):
    c = ws_rr.cell(tot_r, ci)
    c.font = Font(name="Calibri", size=10, bold=True, color=NAVY)
    c.fill = PatternFill("solid", fgColor=LIGHT_BG)
    c.border = double_bottom
    if ci >= 4 and ci not in (5, 14):
        c.alignment = Alignment(horizontal="right", vertical="center")
    elif ci == 5:
        c.alignment = Alignment(horizontal="center", vertical="center")
ws_rr.row_dimensions[tot_r].height = 22
ws_rr.freeze_panes = "C5"
for ci, w in enumerate([11, 22, 39, 13, 10, 11, 13, 13, 13, 11, 13, 15, 13, 28], 1):
    ws_rr.column_dimensions[get_column_letter(ci)].width = w
ws_rr.page_setup.orientation = "landscape"
ws_rr.sheet_properties.pageSetUpPr.fitToPage = True
ws_rr.page_setup.fitToWidth = 1
ws_rr.page_setup.fitToHeight = 1

# =====================================================================
# HELPER FOR WIDE VECTOR SHEETS
# =====================================================================
def write_vector_sheet(wb, title, subtitle, df, col_spec, pillar_spans, freeze_cell="C5", print_cols="N"):
    ws = wb.create_sheet(title)
    ws.views.sheetView[0].showGridLines = True
    n_cols = len(col_spec)
    last_col = get_column_letter(n_cols)

    ws.merge_cells(f"A1:{last_col}1")
    ws["A1"] = title.replace("_", " ") + f" — All {len(df):,} Players (Tournament & Opponent Adjusted)"
    style_range(ws, f"A1:{last_col}1", font=Font(name="Calibri", size=14, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=NAVY), alignment=Alignment(horizontal="left", vertical="center", indent=1))
    ws.row_dimensions[1].height = 26

    ws.merge_cells(f"A2:{last_col}2")
    ws["A2"] = subtitle
    style_range(ws, f"A2:{last_col}2", font=Font(name="Calibri", size=10, italic=True, color="334155"), fill=PatternFill("solid", fgColor=LIGHT_BG), alignment=Alignment(horizontal="left", vertical="center", indent=1))
    ws.row_dimensions[2].height = 19

    for c_start, c_end, p_label, p_color in pillar_spans:
        rng = f"{get_column_letter(c_start)}3:{get_column_letter(c_end)}3"
        if c_start != c_end:
            ws.merge_cells(rng)
        ws.cell(3, c_start, p_label)
        style_range(ws, rng, font=Font(name="Calibri", size=10, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=p_color), alignment=Alignment(horizontal="center", vertical="center"), border=thin_border)
    ws.row_dimensions[3].height = 21

    for ci, (_, hdr, _, al) in enumerate(col_spec, 1):
        c = ws.cell(4, ci, hdr)
        c.font = Font(name="Calibri", size=10, bold=True, color=NAVY)
        c.fill = PatternFill("solid", fgColor=LIGHT_BG)
        c.alignment = Alignment(horizontal=al, vertical="center", wrap_text=True)
        c.border = thin_border
    ws.row_dimensions[4].height = 28

    arrs = [df[src_col].values for src_col, _, _, _ in col_spec]
    fmts = [fmt for _, _, fmt, _ in col_spec]
    als = [al for _, _, _, al in col_spec]
    n_rows = len(df)
    alt_fill = PatternFill("solid", fgColor=ALT_ROW)
    font_reg = Font(name="Calibri", size=10)
    align_map = {
        "left": Alignment(horizontal="left", vertical="center"),
        "right": Alignment(horizontal="right", vertical="center"),
        "center": Alignment(horizontal="center", vertical="center"),
    }

    for r_idx in range(n_rows):
        excel_r = 5 + r_idx
        is_alt = (r_idx % 2 == 1)
        for ci in range(n_cols):
            val = clean_val(arrs[ci][r_idx])
            cell = ws.cell(excel_r, ci + 1, val)
            cell.font = font_reg
            cell.alignment = align_map[als[ci]]
            if is_alt:
                cell.fill = alt_fill
            if fmts[ci] and val is not None:
                cell.number_format = fmts[ci]

    ws.freeze_panes = freeze_cell
    ws.auto_filter.ref = f"A4:{last_col}{n_rows + 4}"

    for ci, (_, hdr, _, _) in enumerate(col_spec, 1):
        if "Player Name" in hdr:
            w = 22
        elif "IPL 2026" in hdr:
            w = 27
        elif "Pool Segment" in hdr or "Sample Tier" in hdr or "Bowling Style" in hdr:
            w = 20
        else:
            w = min(max(len(hdr) + 3, 11), 18)
        ws.column_dimensions[get_column_letter(ci)].width = w

    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1
    ws.print_area = f"A1:{print_cols}32"
    return ws

# =====================================================================
# SHEET 3: BATTERS_FULL_VECTOR
# =====================================================================
bat_spec = [
    ("player_id", "Player ID", "0", "right"),
    ("player_name", "Player Name", None, "left"),
    ("pool_segment", "Pool Segment", None, "center"),
    ("rr_retained", "RR Retained", None, "center"),
    ("in_auction_pool", "Auction Pool", None, "center"),
    ("data_audit_flag", "Data Audit Flag", None, "center"),
    ("ipl_2026_team", "IPL 2026 Team", None, "left"),
    ("batting_type", "Hand", None, "left"),
    ("overseas_flag", "IND/OS", None, "center"),
    ("age_apr_2027", "Age (Apr 27)", "0.0", "right"),
    ("balls_faced", "Balls Faced", "#,##0", "right"),
    ("innings_played", "Innings", "#,##0", "right"),
    ("sample_tier", "Sample Tier", None, "center"),
    ("raw_sr", "Raw SR", "0.0", "right"),
    ("avg_opp_quality", "Avg Opp Quality", "0.0", "right"),
    # Pillar 1 (14-39)
    ("runs_clean", "Clean Runs", "#,##0", "right"),
    ("rae_per_100b", "RAE / 100b", "0.00", "right"),
    ("wicket_val_100b", "Wkt Val / 100b", "0.00", "right"),
    ("total_bat_val_100b", "Total Bat Val/100b", "0.00", "right"),
    ("unorthodoxy_score", "Unorthodoxy", "0.00", "right"),
    ("unorthodox_runs_added_100b", "Unorth. Runs/100b", "0.00", "right"),
    ("unorthodox_stroke_pct", "Unorth. Stroke %", "0.0%", "right"),
    ("behind_square_run_pct", "Behind Sq %", "0.0%", "right"),
    ("off_side_run_pct", "Off-Side %", "0.0%", "right"),
    ("deep_ring_pct", "Deep Ring %", "0.0%", "right"),
    ("boundary_pct", "Boundary %", "0.0%", "right"),
    ("dot_pct", "Dot %", "0.0%", "right"),
    ("rotation_123_pct", "Rotation 1-3 %", "0.0%", "right"),
    ("rae_full_toss", "RAE Full Toss", "0.00", "right"),
    ("rae_yorker", "RAE Yorker", "0.00", "right"),
    ("rae_full", "RAE Full", "0.00", "right"),
    ("rae_good", "RAE Good", "0.00", "right"),
    ("rae_back_of_len", "RAE Back-Len", "0.00", "right"),
    ("rae_short", "RAE Short", "0.00", "right"),
    ("clean_contact_pct", "Clean Contact %", "0.0%", "right"),
    ("false_shot_pct", "False Shot %", "0.0%", "right"),
    ("luck_adj_out_per_100b", "Shrunk Out/100b", "0.00", "right"),
    ("crease_disruption_pct", "Crease Move %", "0.0%", "right"),
    ("startup_rae_b1_10", "Startup RAE (1-10)", "0.00", "right"),
    ("acceleration_slope", "Accel. Slope (11+)", "0.00", "right"),
    ("rae_vs_pace", "RAE vs Pace", "0.00", "right"),
    ("rae_vs_spin", "RAE vs Spin", "0.00", "right"),
    ("rae_vs_turn_away", "RAE Turn Away", "0.00", "right"),
    # Pillar 2 summary (40-51)
    ("rae_c0", "C0 Flat RAE", "0.00", "right"),
    ("bndry_pct_c0", "C0 Bndry %", "0.0%", "right"),
    ("control_pct_c0", "C0 Control %", "0.0%", "right"),
    ("rae_c1", "C1 Bal. RAE", "0.00", "right"),
    ("bndry_pct_c1", "C1 Bndry %", "0.0%", "right"),
    ("control_pct_c1", "C1 Control %", "0.0%", "right"),
    ("rae_c2", "C2 Slow RAE", "0.00", "right"),
    ("bndry_pct_c2", "C2 Bndry %", "0.0%", "right"),
    ("control_pct_c2", "C2 Control %", "0.0%", "right"),
    ("rae_c3", "C3 SpinHi RAE", "0.00", "right"),
    ("bndry_pct_c3", "C3 Bndry %", "0.0%", "right"),
    ("control_pct_c3", "C3 Control %", "0.0%", "right"),
    # Pillar 3 Pressure (52-58)
    ("pressure_final_score", "Pressure Final", "0.00", "right"),
    ("pressure_level", "Press. Level", "0.00", "right"),
    ("pressure_consistency", "Press. Cons.", "0.00", "right"),
    ("pressure_form", "Press. Form", "0.00", "right"),
    ("hp_wpa_per_innings", "HP WPA / Inn", "0.000", "right"),
    ("hp80_balls", "HP80 Balls", "#,##0", "right"),
    ("ko_balls", "KO Balls", "#,##0", "right"),
    ("ko_rae_per_100b", "KO RAE/100b", "0.00", "right"),
    ("mom_rate_valid", "MoM Rate", "0.0%", "right"),
    # Pillar 4 Context (59-66)
    ("form_trend_25_26", "Form Trend 25-26", "0.00", "right"),
    ("top_tier_ball_pct", "Top-Tier %", "0.0%", "right"),
    ("xi_trust_pct", "XI Trust %", "0.0%", "right"),
    ("median_bat_order", "Med Bat Pos", "0.0", "right"),
    ("median_entry_over", "Med Entry Ov", "0.0", "right"),
    ("impact_sub_in_pct", "Impact In %", "0.0%", "right"),
    ("impact_sub_off_pct", "Impact Off %", "0.0%", "right"),
    ("is_wk_pct", "WK %", "0.0%", "right"),
    # Pillar 5 Cricket IQ & Composite (67-71)
    ("post_wicket_composure", "Post-Wkt Comp.", "0.00", "right"),
    ("gear_shift_elasticity", "Gear Shift IQ", "0.00", "right"),
    ("bowler_targeting_iq", "Targeting IQ", "0.00", "right"),
    ("pitch_adaptation_iq", "Pitch Adapt IQ", "0.00", "right"),
    ("v3_rank", "V3 Rank", "0", "right"),
    ("v3_pool", "V3 Pool", None, "center"),
    ("v3_role", "V3 Role", None, "center"),
    ("v3_consensus", "V3 Consensus", "0.000", "right"),
    ("v3_value_per_match", "V3 Val/Match", "0.00", "right"),
    ("v3_low80", "V3 Low80", "0.00", "right"),
    ("v3_sample", "V3 W-IPL Balls", "0.0", "right"),
    ("v3_availability", "V3 Avail (25-26)", "0.0%", "right"),
    ("v3_rr_xii_delta", "RR Best-XII Δ", "+0.00;-0.00;0.00", "right"),
]
bat_pillars = [
    (1, 15, "IDENTITY, AUCTION POOL & DATA AUDIT", SLATE),
    (16, 43, "PILLAR 1: PERFORMANCE (SPATIAL, UNORTHODOXY, WICKET VALUE, TACTICS)", ROYAL_BLUE),
    (44, 55, "PILLAR 2: 4 ML PITCH SUMMARY (SEE FULL TAB)", TEAL),
    (56, 64, "PILLAR 3: PRESSURE & SEPARATE BIG-MATCH KNOCKOUTS", MAGENTA),
    (65, 72, "PILLAR 4: AUCTION CONTEXT", AMBER),
    (73, 76, "PILLAR 5: CRICKET IQ", PURPLE),
    (77, 85, "VERSION 3 RANKING SYSTEM & RR BEST-XII HOOK", NAVY),
]
write_vector_sheet(wb, "Batters_Full_Vector", "All 2,816 batters | RAE and Pressure adjusted for Tournament Tier + Opposing Bowler Quality | Filter Pool Segment for IPL vs Domestic", bat, bat_spec, bat_pillars, freeze_cell="C5", print_cols="O")

# =====================================================================
# SHEET 4: BATTERS_PILLAR1_BY_PITCH (ALL 12 PILLAR 1 METRICS x 4 PITCH TYPES)
# =====================================================================
bat_p1_spec = [
    ("player_id", "Player ID", "0", "right"),
    ("player_name", "Player Name", None, "left"),
    ("pool_segment", "Pool Segment", None, "center"),
    ("ipl_2026_team", "IPL 2026 Team", None, "left"),
    ("sample_tier", "Sample Tier", None, "center"),
    ("balls_faced", "Total Balls", "#,##0", "right"),
]
for j, p_short in [(0, "C0"), (1, "C1"), (2, "C2"), (3, "C3")]:
    bat_p1_spec.extend([
        (f"c{j}_balls", f"{p_short} Balls", "0.0", "right"),
        (f"c{j}_rae", f"{p_short} RAE/100b", "0.00", "right"),
        (f"c{j}_unorthodoxy", f"{p_short} Unorth.", "0.00", "right"),
        (f"c{j}_bndry_pct", f"{p_short} Bndry %", "0.0%", "right"),
        (f"c{j}_dot_pct", f"{p_short} Dot %", "0.0%", "right"),
        (f"c{j}_rot123_pct", f"{p_short} Rot 1-3 %", "0.0%", "right"),
        (f"c{j}_deep_ring_pct", f"{p_short} Deep %", "0.0%", "right"),
        (f"c{j}_control_pct", f"{p_short} Control %", "0.0%", "right"),
        (f"c{j}_false_shot_pct", f"{p_short} False %", "0.0%", "right"),
        (f"c{j}_crease_pct", f"{p_short} Crease %", "0.0%", "right"),
        (f"c{j}_rae_pace", f"{p_short} RAE Pace", "0.00", "right"),
        (f"c{j}_rae_spin", f"{p_short} RAE Spin", "0.00", "right"),
    ])
bat_p1_pillars = [
    (1, 6, "PLAYER IDENTITY", SLATE),
    (7, 18, "CLUSTER 0: EXTREME FLAT PACE ROADS (SRH, PBKS ALT)", AMBER),
    (19, 30, "CLUSTER 1: PACE-LEANING BALANCED (MI, PBKS, GT)", ROYAL_BLUE),
    (31, 42, "CLUSTER 2: SLOW / GRIPPING SPIN (CSK, LSG, RR GUWAHATI)", TEAL),
    (43, 54, "CLUSTER 3: HIGH-SCORING SPIN-HEAVY (RR JAIPUR, KKR, DC, RCB)", MAGENTA),
]
write_vector_sheet(wb, "Batters_Pillar1_By_Pitch", "Every core Pillar 1 batter metric distributed across all 4 ML pitch clusters (soft GMM weighted & shrunk to player baseline)", bat_p1, bat_p1_spec, bat_p1_pillars, freeze_cell="C5", print_cols="R")

# =====================================================================
# SHEET 5: BOWLERS_FULL_VECTOR
# =====================================================================
bwl_spec = [
    ("player_id", "Player ID", "0", "right"),
    ("player_name", "Player Name", None, "left"),
    ("pool_segment", "Pool Segment", None, "center"),
    ("rr_retained", "RR Retained", None, "center"),
    ("in_auction_pool", "Auction Pool", None, "center"),
    ("data_audit_flag", "Data Audit Flag", None, "center"),
    ("ipl_2026_team", "IPL 2026 Team", None, "left"),
    ("pace_or_spin", "Pace/Spin", None, "center"),
    ("bowling_type", "Bowling Style", None, "left"),
    ("overseas_flag", "IND/OS", None, "center"),
    ("age_apr_2027", "Age (Apr 27)", "0.0", "right"),
    ("legal_balls", "Legal Balls", "#,##0", "right"),
    ("innings_bowled", "Innings", "#,##0", "right"),
    ("sample_tier", "Sample Tier", None, "center"),
    ("raw_econ", "Raw Econ", "0.00", "right"),
    ("avg_opp_quality", "Avg Opp Quality", "0.0", "right"),
    # Pillar 1 (15-40)
    ("wickets", "Wickets", "#,##0", "right"),
    ("econ_vs_par", "Econ vs Par", "0.00", "right"),
    ("luck_adj_wkt_per_24", "Qual-Adj Wkt/24", "0.00", "right"),
    ("len_yorker_full_pct", "Yorker/Full %", "0.0%", "right"),
    ("len_good_hard_pct", "Good/Hard %", "0.0%", "right"),
    ("len_short_pct", "Short %", "0.0%", "right"),
    ("bad_ball_pct", "Bad Ball %", "0.0%", "right"),
    ("stumps_off_line_pct", "Stumps/Off %", "0.0%", "right"),
    ("around_wicket_pct", "Around Wkt %", "0.0%", "right"),
    ("variation_mix_pct", "Variation %", "0.0%", "right"),
    ("median_speed_kph", "Med Speed kph", "0.0", "right"),
    ("pace_off_gap_kph", "Pace-Off Gap", "0.0", "right"),
    ("speed_coverage_pct", "Speed Cov %", "0.0%", "right"),
    ("dot_pct", "Dot %", "0.0%", "right"),
    ("deep_ring_conceded_pct", "Deep Ring %", "0.0%", "right"),
    ("induced_false_shot_pct", "False Shot %", "0.0%", "right"),
    ("econ_vs_par_lhb", "Econ vs LHB", "0.00", "right"),
    ("econ_vs_par_rhb", "Econ vs RHB", "0.00", "right"),
    ("wkt24_lhb", "Wkt/24 LHB", "0.00", "right"),
    ("wkt24_rhb", "Wkt/24 RHB", "0.00", "right"),
    ("econ_vs_par_pp", "PP Econ vs Par", "0.00", "right"),
    ("econ_vs_par_mid", "Mid Econ vs Par", "0.00", "right"),
    ("econ_vs_par_death", "Death Econ vs Par", "0.00", "right"),
    ("wkt24_pp", "PP Wkt/24", "0.00", "right"),
    ("wkt24_mid", "Mid Wkt/24", "0.00", "right"),
    ("wkt24_death", "Death Wkt/24", "0.00", "right"),
    # Pillar 2 summary (41-52)
    ("econ_vs_par_c0", "C0 Flat Econ", "0.00", "right"),
    ("wkt24_c0", "C0 Wkt/24", "0.00", "right"),
    ("dot_pct_c0", "C0 Dot %", "0.0%", "right"),
    ("econ_vs_par_c1", "C1 Bal. Econ", "0.00", "right"),
    ("wkt24_c1", "C1 Wkt/24", "0.00", "right"),
    ("dot_pct_c1", "C1 Dot %", "0.0%", "right"),
    ("econ_vs_par_c2", "C2 Slow Econ", "0.00", "right"),
    ("wkt24_c2", "C2 Wkt/24", "0.00", "right"),
    ("dot_pct_c2", "C2 Dot %", "0.0%", "right"),
    ("econ_vs_par_c3", "C3 SpinHi Econ", "0.00", "right"),
    ("wkt24_c3", "C3 Wkt/24", "0.00", "right"),
    ("dot_pct_c3", "C3 Dot %", "0.0%", "right"),
    # Pillar 3 Pressure (53-59)
    ("pressure_final_score", "Pressure Final", "0.00", "right"),
    ("pressure_level", "Press. Level", "0.00", "right"),
    ("pressure_consistency", "Press. Cons.", "0.00", "right"),
    ("pressure_form", "Press. Form", "0.00", "right"),
    ("hp_wpa_per_innings", "HP WPA / Inn", "0.000", "right"),
    ("hp80_balls", "HP80 Balls", "#,##0", "right"),
    ("ko_balls", "KO Balls", "#,##0", "right"),
    ("ko_econ_vs_par", "KO Econ/Par", "0.00", "right"),
    ("mom_rate_valid", "MoM Rate", "0.0%", "right"),
    # Pillar 4 Context (60-66)
    ("form_trend_25_26", "Form Trend 25-26", "0.00", "right"),
    ("top_tier_ball_pct", "Top-Tier %", "0.0%", "right"),
    ("xi_trust_pct", "XI Trust %", "0.0%", "right"),
    ("overs_2025_26", "Overs 25-26", "0.0", "right"),
    ("phase_versatility", "Phase Versat.", "0.00", "right"),
    ("impact_sub_in_pct", "Impact In %", "0.0%", "right"),
    ("impact_sub_off_pct", "Impact Off %", "0.0%", "right"),
    # Pillar 5 Cricket IQ & Composite (67-70)
    ("post_bndry_bounce_back", "Bounce-Back", "0.00", "right"),
    ("in_over_plan_b_pct", "Plan-B Switch %", "0.0%", "right"),
    ("pitch_adaptation_iq", "Pitch Adapt IQ", "0.00", "right"),
    ("v3_rank", "V3 Rank", "0", "right"),
    ("v3_pool", "V3 Pool", None, "center"),
    ("v3_role", "V3 Role", None, "center"),
    ("v3_consensus", "V3 Consensus", "0.000", "right"),
    ("v3_value_per_match", "V3 Val/Match", "0.00", "right"),
    ("v3_low80", "V3 Low80", "0.00", "right"),
    ("v3_sample", "V3 W-IPL Balls", "0.0", "right"),
    ("v3_availability", "V3 Avail (25-26)", "0.0%", "right"),
    ("v3_rr_xii_delta", "RR Best-XII Δ", "+0.00;-0.00;0.00", "right"),
]
bwl_pillars = [
    (1, 16, "IDENTITY, AUCTION POOL & DATA AUDIT", SLATE),
    (17, 42, "PILLAR 1: CONTROL, VARIATION, SPEED, CONTACT & PHASES", ROYAL_BLUE),
    (43, 54, "PILLAR 2: 4 ML PITCH SUMMARY (SEE FULL TAB)", TEAL),
    (55, 63, "PILLAR 3: PRESSURE & SEPARATE BIG-MATCH KNOCKOUTS", MAGENTA),
    (64, 70, "PILLAR 4: AUCTION CONTEXT", AMBER),
    (71, 73, "PILLAR 5: CRICKET IQ", PURPLE),
    (74, 82, "VERSION 3 RANKING SYSTEM & RR BEST-XII HOOK", NAVY),
]
write_vector_sheet(wb, "Bowlers_Full_Vector", "All 1,995 bowlers | Econ vs Par and Pressure adjusted for Tournament Tier + Opposing Batter Quality | Negative Econ = better", bwl, bwl_spec, bwl_pillars, freeze_cell="C5", print_cols="P")

# =====================================================================
# SHEET 6: BOWLERS_PILLAR1_BY_PITCH (ALL 10 PILLAR 1 METRICS x 4 PITCH TYPES)
# =====================================================================
bwl_p1_spec = [
    ("player_id", "Player ID", "0", "right"),
    ("player_name", "Player Name", None, "left"),
    ("pool_segment", "Pool Segment", None, "center"),
    ("ipl_2026_team", "IPL 2026 Team", None, "left"),
    ("sample_tier", "Sample Tier", None, "center"),
    ("legal_balls", "Total Balls", "#,##0", "right"),
]
for j, p_short in [(0, "C0"), (1, "C1"), (2, "C2"), (3, "C3")]:
    bwl_p1_spec.extend([
        (f"c{j}_balls", f"{p_short} Balls", "0.0", "right"),
        (f"c{j}_econ_vs_par", f"{p_short} Econ/Par", "0.00", "right"),
        (f"c{j}_wkt24", f"{p_short} Wkt/24", "0.00", "right"),
        (f"c{j}_dot_pct", f"{p_short} Dot %", "0.0%", "right"),
        (f"c{j}_yorker_full_pct", f"{p_short} York/Full %", "0.0%", "right"),
        (f"c{j}_good_hard_pct", f"{p_short} Good/Hard %", "0.0%", "right"),
        (f"c{j}_bad_ball_pct", f"{p_short} Bad Ball %", "0.0%", "right"),
        (f"c{j}_variation_pct", f"{p_short} Var %", "0.0%", "right"),
        (f"c{j}_deep_ring_pct", f"{p_short} Deep %", "0.0%", "right"),
        (f"c{j}_false_shot_pct", f"{p_short} False %", "0.0%", "right"),
    ])
bwl_p1_pillars = [
    (1, 6, "PLAYER IDENTITY", SLATE),
    (7, 16, "CLUSTER 0: EXTREME FLAT PACE ROADS (SRH, PBKS ALT)", AMBER),
    (17, 26, "CLUSTER 1: PACE-LEANING BALANCED (MI, PBKS, GT)", ROYAL_BLUE),
    (27, 36, "CLUSTER 2: SLOW / GRIPPING SPIN (CSK, LSG, RR GUWAHATI)", TEAL),
    (37, 46, "CLUSTER 3: HIGH-SCORING SPIN-HEAVY (RR JAIPUR, KKR, DC, RCB)", MAGENTA),
]
write_vector_sheet(wb, "Bowlers_Pillar1_By_Pitch", "Every core Pillar 1 bowler metric distributed across all 4 ML pitch clusters (soft GMM weighted & shrunk to player baseline)", bwl_p1, bwl_p1_spec, bwl_p1_pillars, freeze_cell="C5", print_cols="P")

# Wire exact Executive_Dashboard Top 10 formulas:
# Batters_Full_Vector: Col 2=B (Name), Col 15=O (RAE/100b), Col 52=AZ (Pressure Final), Col 71=BS (Composite)
# Bowlers_Full_Vector: Col 2=B (Name), Col 16=P (Econ vs Par), Col 53=BA (Pressure Final), Col 70=BR (Composite)
for i in range(10):
    r = 11 + i
    src_r = 5 + i
    ws_dash.cell(r, 1, f"=Batters_Full_Vector!B{src_r}")
    ws_dash.cell(r, 2, f"=Batters_Full_Vector!CA{src_r}")
    ws_dash.cell(r, 3, f"=Batters_Full_Vector!CB{src_r}")
    ws_dash.cell(r, 4, f"=Batters_Full_Vector!CC{src_r}")
    ws_dash.cell(r, 5, f"=Bowlers_Full_Vector!B{src_r}")
    ws_dash.cell(r, 6, f"=Bowlers_Full_Vector!BX{src_r}")
    ws_dash.cell(r, 7, f"=Bowlers_Full_Vector!BY{src_r}")
    ws_dash.cell(r, 8, f"=Bowlers_Full_Vector!BZ{src_r}")

# =====================================================================
# SHEET 7: VENUE_CLUSTERS
# =====================================================================
ws_ven = wb.create_sheet("Venue_Clusters")
ws_ven.views.sheetView[0].showGridLines = True
ws_ven.merge_cells("A1:P1")
ws_ven["A1"] = "ML 4-Pitch Venue Clusters (Tier-Normalised PCA + Soft GMM on 07_venues.csv)"
style_range(ws_ven, "A1:P1", font=Font(name="Calibri", size=14, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=TEAL), alignment=Alignment(horizontal="left", vertical="center", indent=1))
ws_ven.row_dimensions[1].height = 26

ws_ven.merge_cells("A2:P2")
ws_ven["A2"] = "PC1 = Batting Flatness (52.1% var), PC2 = Chasing Bias (21.0% var), PC3 = Spin Reliance (18.7% var) | Total 3-axis variance: 91.8%"
style_range(ws_ven, "A2:P2", font=Font(name="Calibri", size=10, italic=True, color="334155"), fill=PatternFill("solid", fgColor=LIGHT_BG), alignment=Alignment(horizontal="left", vertical="center", indent=1))
ws_ven.row_dimensions[2].height = 19

ven_spec = [
    ("venue_id", "Venue ID", "0", "right"), ("venue_country", "Country", None, "left"), ("tier", "Tier", None, "center"),
    ("matches", "Matches", "#,##0", "right"), ("avg_first_inn_total", "Avg 1st Inn", "0.0", "right"),
    ("chasing_win_pct", "Chase Win %", "0.0", "right"), ("pace_economy", "Pace Econ", "0.00", "right"),
    ("spin_economy", "Spin Econ", "0.00", "right"), ("spin_share_of_balls_pct", "Spin Share %", "0.0", "right"),
    ("rr_ipl_home_venue", "RR Home", None, "center"), ("PC1_flatness", "PC1 Flatness", "0.00", "right"),
    ("PC2_chasing_bias", "PC2 Chasing", "0.00", "right"), ("PC3_spin_reliance", "PC3 Spin", "0.00", "right"),
    ("cluster_id", "Cluster ID", "0", "center"), ("cluster_name", "ML Pitch Archetype", None, "left"),
    ("p_c3", "P(C3 Jaipur-Type)", "0.0%", "right"),
]
for ci, (_, hdr, _, al) in enumerate(ven_spec, 1):
    c = ws_ven.cell(4, ci, hdr)
    c.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor=TEAL)
    c.alignment = Alignment(horizontal=al, vertical="center")
    c.border = thin_border
ws_ven.row_dimensions[4].height = 22

ven_sorted = ven.copy()
ven_sorted["_is_ipl"] = (ven_sorted["tier"] != "IPL").astype(int)
ven_sorted = ven_sorted.sort_values(["_is_ipl", "matches"], ascending=[True, False]).drop(columns=["_is_ipl"]).reset_index(drop=True)
for i, row in ven_sorted.iterrows():
    r = 5 + i
    for ci, (scol, _, fmt, al) in enumerate(ven_spec, 1):
        val = "YES" if (scol == "rr_ipl_home_venue" and bool(row[scol])) else ("NO" if scol == "rr_ipl_home_venue" else clean_val(row[scol]))
        c = ws_ven.cell(r, ci, val)
        c.font = Font(name="Calibri", size=10)
        c.border = thin_border
        if i % 2 == 1:
            c.fill = PatternFill("solid", fgColor=ALT_ROW)
        c.alignment = Alignment(horizontal=al, vertical="center")
        if fmt and val is not None:
            c.number_format = fmt
    ws_ven.row_dimensions[r].height = 18
ws_ven.freeze_panes = "D5"
ws_ven.auto_filter.ref = f"A4:P{len(ven_sorted)+4}"
for ci, (_, hdr, _, _) in enumerate(ven_spec, 1):
    ws_ven.column_dimensions[get_column_letter(ci)].width = 24 if ci == 15 else (16 if ci == 2 else max(len(hdr) + 3, 11))
ws_ven.page_setup.orientation = "landscape"
ws_ven.sheet_properties.pageSetUpPr.fitToPage = True
ws_ven.page_setup.fitToWidth = 1
ws_ven.page_setup.fitToHeight = 1
ws_ven.print_area = "A1:P32"

# =====================================================================
# SHEET 8: FEATURE_DICTIONARY
# =====================================================================
ws_dict = wb.create_sheet("Feature_Dictionary")
ws_dict.views.sheetView[0].showGridLines = True
ws_dict.merge_cells("A1:D1")
ws_dict["A1"] = "Plain-English Feature Dictionary & Tournament/Opposition Calibration"
style_range(ws_dict, "A1:D1", font=Font(name="Calibri", size=14, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=NAVY), alignment=Alignment(horizontal="left", vertical="center", indent=1))
ws_dict.row_dimensions[1].height = 26

dict_rows = [
    ("Joint Ridge Tier & Opponent Model", "Solved on clean_runs - 6.0 * is_out (444,690 non-wide balls)", "All Players", "Zero hand-picked league weights: Joint Player-Opponent-Venue Ridge estimates IPL=1.000, T20_WC_FM=0.680, T20I_FM=0.597, SMAT=0.455, State League=0.426, T20_WC_ASSOC=0.421, T20I_ASSOC=0.380, Emerging=0.369."),
    ("Headline Ranking (Version 3 System)", "V3 Rank, Pool, Consensus, Val/Match, Low80 & RR XII Δ", "All Players", "Replaces old Composite/Cautious RAR: Proven (>=300 absence-safe weighted IPL balls) ranked by 50:50 Consensus (xRAR + Runs/Inn for Bat; xRAR + Econ vs Par for Bowl); Scouting ranked by Low80 with debut translation error. RR Best-XII Δ is kept separate as an auction hook."),
    ("Auction Pool & Data Audit Flags", "Auction Pool + Data Audit Flag (Nationality/Age)", "All Players", "Current Top 10 is a full-dataset benchmark; update Auction Pool from PENDING_DEC3_LIST once BCCI publishes the 3rd Dec list. Players missing nationality or age are explicitly flagged."),
    ("Pillar 1 — Performance", "Overall + Full Breakdown on Pillar1_By_Pitch Tabs", "Batters & Bowlers", "Includes Spatial Unorthodoxy, 6 length bands, clean contact, shrunk actual out rate (no dropped-catch proxy), quality-adjusted actual bowler wickets (1.15x bowled/LBW/stumped vs 0.95x caught), and full 4-pitch splits."),
    ("Pillar 2 — 4 ML Pitch Types", "C0 Flat | C1 Balanced | C2 Slow | C3 Spin-Heavy", "Batters & Bowlers", "Soft GMM pitch-cluster performance, shrunk toward each player's baseline. RR Home flag fixed strictly to IPL 2023-26 home venues: Jaipur (6) and Guwahati (1241)."),
    ("Pillar 3 — Pressure & Separate Knockouts", "Pressure Final + Separate KO Balls / KO RAE / KO Econ", "Batters & Bowlers", "Rebuilt fresh on all 462,043 Round 2 deliveries. Knockout performance is reported in separate Big-Match columns and excluded from main RAR weights to avoid strong-team bias."),
    ("Pillar 4 & 5 — Context & Cricket IQ", "Form Trend, XI Trust, Impact Sub, Age, Composure, Bounce-Back", "Batters & Bowlers", "2025-26 vs 2022-24 trend, starting-XI rate, workload overs, age as of 1 April 2027, and sequential decision-making metrics (kept as scouting/fit features, not mixed into RAR)."),
]
for ci, h in enumerate(["Pillar / Concept", "Feature Group", "Applies To", "Plain-English Meaning"], 1):
    c = ws_dict.cell(3, ci, h)
    c.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor=ROYAL_BLUE)
    c.alignment = Alignment(horizontal="left", vertical="center")
    c.border = thin_border
ws_dict.row_dimensions[3].height = 22

for i, (p, fg, ap, desc) in enumerate(dict_rows):
    r = 4 + i
    for ci, val in enumerate([p, fg, ap, desc], 1):
        c = ws_dict.cell(r, ci, val)
        c.font = Font(name="Calibri", size=10, bold=(ci == 1))
        c.border = thin_border
        if i % 2 == 1:
            c.fill = PatternFill("solid", fgColor=ALT_ROW)
        c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws_dict.row_dimensions[r].height = 38

ws_dict.merge_cells("A13:D13")
ws_dict["A13"] = "Tournament Strength Weights & Additive Difficulty Offsets (IPL = 0.00 Reference)"
style_range(ws_dict, "A13:D13", font=Font(name="Calibri", size=11, bold=True, color="FFFFFF"), fill=PatternFill("solid", fgColor=SLATE), alignment=Alignment(horizontal="left", vertical="center", indent=1))
ws_dict.row_dimensions[13].height = 22

for ci, h in enumerate(["Competition Tier (Zero Manual Weights)", "Empirical Strength (IPL=1)", "Bowling Diff vs IPL (/100b)", "Batting Diff vs IPL (/100b)"], 1):
    c = ws_dict.cell(14, ci, h)
    c.font = Font(name="Calibri", size=10, bold=True, color=NAVY)
    c.fill = PatternFill("solid", fgColor=LIGHT_BG)
    c.alignment = Alignment(horizontal="left" if ci == 1 else "right", vertical="center")
    c.border = thin_border
ws_dict.row_dimensions[14].height = 20

for idx, tname in enumerate(["IPL", "T20_WC_FM", "T20I_FM", "SMAT", "STATE_LEAGUE", "T20_WC_ASSOC", "T20I_ASSOC", "EMERGING"]):
    r = 15 + idx
    qw = tier_cal["tier_quality_weights"][tname]
    bo = tier_cal["bat_tier_offset_per_100b"][tname]
    wo = tier_cal["bowl_tier_offset_per_100b"][tname]
    for ci, (val, fmt, al) in enumerate([(tname, None, "left"), (qw, "0.00", "right"), (bo, "0.0", "right"), (wo, "0.00", "right")], 1):
        c = ws_dict.cell(r, ci, val)
        c.font = Font(name="Calibri", size=10)
        c.border = thin_border
        c.alignment = Alignment(horizontal=al, vertical="center")
        if fmt:
            c.number_format = fmt
    ws_dict.row_dimensions[r].height = 19


ws_dict.column_dimensions["A"].width = 30
ws_dict.column_dimensions["B"].width = 38
ws_dict.column_dimensions["C"].width = 22
ws_dict.column_dimensions["D"].width = 72
ws_dict.freeze_panes = "A4"
ws_dict.page_setup.orientation = "landscape"
ws_dict.sheet_properties.pageSetUpPr.fitToPage = True
ws_dict.page_setup.fitToWidth = 1
ws_dict.page_setup.fitToHeight = 1

# =====================================================================
# SAVE, RECALCULATE, VALIDATE & RENDER PREVIEWS
# =====================================================================
out_path = OUT_DIR / "RR_Player_Feature_Vectors.xlsx"
wb.save(str(out_path))
print(f"Saved upgraded workbook: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")

recalc_dir = PREV_DIR / "recalc_tmp"
recalc_dir.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
    subprocess.run(
        [
            "libreoffice", f"-env:UserInstallation=file://{lo_profile}",
            "--headless", "--nologo", "--nolockcheck", "--norestore", "--calc",
            "--convert-to", "xlsx", "--outdir", str(recalc_dir), str(out_path),
        ],
        env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"},
        timeout=120, check=True,
    )
shutil.move(str(recalc_dir / out_path.name), str(out_path))
shutil.rmtree(recalc_dir, ignore_errors=True)

res = subprocess.run(["python3", "scripts/validate_excel.py", str(out_path)], capture_output=True, text=True)
print(res.stdout[:2500])
if res.returncode != 0:
    raise SystemExit(f"Validation failed: {res.returncode}")

with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
    subprocess.run(
        [
            "libreoffice", f"-env:UserInstallation=file://{lo_profile}",
            "--headless", "--nologo", "--nolockcheck", "--norestore", "--calc",
            "--convert-to", "pdf", "--outdir", str(PREV_DIR), str(out_path),
        ],
        env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"},
        timeout=120, check=True,
    )
pdf_path = PREV_DIR / f"{out_path.stem}.pdf"
doc = pdfium.PdfDocument(str(pdf_path))
print(f"PDF rendered: {len(doc)} pages")
for i, page in enumerate(doc):
    bmp = page.render(scale=1.6)
    img_path = (PREV_DIR / f"{out_path.stem}_v2_page_{i + 1}.png").resolve()
    bmp.to_pil().save(str(img_path))
    print(f"Rendered preview: {img_path}")
doc.close()
print("UPGRADED WORKBOOK COMPLETE.")
