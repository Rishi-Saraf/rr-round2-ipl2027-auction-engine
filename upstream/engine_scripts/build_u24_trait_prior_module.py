#!/usr/bin/env python3
"""Wire the validated Pure-Mechanics Trait Prior (no XI Trust / Top-Tier) into
a U-24 Indian Young Talent Scouting module and append a styled 'U-24 Scouting'
tab to 09_RR_IPL2027_auction_plan_v4_updated.xlsx, leaving all 18 existing sheets intact.
"""
import os
import sys
import shutil
import tempfile
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pypdfium2 as pdfium

WORKSPACE = Path(__file__).resolve().parents[1]  # was the earlier workspace root; kept for reference only
ROOT = WORKSPACE / "rr_cp1_1"
V4_DIR = WORKSPACE / "claude_v4"
OUT_DIR = WORKSPACE / "artifacts/file_generation/ttl=63d/output"
INT_DIR = WORKSPACE / "artifacts/file_generation/ttl=63d/intermediate"
INT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
from test_trait_prior_backtest import (
    WeightedRidgeCV, fb25, fw25, bat_y26, bwl_y26,
    BAT_TRAITS, BWL_TRAITS, BAT_COL_MAP, BWL_COL_MAP,
    b_all, measure_w_phase, measure_domestic_translation, compute_prior_ipl_and_dom,
)

# 1. Pure-Mechanics feature lists (no XI Trust % or Top-Tier %)
BAT_MECH = [c for c in BAT_TRAITS if c not in ("XI Trust %", "Top-Tier %")]
BWL_MECH = [c for c in BWL_TRAITS if c not in ("XI Trust %", "Top-Tier %")]

# Refit Pure-Mechanics RidgeCV on 2025 features -> IPL 2026 actual per-ball value
tr_bat = fb25.index.intersection(bat_y26[bat_y26["n"] >= 20].index)
m_bat = WeightedRidgeCV().fit(fb25.loc[tr_bat, BAT_MECH], bat_y26.loc[tr_bat, "y"].values, bat_y26.loc[tr_bat, "n"].values)

tr_bwl = fw25.index.intersection(bwl_y26[bwl_y26["n"] >= 20].index)
m_bwl = WeightedRidgeCV().fit(fw25.loc[tr_bwl, BWL_MECH], bwl_y26.loc[tr_bwl, "y"].values, bwl_y26.loc[tr_bwl, "n"].values)

# Full-history domestic priors up to 2026
w_phase_26 = measure_w_phase(b_all)
trans_26 = measure_domestic_translation(b_all, w_phase_26)
bat_h26, bwl_h26 = compute_prior_ipl_and_dom(b_all, 2026, w_phase_26, trans_26)

# Load 352-player active pool & 70-feature vectors
pool = pd.read_csv(V4_DIR / "03_player_personas_pool.csv")
pool = pool[pool["active"] == True].copy()
pool["pid"] = pd.to_numeric(pool["pack_player_id"], errors="coerce")
pool_valid = pool.dropna(subset=["pid"]).copy()
pool_valid["pid"] = pool_valid["pid"].astype(int)
pool_ids = set(pool_valid["pid"])

bv = pd.read_csv(ROOT / "intermediate/batters_vectors.csv")
wv = pd.read_csv(ROOT / "intermediate/bowlers_vectors.csv")

def build_u24_table(df, hist_df, col_map, trait_cols, model, balls_col, discipline, k_shrink):
    X = pd.DataFrame({dst: df[src] if src in df.columns else np.nan for src, dst in col_map.items() if dst in trait_cols}, index=df.index)
    df = df.copy()
    raw_mech = np.clip(model.predict(X[trait_cols]), -0.25, 0.25)
    df["mech_prior_pb"] = raw_mech
    df["ipl_n"] = df["player_id"].map(hist_df["ipl_n"]).fillna(0.0)
    df["ipl_v"] = df["player_id"].map(hist_df["ipl_v"]).fillna(0.0)
    df["dom_prior_pb"] = df["player_id"].map(hist_df["dom_prior"]).fillna(-0.05)

    # 50/50 Blend Prior & Empirical Bayes shrunk skill (per 100 balls)
    df["blend_prior_pb"] = 0.5 * df["dom_prior_pb"] + 0.5 * df["mech_prior_pb"]
    df["skill_base_r100"] = ((df["ipl_v"] + k_shrink * df["dom_prior_pb"]) / (df["ipl_n"] + k_shrink) * 100.0).round(2)
    df["skill_blend_r100"] = ((df["ipl_v"] + k_shrink * df["blend_prior_pb"]) / (df["ipl_n"] + k_shrink) * 100.0).round(2)
    df["mech_prior_r100"] = (df["mech_prior_pb"] * 100.0).round(2)
    df["skill_lift_r100"] = (df["skill_blend_r100"] - df["skill_base_r100"]).round(2)

    u24 = df[
        df["player_id"].isin(pool_ids)
        & (df["overseas_flag"] == "IND")
        & (df["age_apr_2027"] <= 24.5)
        & (df[balls_col] >= 100)
    ].copy()
    u24 = u24.merge(
        pool_valid[["pid", "role_persona", "expected_market_price_cr"]].drop_duplicates(subset=["pid"]),
        left_on="player_id", right_on="pid", how="left"
    )
    u24["discipline"] = discipline
    u24["balls"] = u24[balls_col].astype(int)
    u24["ipl_balls"] = u24["ipl_n"].round(0).astype(int)

    # Key standout mechanic note
    if discipline == "Batter":
        u24["key_traits"] = u24.apply(
            lambda r: f"Clean {r.get('clean_contact_pct', np.nan)*100:.0f}% | RAE Spin {r.get('rae_vs_spin', np.nan):+.1f} | Entry Ov {r.get('median_entry_over', np.nan):.1f}"
            if pd.notna(r.get("clean_contact_pct")) else "Domestic T20 profile", axis=1
        )
    else:
        u24["key_traits"] = u24.apply(
            lambda r: f"Dot {r.get('dot_pct', np.nan)*100:.0f}% | Good/Hard {r.get('len_good_hard_pct', np.nan)*100:.0f}% | Short {r.get('len_short_pct', np.nan)*100:.0f}%"
            if pd.notna(r.get("dot_pct")) else "Domestic T20 profile", axis=1
        )

    u24 = u24.sort_values("mech_prior_r100", ascending=False).reset_index(drop=True)
    return u24[[
        "discipline", "player_name", "age_apr_2027", "role_persona", "balls", "ipl_balls",
        "mech_prior_r100", "skill_base_r100", "skill_blend_r100", "skill_lift_r100",
        "v3_rank", "expected_market_price_cr", "key_traits"
    ]]

u24_bat = build_u24_table(bv, bat_h26, BAT_COL_MAP, BAT_MECH, m_bat, "balls_faced", "Batter", 160.0)
u24_bwl = build_u24_table(wv, bwl_h26, BWL_COL_MAP, BWL_MECH, m_bwl, "legal_balls", "Bowler", 210.0)
u24_all = pd.concat([u24_bat, u24_bwl], ignore_index=True)

csv_path = V4_DIR / "u24_young_talent_scouting.csv"
u24_all.to_csv(csv_path, index=False)
print(f"Saved {csv_path} ({len(u24_all)} rows: {len(u24_bat)} batters, {len(u24_bwl)} bowlers)")

# 2. Append 'U-24 Scouting' tab to 09_RR_IPL2027_auction_plan_v4_updated.xlsx
wb_path = OUT_DIR / "09_RR_IPL2027_auction_plan_v4_updated.xlsx"
wb = openpyxl.load_workbook(wb_path)
if "U-24 Scouting" in wb.sheetnames:
    del wb["U-24 Scouting"]

ws = wb.create_sheet(title="U-24 Scouting")
ws.views.sheetView[0].showGridLines = True
ws.page_setup.orientation = "landscape"
ws.sheet_properties.pageSetUpPr.fitToPage = True

NAVY = "1B2A4A"
PINK = "E91E8C"
LIGHT_BG = "F4F6FA"
BORDER_C = "D9DFE8"
GREEN_BG = "E8F5E9"

thin_border = Border(
    left=Side(style="thin", color=BORDER_C),
    right=Side(style="thin", color=BORDER_C),
    top=Side(style="thin", color=BORDER_C),
    bottom=Side(style="thin", color=BORDER_C),
)
header_fill = PatternFill(start_color=NAVY, end_color=NAVY, fill_type="solid")
sub_fill = PatternFill(start_color="E8EDF5", end_color="E8EDF5", fill_type="solid")
alt_fill = PatternFill(start_color=LIGHT_BG, end_color=LIGHT_BG, fill_type="solid")
pos_fill = PatternFill(start_color=GREEN_BG, end_color=GREEN_BG, fill_type="solid")

# Title banner (A1:M2)
ws.merge_cells("A1:M1")
ws["A1"] = "Rajasthan Royals — U-24 Indian Young Talent Scouting (Pure-Mechanics Trait Prior)"
ws["A1"].font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
ws["A1"].fill = header_fill
ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
ws.row_dimensions[1].height = 28

ws.merge_cells("A2:M2")
ws["A2"] = (
    "Active Indian players (Age <= 24.5, >= 100 balls) from 352-player 2027 pool | "
    "Pure-Mechanics Ridge Prior (no XI Trust / Top-Tier) validated on IPL 2026 holdout: "
    "Bat RMSE +0.80% (Young +2.15%), Bowl RMSE +0.53% (Young +4.03%) | 50/50 Blend with Domestic Prior"
)
ws["A2"].font = Font(name="Calibri", size=9.5, italic=True, color="1B2A4A")
ws["A2"].fill = sub_fill
ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
ws.row_dimensions[2].height = 20

# Summary KPI Strip (Rows 4-5, using live Excel formulas referencing table rows)
# Table starts at row 7 (header), data rows 8..(7+len(u24_all))
hdr_row = 7
first_row = 8
last_row = first_row + len(u24_all) - 1

kpis = [
    ("A4:C4", "U-24 Active Indian Pool", "A5:C5", f"=COUNTA(B{first_row}:B{last_row})", "0"),
    ("D4:F4", "Above-Par Mechanics (>0 r/100b)", "D5:F5", f'=COUNTIF(G{first_row}:G{last_row},">0")', "0"),
    ("G4:I4", "Avg Skill Lift (50/50 Blend)", "G5:I5", f"=AVERAGE(J{first_row}:J{last_row})", "+0.00;-0.00;0.00"),
    ("J4:M4", "Base-Price (<=₹0.50 Cr) Count", "J5:M5", f'=COUNTIF(L{first_row}:L{last_row},"<=0.5")', "0"),
]
for h_rng, h_txt, v_rng, v_f, num_fmt in kpis:
    ws.merge_cells(h_rng)
    c_h = ws[h_rng.split(":")[0]]
    c_h.value = h_txt
    c_h.font = Font(name="Calibri", size=9, bold=True, color="FFFFFF")
    c_h.fill = header_fill
    c_h.alignment = Alignment(horizontal="center", vertical="center")
    ws.merge_cells(v_rng)
    c_v = ws[v_rng.split(":")[0]]
    c_v.value = v_f
    c_v.font = Font(name="Calibri", size=13, bold=True, color=NAVY)
    c_v.fill = alt_fill
    c_v.alignment = Alignment(horizontal="center", vertical="center")
    c_v.number_format = num_fmt
ws.row_dimensions[4].height = 18
ws.row_dimensions[5].height = 24

# Table headers
headers = [
    "Discipline", "Player", "Age (Apr 27)", "Role Persona", "Total Balls", "IPL Balls",
    "Pure-Mech Prior (r/100b)", "Baseline Skill (r/100b)", "Blended Skill (r/100b)",
    "Skill Lift (r/100b)", "Old V3 Rank", "Exp. Price (₹ Cr)", "Key Ball-by-Ball Mechanics"
]
for col_i, h in enumerate(headers, start=1):
    c = ws.cell(row=hdr_row, column=col_i, value=h)
    c.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    c.fill = header_fill
    c.alignment = Alignment(horizontal="center" if col_i in (1, 3, 5, 6, 11) else ("left" if col_i in (2, 4, 13) else "right"), vertical="center", wrap_text=True)
ws.row_dimensions[hdr_row].height = 26

# Populate rows with live formula for Skill Lift (=I - H)
for idx_r, row in u24_all.iterrows():
    r_num = first_row + idx_r
    vals = [
        row["discipline"], row["player_name"], float(row["age_apr_2027"]),
        str(row["role_persona"]) if pd.notna(row["role_persona"]) else "Uncapped",
        int(row["balls"]), int(row["ipl_balls"]),
        float(row["mech_prior_r100"]), float(row["skill_base_r100"]), float(row["skill_blend_r100"]),
        f"=I{r_num}-H{r_num}",
        int(row["v3_rank"]) if pd.notna(row["v3_rank"]) else None,
        float(row["expected_market_price_cr"]) if pd.notna(row["expected_market_price_cr"]) else 0.30,
        row["key_traits"]
    ]
    for col_i, v in enumerate(vals, start=1):
        c = ws.cell(row=r_num, column=col_i, value=v)
        c.font = Font(name="Calibri", size=10, bold=(col_i == 2))
        c.border = thin_border
        if idx_r % 2 == 1:
            c.fill = alt_fill
        if col_i == 7 and isinstance(v, (int, float)) and v > 0:
            c.fill = pos_fill
            c.font = Font(name="Calibri", size=10, bold=True, color="1B5E20")
        if col_i in (1,):
            c.alignment = Alignment(horizontal="center", vertical="center")
        elif col_i in (2, 4, 13):
            c.alignment = Alignment(horizontal="left", vertical="center")
        else:
            c.alignment = Alignment(horizontal="right", vertical="center")

        if col_i == 3:
            c.number_format = "0.0"
        elif col_i in (5, 6, 11):
            c.number_format = "#,##0"
        elif col_i in (7, 8, 9, 10):
            c.number_format = "+0.00;-0.00;0.00"
        elif col_i == 12:
            c.number_format = "0.00"
    ws.row_dimensions[r_num].height = 19

# Embedded Bar Chart below table (2 blank rows gap) — Top 10 batters + bowlers by Pure-Mech Prior
chart_row = last_row + 3
# Create a compact chart helper block? No—we can chart the Top 8 Batters directly from rows 8..15!
top_bat_end = min(first_row + len(u24_bat) - 1, first_row + 7)
chart = BarChart()
chart.type = "bar"
chart.style = 10
chart.title = "Top U-24 Indian Batters — Pure-Mechanics Trait Prior (Runs / 100b)"
chart.x_axis.title = "Runs / 100 balls vs IPL Par"
chart.width = 20
chart.height = 10
data_ref = Reference(ws, min_col=7, min_row=hdr_row, max_row=top_bat_end)
cats_ref = Reference(ws, min_col=2, min_row=first_row, max_row=top_bat_end)
chart.add_data(data_ref, titles_from_data=True)
chart.set_categories(cats_ref)
chart.legend = None
chart.y_axis.tickLblPos = "low"
ws.add_chart(chart, f"A{chart_row}")

# Provenance note beside chart
note_col = "H"
ws.merge_cells(f"H{chart_row}:M{chart_row+1}")
ws[f"H{chart_row}"] = "Methodology & Provenance (rr_cp1_1/scripts/build_u24_trait_prior_module.py)"
ws[f"H{chart_row}"].font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
ws[f"H{chart_row}"].fill = header_fill
ws[f"H{chart_row}"].alignment = Alignment(horizontal="left", vertical="center", indent=1)

notes = [
    "• Model: Weighted RidgeCV trained on 2025 pure-mechanics features -> IPL 2026 actual per-ball value.",
    "• Excluded selection proxies (XI Trust %, Top-Tier %) to eliminate veteran reputation bias.",
    "• Shrinkage: Blended Skill = (IPL_v + k * (0.5*Dom_Prior + 0.5*Mech_Prior)) / (IPL_n + k).",
    "• Backtest (2024->2025 trained, 2026 unseen): Bat RMSE +0.80% (Young +2.15%), Bowl RMSE +0.53% (Young +4.03%).",
    "• Source files: 03_player_personas_pool.csv (active=True), batters_vectors.csv, bowlers_vectors.csv.",
]
for i, txt in enumerate(notes):
    r_n = chart_row + 2 + i
    ws.merge_cells(f"H{r_n}:M{r_n}")
    ws[f"H{r_n}"] = txt
    ws[f"H{r_n}"].font = Font(name="Calibri", size=9.5, color="222222")
    ws[f"H{r_n}"].alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[r_n].height = 18

ws.freeze_panes = "A8"

# Auto-fit column widths skipping merged ranges
col_widths = {1: 12, 2: 22, 3: 12, 4: 34, 5: 12, 6: 11, 7: 16, 8: 15, 9: 15, 10: 14, 11: 12, 12: 14, 13: 38}
for ci, w in col_widths.items():
    ws.column_dimensions[get_column_letter(ci)].width = w

wb.save(wb_path)
print(f"Updated workbook: {wb_path} (sheets: {len(wb.sheetnames)})")

# 3. Recalculate via headless LibreOffice
recalc_dir = INT_DIR / "recalc_u24"
recalc_dir.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
    subprocess.run([
        "libreoffice", f"-env:UserInstallation=file://{lo_profile}",
        "--headless", "--nologo", "--nolockcheck", "--norestore", "--calc",
        "--convert-to", "xlsx", "--outdir", str(recalc_dir), str(wb_path),
    ], env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"}, timeout=60, check=True)
shutil.move(recalc_dir / wb_path.name, wb_path)
shutil.rmtree(recalc_dir, ignore_errors=True)

# 4. Validate with bundled validate_excel.py
subprocess.run(["python3", "skills/excel-processing/scripts/validate_excel.py", str(wb_path)], check=True)

# 5. Render PNG preview of the last sheet (U-24 Scouting) for visual check
with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
    subprocess.run([
        "libreoffice", f"-env:UserInstallation=file://{lo_profile}",
        "--headless", "--nologo", "--nolockcheck", "--norestore", "--calc",
        "--convert-to", "pdf", "--outdir", str(INT_DIR), str(wb_path),
    ], env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"}, timeout=60, check=True)

pdf_path = INT_DIR / f"{wb_path.stem}.pdf"
doc = pdfium.PdfDocument(str(pdf_path))
n_pages = len(doc)
# Render last 2 pages (where U-24 Scouting sits)
for i in range(max(0, n_pages - 2), n_pages):
    bmp = doc[i].render(scale=2.0)
    img_path = (INT_DIR / f"u24_scouting_page_{i+1}.png").resolve()
    bmp.to_pil().save(str(img_path))
    print(f"Rendered preview: {img_path}")
doc.close()
