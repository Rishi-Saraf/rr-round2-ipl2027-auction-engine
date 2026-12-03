import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import config
#!/usr/bin/env python3
"""Rebuild RR_Player_Feature_Vectors.xlsx replacing the old Cautious RAR / Composite Score
with the final Version 3 Ranking System (xRAR v2 + Switch D + Switch E + Switch F + Consensus + RR Best-XII Delta),
keeping all 67 batting and 63 bowling feature columns intact and sorting by V3 Rank.
"""
import json
import pathlib
import subprocess
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.utils import get_column_letter

INT_DIR = config.INT_DIR
OUT_DIR = config.OUT_DIR

# 1. Load full V3 tables directly by running V3 scoring logic (so every single batter/bowler gets exact V3 stats, not just Proven!)
import sys
sys.path.insert(0, "scripts")
from rr_v3_engine import (
    CHOSEN_CONSTANTS, load_raw_tables, slice_by_cutoff, measure_w_phase,
    measure_mom_k_fold, measure_domestic_translation, assign_roles, compute_availability,
)

bbb, matches, comps, players, p11 = load_raw_tables()
b_tr, m_tr, p_tr, max_d = slice_by_cutoff(bbb, matches, p11, "2026-12-31")

w_phase = measure_w_phase(b_tr)
ks = measure_mom_k_fold(b_tr)
trans = measure_domestic_translation(b_tr, w_phase)
bat_role, bat_pos, bwl_role, bwl_phase, bwl_ps = assign_roles(b_tr, players)
avail = compute_availability(p_tr, m_tr, recent_years=(2025, 2026))

decay = CHOSEN_CONSTANTS["RECENCY_DECAY"][0]
opp_k = CHOSEN_CONSTANTS["OPP_SHRINK_INN"][0]
z80 = CHOSEN_CONSTANTS["LOW80_Z"][0]
proven_min = CHOSEN_CONSTANTS["PROVEN_IPL_WEIGHTED_BALLS"][0]

b_tr["w_cal"] = decay ** np.maximum(2026 - b_tr["year"], 0)
ipl_mask = b_tr["tier"] == "IPL"

bat_py = b_tr[ipl_mask & (b_tr["is_ball_faced"] == 1)][["striker_id", "year"]].drop_duplicates()
bat_py["yr_rank"] = bat_py.groupby("striker_id")["year"].rank(ascending=False, method="dense") - 1.0
bat_py["w_bat_e"] = decay ** bat_py["yr_rank"]
b_tr = b_tr.merge(bat_py[["striker_id", "year", "w_bat_e"]], on=["striker_id", "year"], how="left")
b_tr["w_bat_e"] = b_tr["w_bat_e"].fillna(b_tr["w_cal"])

bwl_py = b_tr[ipl_mask & (b_tr["is_legal"] == 1)][["bowler_id", "year"]].drop_duplicates()
bwl_py["yr_rank"] = bwl_py.groupby("bowler_id")["year"].rank(ascending=False, method="dense") - 1.0
bwl_py["w_bwl_e"] = decay ** bwl_py["yr_rank"]
b_tr = b_tr.merge(bwl_py[["bowler_id", "year", "w_bwl_e"]], on=["bowler_id", "year"], how="left")
b_tr["w_bwl_e"] = b_tr["w_bwl_e"].fillna(b_tr["w_cal"])
b_tr["w_val"] = b_tr["phase"].map(w_phase)

# Compute V3 Batter Metrics for ALL batters
bf = b_tr[b_tr["is_ball_faced"] == 1].copy()
bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
bf["r_abv"] = bf["bat_runs"] - bf["par_r"]
bf["o_abv"] = bf["is_bat_out"] - bf["par_o"]

ipl_bf = bf[bf["tier"] == "IPL"]
dom_bf = bf[bf["tier"] != "IPL"]
g = ipl_bf.groupby("striker_id")
w_b = g["w_bat_e"].sum()
w_runs = g.apply(lambda x: np.sum(x["w_bat_e"] * x["bat_runs"]), include_groups=False)
w_r_abv = g.apply(lambda x: np.sum(x["w_bat_e"] * x["r_abv"]), include_groups=False)
w_o_abv = g.apply(lambda x: np.sum(x["w_bat_e"] * x["o_abv"]), include_groups=False)
w_wval = g.apply(lambda x: np.sum(x["w_bat_e"] * x["w_val"]), include_groups=False) / np.maximum(w_b, 1e-6)
inn_w = ipl_bf.groupby(["striker_id", "match_id"])["w_bat_e"].first().groupby("striker_id").sum()

gd = dom_bf.groupby("striker_id")
dom_b = gd["is_ball_faced"].sum()
dom_val = gd.apply(lambda x: np.sum(x["r_abv"] - x["w_val"] * x["o_abv"]), include_groups=False)
dom_rate = (dom_val / np.maximum(dom_b, 1.0)) * (dom_b / (dom_b + 150.0))

v3_bat = pd.DataFrame(index=sorted(set(bf["striker_id"].unique())))
v3_bat.index.name = "player_id"
v3_bat["v3_role"] = v3_bat.index.map(bat_role).fillna("3-4")
v3_bat["v3_sample"] = v3_bat.index.map(w_b).fillna(0.0).round(1)
v3_bat["v3_pool"] = np.where(v3_bat["v3_sample"] >= proven_min, "Proven", "Scouting")
v3_bat["w_ipl_inn"] = v3_bat.index.map(inn_w).fillna(0.0)
v3_bat["v3_rpi"] = v3_bat.index.map(w_runs).fillna(0.0) / np.maximum(v3_bat["w_ipl_inn"], 1.0)
v3_bat["dom_balls"] = v3_bat.index.map(dom_b).fillna(0)

prior_r_dom = np.clip((v3_bat.index.map(dom_rate).fillna(0.0) + trans["bat_offset"]) * trans["bat_slope"], -0.25, 0.25)
prior_pb = np.where(v3_bat["dom_balls"] >= 60, prior_r_dom, 0.0)
kr, kw = ks["k_bat_runs"], ks["k_bat_outs"]
r_sh = (v3_bat.index.map(w_r_abv).fillna(0.0) + kr * prior_pb) / (v3_bat["v3_sample"] + kr)
o_sh = v3_bat.index.map(w_o_abv).fillna(0.0) / (v3_bat["v3_sample"] + kw)
val_pb = r_sh - v3_bat.index.map(w_wval).fillna(w_phase["MID"]) * o_sh

ipl_bpi = ipl_bf.groupby(["striker_id", "match_id"]).size().reset_index(name="b")
ipl_bpi["role"] = ipl_bpi["striker_id"].map(bat_role).fillna("3-4")
role_bpi = ipl_bpi.groupby("role")["b"].mean().to_dict()
r_bpi = v3_bat["v3_role"].map(role_bpi).fillna(15.0)
d_bpi = v3_bat["v3_role"].map(trans["deb_bpi_by_role"]).fillna(r_bpi)
p_bpi = np.where(v3_bat["v3_sample"] < proven_min, d_bpi, r_bpi)
pl_bpi = (v3_bat["v3_sample"] + opp_k * p_bpi) / (v3_bat["w_ipl_inn"] + opp_k)

v3_bat["v3_value_per_match"] = (val_pb * pl_bpi).round(2)
s2_b = float(bf["r_abv"].var(ddof=1))
se_b = np.sqrt(s2_b / (v3_bat["v3_sample"] + kr) + ((kr / (v3_bat["v3_sample"] + kr)) * trans["bat_resid_std"]) ** 2)
v3_bat["v3_low80"] = (v3_bat["v3_value_per_match"] - z80 * se_b * pl_bpi).round(2)
v3_bat["v3_availability"] = v3_bat.index.map(avail).fillna(0.0).round(3)

# Consensus score within Proven batters
pb_mask = v3_bat["v3_pool"] == "Proven"
v3_bat["v3_consensus"] = np.nan
v3_bat.loc[pb_mask, "v3_consensus"] = (
    0.5 * v3_bat.loc[pb_mask, "v3_value_per_match"].rank(pct=True)
    + 0.5 * v3_bat.loc[pb_mask, "v3_rpi"].rank(pct=True)
).round(4)

# Pull RR Best-XII Delta from verified V3 CSVs
ov_csv = pd.read_csv(OUT_DIR / "v3_leaderboard_overall.csv").set_index("player_id")["rr_best_xii_delta"]
sc_csv = pd.read_csv(OUT_DIR / "v3_leaderboard_scouting.csv").set_index("player_id")["rr_best_xii_delta"]
delta_all = pd.concat([ov_csv, sc_csv])
delta_all = delta_all[~delta_all.index.duplicated(keep="first")]
v3_bat["v3_rr_xii_delta"] = v3_bat.index.map(delta_all).fillna(0.0).round(2)

# Compute V3 Bowler Metrics for ALL bowlers
bw = b_tr.copy()
bw["par_br"] = bw.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
    bw.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
)
bw["par_bw"] = bw.groupby(["tier", "year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
    bw.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
)
bw["r_saved"] = np.where(bw["is_legal"] == 1, bw["par_br"], 0.0) - bw["bwl_runs"]
bw["w_abv"] = bw["is_bwl_wkt"] - np.where(bw["is_legal"] == 1, bw["par_bw"], 0.0)

ipl_bw = bw[bw["tier"] == "IPL"]
dom_bw = bw[bw["tier"] != "IPL"]
gw = ipl_bw.groupby("bowler_id")
w_lb = gw.apply(lambda x: np.sum(x["w_bwl_e"] * x["is_legal"]), include_groups=False)
w_rs = gw.apply(lambda x: np.sum(x["w_bwl_e"] * x["r_saved"]), include_groups=False)
w_wa = gw.apply(lambda x: np.sum(x["w_bwl_e"] * x["w_abv"]), include_groups=False)
w_wval_b = gw.apply(lambda x: np.sum(x["w_bwl_e"] * x["is_legal"] * x["w_val"]), include_groups=False) / np.maximum(w_lb, 1e-6)
inn_wb = ipl_bw.groupby(["bowler_id", "match_id"])["w_bwl_e"].first().groupby("bowler_id").sum()

gdw = dom_bw.groupby("bowler_id")
dom_lb = gdw["is_legal"].sum()
dom_rs = gdw["r_saved"].sum()
dom_wa = gdw["w_abv"].sum()

v3_bwl = pd.DataFrame(index=sorted(set(bw["bowler_id"].unique())))
v3_bwl.index.name = "player_id"
v3_bwl["v3_role"] = v3_bwl.index.map(bwl_role).fillna("MID_Pace")
v3_bwl["v3_sample"] = v3_bwl.index.map(w_lb).fillna(0.0).round(1)
v3_bwl["v3_pool"] = np.where(v3_bwl["v3_sample"] >= proven_min, "Proven", "Scouting")
v3_bwl["w_ipl_inn"] = v3_bwl.index.map(inn_wb).fillna(0.0)
v3_bwl["v3_evp"] = (6.0 * v3_bwl.index.map(w_rs).fillna(0.0) / np.maximum(v3_bwl["v3_sample"], 1.0)).round(2)
v3_bwl["dom_balls"] = v3_bwl.index.map(dom_lb).fillna(0)

dom_r_rate = (v3_bwl.index.map(dom_rs).fillna(0.0) / np.maximum(v3_bwl["dom_balls"], 1.0)) * (v3_bwl["dom_balls"] / (v3_bwl["dom_balls"] + 150.0))
dom_w_rate = (v3_bwl.index.map(dom_wa).fillna(0.0) / np.maximum(v3_bwl["dom_balls"], 1.0)) * (v3_bwl["dom_balls"] / (v3_bwl["dom_balls"] + 300.0))
pr_r = np.where(v3_bwl["dom_balls"] >= 60, np.clip(dom_r_rate * trans["bwl_slope_runs"], -0.2, 0.2), 0.0)
pr_w = np.where(v3_bwl["dom_balls"] >= 60, np.clip(dom_w_rate * trans["bwl_slope_wkts"], -0.02, 0.02), 0.0)

krb, kwb = ks["k_bwl_runs"], ks["k_bwl_wkts"]
r_shb = (v3_bwl.index.map(w_rs).fillna(0.0) + krb * pr_r) / (v3_bwl["v3_sample"] + krb)
w_shb = (v3_bwl.index.map(w_wa).fillna(0.0) + kwb * pr_w) / (v3_bwl["v3_sample"] + kwb)
val_pbb = r_shb + v3_bwl.index.map(w_wval_b).fillna(w_phase["MID"]) * w_shb

ipl_bpm = ipl_bw.groupby(["bowler_id", "match_id"])["is_legal"].sum().reset_index(name="b")
ipl_bpm["role"] = ipl_bpm["bowler_id"].map(bwl_role).fillna("MID_Pace")
role_bpm = ipl_bpm.groupby("role")["b"].mean().to_dict()
r_bpm = v3_bwl["v3_role"].map(role_bpm).fillna(20.0)
pl_bpm = (v3_bwl["v3_sample"] + opp_k * r_bpm) / (v3_bwl["w_ipl_inn"] + opp_k)

v3_bwl["v3_value_per_match"] = (val_pbb * pl_bpm).round(2)
s2_bw = float(bw.loc[bw["is_legal"] == 1, "r_saved"].var(ddof=1))
se_bw = np.sqrt(s2_bw / (v3_bwl["v3_sample"] + krb) + ((krb / (v3_bwl["v3_sample"] + krb)) * trans["bwl_resid_std"]) ** 2)
v3_bwl["v3_low80"] = (v3_bwl["v3_value_per_match"] - z80 * se_bw * pl_bpm).round(2)
v3_bwl["v3_availability"] = v3_bwl.index.map(avail).fillna(0.0).round(3)

pw_mask = v3_bwl["v3_pool"] == "Proven"
v3_bwl["v3_consensus"] = np.nan
v3_bwl.loc[pw_mask, "v3_consensus"] = (
    0.5 * v3_bwl.loc[pw_mask, "v3_value_per_match"].rank(pct=True)
    + 0.5 * v3_bwl.loc[pw_mask, "v3_evp"].rank(pct=True)
).round(4)
v3_bwl["v3_rr_xii_delta"] = v3_bwl.index.map(delta_all).fillna(0.0).round(2)

# 2. Merge V3 columns into intermediate/batters_vectors.csv & bowlers_vectors.csv and sort by V3 Rank!
bat = pd.read_csv(INT_DIR / "batters_vectors.csv")
bwl = pd.read_csv(INT_DIR / "bowlers_vectors.csv")

# Drop any prior v3_* columns if re-run
bat = bat[[c for c in bat.columns if not c.startswith("v3_")]]
bwl = bwl[[c for c in bwl.columns if not c.startswith("v3_")]]

bat = bat.merge(v3_bat[["v3_pool", "v3_role", "v3_value_per_match", "v3_low80", "v3_consensus", "v3_sample", "v3_availability", "v3_rr_xii_delta"]].reset_index(), on="player_id", how="left")
bat["_is_prov"] = (bat["v3_pool"] == "Proven").astype(int)
bat = bat.sort_values(["_is_prov", "v3_consensus", "v3_low80", "v3_value_per_match"], ascending=[False, False, False, False], na_position="last").drop(columns=["_is_prov"]).reset_index(drop=True)
bat["v3_rank"] = np.arange(1, len(bat) + 1)
# Replace composite_value_score with V3 Value / Match so any downstream reference uses V3
bat["composite_value_score"] = bat["v3_value_per_match"]
bat.to_csv(INT_DIR / "batters_vectors.csv", index=False)

bwl = bwl.merge(v3_bwl[["v3_pool", "v3_role", "v3_value_per_match", "v3_low80", "v3_consensus", "v3_sample", "v3_availability", "v3_rr_xii_delta"]].reset_index(), on="player_id", how="left")
bwl["_is_prov"] = (bwl["v3_pool"] == "Proven").astype(int)
bwl = bwl.sort_values(["_is_prov", "v3_consensus", "v3_low80", "v3_value_per_match"], ascending=[False, False, False, False], na_position="last").drop(columns=["_is_prov"]).reset_index(drop=True)
bwl["v3_rank"] = np.arange(1, len(bwl) + 1)
bwl["composite_value_score"] = bwl["v3_value_per_match"]
bwl.to_csv(INT_DIR / "bowlers_vectors.csv", index=False)

print("Top 10 Batters in updated batters_vectors.csv:")
print(bat[["v3_rank", "player_id", "player_name", "v3_pool", "v3_role", "v3_value_per_match", "v3_low80", "v3_consensus", "v3_rr_xii_delta"]].head(10).to_string(index=False))
print("\nTop 10 Bowlers in updated bowlers_vectors.csv:")
print(bwl[["v3_rank", "player_id", "player_name", "v3_pool", "v3_role", "v3_value_per_match", "v3_low80", "v3_consensus", "v3_rr_xii_delta"]].head(10).to_string(index=False))

# 3. Patch scripts/build_r2_excel.py to replace Cautious RAR/Match with the full V3 Ranking block & Dashboard links
p_ex = pathlib.Path("scripts/build_r2_excel.py")
txt = p_ex.read_text()

# Update title & dashboard headers
txt = txt.replace(
    'ws_dash["A1"] = "Rajasthan Royals IPL 2027 — 5-Pillar Player Feature Vector Audit (Final — First-Principles Cautious RAR / Match)"',
    'ws_dash["A1"] = "Rajasthan Royals IPL 2027 — 5-Pillar Player Feature Vectors (Ranked by Version 3 System)"'
)
txt = txt.replace(
    'ws_dash["A9"] = "Top 10 Benchmark Batters (Filter to Auction Pool on 3 Dec)"',
    'ws_dash["A9"] = "Top 10 Proven Batters — V3 Consensus (Filter to 3 Dec Pool)"'
)
txt = txt.replace(
    'ws_dash["E9"] = "Top 10 Benchmark Bowlers (Filter to Auction Pool on 3 Dec)"',
    'ws_dash["E9"] = "Top 10 Proven Bowlers — V3 Consensus (Filter to 3 Dec Pool)"'
)
txt = txt.replace(
    'hdrs_dash = ["Batter", "Bat Val/100b", "Pressure", "Cautious RAR", "Bowler", "Econ vs Par", "Pressure", "Cautious RAR"]',
    'hdrs_dash = ["Batter", "V3 Role", "V3 Consensus", "V3 Val/Match", "Bowler", "V3 Role", "V3 Consensus", "V3 Val/Match"]'
)
txt = txt.replace(
    'ch1.title = "Top 10 IPL/T20I Batters — Cautious RAR / Match"',
    'ch1.title = "Top 10 Proven IPL Batters — V3 Value / Match (Runs)"'
)
txt = txt.replace(
    'ch1.y_axis.title = "Cautious RAR / Match (Runs)"',
    'ch1.y_axis.title = "V3 Value / Match (Runs)"'
)
txt = txt.replace(
    'ch2.title = "Top 10 IPL/T20I Bowlers — Cautious RAR / Match"',
    'ch2.title = "Top 10 Proven IPL Bowlers — V3 Value / Match (Runs)"'
)
txt = txt.replace(
    'ch2.y_axis.title = "Cautious RAR / Match (Runs)"',
    'ch2.y_axis.title = "V3 Value / Match (Runs)"'
)

# Replace the trailing composite_value_score in bat_spec with the full V3 Ranking block (cols 77..85)
old_bat_tail = '''    ("composite_value_score", "Cautious RAR/Match", "0.00", "right"),
]
bat_pillars = [
    (1, 15, "IDENTITY, AUCTION POOL & DATA AUDIT", SLATE),
    (16, 43, "PILLAR 1: PERFORMANCE (SPATIAL, UNORTHODOXY, WICKET VALUE, TACTICS)", ROYAL_BLUE),
    (44, 55, "PILLAR 2: 4 ML PITCH SUMMARY (SEE FULL TAB)", TEAL),
    (56, 64, "PILLAR 3: PRESSURE & SEPARATE BIG-MATCH KNOCKOUTS", MAGENTA),
    (65, 72, "PILLAR 4: AUCTION CONTEXT", AMBER),
    (73, 77, "PILLAR 5: CRICKET IQ & CAUTIOUS RAR", PURPLE),
]'''

new_bat_tail = '''    ("v3_rank", "V3 Rank", "0", "right"),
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
]'''
assert old_bat_tail in txt, "old_bat_tail not found"
txt = txt.replace(old_bat_tail, new_bat_tail, 1)

# Replace the trailing composite_value_score in bwl_spec with the full V3 Ranking block (cols 74..82)
old_bwl_tail = '''    ("composite_value_score", "Cautious RAR/Match", "0.00", "right"),
]
bwl_pillars = [
    (1, 16, "IDENTITY, AUCTION POOL & DATA AUDIT", SLATE),
    (17, 42, "PILLAR 1: CONTROL, VARIATION, SPEED, CONTACT & PHASES", ROYAL_BLUE),
    (43, 54, "PILLAR 2: 4 ML PITCH SUMMARY (SEE FULL TAB)", TEAL),
    (55, 63, "PILLAR 3: PRESSURE & SEPARATE BIG-MATCH KNOCKOUTS", MAGENTA),
    (64, 70, "PILLAR 4: AUCTION CONTEXT", AMBER),
    (71, 74, "PILLAR 5: CRICKET IQ & CAUTIOUS RAR", PURPLE),
]'''

new_bwl_tail = '''    ("v3_rank", "V3 Rank", "0", "right"),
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
]'''
assert old_bwl_tail in txt, "old_bwl_tail not found"
txt = txt.replace(old_bwl_tail, new_bwl_tail, 1)

# Re-wire Executive_Dashboard Top 10 formulas to exact new V3 column letters:
# Batters: col 2=B (Name), col 79=CA (V3 Role), col 80=CB (V3 Consensus), col 81=CC (V3 Val/Match)
# Bowlers: col 2=B (Name), col 76=BX (V3 Role), col 77=BY (V3 Consensus), col 78=BZ (V3 Val/Match)
old_wire = '''    ws_dash.cell(r, 1, f"=Batters_Full_Vector!B{src_r}")
    ws_dash.cell(r, 2, f"=Batters_Full_Vector!S{src_r}")
    ws_dash.cell(r, 3, f"=Batters_Full_Vector!BD{src_r}")
    ws_dash.cell(r, 4, f"=Batters_Full_Vector!BY{src_r}")
    ws_dash.cell(r, 5, f"=Bowlers_Full_Vector!B{src_r}")
    ws_dash.cell(r, 6, f"=Bowlers_Full_Vector!R{src_r}")
    ws_dash.cell(r, 7, f"=Bowlers_Full_Vector!BC{src_r}")
    ws_dash.cell(r, 8, f"=Bowlers_Full_Vector!BV{src_r}")'''

new_wire = '''    ws_dash.cell(r, 1, f"=Batters_Full_Vector!B{src_r}")
    ws_dash.cell(r, 2, f"=Batters_Full_Vector!CA{src_r}")
    ws_dash.cell(r, 3, f"=Batters_Full_Vector!CB{src_r}")
    ws_dash.cell(r, 4, f"=Batters_Full_Vector!CC{src_r}")
    ws_dash.cell(r, 5, f"=Bowlers_Full_Vector!B{src_r}")
    ws_dash.cell(r, 6, f"=Bowlers_Full_Vector!BX{src_r}")
    ws_dash.cell(r, 7, f"=Bowlers_Full_Vector!BY{src_r}")
    ws_dash.cell(r, 8, f"=Bowlers_Full_Vector!BZ{src_r}")'''
assert old_wire in txt, "old_wire not found"
txt = txt.replace(old_wire, new_wire, 1)

# Update Feature_Dictionary Headline Metric description
old_dict = '''    ("Headline Metric (Cautious RAR/Match)", "First-Principles Runs Above Replacement per Match", "All Players", "Avg balls/overs per match x (Tournament/Opponent-Adjusted RAE or Econ + 6.5 runs/wicket) minus 0.5 x SE uncertainty buffer. Zero arbitrary composite percentages."),'''
new_dict = '''    ("Headline Ranking (Version 3 System)", "V3 Rank, Pool, Consensus, Val/Match, Low80 & RR XII Δ", "All Players", "Replaces old Composite/Cautious RAR: Proven (>=300 absence-safe weighted IPL balls) ranked by 50:50 Consensus (xRAR + Runs/Inn for Bat; xRAR + Econ vs Par for Bowl); Scouting ranked by Low80 with debut translation error. RR Best-XII Δ is kept separate as an auction hook."),'''
if old_dict in txt:
    txt = txt.replace(old_dict, new_dict, 1)

p_ex.write_text(txt)
print("Patched scripts/build_r2_excel.py successfully.")
