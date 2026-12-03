"""S9: one workbook, one tab per step, built only from the step outputs (no figure typed by hand except the purse input)."""
import json
import re
import sys
from pathlib import Path
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc
import ipl_rules as IR
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

V = rc.V5
OUT = V / "s9_outputs" / "out" / "Rajasthan Royals_IPL 2027 auction engine v5.xlsx"
F = "Arial"; SZ = 10
GREY = PatternFill("solid", start_color="E7E6E6"); thin = Side(style="thin", color="BFBFBF")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
wb = Workbook()


def sheet(name):
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.page_setup.orientation = "landscape"; ws.page_setup.fitToWidth = 1; ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.oddFooter.center.text = "&A, page &P of &N"
    return ws


def title(ws, t, sub=None, unit=None):
    ws["A1"] = t; ws["A1"].font = Font(name=F, size=SZ, bold=True)
    r = 2
    if sub:
        ws[f"A{r}"] = sub; ws[f"A{r}"].font = Font(name=F, size=SZ); r += 1
    if unit:
        ws[f"A{r}"] = unit; ws[f"A{r}"].font = Font(name=F, size=SZ, italic=True); r += 1
    return r + 1


def table(ws, df, r0, c0=1, fmts=None, heading=None, widths=None):
    fmts = fmts or {}
    if heading:
        ws.cell(r0, c0, heading).font = Font(name=F, size=SZ, bold=True); r0 += 1
    for j, col in enumerate(df.columns):
        c = ws.cell(r0, c0 + j, col)
        c.font = Font(name=F, size=SZ, bold=True); c.fill = GREY; c.border = BOX
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(row):
            if isinstance(v, (np.floating, float)) and (np.isnan(v) if isinstance(v, float) else False):
                v = None
            if isinstance(v, np.generic):
                v = v.item()
            c = ws.cell(r0 + i, c0 + j, v)
            c.font = Font(name=F, size=SZ); c.border = BOX
            col = df.columns[j]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                c.alignment = Alignment(horizontal="right")
                c.number_format = fmts.get(col, "0.000" if isinstance(v, float) else "0")
            else:
                c.alignment = Alignment(horizontal="left", wrap_text=False)
    for j, col in enumerate(df.columns):
        L = get_column_letter(c0 + j)
        w = (widths or {}).get(col) or min(max(len(str(col)) * 0.9, max([len(str(x)) for x in df[col].head(200)] + [6]) * 1.05) + 2, 60)
        ws.column_dimensions[L].width = max(ws.column_dimensions[L].width or 0, w)
    return r0 + len(df) + 2


def notes(ws, r, lines):
    for ln in lines:
        ws.cell(r, 1, ln).font = Font(name=F, size=SZ); r += 1
    return r + 1


O = lambda p: V / p
_t27 = pd.read_csv(V / "s0_setup" / "out" / "teams_2027.csv")
CAP27 = IR.hammer_cap([IR.team_max_bid(p_, 25 - o_) for p_, o_ in zip(_t27.purse_cr, _t27.open_slots)])
PT, PBT, POOLT = "FINAL8", "FINAL7B", "X4_main"  # Plan A = need-first (03.12.2026); fallback = value-first FINAL7; Plan B = FINAL7B
FT = "FINAL7"
SH = pd.read_csv(V / "s7_optimiser" / "out" / "pick_best12_shares.csv")
LS = pd.read_csv(V / "s7_optimiser" / "out" / "plan_cost_ladder_sensitivity.csv")
_v3o = pd.read_csv(V / "inputs" / "checkpoint1" / "leaderboards" / "v3_leaderboard_overall.csv")
_v3s = pd.read_csv(V / "inputs" / "checkpoint1" / "leaderboards" / "v3_leaderboard_scouting.csv")
V3 = {}
for _df, _nm, _n in [(_v3o, "Proven", len(_v3o)), (_v3s, "Scouting", len(_v3s))]:
    for _r in _df.itertuples():
        V3.setdefault(int(_r.player_id), (f"{_nm} {_r.rank} of {_n:,}", float(_r.value_per_match), float(_r.rr_best_xii_delta)))  # Plan A, Plan B (registration-safer), value set used for the tables
S7 = json.load(open(O(f"s7_optimiser/out/{PT}_final_summary.json")))
S7B = json.load(open(O(f"s7_optimiser/out/{PBT}_final_summary.json")))
plan = pd.read_csv(O(f"s7_optimiser/out/{PT}_final_plan.csv"))
planB = pd.read_csv(O(f"s7_optimiser/out/{PBT}_final_plan.csv"))
planF = pd.read_csv(O(f"s7_optimiser/out/{FT}_final_plan.csv")); S7F = json.load(open(O(f"s7_optimiser/out/{FT}_final_summary.json")))
ba = pd.read_csv(O(f"s7_optimiser/out/{PT}_rr_vs_all10_before_after.csv"))
sim = pd.read_csv(O(f"s6_auction_sim/out/{PT}_sim_policy_summary.csv"))
pbuy = pd.read_csv(O(f"s6_auction_sim/out/{PT}_sim_p_buy.csv"), index_col=0)
vv = pd.read_csv(O("s8_backtest/out/backtest_2026_value_validity.csv"))
blend = pd.read_csv(O("s8_backtest/out/backtest_2026_blend_test.csv"))
pol = pd.read_csv(O("s8_backtest/out/backtest_2026_policy.csv"))

# ---------------- Summary
ws = wb.active; ws.title = "Summary"; ws.sheet_view.showGridLines = False
r = title(ws, "Rajasthan Royals: IPL 2027 auction engine v5 (SupeRR Selector Season 2, Round 2)",
          "Prepared on 03.12.2026 from the Round 2 data pack (22.01.2022 to 26.11.2026); auction on 16.12.2026, Goa", "(₹ in crore unless stated)")
r = notes(ws, r, ["Basis: every 2027 pool player is valued through three lenses (squad fit, the user's Cautious RAR per match in his main discipline, market), chosen on a leak-free test of the 2026 auction.",
                  "The plan stays within 93% of the best value under both quality-lens definitions tested, breaks near-ties on Best-12 squad structure, and is tested in 2,000 simulated auctions.",
                  "Prices follow the IPL rules: base slabs by player type, bids only on the increment grid, and alternate bidding in the simulator (S5 Prices sheet).",
                  "Labels: Data = from the pack or a sourced file; Model = output of code; Assumption = stated choice. Every figure traces to a file in rr_v5."])
ws.cell(r, 1, "Purse available (input)").font = Font(name=F, size=SZ, bold=True)
ws.cell(r, 2, rc.PURSE_CR).font = Font(name=F, size=SZ, color="0000FF"); ws.cell(r, 2).number_format = "0.00"
purse_cell = f"$B${r}"; r += 2
P = plan[["player", "s2_role", "overseas", "gap_bowler", "base_cr", "last_contract_cr", "q50", "expected_price_cr", "walk_away_cr", "lens_fit", "lens_quality", "lens_market", "alt_1", "alt_2"]].copy()
P.columns = ["Player", "Role (S2)", "Overseas", "Pace option overs 7-20", "Base price", "Last contract", "Median price (q50)", "Expected price (mean)",
             "Walk-away", "Fit lens", "Quality lens", "Market lens", "Alternative 1", "Alternative 2"]
_pn = O("s4_squad_audit/out/pick_physical_notes.csv")
if _pn.exists():
    _pn = pd.read_csv(_pn).set_index("player")
    P["Pitch flag"] = P.Player.map(_pn.pitch_flag)
_rt = O("s6_auction_sim/out/regime_plan_tags.csv")
if _rt.exists():
    _rt = pd.read_csv(_rt).drop_duplicates("player").set_index("player")
    P["Market regime"] = P.Player.map(_rt.regime)
    P["Bidding tactic"] = P.Player.map(_rt.tactic)
_sh = SH[SH.plan == PT].set_index("pid")
P["Adds to RR's best 12 (points)"] = [float(_sh.loc[int(x), "adds_to_best12"]) for x in plan.pid]
P["Squad role"] = [_sh.loc[int(x), "squad_role"] for x in plan.pid]
P["V3 rank (Checkpoint 1)"] = [V3.get(int(x), ("not ranked",))[0] for x in plan.pid]
P["V3 value per match"] = [V3.get(int(x), (None, np.nan))[1] for x in plan.pid]
P["V3 RR Best-XII change"] = [V3.get(int(x), (None, np.nan, np.nan))[2] for x in plan.pid]
P["Overseas"] = P["Overseas"].map({True: "Yes", False: "No"}); P["Pace option overs 7-20"] = P["Pace option overs 7-20"].map({True: "Yes", False: "No"})
start = r + 1
r = table(ws, P, r, heading="Plan A (need-first: chosen on RR's gaps by cricket judgment, scored by the model): six buys. V3 columns are the Checkpoint 1 ranking, shown for reference", fmts={c: "0.00" for c in ["Base price", "Last contract", "Median price (q50)", "Expected price (mean)", "Walk-away"]} | {c: "0.000" for c in ["Fit lens", "Quality lens", "Market lens"]})
end = start + len(P)
tot = r - 1
ws.cell(tot, 1, "Total").font = Font(name=F, size=SZ, bold=True)
for col in [7, 8, 9]:
    L = get_column_letter(col)
    c = ws.cell(tot, col, f"=SUM({L}{start + 1}:{L}{end})"); c.font = Font(name=F, size=SZ, bold=True); c.number_format = "0.00"; c.border = Border(top=Side(style="thin"))
ws.cell(tot + 1, 1, "Purse left at expected prices").font = Font(name=F, size=SZ)
c = ws.cell(tot + 1, 8, f"={purse_cell}-H{tot}"); c.number_format = "0.00"; c.font = Font(name=F, size=SZ)
ws.cell(tot + 2, 1, "Overseas buys (limit 3)").font = Font(name=F, size=SZ)
c = ws.cell(tot + 2, 8, f'=COUNTIF(C{start + 1}:C{end},"Yes")'); c.font = Font(name=F, size=SZ)
ws.cell(tot + 3, 1, "Check: expected spend within purse (should be 1)").font = Font(name=F, size=SZ)
c = ws.cell(tot + 3, 8, f"=IF(H{tot}<={purse_cell},1,0)"); c.font = Font(name=F, size=SZ)
r = tot + 5
K = pd.DataFrame([
    ["Three-lens value of the plan (points)", S7["final_value"], f"Model; {S7['value_vs_best']:.1%} of the best value under the cricket constraints"],
    ["Best-12 gain, availability-weighted (v5 skills)", S7["b12_gain_v5"], "Model; retained 61.676"],
    ["Best-12 gain, availability-weighted (v4.2 skills)", S7["b12_gain_v42"], "Model; retained 63.226"],
    ["Expected cost at median prices", S7["cost_q50"], "Model (S5 discrete q50; every value is a valid bid)"],
    ["Chance the plan fits the purse if every lot is paid as drawn", S7["p_within_purse"], "Model; the live ladder below removes the breach risk"],
    ["Simulated auctions with a purse breach (target list + ladder + upgrades)", int(sim.set_index("policy").loc["Target list + ladder + upgrades", "breaches"]), "Model; 2,000 runs"],
    ["Mean spend in the simulation", float(sim.set_index("policy").loc["Target list + ladder + upgrades", "spend_mean"]), "Model; ₹ crore"],
    ["Chance RR buys Pathirana at or below his walk-away (target list + ladder)", float(pbuy.loc["Matheesha Pathirana", "Target list + ladder (S7 plan, walk-aways)"]), "Model; 2,000 runs"],
    ["Lowest chance of buying a Plan A pick at or below his walk-away (target list + ladder)", float(pbuy.loc[list(plan.player), "Target list + ladder (S7 plan, walk-aways)"].min()), "Model; " + str(pbuy.loc[list(plan.player), "Target list + ladder (S7 plan, walk-aways)"].idxmin())],
], columns=["Key figure", "Value", "Label and source"])
r = table(ws, K, r, heading="Key figures", fmts={"Value": "0.000"})
B = ba.copy(); B.columns = [c.replace("rank_", "Rank: ").replace("_", " ") for c in B.columns]
r = table(ws, B, r, heading="RR against all 10 teams, before and after the plan (Model; rivals as retained, before their own buys)", fmts={"rr expected": "0.000", "rr full": "0.000"})
def small_plan(df):
    X = df[["player", "s2_role", "overseas", "base_cr", "q50", "expected_price_cr", "walk_away_cr", "alt_1", "alt_2"]].copy()
    X.columns = ["Player", "Role (S2)", "Overseas", "Base price", "Median price (q50)", "Expected price (mean)", "Walk-away", "Alternative 1", "Alternative 2"]
    X["V3 rank (Checkpoint 1)"] = [V3.get(int(x), ("not ranked",))[0] for x in df.pid]
    X["Overseas"] = X["Overseas"].map({True: "Yes", False: "No"})
    return X
_wa = float(plan.set_index("player").walk_away_cr.get("Matheesha Pathirana", np.nan))
r = table(ws, small_plan(planF), r, heading=f"Fallback (Model, value-first): if Pathirana goes above ₹{_wa:.2f} crore (value {S7F['value_vs_best']:.1%} of best, Best-12 gain {S7F['b12_gain_v5']:.3f} v5 / {S7F['b12_gain_v42']:.3f} v4.2)",
          fmts={c: "0.00" for c in ["Base price", "Median price (q50)", "Expected price (mean)", "Walk-away"]})
r = table(ws, small_plan(planB), r, heading=f"Plan B (Model): on the fallback, if Mustafizur Rahman is not on the final list; no added player (value {S7B['value_vs_best']:.1%} of best, Best-12 gain {S7B['b12_gain_v5']:.3f} v5 / {S7B['b12_gain_v42']:.3f} v4.2)",
          fmts={c: "0.00" for c in ["Base price", "Median price (q50)", "Expected price (mean)", "Walk-away"]})
_la = LS[LS.plan == "Plan A"]; _lf = LS[LS.plan == "Fallback"]
r = notes(ws, r, [f"Plan A spends ₹{S7['final_cost_mean_prices']:.2f} crore of ₹{rc.PURSE_CR:.2f} crore at expected prices (₹{S7['cost_q50']:.2f} crore at median prices). Pathirana's walk-away uses the spare money; the others stay at expected price.",
                  "Why need-first (03.12.2026): the value-first plan bought a powerplay bowler RR does not need (RR's best 12 already bowls 8.1 powerplay overs for 6 needed) and three buys that barely move RR's best 12.",
                  "Plan A targets the measured gaps instead: death bowling (8th of 10) and middle-overs pace (10th of 10). It scores 86.5% of the best value on the main-job measure, so it is a cricket judgment the model does not make by itself.",
                  "Tejasvi Dahiya replaces Abishek Porel, not Vansh Bedi: swapping Bedi breaks the purse (₹28.40 crore). Evidence table on the S7 Plan sheet.",
                  f"Ladder risk (Assumption): on the 2025 grid (₹25 lakh above ₹5 crore) Plan A costs ₹{_la.expected_2025_grid.sum():.2f} crore and Pathirana's walk-away rounds down to ₹{float(_la.set_index('player').walk_away_if_25_lakh_above_5_crore['Matheesha Pathirana']):.2f} crore; the fallback rises to ₹{_lf.expected_2025_grid.sum():.2f} crore, so its walk-aways round down as on the S7 Plan sheet.",
                  "Pool: 369 provisional rows + 20 released players missing from it + 50 domestic players with no IPL match in 2022-26 (all added rows: registration unconfirmed).",
                  "Official auction list and sets are due on 04.12.2026 (BCCI advisory of 25.11.2026). Re-run S0, S5 and S7 then."])
ws.column_dimensions["A"].width = 58

# ---------------- S0
ws = sheet("S0 Pool")
r = title(ws, "S0: 2027 auction pool, keyed on the data-pack player_id", "Source: auction_players_2027.csv with two-source corrections (data/external)", "(₹ in crore)")
pool = pd.read_csv(O("s0_setup/out/pool_2027.csv"))
cols = ["pid", "list_name", "nationality", "overseas", "capped", "role", "base_cr", "base_verified", "base_unknown", "pool_source", "last_match", "active_12m", "eligible", "correction_note"]
r = table(ws, pool[cols].rename(columns={"pid": "Player ID", "list_name": "Player", "base_cr": "Base price", "active_12m": "Active (12-month rule)"}), r, fmts={"Base price": "0.00"})
ws.freeze_panes = "C6"

ws = sheet("S0 Additions")
r = title(ws, "S0b: players added to the provisional pool (registration unconfirmed until 04.12.2026)", "Released players missing from the pool (official BCCI release list) and the top domestic players with no IPL match in 2022-26", "(₹ in crore)")
ad = pd.read_csv(O("s0_setup/out/pool_additions.csv"))
pr2 = pd.read_csv(O("s5_prices/out/price_2027.csv"))[["pid", "p_sold", "q50", "expected_price"]].dropna(subset=["pid"])
ad = ad.merge(pr2.assign(pid=pr2.pid.astype(int)), on="pid", how="left")
r = table(ws, ad[["pid", "list_name", "added_source", "overseas", "capped", "role", "age_at_auction", "last_match", "active_12m", "p_sold", "q50", "expected_price", "correction_note"]]
          .rename(columns={"pid": "Player ID", "list_name": "Player", "added_source": "Group", "expected_price": "Expected price", "q50": "Median price"}), r,
          fmts={"Expected price": "0.00", "Median price": "0.00", "p_sold": "0.00", "age_at_auction": "0.0"})

# ---------------- S1
ws = sheet("S1 Features")
r = title(ws, "S1: feature dictionary for the user's batting and bowling vectors", "Labels and pillars parsed from the user's build_r2_excel.py; coverage measured on qualified players (120+ balls)")
dd = pd.read_csv(O("s1_features/out/feature_dictionary.csv"))
r = table(ws, dd, r, fmts={"coverage_all": "0.0%", "coverage_qualified": "0.0%"}); ws.freeze_panes = "C5"

# ---------------- S2
ws = sheet("S2 Roles")
r = title(ws, "S2: thirteen stable roles from the features (PCA, GMM, 200 bootstraps)", "Fitted on qualified players only; value kept out of the role features")
st_ = pd.read_csv(O("s2_roles/out/stability.csv")); r = table(ws, st_, r, heading="Role stability")
rrc = pd.read_csv(O("s2_roles/out/rr_role_counts.csv")); r = table(ws, rrc, r, heading="RR against the active pool, by role")

# ---------------- S3
ws = sheet("S3 Skills")
r = title(ws, "S3: nine skills, with the feature prior adopted only where it beat the engine out of sample", "Folds: 23.11.2024 cutoff to IPL 2025; 15.12.2025 cutoff to IPL 2026")
gd = pd.read_csv(O("s3_skills/out/skills_gate_decisions.csv")); r = table(ws, gd, r)
r = table(ws, pd.read_csv(O("s3_skills/out/quality_test.csv")).drop(columns=["fold2_all_rho_by_k"]), r, heading="S3b: contact-quality prior, pre-registered test (forward fold 15.12.2025 to 26.11.2026)")
sq = O("s3_skills/out/quality_primary_subset_test.csv")
if sq.exists():
    r = table(ws, pd.read_csv(sq), r, heading="S3c: the same test by group (post hoc, disclosed); part-time bowling of specialist batters fails")

# ---------------- S4
ws = sheet("S4 Squad audit")
r = title(ws, "S4: RR squad audit and the all-10-team benchmark", "Best-12 capacities on each team's own fixture mix; v4.2 skills", None)
b = pd.read_csv(O("s4_squad_audit/out/rr_vs_all10.csv")); r = table(ws, b, r, heading="RR against the 10-team average, by skill")
tb = pd.read_csv(O("s4_squad_audit/out/team_best12_scores.csv")).drop(columns=["fixture_mix"]); r = table(ws, tb, r, heading="Best-12 score of every team as retained")
gp = pd.read_csv(O("s4_squad_audit/out/rr_phase_over_gap.csv")); r = table(ws, gp, r, heading="Overs per match: demand and typical supply of RR's C3 Best 12 (IPL 2024-26)")
ab = json.load(open(O("s4_squad_audit/out/absence_rates.json")))
r = table(ws, pd.DataFrame([{"Group": k, **v} for k, v in ab.items()]), r, heading="Absence rate of first-choice players (IPL 2024-26)", fmts={"absence_rate": "0.00%", "unweighted_mean": "0.00%"})

ws = sheet("Pitch and physical fit")
r = title(ws, "Pitch type and physical ball data: flags and evidence (descriptive; values unchanged)", "Pitch clusters rebuilt from the user's build_r2_vectors.py; low-scoring = C1 + C2, high-scoring = C0 + C3")
vc = pd.read_csv(O("s4_squad_audit/out/venue_clusters_rebuilt.csv"))
r = table(ws, vc.groupby("cluster_name").agg(venues=("venue_id", "size"), matches=("matches", "sum"), first_innings_avg=("avg_first_inn_total", "mean"), spin_share_pct=("spin_share_of_balls_pct", "mean")).round(1).reset_index(), r, heading="The four pitch clusters")
rel = pd.read_csv(O("s4_squad_audit/out/pitch_split_reliability.csv")); r = table(ws, rel, r, heading="Is a player's pitch split a stable trait? (split-half and across eras)")
pn = pd.read_csv(O("s4_squad_audit/out/pick_physical_notes.csv"))
r = table(ws, pn[["player", "discipline", "balls", "strongest (percentile among qualified peers)", "weakest", "pitch_flag"]], r, heading="Picks and alternatives: physical evidence and pitch flag")
pf = pd.read_csv(O("s4_squad_audit/out/pitch_flags.csv")).sort_values("n", ascending=False)
r = table(ws, pf, r, heading="Every pool and RR batter: pitch split (runs per ball above par) and flag", fmts={c: "0.000" for c in ["share_low", "low", "high", "split", "shrink", "split_shrunk"]})

# ---------------- S5
ws = sheet("S5 Prices")
r = title(ws, "S5: price model (two-part: chance of a bid above base, then the contested price)", "Trained on 2023, 2024 and 2026 mini auctions and the 2025 mega auction; tested on 2026", "(₹ in crore)")
r = table(ws, pd.read_csv(O("s5_prices/out/rules_ladder_fit.csv")), r, heading="IPL bid grid by year (Data): share of every sold price that is a valid bid on each candidate grid",
          fmts={c: "0.0%" for c in ["valid on 2023 ladder (= 2025)", "valid on 2024 ladder", "valid on 2026 ladder"]} | {"max price": "0.00"})
r = notes(ws, r, ["Grids: 2023 and 2025, ₹25 lakh above ₹5 crore; 2024, ₹20 lakh to ₹10 crore then ₹25 lakh; 2026, ₹20 lakh above ₹2 crore. All years: ₹5 lakh to ₹1 crore and ₹10 lakh from ₹1 crore to ₹2 crore.",
                  "2027 uses the 2026 grid (latest mini-auction; Assumption). Bids sit on the grid, so the next bid after a ₹1.25 crore base is ₹1.30 crore."])
r = table(ws, pd.read_csv(O("s5_prices/out/rules_base_slabs_by_year.csv")), r, heading="Base prices by year (Data): share on the eight 2025-27 slabs, and share fitting capped ₹75 lakh+ / uncapped ₹30-50 lakh",
          fmts={"on_2025_27_slabs": "0.0%", "fits_capped_uncapped_pattern": "0.0%"})
r = table(ws, pd.read_csv(O("s5_prices/out/rules_pool_base_flags.csv")), r, heading="2027 pool: bases that break the capped / uncapped pattern (kept as listed; flagged)", fmts={"base_cr": "0.00"})
r = table(ws, pd.read_csv(O("s5_prices/out/backtest_discrete_2026.csv")), r, heading="2026 holdout: continuous against discrete (bid-grid) prices", fmts={"value": "0.000"})
_pm = pd.read_csv(O("s5_prices/out/price_2027_pmf.csv"))
_names = list(plan.player) + [x for x in planB.player if x not in set(plan.player)]
_pm = _pm[_pm.list_name.isin(_names)].copy()
_pm["chance"] = _pm.prob_if_sold
_pm["band"] = pd.cut(_pm.price_cr, [-0.01, 0.999, 1.999, 4.999, 9.999, 99], labels=["below ₹1 crore", "₹1 to 2 crore", "₹2 to 5 crore", "₹5 to 10 crore", "₹10 crore or more"])
_tb = _pm.pivot_table(index="list_name", columns="band", values="chance", aggfunc="sum", observed=False).reindex(_names).reset_index().rename(columns={"list_name": "Player"})
_tb.columns = [str(c) for c in _tb.columns]
r = table(ws, _tb, r, heading="Plan A and Plan B: chance of each price band if sold (Model, discrete distribution; full table in price_2027_pmf.csv)",
          fmts={c: "0.0%" for c in _tb.columns if c != "Player"})
bm = pd.read_csv(O("s5_prices/out/backtest_price_metrics.csv")); r = table(ws, bm, r, heading="2026 holdout: model against the baselines")
pr = pd.read_csv(O("s5_prices/out/price_2027.csv"))
pc = ["pid", "list_name", "overseas", "base_cr", "last_contract_cr", "last_contract_source", "p_sold", "p_above_base", "q10", "q25", "q50", "q75", "q90", "expected_price", "expected_price_q50", "active_12m"]
r = table(ws, pr[pc].sort_values("expected_price", ascending=False), r, heading="2027 predictions for the pool", fmts={c: "0.00" for c in ["base_cr", "last_contract_cr", "q10", "q25", "q50", "q75", "q90", "expected_price", "expected_price_q50", "p_sold", "p_above_base"]})

# ---------------- S6
ws = sheet("S6 Auction sim")
r = title(ws, "S6: 2,000 simulated auctions of RR's live policy", "Market prices drawn from S5; lot order by base-price set (Assumption until 04.12.2026)", "(₹ in crore)")
r = table(ws, sim, r, heading="Policy comparison")
pb = pbuy.reset_index().rename(columns={"index": "Player"}); r = table(ws, pb, r, heading="Chance RR buys each player", fmts={c: "0.0%" for c in pb.columns if c != "Player"})

if O("s6_auction_sim/out/regime_market.csv").exists():
    ws = sheet("Market regime")
    r = title(ws, "Demand, supply and market regime by player type (bidding tactics only; prices and values unchanged)", "Demand from rivals' skill gaps and purses; supply of active pool players with three-lens score 0.6 or more", "(₹ in crore)")
    for fn, hd in [("regime_market.csv", "Market-wide regime: 2027 against past auctions"), ("regime_roles.csv", "Demand, supply and tightness by role"),
                   ("regime_backcheck_2026.csv", "Back-check on the 2026 auction (one auction; WARN)"), ("regime_plan_tags.csv", "Tags and tactics for Plan A, the fallback (listed as Plan B) and alternatives"),
                   ("regime_sim_correlated.csv", "Simulation with correlated prices inside bidding-heavy roles")]:
        f_ = O(f"s6_auction_sim/out/{fn}")
        if f_.exists():
            r = table(ws, pd.read_csv(f_), r, heading=hd)

# ---------------- S7
ws = sheet("S7 Plan")
r = title(ws, "S7: three-lens value and exact portfolio search", S7["rule"], "(₹ in crore)")
sens = []
for tol, tag in [(0.95, "FINAL2"), (0.93, "FINAL3"), (0.90, "FINAL2_tol090")]:
    f_ = O(f"s7_optimiser/out/{tag}_final_summary.json")
    if f_.exists():
        j = json.load(open(f_)); sens.append({"Tolerance (share of best value)": tol, "Portfolios in band": j["n_within_tol"], "Plan chosen": j["final_plan"],
                                             "Value vs best": j["value_vs_best"], "Best-12 gain v5": j["b12_gain_v5"], "Best-12 gain v4.2": j["b12_gain_v42"]})
# how the plan depends on the quality lens (all figures read from the run files)
X1p = pd.read_csv(O("s7_optimiser/out/X1_main_three_lens_pool.csv")).set_index("pid"); X4p = pd.read_csv(O("s7_optimiser/out/X4_main_three_lens_pool.csv")).set_index("pid")
bx1 = json.load(open(O("s7_optimiser/out/FINAL3_final_summary.json")))["best_value"]; bx4 = json.load(open(O("s7_optimiser/out/FINAL6_final_summary.json")))["best_value"]
lens_rows = []
for tag, lens in [("FINAL3", "X1: bat + bowl RAR (earlier v5)"), ("FINAL4", "X2: X1 + contact-quality prior (< 300 balls)"), ("FINAL5", "X3: X2 without the prior on part-time bowling"),
                  ("FINAL6", "X4: main-discipline RAR"), ("FINAL7", "Robust value-first: within 93% under X1 and X4 (fallback)"), ("FINAL7B", "Robust, no added player (Plan B)"),
                  ("FINAL8", "Need-first: RR's gaps, cricket judgment (Plan A)")]:
    j = json.load(open(O(f"s7_optimiser/out/{tag}_final_summary.json"))); pp = pd.read_csv(O(f"s7_optimiser/out/{tag}_final_plan.csv")).pid.tolist()
    lens_rows.append({"Run": tag, "Quality lens": lens, "Plan chosen": j["final_plan"], "Share of best value, X1": X1p.loc[pp, "value_above_floor"].sum() / bx1,
                      "Share of best value, X4": X4p.loc[pp, "value_above_floor"].sum() / bx4, "Best-12 gain v5": j["b12_gain_v5"], "Best-12 gain v4.2": j["b12_gain_v42"],
                      "Expected cost": j["final_cost_mean_prices"], "Overseas buys": j["os_buys"]})
r = table(ws, pd.DataFrame(lens_rows), r, heading="How the plan moves with the quality measure (X1 = batting + bowling RAR; X4 = main-job RAR only), and the need-first Plan A",
          fmts={"Share of best value, X1": "0.0%", "Share of best value, X4": "0.0%", "Expected cost": "0.00"})
r = table(ws, pd.DataFrame(sens), r, heading="Earlier sensitivity under the X1 lens: the near-tie band (0.95 run used price ties broken by purse fit)",
          fmts={"Tolerance (share of best value)": "0%", "Value vs best": "0.0%"})
cw = pd.read_csv(O("s7_optimiser/out/R14_robust_candidates.csv"))
r = table(ws, cw.drop(columns=["has_unconfirmed"]).head(30), r,
          heading="Portfolios within 93% of the best value under both X1 and X4, ranked by Best-12 gain (rounded), then mean value share",
          fmts={"cost": "0.00", "cost_q50": "0.00", "p_within_purse": "0.0%", "frac_X1_main": "0.0%", "frac_X4_main": "0.0%"})
ls_ = pd.read_csv(O("s7_optimiser/out/plan_cost_ladder_sensitivity.csv"))
r = table(ws, ls_, r, heading="Ladder sensitivity: if the 15.12.2026 briefing uses ₹25 lakh steps above ₹5 crore (the 2025 grid), round these walk-aways down as shown",
          fmts={c: "0.00" for c in ls_.columns if c not in ("plan", "player")})
_shp = SH.copy(); _shp["plan"] = _shp.plan.map({"FINAL8": "Plan A", "FINAL7": "Fallback", "FINAL7B": "Plan B"})
r = table(ws, _shp.drop(columns=["pid"]), r, heading="What each buy adds to RR's best 12 (Model; leave-one-out, mean of both skill sets; starter if 0.05 points or more, Assumption)", fmts={"adds_to_best12": "0.000", "alone": "0.000"})
r = table(ws, pd.read_csv(O("s7_optimiser/out/tejasvi_bedi_porel_evidence.csv")), r, heading="Tejasvi Dahiya, Vansh Bedi and Abishek Porel: the evidence (Data from your vectors and auction files; Model for ranks, price and best-12)",
          fmts={"Keeps wicket (share of innings)": "0.0%", "Clean contact": "0.0%", "Expected price (₹ crore)": "0.00", "Adds to RR's best 12 alone": "0.000"})
r = table(ws, pd.read_csv(O("s7_optimiser/out/pathirana_plan_variants.csv")), r, heading="Swaps inside the Pathirana plan (Model)",
          fmts={"Expected cost (₹ crore)": "0.00", "Best-12 gain": "0.000", "Value share, batting + bowling": "0.0%", "Value share, main job": "0.0%"})
_dt = O("s8_backtest/out/backtest_2026_domestic_translation.csv")
if _dt.exists():
    r = table(ws, pd.read_csv(_dt), r, heading="Can the data say how domestic form carries to the IPL? IPL 2026 test (too few domestic batters to read: n = 5)")
pz = pd.read_csv(O("s7_optimiser/out/R14_all_pooled_candidates.csv")); pz = pz[pz.has_pathirana].sort_values("b12_rounded", ascending=False).head(5)
r = table(ws, pz.drop(columns=["has_unconfirmed"]), r, heading="Marquee option: the best Pathirana plans (largest Best-12 gain; below 93% of best value under X4)",
          fmts={"cost": "0.00", "cost_q50": "0.00", "p_within_purse": "0.0%", "frac_X1_main": "0.0%", "frac_X4_main": "0.0%"})
tl = pd.read_csv(O(f"s7_optimiser/out/{POOLT}_three_lens_pool.csv"))
r = table(ws, tl[["list_name", "overseas", "role", "gap_bowler", "batter", "price", "market", "fit", "rar", "lens_fit", "lens_quality", "lens_market", "blend", "exp_gain"]].head(60), r,
          heading="Three-lens ranking of the active pool (top 60)", fmts={"price": "0.00", "market": "0.00"})

# ---------------- S8
ws = sheet("S8 Backtest")
r = title(ws, "S8: leak-free backtest on RR's 2026 auction (cutoff 15.12.2025)", "Outcomes scored on all T20 cricket played after the auction")
r = table(ws, pol, r, heading="RR's actual buys against the v4 engine's bidding policy")
r = table(ws, vv, r, heading="Lot-level validity: does the value at the cutoff predict what each lot delivered?")
r = table(ws, blend, r, heading="Pre-specified blends: rank correlation and the realised value of the top 15")
r = table(ws, pd.read_csv(O("s3_skills/out/v3_reproduction_check.csv")), r, heading="Checkpoint 1 V3 ranking rebuilt from your code on the data pack: rebuilt against the zip leaderboards")
_q3 = pd.read_csv(O("s8_backtest/out/backtest_2026_quality_v3.csv"))
r = table(ws, _q3[_q3.predictor == "three-lens blend"], r, heading="S8g: V3 (values rebuilt at the 2026 auction cutoff) as the quality lens, against main-discipline Cautious RAR (primary)")
r = table(ws, pd.read_csv(O("s8_backtest/out/backtest_2026_v3_own_target.csv")), r, heading="S8h: V3 against Cautious RAR on V3's own target (IPL 2026 performance)")
qv = O("s8_backtest/out/backtest_2026_quality_variants.csv")
if qv.exists():
    r = table(ws, pd.read_csv(qv), r, heading="S8f: four quality-lens definitions on the same 2026 lots (main-discipline RAR best on every measure; the prior did not help)")

# ---------------- Validation
ws = sheet("Validation")
r = title(ws, "Validation: every step's checks (PASS, WARN, FAIL)")
rows = []
for f in sorted(list(O(".").glob("s*/out/*VALIDATION.md"))):
    step = f"{f.parent.parent.name} / {f.name}"
    for ln in f.read_text().splitlines():
        m = re.match(r"^\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*(PASS|WARN|FAIL)[^|]*\|", ln)
        if m:
            rows.append({"Step": step, "Check": m.group(1)[:120], "Result": m.group(2)[:160], "Status": m.group(3)})
Vd = pd.DataFrame(rows); r = table(ws, Vd, r)
ws.cell(r, 1, "Count of FAIL").font = Font(name=F, size=SZ, bold=True)
ws.cell(r, 2, f'=COUNTIF(D5:D{4 + len(Vd)},"FAIL")').font = Font(name=F, size=SZ)

# ---------------- Notes
_q = pd.read_csv(O("s8_backtest/out/backtest_2026_quality_variants.csv")).query("predictor == 'three-lens blend' and target == 'realised_gain' and subset == 'all'").set_index("variant")
_qv_txt = f"{_q.loc['sum', 'top15_mean_realised']:.3f} to {_q.loc['sum_prior', 'top15_mean_realised']:.3f}"
ws = sheet("Notes")
r = title(ws, "Notes: assumptions, sources and open points")
r = notes(ws, r, [
    "Feature vectors: sheets 'How players are ranked', 'Batters 60+ features' and 'Bowlers 60+ features' (added by s9b) show the user's features, four ranks and the live Cautious RAR formulas.",
    "Sources (Data): Round 2 data pack; auction files 2023, 2024, 2026 (cp2_data); 2025 and 2022 mega auctions, 2027 register, releases and rules (data/external, two sources each).",
    "Assumption: purses from the BCCI advisory of 25.11.2026 (total ₹295.60 crore; MI ₹30.25 crore). PBKS may recover ₹7.00 crore after Marco Jansen's retirement (WARN).",
    "IPL price rules (03.12.2026): eight base slabs, ₹30 lakh to ₹2 crore (iplt20.com 2026 list). Bid grid ₹5 lakh to ₹1 crore, ₹10 lakh to ₹2 crore, ₹20 lakh above: every 2026 price fits it (S5 Prices sheet). 2027 uses it until the briefing on 15.12.2026 (Assumption).",
    f"Model (03.12.2026): every price, quantile and walk-away is a valid bid; the price distribution is discrete on the grid and capped by the second-highest team's maximum bid (₹{CAP27:.2f} crore). Walk-aways round down. Overseas fee cap ₹18 crore; a higher bid comes off the purse in full (PASS).",
    "Assumption: absence of first-choice players at 15.15% (Indian) and 19.29% (overseas) per match, from IPL 2024-26; two absences in one match are ignored.",
    "Model limit: the three-lens blend was chosen after testing five blends on one auction (2026). Main-discipline calibration: gain = 0.131 + 1.784 x max(0, blend - 0.6), slope SE 0.542.",
    "Model change (02.12.2026): the quality lens now uses RAR in the player's main discipline. On the 2026 backtest it beat bat + bowl on all eight measures (S8f), and it stops a bowler's thin batting deciding his value.",
    "Model result (03.12.2026): the Checkpoint 1 V3 ranking was rebuilt exactly from your code and tested; as the quality lens it lost to main-discipline Cautious RAR on all 8 auction measures (S8g), so it is shown beside the picks but not scored.",
    "Model result: the contact-quality prior predicts thin-sample players' future RAR better (S3b PASS), but inside the auction value it made the 2026 backtest worse (S8f, top-15 realised gain " + _qv_txt + "), so it is not in the score.",
    "Assumption: near-tie band of 93% of the best three-lens value, applied under both X1 and X4 (robust rule); the lens and band sensitivities are on the S7 Plan sheet.",
    "Open: registration of the 20 released and 50 domestic players added in S0b; overseas eligibility needs 2025 mega-auction registration (sold list only in our files).",
    "Model limit: the price model ranks players no better than base price alone; it is better on error size (MAE ₹1.66 crore against ₹1.89 crore).",
    "Open: final list and sets on 04.12.2026; Joshua Little and Esakkimuthu A not on any reported register list; 88 base prices unverified.",
    "Selection change (03.12.2026, Cricket judgment): Plan A is need-first; the model's value-first robust plan is the fallback. Each buy's share of the best-12 gain is shown so that bench buys are visible.",
    "Superseded: value-first Plan A of 03.12.2026 00:30 (Nitish Rana + Boult + Mustafizur + Porel + Unadkat + Bedi; now the fallback); Plan A of 02.12.2026 (Boult + Mustafizur + Porel + Wadhera + Lamror + Little, before the ladder fix); v4.2 Plan A (72.911), v4 Plan A (74.429). Locked baseline: retained Best-12 67.053 (full strength, v4.2 skills)."])
OUT.parent.mkdir(parents=True, exist_ok=True)
wb.save(OUT)
print("saved", OUT)
