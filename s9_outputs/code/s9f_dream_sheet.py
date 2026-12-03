"""S9f: add the "Dream 6" sheet to the workbook (run after s9b_feature_sheets.py, before recalculation).
All figures are read from s7_optimiser/out/dream6_*.csv/json, FINAL8_final_summary.json and the DREAM6 benchmark file;
totals, the purse check and Plan A's share of the dream gain are live formulas.
Usage: python3 -I s9f_dream_sheet.py"""
import json
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import rr_common as rc

O = rc.V5 / "s7_optimiser" / "out"
WB = rc.V5 / "s9_outputs" / "out" / "Rajasthan Royals_IPL 2027 auction engine v5.xlsx"
F, SZ = "Arial", 10
GREY = PatternFill("solid", fgColor="E7E6E6")
thin = Side(style="thin", color="808080"); BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
T = pd.read_csv(O / "dream6_plan.csv"); S = json.load(open(O / "dream6_summary.json"))
F8 = json.load(open(O / "FINAL8_final_summary.json")); chk = pd.read_csv(O / "dream6_search_check.csv")
ba = pd.read_csv(O / "DREAM6_rr_vs_all10_before_after.csv"); bA = pd.read_csv(O / "FINAL8_rr_vs_all10_before_after.csv")
NAME = "Dream 6"
wb = load_workbook(WB)
if NAME in wb.sheetnames:
    del wb[NAME]
ws = wb.create_sheet(NAME)
ws.sheet_view.showGridLines = False


def put(r, c, v, bold=False, fmt=None, fill=None, box=False, align=None, color=None, italic=False):
    x = ws.cell(r, c, v); x.font = Font(name=F, size=SZ, bold=bold, color=color, italic=italic)
    if fmt: x.number_format = fmt
    if fill: x.fill = fill
    if box: x.border = BOX
    if align: x.alignment = Alignment(horizontal=align, vertical="top", wrap_text=True)
    return x


put(1, 1, "Dream 6: the six buys that would add most to RR's best 12 if money were no object (Model)", bold=True)
put(2, 1, "Rule: largest availability-weighted Best-12 gain (mean of v5 and v4.2 skills); at most 6 buys and 3 overseas buys; no purse, price or role limit.")
put(3, 1, "(₹ in crore)", italic=True)
cols = [("player", "Player (most valuable first)", None), ("role", "S2 role", None), ("overseas", "Overseas", None),
        ("adds_to_best12_mean", "Adds to best 12 (mean)", "0.000"), ("adds_to_best12_v5", "Adds (v5)", "0.000"), ("adds_to_best12_v42", "Adds (v4.2)", "0.000"),
        ("gain_alone_mean", "Gain if bought alone", "0.000"), ("in_plan_A", "In Plan A", None), ("base_cr", "Base", "0.00"), ("p_sold", "Chance sold", "0%"),
        ("expected_price_cr", "Expected price", "0.00"), ("q50_cr", "Median price", "0.00"), ("q75_cr", "Upper quartile", "0.00"), ("q90_cr", "90th percentile", "0.00"),
        ("last_contract_cr", "Last contract", "0.00"), ("top_rival", "Rival that gains most", None), ("top_rival_gain_v42", "That rival's gain (v4.2)", "0.000"),
        ("rivals_gaining_over_0_1", "Rivals gaining > 0.1", "0"), ("top_rival_max_bid_cr", "That rival's maximum bid", "0.00")]
r0 = 5
put(r0, 1, "The six", bold=True)
for j, (_, h, _) in enumerate(cols, start=1):
    put(r0 + 1, j, h, bold=True, fill=GREY, box=True, align="center")
for i, row in T.iterrows():
    for j, (k, _, fmt) in enumerate(cols, start=1):
        v = row[k]
        put(r0 + 2 + i, j, None if pd.isna(v) else v, fmt=fmt, box=True, align="right" if fmt else "left")
first, last = r0 + 2, r0 + 1 + len(T)
tot = last + 1
put(tot, 1, "Total", bold=True)
L = {k: get_column_letter(j) for j, (k, _, _) in enumerate(cols, start=1)}
for k in ("expected_price_cr", "q50_cr", "q75_cr"):
    put(tot, cols.index(next(c for c in cols if c[0] == k)) + 1, f"=SUM({L[k]}{first}:{L[k]}{last})", bold=True, fmt="0.00", box=True, align="right")
r = tot + 2
put(r, 1, "Purse available (input)", bold=True); put(r, 4, rc.PURSE_CR, fmt="0.00", color="0000FF"); purse = f"D{r}"
put(r + 1, 1, "Over the purse at expected prices"); put(r + 1, 4, f"={L['expected_price_cr']}{tot}-{purse}", fmt="0.00")
put(r + 2, 1, "Over the purse at median prices"); put(r + 2, 4, f"={L['q50_cr']}{tot}-{purse}", fmt="0.00")
put(r + 3, 1, "Overseas buys (limit 3)"); put(r + 3, 4, f'=COUNTIF({L["overseas"]}{first}:{L["overseas"]}{last},"Yes")', fmt="0")
put(r + 4, 1, "Picks also in Plan A"); put(r + 4, 4, f'=COUNTIF({L["in_plan_A"]}{first}:{L["in_plan_A"]}{last},"Yes")', fmt="0")
put(r + 5, 1, "Note: 'Adds to best 12' is each pick's leave-one-out share inside the six; the column does not sum to the six's total gain because picks overlap.", italic=True)

r += 7
put(r, 1, "Dream 6 against Plan A", bold=True); r += 1
for j, h in enumerate(["Measure", "Dream 6", "Plan A (FINAL8)"], start=1):
    put(r, j, h, bold=True, fill=GREY, box=True, align="center")
rows = [("Best-12 gain, v5 skills", S["b12_gain_v5"], F8["b12_gain_v5"], "0.000"), ("Best-12 gain, v4.2 skills", S["b12_gain_v42"], F8["b12_gain_v42"], "0.000"),
        ("Best-12 gain, mean", S["b12_gain_mean"], round((F8["b12_gain_v5"] + F8["b12_gain_v42"]) / 2, 3), "0.000"),
        ("Expected cost", S["cost_expected_cr"], F8["final_cost_mean_prices"], "0.00"), ("Overseas buys", S["overseas_buys"], F8["os_buys"], "0")]
for k, (lab, a, b, fmt) in enumerate(rows, start=1):
    put(r + k, 1, lab, box=True); put(r + k, 2, a, fmt=fmt, box=True, align="right"); put(r + k, 3, b, fmt=fmt, box=True, align="right")
mean_row = r + 3
for eng, lab in [("v5", "v5"), ("v42", "v4.2")]:
    k = len(rows) + (1 if eng == "v5" else 2)
    aft = ba[(ba.engine == eng) & (ba.rr_state == "after")].rr_rank_expected
    bef = ba[(ba.engine == eng) & (ba.rr_state == "before")].rr_rank_expected
    put(r + k, 1, f"RR's rank of 10 after buying ({lab} skills; now {int(bef.iloc[0])})", box=True)
    aA = bA[(bA.engine == eng) & (bA.rr_state == "after")].rr_rank_expected
    put(r + k, 2, int(aft.iloc[0]) if len(aft) else None, fmt="0", box=True, align="right"); put(r + k, 3, int(aA.iloc[0]) if len(aA) else None, fmt="0", box=True, align="right")
r += len(rows) + 3
put(r, 1, "Plan A's share of the dream gain (mean)"); put(r, 3, f"=C{mean_row}/B{mean_row}", fmt="0.0%")
r += 2
put(r, 1, "Search check: method B (greedy) must not beat method A; no single swap with any pool player improves method A", bold=True); r += 1
for j, h in enumerate(["Method and the six it found", "Gain (mean)"], start=1):
    put(r, j, h, bold=True, fill=GREY, box=True, align="center")
for k, row in chk.iterrows():
    put(r + 1 + k, 1, f"{row.method}: {row.players}", box=True, align="left"); put(r + 1 + k, 2, row.gain_mean, fmt="0.000", box=True, align="right")
r += len(chk) + 2
notes = [
    "How other teams' demand enters the model:",
    "1. Prices (S5) are learnt from what teams actually paid in the 2023 to 2026 auctions, then scaled for 2027 money per open slot (factor 1.50) (Model).",
    "2. Each team's maximum bid = purse less ₹30 lakh for each slot it still needs to reach 18; no lot can pass the second-highest maximum plus one bid, ₹41.80 crore (Data and Model).",
    "3. The team gain matrix (S6a) scores every pool player for each of the 10 squads with that team's own fixture mix; the columns above show the rival that gains most and how many rivals gain more than 0.1 points (Model).",
    "4. The market-regime step (S6d) turns rivals' needs and money into demand per role and a bidding tactic for each pick (Model).",
    "5. In the 2,000-run simulation the top rival's last bid is drawn from the S5 price distribution, which already reflects how hard teams bid. It does not yet make each named rival bid by its own need (Assumption).",
    "Why the dream is not the plan: it costs far more than RR's ₹27.05 crore purse, and several picks are the most contested players in the pool.",
]
for k, ln in enumerate(notes):
    put(r + k, 1, ln, bold=(k == 0))
widths = [46, 9, 9, 12, 10, 10, 12, 9, 8, 9, 11, 10, 11, 11, 11, 14, 12, 12, 13]
for j, w in enumerate(widths, start=1):
    ws.column_dimensions[get_column_letter(j)].width = w
order = wb._sheets
pos = [s.title for s in order].index("S7 Plan") + 1 if "S7 Plan" in wb.sheetnames else len(order)
wb._sheets = [s for s in order if s.title != NAME]
wb._sheets.insert(pos, ws)
wb.save(WB)
print("saved", WB, "sheet", NAME)
