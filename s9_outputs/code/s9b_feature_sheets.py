"""S9b: add the user's batter and bowler feature vectors to the v5 workbook, with every rank and how it is built.

Sheets added after "S1 Features":
  "Batters 60+ features"  : qualified batters (120+ balls) plus every RR and 2027-pool player whose main discipline is batting.
  "Bowlers 60+ features"  : the same for bowling (120+ legal balls).
  "How players are ranked": the method, the constants, the four ranks and where the features feed the v5 model.
The Cautious RAR chain and the two RAR ranks are live Excel formulas, so the reader can see and change how a rank is built.
Feature values (Data) come unchanged from the user's vectors (build_r2_vectors.py, reference date 16.12.2026).
Column labels, number formats and pillar groups come from the user's own builder (build_r2_excel.py, bat_spec / bwl_spec).
Usage: python3 -I s9b_feature_sheets.py   (run after s9_workbook.py; then recalc)"""
import ast
import json
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.workbook.defined_name import DefinedName

V = rc.V5
OUT = V / "s9_outputs" / "out" / "Rajasthan Royals_IPL 2027 auction engine v5.xlsx"
SRC = (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/upstream/engine_scripts/build_r2_excel.py"
F = "Arial"; SZ = 10
GREY = PatternFill("solid", start_color="E7E6E6"); LIGHT = PatternFill("solid", start_color="F2F2F2")
thin = Side(style="thin", color="BFBFBF"); BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
BLUE = "0000FF"
SH_BAT, SH_BWL, SH_HOW = "Batters 60+ features", "Bowlers 60+ features", "How players are ranked"
HDR, R0 = 6, 7  # header row, first data row


def user_spec(name):
    """The column list exactly as the user's builder defines it: (key, label, number format, alignment)."""
    src = open(SRC).read()
    i = src.index(f"{name} = [")
    j = src.index("\n]\n", i) + 2
    return ast.literal_eval(src[i + len(name) + 3:j])


def user_pillars(spec, ranges):
    """Map each spec key to the user's pillar band (1-based positions in the spec)."""
    out = {}
    for lo, hi, nm in ranges:
        for k in spec[lo - 1:hi]:
            out[k[0]] = nm
    return out


BAT_SPEC, BWL_SPEC = user_spec("bat_spec"), user_spec("bwl_spec")
BAT_P = user_pillars(BAT_SPEC, [(16, 43, "Pillar 1: performance (spatial, unorthodoxy, wicket value, tactics)"), (44, 55, "Pillar 2: four pitch clusters"),
                                (56, 64, "Pillar 3: pressure and knockouts"), (65, 72, "Pillar 4: auction context"), (73, 76, "Pillar 5: cricket IQ"),
                                (77, 85, "Version 3 ranking system (earlier)")])
BWL_P = user_pillars(BWL_SPEC, [(17, 42, "Pillar 1: control, variation, speed, contact and phases"), (43, 54, "Pillar 2: four pitch clusters"),
                                (55, 63, "Pillar 3: pressure and knockouts"), (64, 70, "Pillar 4: auction context"), (71, 73, "Pillar 5: cricket IQ"),
                                (74, 82, "Version 3 ranking system (earlier)")])

# ------------------------------------------------------------------ data
B = pd.read_csv(rc.INPUTS / "feature_vectors" / "batters_vectors.csv")
W = pd.read_csv(rc.INPUTS / "feature_vectors" / "bowlers_vectors.csv")
pool = pd.read_csv(V / "s0_setup" / "out" / "pool_2027.csv")
act = set(pool[(pool.active_12m == True) & (pool.eligible == True) & pool.pid.notna()].pid.astype(int))
listed = set(pool[pool.pid.notna()].pid.astype(int))
RR = set(rc.RR_IDS)
X4 = pd.read_csv(V / "s7_optimiser" / "out" / "X4_main_three_lens_pool.csv")
X4["rank_3l"] = X4.blend.rank(ascending=False, method="min").astype(int)
x4 = X4.set_index("pid")
cal = json.load(open(V / "s7_optimiser" / "out" / "X4_main_summary.json"))["calibration"]
roles = pd.read_csv(V / "s2_roles" / "out" / "roles.csv")
nb = B.set_index("player_id").balls_faced; nw = W.set_index("player_id").legal_balls


def status(p):
    if p in RR:
        return "RR retained"
    if p in act:
        return "2027 pool"
    if p in listed:
        return "On 2027 list, not active or not eligible"
    return "Not in 2027 pool"


def main_disc(p):
    return "bat" if float(nb.get(p, 0)) >= float(nw.get(p, 0)) else "bowl"


def prep(D, disc, nballs):
    D = D.copy()
    D["status"] = D.player_id.map(status)
    keep = (D[nballs] >= 120) | ((D.status.isin(["RR retained", "2027 pool"])) & (D.player_id.map(main_disc) == disc))
    D = D[keep].copy()
    rl = roles[roles.discipline == ("Batting" if disc == "bat" else "Bowling")].set_index("pid")
    D["s2_role"] = D.player_id.map(rl.role_id); D["s2_role_name"] = D.player_id.map(rl.role_name)
    for c in ["rank_3l", "blend", "lens_fit", "lens_quality", "lens_market"]:
        D[c] = [x4.at[p, c] if (p in x4.index and s == "2027 pool") else np.nan for p, s in zip(D.player_id, D.status)]
    D["_q"] = (D[nballs] >= 120).astype(int)
    return D.sort_values(["_q", "cautious_rar_per_match"], ascending=False).reset_index(drop=True)


Bk, Wk = prep(B, "bat", "balls_faced"), prep(W, "bowl", "legal_balls")
# pandas reference values for the post-recalc check (second method)
for D, n in [(Bk, "balls_faced"), (Wk, "legal_balls")]:
    q = D[n] >= 120
    D["chk_rank_q"] = np.where(q, D.cautious_rar_per_match.where(q).rank(ascending=False, method="min"), np.nan)
    qp = q & (D.status == "2027 pool")
    D["chk_rank_pool"] = np.where(qp, D.cautious_rar_per_match.where(qp).rank(ascending=False, method="min"), np.nan)
Bk.to_csv(V / "s9_outputs" / "out" / "feature_sheet_batters_check.csv", index=False)
Wk.to_csv(V / "s9_outputs" / "out" / "feature_sheet_bowlers_check.csv", index=False)
if "--checks-only" in sys.argv:  # S7.16 needs only these pandas check files; the workbook sheets are added at S9.02
    print("check files written"); sys.exit(0)

# ------------------------------------------------------------------ column plans: (key, header, format, group, formula or None)
ID = "Identity and sample"; RK = "Ranks"; BU = "How the Cautious RAR is built (live formulas)"
bat_cols = [
    ("player_id", "Player ID", "0", ID, None), ("player_name", "Player", None, ID, None), ("ipl_2026_team", "IPL 2026 team", None, ID, None),
    ("batting_type", "Hand", None, ID, None), ("overseas_flag", "IND/OS", None, ID, None), ("age_apr_2027", "Age (Apr 2027)", "0.0", ID, None),
    ("status", "2027 status", None, ID, None), ("s2_role", "Role (S2)", None, ID, None), ("s2_role_name", "Role name (S2)", None, ID, None),
    ("pool_segment", "Pool segment", None, ID, None), ("sample_tier", "Sample tier", None, ID, None),
    ("balls_faced", "Balls faced", "#,##0", ID, None), ("innings_played", "Innings", "#,##0", ID, None),
    ("rank_q", "Rank: Cautious RAR among all qualified batters", "0", RK, "=IF({sample_tier}{r}=\"QUALIFIED (120+)\",1+SUMPRODUCT(--({sample_tier}$R0:{sample_tier}$RN=\"QUALIFIED (120+)\"),--({cautious}$R0:{cautious}$RN>{cautious}{r})),\"\")"),
    ("rank_pool", "Rank: Cautious RAR among qualified 2027-pool batters", "0", RK, "=IF(AND({sample_tier}{r}=\"QUALIFIED (120+)\",{status}{r}=\"2027 pool\"),1+SUMPRODUCT(--({sample_tier}$R0:{sample_tier}$RN=\"QUALIFIED (120+)\"),--({status}$R0:{status}$RN=\"2027 pool\"),--({cautious}$R0:{cautious}$RN>{cautious}{r})),\"\")"),
    ("rank_3l", "Rank: v5 three-lens score, whole 2027 pool", "0", RK, None), ("blend", "Three-lens score (v5)", "0.000", RK, None),
    ("lens_fit", "Fit lens (percentile)", "0.000", RK, None), ("lens_quality", "Quality lens (percentile)", "0.000", RK, None),
    ("lens_market", "Market lens (percentile)", "0.000", RK, None), ("v3_rank", "V3 rank (earlier system)", "0", RK, None),
    ("rae_per_100b", "Runs above expected per 100 balls (RAE)", "0.00", BU, None), ("outs", "Outs", "#,##0", BU, None),
    ("shrunk_out", "Shrunk outs per 100 balls", "0.00", BU, "=100*({outs}{r}+120*AVG_OUT_100B/100)/({balls_faced}{r}+120)"),
    ("wkt_val", "Wicket value per 100 balls", "0.00", BU, "=6.5*(AVG_OUT_100B-{shrunk_out}{r})"),
    ("tot_val", "Total batting value per 100 balls", "0.00", BU, "={rae_per_100b}{r}+{wkt_val}{r}"),
    ("bpi", "Balls per innings (cap 35)", "0.0", BU, "=MIN({balls_faced}{r}/MAX({innings_played}{r},1),35)"),
    ("raw", "Raw RAR per match", "0.00", BU, "={bpi}{r}*{tot_val}{r}/100"),
    ("pen", "Small-sample penalty", "0.00", BU, "=0.5*12/SQRT(MAX({innings_played}{r},1))"),
    ("cautious", "Cautious RAR per match", "0.00", BU, "={raw}{r}-{pen}{r}"),
]
bwl_cols = [
    ("player_id", "Player ID", "0", ID, None), ("player_name", "Player", None, ID, None), ("ipl_2026_team", "IPL 2026 team", None, ID, None),
    ("bowling_type", "Bowling type", None, ID, None), ("pace_or_spin", "Pace or spin", None, ID, None), ("overseas_flag", "IND/OS", None, ID, None),
    ("age_apr_2027", "Age (Apr 2027)", "0.0", ID, None), ("status", "2027 status", None, ID, None), ("s2_role", "Role (S2)", None, ID, None),
    ("s2_role_name", "Role name (S2)", None, ID, None), ("pool_segment", "Pool segment", None, ID, None), ("sample_tier", "Sample tier", None, ID, None),
    ("legal_balls", "Legal balls", "#,##0", ID, None), ("innings_bowled", "Innings bowled", "#,##0", ID, None),
    ("rank_q", "Rank: Cautious RAR among all qualified bowlers", "0", RK, "=IF({sample_tier}{r}=\"QUALIFIED (120+)\",1+SUMPRODUCT(--({sample_tier}$R0:{sample_tier}$RN=\"QUALIFIED (120+)\"),--({cautious}$R0:{cautious}$RN>{cautious}{r})),\"\")"),
    ("rank_pool", "Rank: Cautious RAR among qualified 2027-pool bowlers", "0", RK, "=IF(AND({sample_tier}{r}=\"QUALIFIED (120+)\",{status}{r}=\"2027 pool\"),1+SUMPRODUCT(--({sample_tier}$R0:{sample_tier}$RN=\"QUALIFIED (120+)\"),--({status}$R0:{status}$RN=\"2027 pool\"),--({cautious}$R0:{cautious}$RN>{cautious}{r})),\"\")"),
    ("rank_3l", "Rank: v5 three-lens score, whole 2027 pool", "0", RK, None), ("blend", "Three-lens score (v5)", "0.000", RK, None),
    ("lens_fit", "Fit lens (percentile)", "0.000", RK, None), ("lens_quality", "Quality lens (percentile)", "0.000", RK, None),
    ("lens_market", "Market lens (percentile)", "0.000", RK, None), ("v3_rank", "V3 rank (earlier system)", "0", RK, None),
    ("econ_vs_par", "Economy against par, runs per over (negative is better)", "0.00", BU, None),
    ("luck_adj_wkt_per_24", "Luck-adjusted wickets per 24 balls", "0.00", BU, None),
    ("econ_val", "Economy value per 4 overs (runs)", "0.00", BU, "=-4*{econ_vs_par}{r}"),
    ("wkt_val", "Wicket value against the proven average (runs)", "0.00", BU, "=6.5*({luck_adj_wkt_per_24}{r}-AVG_W24_PROVEN)"),
    ("opi", "Overs per innings (cap 4)", "0.00", BU, "=MIN({legal_balls}{r}/6/MAX({innings_bowled}{r},1),4)"),
    ("raw", "Raw RAR per match", "0.00", BU, "={opi}{r}/4*({econ_val}{r}+{wkt_val}{r})"),
    ("pen", "Small-sample penalty", "0.00", BU, "=0.5*10/SQRT(MAX({innings_bowled}{r},1))"),
    ("cautious", "Cautious RAR per match", "0.00", BU, "={raw}{r}-{pen}{r}"),
]


def add_user_features(cols, spec, pillars):
    used = {c[0] for c in cols} | {"rae_per_100b", "wicket_val_100b", "total_bat_val_100b", "econ_vs_par", "luck_adj_wkt_per_24", "v3_rank"}
    ctx = [k for k in spec if k[0] in ("raw_sr", "raw_econ", "avg_opp_quality", "runs_conceded", "wickets") and k[0] not in used]
    out = list(cols)
    for k in ctx:
        out.append((k[0], k[1], k[2], "Context", None)); used.add(k[0])
    for k in spec:
        if k[0] in pillars and k[0] not in used:
            out.append((k[0], k[1], k[2], pillars[k[0]], None)); used.add(k[0])
    return out


bat_cols = add_user_features(bat_cols, BAT_SPEC, BAT_P)
bwl_cols = add_user_features(bwl_cols, BWL_SPEC, BWL_P)

# ------------------------------------------------------------------ workbook
wb = load_workbook(OUT)
for nm in (SH_BAT, SH_BWL, SH_HOW):
    if nm in wb.sheetnames:
        del wb[nm]


def new_sheet(name):
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.page_setup.orientation = "landscape"; ws.page_setup.fitToWidth = 1; ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.oddFooter.center.text = "&A, page &P of &N"
    return ws


def cell(ws, r, c, v, bold=False, fmt=None, fill=None, wrap=False, align=None, color=None, italic=False, box=True):
    x = ws.cell(r, c, v)
    x.font = Font(name=F, size=SZ, bold=bold, italic=italic, color=color)
    if fmt:
        x.number_format = fmt
    if fill:
        x.fill = fill
    if box:
        x.border = BOX
    x.alignment = Alignment(horizontal=align, vertical="center" if wrap else None, wrap_text=wrap)
    return x


def feature_sheet(name, D, cols, title, sub):
    ws = new_sheet(name)
    ws["A1"] = title; ws["A1"].font = Font(name=F, size=SZ, bold=True)
    ws["A2"] = sub; ws["A2"].font = Font(name=F, size=SZ)
    ws["A3"] = ("Data = the user's vectors (unchanged). Model = v5 outputs. Formula = live Excel formula. "
                "Blank rank = not in that ranked group. Sheet 'How players are ranked' explains each rank.")
    ws["A3"].font = Font(name=F, size=SZ, italic=True)
    letter = {k[0]: get_column_letter(i + 1) for i, k in enumerate(cols)}
    rn = R0 + len(D) - 1
    # group band (row 5) and headers (row 6)
    start = 0
    for i in range(1, len(cols) + 1):
        if i == len(cols) or cols[i][3] != cols[start][3]:
            c = cell(ws, HDR - 1, start + 1, cols[start][3], bold=True, fill=LIGHT, align="center")
            if i - start > 1:
                ws.merge_cells(start_row=HDR - 1, start_column=start + 1, end_row=HDR - 1, end_column=i)
            start = i
    for j, (k, h, fmt, grp, fx) in enumerate(cols, start=1):
        cell(ws, HDR, j, h, bold=True, fill=GREY, wrap=True, align="center")
    ws.row_dimensions[HDR].height = 66
    for i, row in enumerate(D.itertuples(index=False)):
        r = R0 + i; rd = row._asdict()
        for j, (k, h, fmt, grp, fx) in enumerate(cols, start=1):
            if fx:
                f = fx.replace("$R0", f"${R0}").replace("$RN", f"${rn}")
                for kk, L in letter.items():
                    f = f.replace("{" + kk + "}", L)
                v = f.replace("{r}", str(r))
            else:
                v = rd.get(k)
                if isinstance(v, float) and np.isnan(v):
                    v = None
                elif isinstance(v, np.generic):
                    v = v.item()
            x = ws.cell(r, j, v)
            x.font = Font(name=F, size=SZ); x.border = BOX
            if fmt and (fx or isinstance(v, (int, float))):
                x.number_format = fmt
            if isinstance(v, str) and not fx:
                x.alignment = Alignment(horizontal="left")
    for j, (k, h, fmt, grp, fx) in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(j)].width = 24 if k in ("player_name", "s2_role_name") else (18 if k in ("ipl_2026_team", "status", "pool_segment", "sample_tier", "bowling_type") else 11)
    ws.freeze_panes = ws.cell(R0, 3)
    ws.auto_filter.ref = f"A{HDR}:{get_column_letter(len(cols))}{rn}"
    return ws, letter, rn


wsb, Lb, rnb = feature_sheet(SH_BAT, Bk, bat_cols,
                             f"Batters: the user's feature vectors with ranks ({len(Bk):,} players; {int((Bk.balls_faced >= 120).sum()):,} qualified with 120+ balls)",
                             "Qualified batters plus every RR and 2027-pool player whose main discipline is batting. Sorted by Cautious RAR, qualified first; use the filters to re-sort.")
wsw, Lw, rnw = feature_sheet(SH_BWL, Wk, bwl_cols,
                             f"Bowlers: the user's feature vectors with ranks ({len(Wk):,} players; {int((Wk.legal_balls >= 120).sum()):,} qualified with 120+ legal balls)",
                             "Qualified bowlers plus every RR and 2027-pool player whose main discipline is bowling. Sorted by Cautious RAR, qualified first; use the filters to re-sort.")

# ------------------------------------------------------------------ method sheet
ws = new_sheet(SH_HOW)
ws["A1"] = "How players are ranked: from the feature vectors to the v5 auction value"; ws["A1"].font = Font(name=F, size=SZ, bold=True)
ws["A2"] = "Source of every formula: the user's build_r2_vectors.py (features and RAR), update_r2_excel_to_v3.py (V3 rank) and the v5 step code (three-lens score)."
ws["A2"].font = Font(name=F, size=SZ)
r = 4


def block(ws, r, heading, df, widths=None):
    ws.cell(r, 1, heading).font = Font(name=F, size=SZ, bold=True); r += 1
    for j, c in enumerate(df.columns, start=1):
        cell(ws, r, j, c, bold=True, fill=GREY, wrap=True, align="center")
    for i, row in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(row, start=1):
            if isinstance(v, np.generic):
                v = v.item()
            cell(ws, r + i, j, v, wrap=isinstance(v, str), align="left" if isinstance(v, str) else None)
    return r + len(df) + 2


# constants as live formulas over the feature sheets (defined names used by the formulas there)
ws.cell(r, 1, "Constants used by the formulas (live: computed from the feature sheets)").font = Font(name=F, size=SZ, bold=True); r += 1
for j, h in enumerate(["Name", "Value", "What it is", "Formula source"], start=1):
    cell(ws, r, j, h, bold=True, fill=GREY, align="center")
r += 1
qb = f"'{SH_BAT}'!${Lb['sample_tier']}${R0}:${Lb['sample_tier']}${rnb}"
cell(ws, r, 1, "AVG_OUT_100B")
cell(ws, r, 2, f"=SUMIFS('{SH_BAT}'!${Lb['outs']}${R0}:${Lb['outs']}${rnb},{qb},\"QUALIFIED (120+)\")/SUMIFS('{SH_BAT}'!${Lb['balls_faced']}${R0}:${Lb['balls_faced']}${rnb},{qb},\"QUALIFIED (120+)\")*100", fmt="0.0000")
cell(ws, r, 3, "Average outs per 100 balls across all qualified batters (120+ balls)", wrap=True)
cell(ws, r, 4, "build_r2_vectors.py, wicket preservation value (avg_out_100b)", wrap=True)
wb.defined_names["AVG_OUT_100B"] = DefinedName("AVG_OUT_100B", attr_text=f"'{SH_HOW}'!$B${r}")
r += 1
cell(ws, r, 1, "AVG_W24_PROVEN")
cell(ws, r, 2, f"=AVERAGEIFS('{SH_BWL}'!${Lw['luck_adj_wkt_per_24']}${R0}:${Lw['luck_adj_wkt_per_24']}${rnw},'{SH_BWL}'!${Lw['legal_balls']}${R0}:${Lw['legal_balls']}${rnw},\">=120\",'{SH_BWL}'!${Lw['pool_segment']}${R0}:${Lw['pool_segment']}${rnw},\"IPL / T20I Proven\")", fmt="0.0000")
cell(ws, r, 3, "Average luck-adjusted wickets per 24 balls of qualified bowlers in the 'IPL / T20I Proven' segment", wrap=True)
cell(ws, r, 4, "build_r2_vectors.py (avg_w24_ipl)", wrap=True)
wb.defined_names["AVG_W24_PROVEN"] = DefinedName("AVG_W24_PROVEN", attr_text=f"'{SH_HOW}'!$B${r}")
r += 2

steps_bat = pd.DataFrame([
    [1, "Weight every ball", "Weight = 0.5 ^ (days before 16.12.2026 / 365) x tier weight. Tier weight = exp((tier skill - IPL skill) / 15), so IPL = 1.00.", "Recent balls and stronger tiers count for more; old balls and weaker tiers count for less."],
    [2, "Expected runs per ball", "Mean runs in the same tier, phase, pitch cluster and pace-or-spin cell.", "It compares like with like."],
    [3, "Runs above expected (per ball)", "(Runs - expected) + tier offset + quality of the bowler faced (ridge skill, IPL mean = 0).", "It rewards runs scored against good bowlers and in strong tiers."],
    [4, "RAE per 100 balls", "100 x (sum of weight x RAE + 80 x (-0.08)) / (sum of weight + 80).", "It pulls a thin sample towards -8 runs per 100 balls, the level of an unproven batter."],
    [5, "Wicket value per 100 balls", "6.5 x (AVG_OUT_100B - shrunk outs per 100 balls); shrunk outs = 100 x (outs + 120 x AVG_OUT_100B / 100) / (balls + 120).", "Each wicket saved against the average is worth 6.5 runs."],
    [6, "Total batting value per 100 balls", "RAE per 100 balls + wicket value per 100 balls.", "It adds scoring and wicket preservation."],
    [7, "Raw RAR per match", "min(balls per innings, 35) x total value / 100.", "It turns a rate into runs per match at his usual workload."],
    [8, "Cautious RAR per match", "Raw RAR - 0.5 x 12 / sqrt(innings).", "It takes away half a standard error, so a short record must be better to rank higher."],
], columns=["Step", "Batting", "Formula", "Why"])
r = block(ws, r, "Batting: from ball-by-ball data to Cautious RAR per match (steps 1 to 4 are Data from the vectors; steps 5 to 8 are live formulas in the sheet)", steps_bat)
steps_bwl = pd.DataFrame([
    [1, "Weight every legal ball", "Same recency and tier weights as batting.", "Recent balls and stronger tiers count for more."],
    [2, "Runs saved per ball", "(Expected bowler runs - runs conceded) + tier offset + quality of the batter bowled to (ridge skill).", "It rewards economy against good batters and in strong tiers."],
    [3, "Economy against par", "-6 x shrunk runs saved per ball (prior -0.10, k = 100), in runs per over.", "A negative figure is better than par."],
    [4, "Luck-adjusted wickets per 24 balls", "Each wicket counts 1.15 if bowled, LBW, stumped or hit wicket and 0.95 otherwise, weighted by tier; shrunk (k = 100) towards 90% of the pool wicket rate.", "Wickets the bowler earned alone count for more than catches, which depend partly on the fielders."],
    [5, "Raw RAR per match", "(min(overs per innings, 4) / 4) x (-4 x economy against par + 6.5 x (wickets per 24 - AVG_W24_PROVEN)).", "It adds runs saved over four overs and 6.5 runs for each wicket above the proven average."],
    [6, "Cautious RAR per match", "Raw RAR - 0.5 x 10 / sqrt(innings bowled).", "It applies the same small-sample penalty as batting."],
], columns=["Step", "Bowling", "Formula", "Why"])
r = block(ws, r, "Bowling: from ball-by-ball data to Cautious RAR per match (steps 1 to 4 are Data; steps 5 and 6 are live formulas)", steps_bwl)
ranks = pd.DataFrame([
    ["Rank: Cautious RAR among all qualified players", "Every player with 120+ balls (batting) or 120+ legal balls (bowling) in that sheet",
     "1 + number of qualified players with a higher Cautious RAR (live formula). Ties share a rank.", "It is the user's own measure and the base of the v5 quality lens."],
    ["Rank: Cautious RAR among qualified 2027-pool players", "Qualified players who are in the active 2027 pool (12-month rule, eligible)",
     "Same rule, inside the auction pool only (live formula).", "It shows the best performers RR can actually buy."],
    ["Rank: v5 three-lens score, whole 2027 pool", "All 355 active pool players, batters and bowlers together",
     "Rank of the three-lens score: (fit percentile + quality percentile + market percentile) / 3.", "This is the ranking the auction plan optimises."],
    ["V3 rank (earlier system)", "All players in the user's vectors",
     "Proven players first, then V3 consensus (50% value per match percentile + 50% runs per innings or economy percentile), then the low-80% bound, then value per match.",
     "It is kept for comparison; v5 supersedes it."],
], columns=["Rank", "Who is ranked", "Rule", "Why it matters"])
r = block(ws, r, "The four ranks in the feature sheets", ranks)
lens = pd.DataFrame([
    ["Fit lens", "Gap-weighted skill sum: sum over nine skills of skill x fixture weight x exp(-RR capacity / tau) / tau.", "It measures how much of RR's missing skill he brings (S3 skills, S4 squad audit)."],
    ["Quality lens", "Cautious RAR per match in his main discipline (more balls), as a percentile in the pool.", "It is the user's measure; S8f showed that main-discipline RAR worked best on the 2026 backtest."],
    ["Market lens", "Last contract price, or base price if none, as a percentile in the pool.", "It records what the market has already paid for him."],
    ["Three-lens score", "Equal-weight mean of the three percentiles (pre-specified; no weights tuned on outcomes).", "It was chosen on a leak-free test of the 2026 auction (S8)."],
    ["Expected gain (points)", f"{cal['a']:.4f} + {cal['b']:.4f} x max(0, score - 0.6); slope standard error {cal['slope_se']:.4f}; fitted on {cal['n']} lots of 2026.", "It converts the score into points for the portfolio search (S7)."],
], columns=["Part", "Definition", "Purpose and source"])
r = block(ws, r, "The v5 three-lens score (Model)", lens)

# pillar counts from the user's spec
def canon(nm):
    if nm.startswith("Pillar 1"):
        return "Pillar 1: performance (batting); control, variation, speed, contact and phases (bowling)"
    return nm


def pillar_count(spec, pillars):
    return pd.Series([canon(pillars[k[0]]) for k in spec if k[0] in pillars and k[0] != "v3_rank"]).value_counts()


cb, cw_ = pillar_count(BAT_SPEC, BAT_P), pillar_count(BWL_SPEC, BWL_P)
names = list(dict.fromkeys([canon(v) for v in BAT_P.values()]))
P = pd.DataFrame({"Pillar (user's workbook)": names, "Batting columns": [int(cb.get(n, 0)) for n in names], "Bowling columns": [int(cw_.get(n, 0)) for n in names]})
P = pd.concat([P, pd.DataFrame([{"Pillar (user's workbook)": "Total", "Batting columns": int(P["Batting columns"].sum()), "Bowling columns": int(P["Bowling columns"].sum())}])], ignore_index=True)
r = block(ws, r, "Features per pillar shown in the sheets (labels and groups from the user's build_r2_excel.py)", P)
uses = pd.DataFrame([
    ["S2 roles", f"It uses {len(pd.read_csv(V / 's2_roles' / 'out' / 'role_features_used.csv'))} style and usage features, then PCA and a Gaussian mixture, to find 13 stable roles (200 bootstraps).", "It sets the Role (S2) column, and the alternatives are role neighbours."],
    ["S3 skills", "A feature prior is blended into two skills (batting and bowling in the middle overs against pace), where it beat the engine out of sample.", "It feeds the fit lens and the Best-12 check."],
    ["Quality lens", "The quality lens uses Cautious RAR per match in the main discipline.", "It sets the quality lens of the three-lens score."],
    ["Pitch flags (S4f)", "Pillar 2 cluster RAE (C0 to C3) is split into low- and high-scoring pitches and shrunk.", "It sets the pitch flag in the plan, which is descriptive only."],
    ["Contact-quality prior (S3b)", "Clean contact, false shots and similar process features predict thin-sample RAR.", "It was tested and did not improve the auction backtest, so it is not in the score."],
], columns=["Where", "Which features", "Effect"])
r = block(ws, r, "Where the features feed the v5 model", uses)
ws.cell(r, 1, "Limits: Cautious RAR depends on recency (half-life of one year) and on tier weights fitted by the user's ridge model. Ranks of players with fewer than 120 balls are left blank on purpose.").font = Font(name=F, size=SZ)
for col, w in zip("ABCD", [34, 46, 70, 52]):
    ws.column_dimensions[col].width = w

# place the three sheets right after "S1 Features"
order = [s for s in wb._sheets if s.title not in (SH_BAT, SH_BWL, SH_HOW)]
pos = [s.title for s in order].index("S1 Features") + 1
wb._sheets = order[:pos] + [wb[SH_HOW], wb[SH_BAT], wb[SH_BWL]] + order[pos:]
wb.save(OUT)
print("saved", OUT, "| batters", len(Bk), "bowlers", len(Wk), "| bat cols", len(bat_cols), "bowl cols", len(bwl_cols))
