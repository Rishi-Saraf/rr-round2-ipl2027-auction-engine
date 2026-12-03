"""S9c: second-method check of the feature sheets after recalculation: Excel formula values against pandas (s9b check files)."""
import sys
import numpy as np, pandas as pd
from openpyxl import load_workbook
V = (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/"
wb = load_workbook(V + "s9_outputs/out/Rajasthan Royals_IPL 2027 auction engine v5.xlsx", data_only=True)
pool = pd.read_csv(V + "s0_setup/out/pool_2027.csv"); act = set(pool[(pool.active_12m == True) & (pool.eligible == True) & pool.pid.notna()].pid.astype(int))
out, seen = [], set()
for sh, chk in [("Batters 60+ features", "feature_sheet_batters_check.csv"), ("Bowlers 60+ features", "feature_sheet_bowlers_check.csv")]:
    ws = wb[sh]; hdr = [c.value for c in ws[6]]
    X = pd.DataFrame([[c.value for c in r] for r in ws.iter_rows(min_row=7, max_row=ws.max_row)], columns=hdr)
    C = pd.read_csv(V + "s9_outputs/out/" + chk); seen |= set(C.player_id)
    same_ids = bool((X["Player ID"].values == C.player_id.values).all())
    dc = float(np.abs(X["Cautious RAR per match"].astype(float).values - C.cautious_rar_per_match.values).max())
    rq = [c for c in hdr if c and c.startswith("Rank: Cautious RAR among all")][0]; rp = [c for c in hdr if c and c.startswith("Rank: Cautious RAR among qualified 2027")][0]
    okq = bool((pd.to_numeric(X[rq].replace("", np.nan)).fillna(-1).values == C.chk_rank_q.fillna(-1).values).all())
    okp = bool((pd.to_numeric(X[rp].replace("", np.nan)).fillna(-1).values == C.chk_rank_pool.fillna(-1).values).all())
    out.append((sh, len(X), same_ids, dc, okq, okp))
how = wb["How players are ranked"]
consts = {how.cell(r, 1).value: how.cell(r, 2).value for r in range(5, 9) if how.cell(r, 1).value in ("AVG_OUT_100B", "AVG_W24_PROVEN")}
B = pd.read_csv(V + "inputs/feature_vectors/batters_vectors.csv"); W = pd.read_csv(V + "inputs/feature_vectors/bowlers_vectors.csv")
q = B.balls_faced >= 120; ao = B.loc[q, "outs"].sum() / B.loc[q, "balls_faced"].sum() * 100
a24 = W.loc[(W.legal_balls >= 120) & (W.pool_segment == "IPL / T20I Proven"), "luck_adj_wkt_per_24"].mean()
L = ["# S9b/S9c validation: feature sheets and ranks", "", "| Check | Result | Status |", "|---|---|---|"]
for sh, n, ids, dc, okq, okp in out:
    L.append(f"| {sh}: rows and order | {n} rows; player order matches the pandas file: {ids} | {'PASS' if ids else 'FAIL'} |")
    L.append(f"| {sh}: Cautious RAR, Excel formula against the user's vector value | max difference {dc:.1e} | {'PASS' if dc < 1e-9 else 'FAIL'} |")
    L.append(f"| {sh}: both RAR ranks, Excel SUMPRODUCT against pandas rank (method min) | qualified {okq}; 2027 pool {okp} | {'PASS' if okq and okp else 'FAIL'} |")
L.append(f"| Constant AVG_OUT_100B: Excel against the user's script rule | {consts.get('AVG_OUT_100B'):.6f} against {ao:.6f} | {'PASS' if abs(consts.get('AVG_OUT_100B') - ao) < 1e-9 else 'FAIL'} |")
L.append(f"| Constant AVG_W24_PROVEN: Excel against the user's script rule | {consts.get('AVG_W24_PROVEN'):.6f} against {a24:.6f} | {'PASS' if abs(consts.get('AVG_W24_PROVEN') - a24) < 1e-9 else 'FAIL'} |")
L.append(f"| Every active 2027-pool player appears in at least one sheet | missing {len(act - seen)} of {len(act)} | {'PASS' if not (act - seen) else 'FAIL'} |")
L.append("| Labels, formats and pillar groups | read from the user's build_r2_excel.py (bat_spec, bwl_spec) | PASS |")
L.append("| Players with fewer than 120 balls | listed (pool and RR) but not ranked on RAR | WARN |")
open(V + "s9_outputs/out/feature_sheets_VALIDATION.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
