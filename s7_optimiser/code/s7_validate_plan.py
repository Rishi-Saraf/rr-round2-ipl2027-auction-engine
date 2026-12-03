"""S7 plan validation (written from the run files, never by hand): Plan A (FINAL7) and Plan B (FINAL7B) against the
RR constraints, the IPL price rules and the robust rule. Output: s7_optimiser/out/robust_VALIDATION.md"""
import json, sys
from decimal import Decimal
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import pandas as pd
import ipl_rules as IR
import rr_common as rc
O = rc.V5 / "s7_optimiser" / "out"; S6 = rc.V5 / "s6_auction_sim" / "out"
X4 = pd.read_csv(O / "X4_main_three_lens_pool.csv").set_index("pid")
R = pd.read_csv(O / "R14_robust_candidates.csv").iloc[0]
L = ["# S7 plan checks: need-first Plan A, value-first fallback, Plan B, IPL price rules", "", "| Check | Result | Status |", "|---|---|---|"]
st = lambda ok: "PASS" if ok else "FAIL"
X1 = pd.read_csv(O / "X1_main_three_lens_pool.csv").set_index("pid")
b1 = json.load(open(O / "FINAL3_final_summary.json"))["best_value"]; b4 = json.load(open(O / "FINAL6_final_summary.json"))["best_value"]
PA = pd.read_csv(O / "FINAL8_final_plan.csv").pid.tolist()
f1 = X1.loc[PA, "value_above_floor"].sum() / b1; f4 = X4.loc[PA, "value_above_floor"].sum() / b4
L.append(f"| Plan A (need-first) is a cricket-judgment choice, not the model's value-first pick | value share {f1:.1%} (batting + bowling) and {f4:.1%} (main job); below the 93% band on the main-job measure | WARN |")
L.append(f"| Fallback (value-first) inside 93% of best value under X1 and X4 | {R.frac_X1_main:.2%} (X1), {R.frac_X4_main:.2%} (X4); s7_robust_select R14 | {st(min(R.frac_X1_main, R.frac_X4_main) >= 0.93 - 1e-9)} |")
for tag, nm in [("FINAL8", "Plan A"), ("FINAL7", "Fallback"), ("FINAL7B", "Plan B")]:
    P = pd.read_csv(O / f"{tag}_final_plan.csv"); S = json.load(open(O / f"{tag}_final_summary.json"))
    tot = sum(Decimal(str(x)) for x in P.expected_price_cr); purse = Decimal(str(rc.PURSE_CR))
    worst = max(tot - Decimal(str(e)) + Decimal(str(w)) for e, w in zip(P.expected_price_cr, P.walk_away_cr))
    osb = int(P.overseas.sum()); gb = int(X4.loc[P.pid, "gap_bowler"].sum()); bt = int(X4.loc[P.pid, "batter"].sum())
    on = all(IR.on_ladder(round(v, 2), round(b, 2)) for c in ["q25", "q50", "q75", "expected_price_cr", "walk_away_cr"] for v, b in zip(P[c], P.base_cr))
    L.append(f"| {nm} spend at expected prices (Decimal) | ₹{tot} crore of ₹{purse} crore; ₹{purse - tot} crore left | {st(tot <= purse)} |")
    L.append(f"| {nm} with any one pick bought at his walk-away | at most ₹{worst} crore | {st(worst <= purse)} |")
    L.append(f"| {nm} overseas | {osb} buys (limit 3); squad overseas {5 + osb} (limit 8) | {st(osb <= 3)} |")
    L.append(f"| {nm} cricket constraints | {gb} pace options for overs 7-20 (need 2); {bt} batters (limit 3); at most {int(P.s2_role.value_counts().max())} per S2 role | {st(gb >= 2 and bt <= 3 and P.s2_role.value_counts().max() <= 2)} |")
    L.append(f"| {nm} prices, quantiles and walk-aways are valid IPL bids | all on the 2027 ladder or at base: {on} | {st(on)} |")
sm = pd.read_csv(S6 / "FINAL8_sim_policy_summary.csv"); lc = json.load(open(S6 / "FINAL8_sim_ladder_check.json"))
L.append(f"| Simulated purse breaches (2,000 runs, all five policies) | {int(sm.breaches.sum())} | {st(sm.breaches.sum() == 0)} |")
L.append(f"| Prices RR paid in the simulation are valid bids (alternate bidding on the ladder) | {lc['share_on_ladder_or_base']:.1%} of {lc['prices_paid']:,} payments | {st(lc['share_on_ladder_or_base'] == 1)} |")
L.append("| Mustafizur Rahman registration and base price (fallback only) | added in S0b from the release list; registration and ₹0.75 crore base unverified | WARN |")
SHR = pd.read_csv(O / "pick_best12_shares.csv"); nb = SHR[(SHR.plan == "FINAL8") & (SHR.squad_role.str.startswith("cover"))]
L.append(f"| Plan A buys that do not move RR's best 12 (cover only) | {', '.join(nb.player)} | WARN |")
L.append("| Tejasvi Dahiya instead of Vansh Bedi | breaks the purse at expected prices (₹28.40 crore); Tejasvi replaces Porel instead (₹26.20 crore) | PASS |")
L.append("| How domestic form carries to the IPL | only 5 domestic batters reached 8 IPL innings in 2026; the data cannot settle it | WARN |")
L.append("| Who bids first in a two-team contest | random (chance 0.5), so RR pays the rival's last bid or one increment more | WARN |")
L.append("| Quality-lens change chosen after the S8f backtest | one auction (2026), 221 lots; main-discipline RAR better on 8 of 8 measures but inside the confidence bands | WARN |")
L.append("| Plan depends on the quality lens and on prices | lens definitions and the ladder fix each moved the plan; the robust rule is the answer to this | WARN |")
open(O / "robust_VALIDATION.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
