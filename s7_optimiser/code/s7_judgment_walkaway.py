"""S7j: walk-aways for the need-first Plan A (FINAL8, chosen by cricket judgment on RR's gaps, 03.12.2026).
The value-based walk-away rule does not apply to a plan chosen on need, so: the anchor pick (Pathirana) may use the purse
left after the other five at their expected prices, rounded DOWN to a valid IPL bid; every other pick stays at his
expected price. Check: no single pick at his walk-away takes the plan over the purse."""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
from decimal import Decimal
import pandas as pd
import ipl_rules as IR
import rr_common as rc
F = rc.V5 / "s7_optimiser" / "out" / "FINAL8_final_plan.csv"
P = pd.read_csv(F)
ANCHOR = 8661
rest = float(P.loc[P.pid != ANCHOR, "expected_price_cr"].sum())
i = P.index[P.pid == ANCHOR][0]
P.loc[i, "walk_away_cr"] = IR.snap_down(rc.PURSE_CR - rest, float(P.loc[i, "base_cr"]))
P["walk_away_rule"] = ["anchor: purse less the other five at expected prices, rounded down to a valid bid" if p == ANCHOR else "expected price" for p in P.pid]
tot = sum(Decimal(str(x)) for x in P.expected_price_cr)
worst = max(tot - Decimal(str(e)) + Decimal(str(w)) for e, w in zip(P.expected_price_cr, P.walk_away_cr))
assert worst <= Decimal(str(rc.PURSE_CR)), worst
P.to_csv(F, index=False); print(P[["player", "expected_price_cr", "walk_away_cr"]].to_string(index=False)); print("cost", tot, "worst case with one pick at walk-away", worst)
