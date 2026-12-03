# S7 plan checks: need-first Plan A, value-first fallback, Plan B, IPL price rules

| Check | Result | Status |
|---|---|---|
| Plan A (need-first) is a cricket-judgment choice, not the model's value-first pick | value share 93.0% (batting + bowling) and 86.7% (main job); below the 93% band on the main-job measure | WARN |
| Fallback (value-first) inside 93% of best value under X1 and X4 | 95.28% (X1), 98.07% (X4); s7_robust_select R14 | PASS |
| Plan A spend at expected prices (Decimal) | ₹26.2 crore of ₹27.05 crore; ₹0.85 crore left | PASS |
| Plan A with any one pick bought at his walk-away | at most ₹27.0 crore | PASS |
| Plan A overseas | 2 buys (limit 3); squad overseas 7 (limit 8) | PASS |
| Plan A cricket constraints | 3 pace options for overs 7-20 (need 2); 3 batters (limit 3); at most 2 per S2 role | PASS |
| Plan A prices, quantiles and walk-aways are valid IPL bids | all on the 2027 ladder or at base: True | PASS |
| Fallback spend at expected prices (Decimal) | ₹27.0 crore of ₹27.05 crore; ₹0.05 crore left | PASS |
| Fallback with any one pick bought at his walk-away | at most ₹27.0 crore | PASS |
| Fallback overseas | 2 buys (limit 3); squad overseas 7 (limit 8) | PASS |
| Fallback cricket constraints | 2 pace options for overs 7-20 (need 2); 3 batters (limit 3); at most 2 per S2 role | PASS |
| Fallback prices, quantiles and walk-aways are valid IPL bids | all on the 2027 ladder or at base: True | PASS |
| Plan B spend at expected prices (Decimal) | ₹27.0 crore of ₹27.05 crore; ₹0.05 crore left | PASS |
| Plan B with any one pick bought at his walk-away | at most ₹27.0 crore | PASS |
| Plan B overseas | 3 buys (limit 3); squad overseas 8 (limit 8) | PASS |
| Plan B cricket constraints | 2 pace options for overs 7-20 (need 2); 3 batters (limit 3); at most 2 per S2 role | PASS |
| Plan B prices, quantiles and walk-aways are valid IPL bids | all on the 2027 ladder or at base: True | PASS |
| Simulated purse breaches (2,000 runs, all five policies) | 0 | PASS |
| Prices RR paid in the simulation are valid bids (alternate bidding on the ladder) | 100.0% of 59,768 payments | PASS |
| Mustafizur Rahman registration and base price (fallback only) | added in S0b from the release list; registration and ₹0.75 crore base unverified | WARN |
| Plan A buys that do not move RR's best 12 (cover only) | Jaydev Unadkat, Tejasvi Singh | WARN |
| Tejasvi Dahiya instead of Vansh Bedi | breaks the purse at expected prices (₹28.40 crore); Tejasvi replaces Porel instead (₹26.20 crore) | PASS |
| How domestic form carries to the IPL | only 5 domestic batters reached 8 IPL innings in 2026; the data cannot settle it | WARN |
| Who bids first in a two-team contest | random (chance 0.5), so RR pays the rival's last bid or one increment more | WARN |
| Quality-lens change chosen after the S8f backtest | one auction (2026), 221 lots; main-discipline RAR better on 8 of 8 measures but inside the confidence bands | WARN |
| Plan depends on the quality lens and on prices | lens definitions and the ladder fix each moved the plan; the robust rule is the answer to this | WARN |
