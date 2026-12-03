# Maths guide: worked examples, two-route checks

| # | Check | Model file | Second method | Status | Note |
|---|---|---|---|---|---|
| 1 | S1 Tejasvi rae_per_100b | 14.198576 | 14.198576 | PASS |  |
| 2 | S1 pool out-rate per 100 balls (qualified) | 5.1958 | 5.1958 | PASS | workbook constant AVG_OUT_100B |
| 3 | S1 Tejasvi shrunk out per 100 | 4.984995 | 4.984995 | PASS |  |
| 4 | S1 Tejasvi Cautious RAR | 1.622014 | 1.622014 | PASS |  |
| 5 | S1 Pathirana econ_vs_par | 0.076871 | 0.076871 | PASS |  |
| 6 | S1 IPL/T20I-proven mean wickets per 24 (qualified) | 1.259 | 1.259 | PASS | workbook constant AVG_W24_PROVEN |
| 7 | S1 Pathirana Cautious RAR (bowling) | 1.208344 | 1.208344 | PASS |  |
| 8 | S3 Pathirana death-bowling skill | 2.995 | 2.995 | PASS |  |
| 9 | S4 pitch C3 score, formula by hand vs scorer | 65.540022 | 65.540022 | PASS |  |
| 10 | S4 RR full score (v5) vs summary file | 65.295 | 65.295 | PASS |  |
| 11 | S4 RR availability-weighted score E (v5) | 61.676 | 61.676 | PASS |  |
| 12 | S4 Plan A Best-12 gain (v5) | 5.214 | 5.214 | PASS |  |
| 13 | S4 Plan A Best-12 gain (v4.2) | 6.213 | 6.213 | PASS |  |
| 14 | S4 fixture weights sum to 1 | 1.0 | 1.0 | PASS |  |
| 15 | S4 absence rate indian | 0.1515 | 0.1515 | PASS |  |
| 16 | S4 absence rate overseas | 0.1929 | 0.1929 | PASS |  |
| 17 | S5 Pathirana mean if sold (pmf vs file) | 11.8422 | 11.841991 | PASS |  |
| 18 | S5 Pathirana expected price = snap_up(mean) | 12.0 | 12.0 | PASS |  |
| 19 | S5 Pathirana P(above base | sold) | 0.8503 | 0.850313 | PASS |  |
| 20 | S5 chance of winning Pathirana: analytic vs simulation | 0.75 | 0.75 | PASS | simulation also sees ladder alternatives; tolerance 0.02 |
| 21 | S5 purse per open slot 2027 | 4.41194 | 4.41194 | PASS |  |
| 22 | S5 hammer cap 2027 = min(next bid above 2nd-highest max bid, highest) | 41.8 | 41.8 | PASS |  |
| 23 | S7 Pathirana fit (gap-weighted skill sum) | 0.11104 | 0.11104 | PASS |  |
| 24 | S7 Pathirana fit percentile | 1.0 | 1.0 | PASS |  |
| 25 | S7 Pathirana quality percentile | 0.965909 | 0.965909 | PASS |  |
| 26 | S7 Pathirana market percentile | 1.0 | 1.0 | PASS |  |
| 27 | S7 calibration intercept a | 0.1308 | 0.130843 | PASS |  |
| 28 | S7 calibration slope b | 1.7835 | 1.783532 | PASS |  |
| 29 | S7 calibration slope SE | 0.5415 | 0.541546 | PASS |  |
| 30 | S7 Pathirana expected gain | 0.823989 | 0.823989 | PASS |  |
| 31 | S7 Pathirana value above floor | 0.693146 | 0.693146 | PASS |  |
| 32 | S7 market rate (points per crore) | 0.0739 | 0.0739 | PASS |  |
| 33 | S7 Plan A three-lens value | 2.7773 | 2.7773 | PASS |  |
| 34 | S7 Plan A expected cost | 26.2 | 26.2 | PASS |  |
| 35 | S7 Pathirana walk-away = snap_down(purse - other five) | 12.8 | 12.8 | PASS |  |
| 36 | S0 purse = 130.00 - 102.95 | 27.05 | 27.05 | PASS |  |
| 37 | S0 sum of 19 retained salaries | 102.95 | 102.95 | PASS |  |
| 38 | S2 role probabilities sum to 1 (max error) | 0.0 | 0.0 | PASS | top-two probabilities never exceed 1 |
| 39 | S7 Plan A Best-12 gain above every set in the 93% band | 1.0 | 1.0 | PASS |  |
| 40 | Dream 6: expected cost, sum of the six rows | 45.4 | 45.4 | PASS |  |
| 41 | Dream 6: greedy check (method B) does not beat method A | 1.0 | 1.0 | PASS |  |
| 42 | Dream 6: overseas buys within 3 | 1.0 | 1.0 | PASS |  |
| 43 | Dream 6: Best-12 gain (mean), rescored | 7.878 | 7.878 | PASS |  |
