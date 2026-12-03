# S9b/S9c validation: feature sheets and ranks

| Check | Result | Status |
|---|---|---|
| Batters 60+ features: rows and order | 794 rows; player order matches the pandas file: True | PASS |
| Batters 60+ features: Cautious RAR, Excel formula against the user's vector value | max difference 4.3e-14 | PASS |
| Batters 60+ features: both RAR ranks, Excel SUMPRODUCT against pandas rank (method min) | qualified True; 2027 pool True | PASS |
| Bowlers 60+ features: rows and order | 825 rows; player order matches the pandas file: True | PASS |
| Bowlers 60+ features: Cautious RAR, Excel formula against the user's vector value | max difference 8.4e-15 | PASS |
| Bowlers 60+ features: both RAR ranks, Excel SUMPRODUCT against pandas rank (method min) | qualified True; 2027 pool True | PASS |
| Constant AVG_OUT_100B: Excel against the user's script rule | 5.195761 against 5.195761 | PASS |
| Constant AVG_W24_PROVEN: Excel against the user's script rule | 1.258985 against 1.258985 | PASS |
| Every active 2027-pool player appears in at least one sheet | missing 0 of 352 | PASS |
| Labels, formats and pillar groups | read from the user's build_r2_excel.py (bat_spec, bwl_spec) | PASS |
| Players with fewer than 120 balls | listed (pool and RR) but not ranked on RAR | WARN |
