# RR Auction Engine v5: step-by-step rebuild

Deadline: 3 December 2026, 2:00 PM IST. All amounts in ₹ crore. Player key everywhere: `pid` = data-pack `player_id` (integer).

## Rules for every step

1. Each step reads only `inputs/` and the `out/` folders of earlier steps. It writes only to its own `sNN_*/out/`.
2. Code lives in `sNN_*/code/`. Run Python with `python3 -I` and pass paths as arguments, or import `lib/rr_common.py` after inserting `<package root>/lib` into `sys.path`.
3. Each step ends with `sNN_*/out/VALIDATION.md`: what was checked, by which second method, PASS / WARN / FAIL.
4. Never invent a number. Every figure comes from a file or code. Label statements Data, Model, Cricket judgement or Assumption.
5. A sample below 120 balls (batting) or 120 legal balls (bowling) is "indicative". Below 60 for a phase or match-up rate, the same.
6. Sum counts, then divide. Never average rates.
7. Backtests are leak-free: for an auction on date T, only deliveries before T.

## Fixed facts (Data, from the pack unless stated)

| Item | Value |
|---|---|
| RR retained | 19 players, 5 overseas; salaries ₹102.95 Cr; purse ₹27.05 Cr |
| Buys | Up to 6; at most 3 overseas (squad max 8 overseas, max 25 players) |
| Playing 12 | At most 4 overseas; the Impact Player must be Indian if 4 overseas start |
| Activity rule | Exclude any player with no T20 match in the 12 months to 26.11.2026 |
| League purses | Use `inputs/v4_reference/01_ten_team_gap_matrix.csv` as the current working figures (Assumption agreed with user on 02.12.2026: MI ₹30.25 Cr; total ₹295.60 Cr) |

## Steps and owners

| Step | Folder | What it produces | Owner |
|---|---|---|---|
| S0 Setup | `s0_setup` | `pool_2027.csv` (auction pool with activity flag, overseas, capped, base, last match), `rr_retained.csv`, `teams_2027.csv` | Lead |
| S1 Features | `s1_features` | `feature_dictionary.csv` (all 67 batting + 63 bowling features, definition, coverage), `features_bat_clean.csv`, `features_bowl_clean.csv`, quality report | Lead |
| S2 Roles and latent space | `s2_roles` | `roles.csv` (pid, discipline, role, probability, stability), `latent_coords.csv` (PCA + 2-D map), `neighbours.csv` (5 nearest available alternatives per player) | Agent L |
| S3 Skills | `s3_skills` | `skills_2027.csv` (pid, 9 skills, SE), feature-prior blend only if it beats the outcome engine out of sample; `skills_backtest.csv` | Agent S |
| S4 Squad audit | `s4_squad_audit` | RR Best 12 per pitch, phase-over supply and demand (20 overs), gap table, RR vs all 10 teams | Lead |
| S5 Prices | `s5_prices` | `price_2027.csv` (pid, p_sold, q10, q25, q50, q75, q90), trained on 2023, 2024, 2026 (+2025 mega if sourced); held-out backtest on 2026 | Agent P |
| S6 Auction simulation | `s6_auction_sim` | 10-team Monte Carlo (needs from S4 method applied to all teams, purses, prices from S5): clearing-price distribution and P(RR wins) per player | Lead |
| S7 Optimiser | `s7_optimiser` | Exact search for Plan A / B / C, bundle ladders, walk-away prices from marginal value, feasibility table | Lead |
| S8 Backtest | `s8_backtest` | Engine run on the 2026 auction (cutoff 15.12.2025): what it would have told RR, what happened | Lead |
| S9 Outputs | `s9_outputs` | One workbook (one tab per step), the deck, methods note | Lead |
| External data | `data/external` | 2025 mega-auction prices, 2027 register (capped, base), rule checks, each with two sources | Agent R |

## Known defects in v4.2 that v5 must remove

1. Slot roles chosen by alphabetical tie-break when every role adds 0.000 (BAT-1 four times).
2. Beam search ranked by whole-squad score and lost Joshua Little (+0.163).
3. Shapley walk-aways normalised to the purse: meaningless when one player carries most of the gain.
4. Prices: base-band fallback when the last auction price is missing (Nitish Rana ₹0.50 Cr); 2025 mega auction absent; provisional list marks some capped players as uncapped.
5. Two price sources disagree by up to 4x (Pathirana ₹20.25 Cr vs median ₹4.60 Cr). v5 has one price model, with a backtest.
6. Three different baseline scores across files. v5 has one register.
