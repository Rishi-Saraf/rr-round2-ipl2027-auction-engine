# Data Dictionary & File Schema Guide (Checkpoint 1)

## 1. Workbook: `workbook/RR_Player_Feature_Vectors.xlsx`
| Tab | Rows × Cols | Contents |
| :--- | :--- | :--- |
| `Executive_Dashboard` | 28 × 8 | KPIs, live-linked V3 Top 10 Proven Batters & Bowlers, ML 4-Pitch Venue Clusters, 2 bar charts. |
| `RR_Squad_Audit` | 24 × 13 | 19 retained RR players (`08_rr_current_squad.csv`), live ₹102.95 Cr payroll & ₹27.05 Cr purse check. |
| `Batters_Full_Vector` | 2,820 × 85 | All 2,816 batters: Identity/Audit + 5 Feature Pillars (67 features) + **Version 3 Ranking Block (`V3 Rank`..`RR Best-XII Δ`)**, sorted by `V3 Rank`. |
| `Batters_Pillar1_By_Pitch` | 2,820 × 54 | 12 Pillar 1 batter metrics distributed across all 4 ML pitch clusters (`C0–C3`). |
| `Bowlers_Full_Vector` | 1,999 × 82 | All 1,995 bowlers: Identity/Audit + 5 Feature Pillars (63 features) + **Version 3 Ranking Block (`V3 Rank`..`RR Best-XII Δ`)**, sorted by `V3 Rank`. |
| `Bowlers_Pillar1_By_Pitch` | 1,999 × 46 | 10 Pillar 1 bowler metrics distributed across all 4 ML pitch clusters (`C0–C3`). |
| `Venue_Clusters` | 182 × 16 | Tier-normalised PCA (91.8% var) + Soft GMM 4-pitch clusters; true RR homes `6` (Jaipur) & `1241` (Guwahati). |
| `Feature_Dictionary` | 22 × 4 | Plain-English definitions of every pillar, Joint Ridge tier weights, and Version 3 ranking system. |

## 2. Version 3 Leaderboards (`leaderboards/v3_*.csv`)
Common columns across all role/overall/all-rounder/scouting CSVs:
- `player_id`: Exact numeric ID from `players.csv` (never join by name).
- `name`, `role`, `pool` (`Proven` >= 300 weighted IPL balls, `Scouting` < 300).
- `value_per_match`: Version 3 expected runs/match above IPL par (team-agnostic raw skill).
- `low80`: 80% conservative lower bound (`value_per_match - 0.8416 * SE`, including debut translation error).
- `sample`: Absence-safe recency-weighted IPL balls (`decay = 0.75` per season played).
- `availability`: Share of team's IPL matches played in 2025–2026.
- `rank`: Rank within that leaderboard (`Consensus` for Proven, `low80` for Scouting).
- `rr_best_xii_delta`: Marginal runs/match added to RR's retained 19-man Best XII (`+17.68` baseline) under IPL's 4-OS, `>=1` WK, `>=5` bowler rules.

## 3. Nonlinear Submodular Squad-Graph Outputs (`nonlinear/`)
- `rr_nonlinear_query_profile.csv`: RR's 9-skill concave capacity (`rr_cap`), Playoff P75 target, saturation %, and nonlinear attention query slope (`w_j * g'_j(S_RR)`).
- `rr_nonlinear_candidate_rankings.csv`: All 339 auction-pool players matched from `player_predictions_2027.csv`, ranked by exact nonlinear marginal gain `Δf(p | S_RR) = f(S_RR ∪ {p}) - f(S_RR)` with provisional median/P90 prices and primary gap closed.
- `rr_portfolio_A_price_free.csv` & `rr_portfolio_B_provisional_budget.csv`: 6-slot sequential greedy portfolios (max 3 overseas) with cumulative squad score and role-matched 63-bat / 56-bowl NMF style-twin backups (`role_matched_nmf_twins`).
- `stat_measured_skill_weights.csv`: Out-of-sample validated match-win skill weights across IPL, IPL+T20I, and IPL+T20I+Domestic (`1,538` matches).

## 4. Leak-Free Temporal Feature Vectors (`leak_free_cutoffs/`)
- `features_bat_2024.csv` (2,071 × 68, max date `2024-12-30`), `features_bat_2025.csv` (2,473 × 68, max date `2025-12-19`).
- `features_bowl_2024.csv` (1,475 × 64, max date `2024-12-30`), `features_bowl_2025.csv` (1,760 × 64, max date `2025-12-19`).
- Exact column names matching `families_bat.csv` and `families_bowl.csv`; 100% finite, unique `player_id`, zero text columns.
