# Rajasthan Royals SupeRR Selector S2 (Round 2) — Checkpoint 1

**As of:** 2026-11-28 (Data Pack through `2026-11-26` | Pre-Dec 3 Official Auction Register)  
**Target Event:** IPL 2027 Mini-Auction (16 December 2026)  
**RR Constraints (`08_rr_current_squad.csv`):** 19 retained players (5 overseas), ₹102.95 Cr committed, **₹27.05 Cr remaining**, **6 open slots (max 3 overseas)**. True IPL 2023–2026 RR home venues: **Jaipur (`venue_id = 6`)** and **Guwahati (`venue_id = 1241`)**.

---

## 1. What Is Locked In at Checkpoint 1

1. **70-Feature Player Vector Workbook (`workbook/RR_Player_Feature_Vectors.xlsx`):**
   - 8 tabs (`Executive_Dashboard`, `RR_Squad_Audit`, `Batters_Full_Vector`, `Batters_Pillar1_By_Pitch`, `Bowlers_Full_Vector`, `Bowlers_Pillar1_By_Pitch`, `Venue_Clusters`, `Feature_Dictionary`), validated with **0 formula errors**.
   - All 67 batting and 63 bowling features retained intact; old Composite / Cautious RAR replaced by the **Version 3 Ranking System** (`V3 Rank`, `V3 Pool`, `V3 Role`, `V3 Consensus`, `V3 Val/Match`, `V3 Low80`, `V3 W-IPL Balls`, `V3 Avail (25-26)`, `RR Best-XII Δ`).
2. **Version 3 Team-Agnostic Ranking System (`leaderboards/v3_*.csv`):**
   - Pure player skill in IPL runs/match above par: tier/year/phase par, empirical IPL run-expectancy wicket costs `W(PP=14.86, Mid=7.08, Death=2.22)`, separate Method-of-Moments shrinkage `k` (`158.1` bat runs, `499.8` bat outs, `210.3` bowl runs, `3,663.6` bowl wickets), domestic-only prior with debut translation error (`0.298` bat / `0.289` bowl runs/ball), player-specific opportunity, absence-safe seasons-played decay (`0.75`) + 2025–26 availability, and 50:50 Consensus within Proven pools (`>= 300` weighted IPL balls).
   - **RR Best-XII Auction Hook (`rr_best_xii_delta`):** Exact runs/match added to RR's retained 19-man Best XII (`+17.68` baseline) under IPL's 4-overseas, `>=1` WK, and `>=5` bowler rules.
3. **4-Stage Nonlinear Submodular Squad-Graph & Cross-Attention Engine (`nonlinear/`):**
   - **Stage 1 (Statistically Measured Skill Weights):** Leak-free match-win decomposition across **1,538 tier-weighted IPL + T20I + Domestic matches** beat IPL-only in both unseen IPL seasons (`AUC 0.9726 / 0.9790`). Dropped `Top-6 Handedness Balance` (`0.0%` win signal) and measured exact weights led by `Bowl: Death (14.9%)`, `Bat: Death/Finisher (14.4%)`, `Bat: Powerplay (13.0%)`, `Bowl: Middle Spin (12.7%)`, and `Bat: Middle vs Spin (12.6%)`.
   - **Stage 2 (Hierarchical Empirical Bayes Slice Scoring):** Per-slice Method-of-Moments `k_slice`, player-specific phase balls/match, true posterior SE + debut translation std, data-measured IPL 20th-pct replacement level, and strict **Finding 5** domestic-to-IPL translation inside every slice.
   - **Stage 3 (Concave Submodular Set Aggregation):** Diminishing-returns curves `1 - exp(-cap / tau)` with Top-k slot caps (e.g., `WK = 1.0 × #1 + 0.35 × #2 + 0.05 × #3`). **Backtested leak-free on IPL 2025 & IPL 2026 team standings**, beating Linear Sum in both seasons (`+0.293 vs +0.268` in 2025; `+0.185 vs +0.068` in 2026).
   - **Stage 4 (Nonlinear Cross-Attention & Full-Feature Role-Matched NMF Backups):** RR's retained concave baseline is **`65.34 / 100`**, with steepest query slopes on `Bowl: Death (2.328)`, `Bowl: Middle Pace (2.090)`, `Bat: Middle vs Pace (1.659)`, `Bat: Death/Finisher (1.383)`, and `Bat: Middle vs Spin (1.263)`. Both Price-Free and Provisional-Budget 6-slot loops converge to **`+10.24` squad gain (`65.34 → 75.58`)**: **Matheesha Pathirana**, **Devon Conway**, **Naveen-ul-Haq**, **Nitish Rana**, **Deepak Chahar**, and **Vignesh Puthur** (₹17.90 Cr provisional median), each paired with role-matched 63-bat / 56-bowl NMF style twins.

---

## 2. Archive Structure

```text
RR_IPL2027_Checkpoint1.zip
├── docs/
│   ├── README_CHECKPOINT_1.md            # This master checkpoint summary
│   ├── METHODOLOGY_AND_FINDINGS.md       # Full math, backtest tables, eye-tests & resolved bugs
│   └── DATA_DICTIONARY_AND_OUTPUTS.md    # Schema guide for every CSV, Excel tab & script
├── workbook/
│   └── RR_Player_Feature_Vectors.xlsx    # Latest 8-tab 70-feature workbook ranked by V3
├── reports/
│   ├── RR_V3_Judge_Briefing.html         # One-page judge briefing + Top-25 ranking cards
│   └── RR_Squad_Graph_Cross_Attention.html
├── leaderboards/
│   ├── v3_leaderboard_overall.csv
│   ├── v3_leaderboard_batting_overall.csv
│   ├── v3_leaderboard_bowling_overall.csv
│   ├── v3_leaderboard_bat_openers_1_2.csv
│   ├── v3_leaderboard_bat_top_mid_3_4.csv
│   ├── v3_leaderboard_bat_finishers_5_6.csv
│   ├── v3_leaderboard_bat_lower_7plus.csv
│   ├── v3_leaderboard_bowl_powerplay.csv
│   ├── v3_leaderboard_bowl_middle.csv
│   ├── v3_leaderboard_bowl_death.csv
│   ├── v3_leaderboard_allrounders.csv
│   ├── v3_leaderboard_scouting.csv
│   ├── v3_top25_ranking_cards.csv
│   └── stat_measured_skill_weights.csv
├── nonlinear/
│   ├── rr_nonlinear_query_profile.csv
│   ├── rr_nonlinear_candidate_rankings.csv
│   ├── rr_portfolio_A_price_free.csv
│   ├── rr_portfolio_B_provisional_budget.csv
│   ├── rr_squad_gap_vector.csv
│   ├── rr_squad_graph_attention_scores.csv
│   └── rr_sim_vs_attention_comparison.csv
├── leak_free_cutoffs/
│   ├── features_bat_2024.csv
│   ├── features_bat_2025.csv
│   ├── features_bowl_2024.csv
│   └── features_bowl_2025.csv
└── scripts/
    ├── build_r2_vectors.py               # 70-feature 5-pillar vector generator
    ├── build_r2_vectors_cutoff.py        # Leak-free 2024 & 2025 cutoff CSV builder
    ├── rr_v3_engine.py                   # V3 ranking & Switches A-G backtest engine
    ├── rr_v3_build_final.py              # V3 final leaderboards, eye-tests & RR Best-XII hook
    ├── rr_v3_build_memo_and_cards.py     # Top-25 cards & Judge Briefing HTML generator
    ├── update_r2_excel_to_v3.py          # Integrates V3 rankings into 70-feature CSVs & Excel
    ├── build_r2_excel.py                 # Builds 8-tab RR_Player_Feature_Vectors.xlsx
    ├── validate_excel.py                 # LibreOffice + formula audit validator
    ├── test_win_decomp_weights.py        # IPL+T20I+Domestic match-win weight decomposition
    ├── rr_squad_graph_attention.py       # 14-dim linear Squad-Graph Cross-Attention baseline
    ├── build_rr_attention_html.py        # Visual HTML builder for Squad-Graph report
    └── rr_nonlinear_submod_v2.py         # Latest 4-stage Nonlinear Submodular & NMF engine
```

---

## 3. Exact Reproduction Order

```bash
# 1. Build 70-feature vectors & leak-free cutoffs
python3 scripts/build_r2_vectors.py
python3 scripts/build_r2_vectors_cutoff.py

# 2. Run Version 3 backtests (Switches A-G) & final leaderboards + Judge Briefing
python3 scripts/rr_v3_engine.py
PYTHONPATH=scripts python3 scripts/rr_v3_build_final.py
python3 scripts/rr_v3_build_memo_and_cards.py

# 3. Integrate Version 3 rankings into 8-tab Excel workbook & validate (0 errors)
python3 scripts/update_r2_excel_to_v3.py
python3 scripts/build_r2_excel.py

# 4. Run Match-Win Decomposition & Latest 4-Stage Nonlinear Submodular Engine
python3 scripts/test_win_decomp_weights.py
python3 scripts/rr_nonlinear_submod_v2.py
```

---

## 4. Next Steps (Checkpoint 2 Roadmap)

1. **Rebuild the Auction Pricing Model:** Replace provisional `player_predictions_2027.csv` clearing-price estimates with an improved, calibrated mini-auction pricing & rival-demand simulator (fixing nuances like Hasaranga's ₹33.4 Cr P90 and rival purse-pacing).
2. **Ingest the Official 3 December Auction Register:** Filter all V3 leaderboards, `rr_best_xii_delta`, and `rr_nonlinear_candidate_rankings.csv` to confirmed available players.
3. **Final Constrained Optimizer & Presentation Deck:** Solve exact integer/knapsack optimization under ₹27.05 Cr, 6 slots, max 3 overseas (evaluating median + P90 stress scenarios) and build the final Rajasthan Royals Round 2 presentation deck.
