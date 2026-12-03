# Technical Methodology, Backtest Results & Audit Log (Checkpoint 1)

## 1. Fixed Data Rules (Enforced Across Every Script)
- **Innings & Phases:** Innings `1` and `2` only (`461,884` deliveries across `2,052` matches; super overs excluded). Phases: Powerplay (`1–6`), Middle (`7–15`), Death (`16–20`).
- **Ball & Run Accounting:** Ball faced = `extras_type != 'wide'`. Legal ball = not `wide`, `Overstep`, or `other`. `runs` already includes overthrows. Bowler runs = `runs + extras1_runs` on wides and no-balls.
- **Wickets:** Bowler wickets = `{Caught, Bowled, LBW, Stump, Hit Wicket}`. Batter outs = any dismissal except `Absent hurt`.
- **Identity & Clean Fields:** Join strictly on `player_id` (111 duplicate names exist). `bowling_speed <= 0` treated as missing. CSV spelling is `picth_map_zone`. Non-wicket `fielding_event_position` rows are NEVER treated as dropped catches.
- **RR Home Venues:** Strictly `venue_id = 6` (Jaipur, 19 IPL 2023–26 home games, ML Cluster C3 Spin-Heavy) and `venue_id = 1241` (Guwahati, 9 IPL 2023–26 home games, ML Cluster C2 Slow/Gripping). IPL 2022 neutral venues excluded.

---

## 2. Version 3 Ranking System — Measured vs. Chosen Constants

### Measured Constants (Refit Strictly Inside Every Fold)
- **IPL Run-Expectancy Wicket Costs `W(phase)`:** PP = `14.86`, Middle = `7.08`, Death = `2.22` (Ref: `14.1 / 6.8 / 1.9`).
- **Method-of-Moments Prior Sample Sizes `k`:** `k_bat_runs = 158.1` (ref `160`), `k_bat_outs = 499.8` (ref `831`), `k_bwl_runs = 210.3` (ref `272`), `k_bwl_wkts = 3,663.6` (ref `3,336`).
- **Domestic-to-IPL Debut Translation:** `bat_offset = -0.2445`, `bat_slope = 0.030` (`n=50`), `bat_resid_std = 0.298`; `bwl_slope_runs = 0.079`, `bwl_slope_wkts = 0.250` (`n=77`), `bwl_resid_std = 0.289`.
- **50-Random-Split Reliability Ceilings:**
  - Fold A (IPL 2025): Bat `0.282` (`n=69`), Bowl `0.615` (`n=84`).
  - Fold B (IPL 2026): Bat `0.439` (`n=61`), Bowl `0.483` (`n=81`).
  - Two-Season G1 (2024–25): Bat `0.591` (`n=68`), Bowl `0.480` (`n=88`).
  - Two-Season G2 (2025–26): Bat `0.537` (`n=66`), Bowl `0.394` (`n=90`).

### Explicitly Chosen Design Constants
- `RECENCY_DECAY = 0.75` (applied to seasons played, not calendar years missed)
- `PROVEN_IPL_WEIGHTED_BALLS = 300.0`
- `CONSENSUS_WEIGHT_XRAR = 0.50` (50:50 blend with Runs/Inn for Bat; Econ vs Par for Bowl)
- `OPP_SHRINK_INN = 15.0`
- `LOW80_Z = 0.8416` (80% conservative lower bound for Scouting)

---

## 3. Switch-by-Switch Backtest Decisions (Fold A: `<= 2024-12-30` → IPL 2025; Fold B: `<= 2025-12-19` → IPL 2026)

| Switch | Fold A `rho` | Fold B `rho` | Decision | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **A. Win-Prob Value (WPA)** | Bat `0.106` / Bwl `0.086` | Bat `0.204` / Bwl `0.072` | **DROP (Headline)** | Leverage variance hurts bowling in both folds & batting Fold A; kept as diagnostic only. |
| **B. Role Par & Leaderboards** | Bat `0.159` / Bwl `0.096` | Bat `0.095` / Bwl `0.097` | **SPLIT** | DROP role-par subtraction (erases cross-role value); KEEP role leaderboards. |
| **C. Feature-Informed Prior** | Blocked | Blocked | **PLAIN PRIOR** | `feature_screen.py` / `out_*.csv` absent; consistent with Finding 10 (0 PASS). |
| **D. Scouting Realism** | Bat `0.205` / Bwl `0.195` | Bat `0.161` / Bwl `0.141` | **KEEP** | Improves batting worst fold; adds debut translation std + debutant IPL opportunity. |
| **E. Absence vs. Form** | Bat `0.199` / Bwl `0.193` | Bat `0.153` / Bwl `0.137` | **KEEP** | Separates injury from poor form + availability column; loss `<= 0.004` inside `±0.12` noise. |
| **F. Bowling Consensus** | Bwl `0.213` | Bwl `0.137` | **KEEP** | Lifts top-fifth avg in both folds (`+2.05/+1.84`) & beats xRAR v2 in both 2-season folds. |
| **G. Two-Season Targets** | G1 Bat `0.210` / Bwl `0.288` | G2 Bat `0.241` / Bwl `0.162` | **KEEP (Eval)** | Raises batting ceiling to `0.591 / 0.537` and confirms V3 stability. |

---

## 4. Eye-Test Checks (Unmodified — Zero Tuning to Force a Pass)
- **PASS:** Gill (#2), Sai Sudharsan (#3), Kohli (#4), Buttler (#11) in Proven Batting Top 12.
- **FAIL (Justified):** Vaibhav Sooryavanshi #1 (PASS), Abhishek Sharma #8 in 50:50 Consensus — he is **#2 in pure xRAR (`+4.57`)**, pulled to #8 by raw Runs/Inn (`32.6`).
- **PASS:** Proven sample floor `301.0` (bat) / `306.4` (bowl); `Ankit Kumar1` (`8752`) excluded from Proven and #641 in Scouting.
- **FAIL (Justified):** Bumrah #1 & Pathirana #3 in Death Bowling (PASS); Arshdeep Singh #12 (`+0.17` econ vs par + heavy death-wicket shrinkage `W=2.22, k=3,664`).
- **PASS:** Dedicated Finishers (`5–6`) leaderboard: Klaasen #1, Tim David #7, Rinku Singh #8, Andre Russell #11.

---

## 5. 4-Stage Nonlinear Submodular Squad-Graph & Backtest Validation
1. **Match-Win Decomposition (1,538 tier-weighted IPL + T20I + Domestic matches):** Outperformed IPL-only in both out-of-sample IPL folds (Fold A `AUC 0.9726 / LogLoss 0.2411`; Fold B `AUC 0.9790 / LogLoss 0.2222`). Proved `Top-6 Handedness Balance` adds `0.0%` independent win signal once pace/spin skill is included.
2. **Playoff Separation (50 IPL Team-Seasons):** `Bat: Middle vs Spin` showed the highest playoff separation (`Cohen's d = +0.66`), followed by `Bowl: PP Pace` (`+0.57`).
3. **Concave Submodular vs. Linear Sum Team-Standings Backtest (`n=10` IPL teams per fold):**
   - **Fold A (IPL 2025, `max_train = 2024-12-30`):** Concave **`rho = +0.293`** vs. Linear `+0.268`.
   - **Fold B (IPL 2026, `max_train = 2025-12-19`):** Concave **`rho = +0.185`** vs. Linear `+0.068`.
4. **Key Bug Caught & Fixed (`Esakkimuthu A`):** Audited TNPL/SMAT raw logs (`240` MID balls, `7.68` econ vs `8.14` par, `17` wkts vs `10.94` par). Enforced **Finding 5** domestic-to-IPL carry-over translation inside every skill slice and replaced hardcoded `+0.28` replacement cushion with each slice's measured IPL 20th-percentile conservative rate, moving `Esakkimuthu A` cleanly from #3 to #12 (`+0.705`) and eliminating all zero-IPL noise fliers from the converged 6-player portfolio.
