# Rajasthan Royals: IPL 2027 auction engine

This is the code behind our SupeRR Selector Season 2, Round 2 entry. It answers one question: if we were in Rajasthan Royals' recruitment team, whom would we sign at the IPL 2027 auction, and why?

The pipeline goes from the organisers' ball-by-ball data to six recommended buys, with walk-away prices, alternatives and a check against the other nine teams. Every figure in the submitted deck and workbook is produced by this code. A fresh run reproduces all 131 headline figures exactly.

## This branch: squad mode and the joined engine

The `main` branch is the Round 2 entry. This branch keeps its method and figures (one line of `run_pipeline.py` now sets UTF-8, for Windows) and adds a second way to use the same player ratings and prices:

- **Any squad.** Give a squad, a purse and the open slots, and get the plans, walk-away prices and back-ups for it.
- **One engine.** The plan search and the auction simulator work together. Nine named rivals bid with their own squads, purses, slots and overseas places, and these change after every sale.
- **The official auction list of 3 December 2026**, with its sets and reserve prices.
- **Walk-away prices that fit the purse together.** Money saved on one player moves to the next.
- **A local app**, with a page for auction day.

| Folder or file | What it does |
|---|---|
| `run_squad_mode.py` | One command for a full run on a squad folder (`inputs/custom_squad/`) |
| `app/`, `start_app.bat` | The local app (Streamlit) |
| `lib/market.py`, `market_sim.py`, `market_engine.py` | The shared rules, the simulated auction and the joined engine |
| `lib/squad_*.py` | Squad rules, ten-team comparison, values, plan search, live auction, reports |
| `s10_market_engine/` | The rivals' bidding set on the 2024 auction and tested on the 2026 auction |
| `s11_official_list/` | Reads the official list, matches the players and prices them |
| `tests/`, `RUNBOOK.md` | 90 tests, and how to use the app on the day |

**To run it** (Windows, Python 3.11 or later), after the Round 2 pipeline below has been run once:

```
pip install -r requirements_squad_mode.txt
python -X utf8 s10_market_engine/code/m1_past_squads.py      then m2, m3 and m4
python -X utf8 s11_official_list/code/o1_read_list.py        then o2 and o3
python -X utf8 run_squad_mode.py                             Rajasthan Royals on the official list
start_app.bat                                                the app
```

The official list is not published here. Save the IPL's PDF as `inputs/auctions/official_2027/TATA_IPL_2027_Auction_List_3rd_December.pdf` before `o1_read_list.py`.

**Not in this branch:** the organisers' data pack, generated results, player photos and the PDF. The rivals are the nine real IPL 2027 teams; ten given squads are the next step.

## The answer of the Round 2 entry (Model)

| Item | Result |
|---|---|
| Plan A (need-first) | Matheesha Pathirana, Tejasvi Singh, Nehal Wadhera, Vansh Bedi, Joshua Little, Jaydev Unadkat |
| Expected cost | ₹26.20 crore against a purse of ₹27.05 crore |
| Squad strength rank | 4th of 10 now, 1st of 10 after Plan A (both rating sets) |
| Back-up options | Plan B (registration-confirmed players only) and Plan C (value-first), each ranked 3rd of 10 after the buys |

The full results are in `submitted_results/`: the workbook, the maths guide (every formula with a worked example), the plan files and the validation reports.

## Reproduce the results

You need Python 3.13. Node.js is optional; it only builds the maths guide as a Word file.

1. **Add the data pack.** The organisers' data pack is not published here (see `inputs/data_pack/README.md`). Copy its seven CSV files into `inputs/data_pack/`, then confirm they are the same files:

   ```
   python3 check_data_pack.py
   ```

2. **Install the exact library versions used for the entry:**

   ```
   python3 -m venv .venv
   source .venv/bin/activate        # on Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   npm install                      # optional: Word maths guide
   ```

3. **Run the whole pipeline:**

   ```
   python3 run_pipeline.py
   ```

   A full run took 1,883 seconds (about 31 minutes) in our test on a clean copy. `python3 run_pipeline.py --list` shows all 80 steps. `--from S7.01` restarts from a step, and `--only S6.03` runs one step. Each step's log is written to `run_logs/`.

4. **Check the results against the submitted figures:**

   ```
   python3 verify_against_reference.py
   ```

   It prints a PASS / FAIL line for each of the 131 headline figures in `reference/key_figures.json`.

**Docker.** As an alternative to steps 2 to 4, run the pipeline in Docker with the same versions:

```
docker build -t rr-auction-engine .
docker run --rm -v "$PWD/inputs/data_pack:/app/inputs/data_pack" -v "$PWD/docker_submission:/app/submission" rr-auction-engine
```

**Optional workbook recalculation.** Two steps store the workbook's formula results and cross-check the feature sheets (S9.03 and S9.04). They need LibreOffice and a recalculation script named in the `RR_RECALC` environment variable. Without it they are skipped. Excel recalculates the workbook when it opens, and the 131 figures do not depend on these steps.

**Random numbers.** Every random step uses a fixed seed, so a run with the pinned versions repeats exactly. Other library versions can change the order of random draws. That moves some simulated chances slightly, while the plans and prices stay the same. Use `requirements.txt` or Docker for an exact match.

## How the pipeline works

Each stage reads only `inputs/`, `data/` and the output folders of earlier stages. It writes only to its own `out/` folder, and ends with a `VALIDATION.md` that checks its key figures a second way.

| Folder | Stage | What it does |
|---|---|---|
| `s0_setup` | Auction pool | Builds the list of players who can be bought (436 screened, 352 active), net of players out of IPL 2027 |
| `s1_features` | Player statistics | 60+ batting and bowling measures per player, by phase, with small-sample caution |
| `s2_roles` | Playing roles | Finds roles from playing style (principal components and a Gaussian mixture, with bootstrap stability) and each player's nearest look-alikes |
| `s3_skills` | Department ratings | Rates each player in nine phase jobs (runs per match), adjusted for the level of cricket and for recency |
| `s4_squad_audit` | Squad audit | Scores RR's best 12 against all ten squads, by department, with an allowance for matches a player may miss |
| `s5_prices` | Price model | Expected auction price on the IPL bid ladder, learnt from past auctions |
| `s6_auction_sim` | Rival demand and auction simulation | What each team would gain from each player, the auction market reading, and 2,000 simulated auctions per plan |
| `s7_optimiser` | Squad-building search | The best buys inside the purse, slots and overseas limit, with walk-away prices and alternatives |
| `s8_backtest` | Test on the 2026 auction | Reruns the method using only data from before that auction and compares it with what happened |
| `s9_outputs` | Outputs | Workbook, feature sheets, maths guide, deck tables and checks |

**Shared code.** `lib/` holds code used by many stages: paths, IPL rules, the bid ladder, and the fast squad-strength scorer.

**Earlier engine.** `upstream/` holds our earlier (checkpoint) engine. The pipeline reuses its squad scorer and some of its data.

**Squad strength score.** The squad strength score (0 to 100) measures how well a squad's best 12 cover the nine departments:

- powerplay batting;
- middle-overs batting against pace;
- middle-overs batting against spin;
- death-overs batting;
- powerplay pace bowling;
- middle-overs pace bowling;
- middle-overs spin bowling;
- death-overs bowling;
- wicket-keeping depth.

Each department adds less as it fills up. Every player is weighted by the chance that he is available. The maths guide in `submitted_results/` explains each formula with a worked example.

## Names used in the code

| In the code | Meaning |
|---|---|
| FINAL8 | Plan A (need-first) |
| FINAL7B | Plan B (registration-confirmed players only) |
| FINAL7 | Plan C (value-first fallback) |
| DREAM6 | Best six with no purse limit |
| X4 / X1 | Quality measured in a player's main discipline (used) / as batting plus bowling (tested) |
| X2, X3 | Sensitivity tests for thin samples |
| v5 / v4.2 | Current department ratings / earlier (checkpoint) ratings. Results are shown on both |
| RAR | Runs above a replacement player per match |
| Best-12 | The squad strength score |

## Data

| Source | Where | Notes |
|---|---|---|
| Organisers' data pack | `inputs/data_pack/` (add it yourself) | Ball-by-ball, matches, players, teams and squads, from 22.01.2022 to 26.11.2026 |
| Past auction prices and team purses | `inputs/auctions/`, `data/external/` | Compiled from public sources. Each file's source and date are listed in `data/external/README.md` |
| Players out of IPL 2027 | `data/external/ipl_2027_withdrawn.csv` | Only players confirmed by two sources are excluded |
| Earlier rating model | `inputs/engine/engine_state.pkl` | Saved state of our checkpoint model, read as an input |

## Rules the code follows

1. Counts are summed first and then divided. Rates are never averaged.
2. Each rate is shrunk towards its group average, more strongly when the sample is small. A rate below 120 balls (batting) or 120 legal balls (bowling) is treated as indicative.
3. Backtests use only data from before the auction they test.
4. Every headline figure is checked by a second method in the stage's `VALIDATION.md`.

`docs/build_rules.md` sets out the full rules.

## Known limits of the Round 2 entry

1. In the auction simulation, the highest rival bid for each player is drawn from the price model. The nine named teams do not each bid by their own need and purse. Rival need enters through the price model and the table of what each team gains from each player.
2. The official auction list was not out when the entry was made, so lot order within a price set is random (Assumption).
3. Player availability (fitness, registration) comes from public sources at the time of the entry. Check it against the official list.
