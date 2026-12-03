# Runbook: the day the squad arrives

Start the app: double-click `start_app.bat`. It opens in the browser and needs no internet.

## Settle these from the brief first

| Question | Why it matters | Where it goes |
|---|---|---|
| Is the stated money the purse left or the salary cap? | It changes every plan. | Squad page: "Purse left" or "Salary cap". If both and the salaries are given, the app checks that they agree. |
| How many slots and overseas slots are open? | They limit the buys. | "Open slots", "Overseas slots left". Empty means the maximum less the players held. |
| Is there a minimum squad size? | It makes some buys compulsory. | "Minimum squad" (18 unless told otherwise). |
| Is the pool the official IPL 2027 list? | Players outside it have no price yet. | "Auction list" on the Squad page: the official list of 3 December 2026 is the default. If they use another pool, upload it. New players are priced in about a minute. |
| Are the other teams given? | It decides who bids against us. | "Rival room". The default is the nine other real IPL 2027 teams. |
| What do their "scores" mean? | A higher score must mean a better player. | Upload the scores. Weight 0 only compares them with ours. |
| Is there a home venue? | It changes the pitch mix. | "Home venue or home pitch". If not stated, the league average is used. |
| Do we want the new engine or the Round 2 method? | In the new engine each team bids by its own need and purse, and the plan is chosen on simulated auctions. | Run page: "How the auction is simulated". New squads start on the new engine. |
| What output format and time limit apply? | They decide when to stop improving. | Export page: Excel, PowerPoint, PDF. |

## The steps

1. **Enter the squad** (Squad page). Upload the file, or type the names. Copy every figure from the brief, then read the "Check" line back against it.
2. **Clear the doubtful names.** Choose the right player for each "Unresolved" name. Read each "Check" name. Mark a player as having no data only if he is not in the list.
3. **Run "Quick plans"** (Run page). If the plans look sensible, run **"Full run"**. It gives 2,000 simulated auctions, the workbook and the deck. Times in the dry runs: with each team bidding by its own need, 32 to 128 seconds for the quick plans and 81 to 269 seconds for a full run (more open slots take longer); with the Round 2 method, 8 to 37 and 31 to 60 seconds.
4. **Read the badge and the report** (Export page). FAIL: do not use the run. WARN: read each point and decide.
5. **Review the plan as a cricket person** (Squad diagnosis, Plans and Player explorer):
   - Do the buys fill the real gaps, and do both rating sets agree on them?
   - Overseas: do the best 12 and the bench balance, with at most four playing?
   - Is there a second keeper? Who is the Impact Player?
   - Is there a left-hander in the top order?
   - Is any pick a man with no IPL match or a thin record? Would a scout agree?
   - Is one player carrying the plan? Are his back-ups good enough?
   - To change something, use "What if" on the Plans page: lock a player in, rule him out, or change a price.
6. **Export and submit** (Export page). Add player photos if you have them and build the deck again. Open the deck and the PDF once before you send them.

## If something goes wrong

| What you see | What to do |
|---|---|
| The run stops with a list of points | The squad breaks a rule. Change it on the Squad page and run again. |
| The page shows only grey bars for more than 10 seconds | Open `http://127.0.0.1:8501` instead of `http://localhost:8501`. If that works, the cookies of other local projects were in the way. |
| Players disappear from the Squad page | Keep the app open in one browser tab only. Each tab saves its own copy of the squad. |
| The app does not open | In this folder, run `.venv\Scripts\python -X utf8 app/start.py` and read the message. |
| No PDF | PowerPoint was busy. Close its dialog boxes and build the deck again, or save the deck as PDF yourself. |
| You need the plans without the app | `.venv\Scripts\python -X utf8 run_squad_mode.py inputs/custom_squad/ --quick`, with `squad.csv` and `squad_config.json` in that folder. The answer is in `runs/`, in `6_report/out/ANSWER.md`. |

**How to read a walk-away price.** The walk-away prices of all targets fit the purse together. If a player costs less than his walk-away price, or is lost, the money saved moves to the next target. "With saved money, up to" is the most a player is worth to us. Use it only with money already saved, and always keep the walk-away prices of the targets still to come. The Auction day page works this out after each lot.

Live auction: open the run, go to **Auction day**, and record each lot. The plan is worked out again from the present state of every team: in about 10 to 20 seconds when each team bids by its own need (the purse, the slots and the form are ready at once), and in two to four seconds with the Round 2 method. If several lots pass quickly, turn on "Enter several lots first" and turn it off after the last one. Lots are saved with the run.
