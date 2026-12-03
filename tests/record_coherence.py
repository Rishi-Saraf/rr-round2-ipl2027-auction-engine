"""Step 5 of the joined engine on the six dry-run squads: the plan search and the simulator must be one engine. Writes the results and the run times.

    .venv/Scripts/python -X utf8 tests/record_coherence.py

Writes s10_market_engine/out/coherence.csv and COHERENCE.md, and docs/dry_runs_new_engine.md. The runs stay in runs/, so they can be opened in the app.
The record of the Round 2 method (docs/dry_runs.md) is not touched."""
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_squad_mode as M  # noqa: E402
import market as MK  # noqa: E402
import market_engine as ME  # noqa: E402
from record_dry_runs import CASES, messy  # noqa: E402

OUT = ROOT / "s10_market_engine" / "out"
SHORT = ["1. Rivals off, no randomness", "2. Prices fixed at expected values", "3. First-bid gains against the team gain table", "4. No limit broken by any team", "Fast replay against full simulation"]


def more(X):
    """Test 5 and the count of breaches over every simulated auction of the run."""
    E, sol = X["engine"], X["sol"]
    pl, sc = sol["plans"]["A"]
    out = []
    n = sc["runs"]
    again = ME.Engine(X["S"], n_runs=n).score(pl)
    same = bool((again["gains"] == sc["gains"]).all() and (again["res"]["price"] == sc["res"]["price"]).all() and (again["res"]["owner"] == sc["res"]["owner"]).all())
    out.append(("5a. The same seed gives the same auctions", f"{n:,} auctions played again from the start; every sale, price and gain {'identical' if same else 'NOT identical'}", same))
    big = ME.Engine(X["S"], n_runs=2 * n, seed=MK.SEED + 1).score(pl)
    d, e = big["gain_mean"] - sc["gain_mean"], float(np.hypot(big["gain_se"], sc["gain_se"]))
    a, b = (z["players"][z["players"].kind == "Target"].set_index("pid").chance_simulated for z in (sc, big))
    worst = float((a - b).abs().max())
    lim = 4 * float(np.sqrt(0.25 / n + 0.25 / (2 * n)))
    out.append((f"5b. {n:,} and {2 * n:,} runs agree", f"mean gain {sc['gain_mean']:.3f} (error {sc['gain_se']:.3f}) and {big['gain_mean']:.3f} (error {big['gain_se']:.3f}) with other random numbers: {abs(d) / e:.1f} times the joint error; "
                f"largest difference in a chance of winning {worst:.1%}", bool(abs(d) <= 3 * e and worst <= lim)))
    bad, txt = 0, []
    for k, (p, z) in [*sol["plans"].items(), ("4,000 runs", (pl, big))]:
        x, t = E.breaches(z["res"])
        bad += x
        txt.append(z["res"]["owner"].shape[0])
    out.append(("4. No limit broken in any auction of the run", f"{bad} breaches of purse, squad size, overseas places, slots or the bid ladder by {len(E.teams)} teams in {sum(txt):,} auctions", bad == 0))
    return out


def main():
    rows, recs, steps = [], [], {}
    t0 = time.time()
    for name, folder in CASES:
        if folder is None:
            folder, _ = messy()
        rec = {}
        for mode in ("quick", "full"):
            run, X = M.execute(folder, mode, echo=False, engine=MK.BY_NEED)
            rec[mode] = json.load(open(run.dir / "status.json", encoding="utf8"))
            print(name, mode, rec[mode]["seconds"], rec[mode]["badge"], flush=True)
        co = X["sol"]["coherence"]
        for s, r in zip(SHORT, co.itertuples()):
            rows.append({"squad": name, "test": s, "result": r.result, "passed": bool(r.passed)})
        for t, r, p in more(X):
            rows.append({"squad": name, "test": t, "result": r, "passed": p})
        rows.append({"squad": name, "test": "6. Every check of the full run", "result": f"{rec['full']['badge']['pass']} passed, {rec['full']['badge']['warn']} to read, {rec['full']['badge']['fail']} failed", "passed": rec["full"]["badge"]["fail"] == 0 and rec["quick"]["badge"]["fail"] == 0})
        a, b = X["D"]["A"], rec["full"]["badge"]
        n = X["sol"]["info"]
        recs.append(f"| {name} | {rec['quick']['seconds']:.0f} s | {rec['full']['seconds']:.0f} s | {b['status']}: {b['pass']} passed, {b['warn']} to read, {b['fail']} failed | {M.R.join(a['players'])} | {a['expected_gain']:.2f} ({a['expected_gain_se']:.2f}) | {a['gain_p10']:.2f} | "
                    f"₹{a['expected_spend_cr']:.2f} crore of ₹{X['live'].squad.purse:.2f} crore | {a['hot_room_gain']:.2f} | {M.R.nth(a['rank_before'])} today; 1st in {a['first_after_auction']:.0%}, mean rank {a['mean_rank_after_auction']:.1f} | {n['repeats']} |")
        steps[name] = {s["name"]: s["seconds"] for s in rec["full"]["steps"]}
        print(f"   {sum(not r['passed'] for r in rows if r['squad'] == name)} tests failed", flush=True)
    shutil.rmtree(ROOT / "runs" / "_messy_settled", ignore_errors=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "coherence.csv", index=False)
    order = [x for x in T.test.drop_duplicates()]
    L = ["# Are the plan search and the simulator one engine? (Model)", "", f"Written by `tests/record_coherence.py`. {int(T.passed.sum())} of {len(T)} tests pass on the six dry-run squads.", "",
         "| Test | " + " | ".join(n for n, _ in CASES) + " |", "|---|" + "---|" * len(CASES)]
    for t in order:
        L.append(f"| {t} | " + " | ".join("PASS" if T[(T.test == t) & (T.squad == n)].passed.all() else "FAIL" for n, _ in CASES) + " |")
    L += ["", "What each test found, squad by squad:", ""]
    for n, _ in CASES:
        L += [f"## {n}", ""] + [f"- {r.test}: {r.result}." for r in T[T.squad == n].itertuples()] + [""]
    (OUT / "COHERENCE.md").write_text("\n".join(L), encoding="utf8")
    D = ["# Dry runs: each team bids by its own need and purse", "", "Written by `tests/record_coherence.py` from the files of the runs. The same squads on the Round 2 method are in `docs/dry_runs.md`.", "",
         "| Squad | Quick plans | Full run | Checks (full run) | Plan A (Model) | Average gain (simulation error) | Worst tenth | Average spend | Gain in a hot room | Rank | Rounds |", "|---|---|---|---|---|---|---|---|---|---|---|", *recs, "",
         "Quick plans use 800 simulated auctions and at most two rounds; a full run uses 2,000 auctions and at most five rounds. The messy squad stopped first on its two doubtful names, as it should, and ran once they were settled.", "",
         "## Time of each step in the full run (seconds)", "", "| Step | " + " | ".join(steps) + " |", "|---|" + "---|" * len(steps)]
    for s in next(iter(steps.values())):
        D.append(f"| {s} | " + " | ".join(f"{steps[n][s]:.1f}" for n in steps) + " |")
    D += ["", "The simulated auctions are played while the plans are chosen, so their time is in 'Search for the plans'.", ""]
    (ROOT / "docs" / "dry_runs_new_engine.md").write_text("\n".join(D), encoding="utf8")
    print(f"{int(T.passed.sum())} of {len(T)} tests pass; {time.time() - t0:.0f} s")
    print(T[~T.passed].to_string())


if __name__ == "__main__":
    main()
