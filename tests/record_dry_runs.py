"""Run the six dry runs on the fast and the full path and write the record to docs/dry_runs.md.

    .venv/Scripts/python -X utf8 tests/record_dry_runs.py

The runs stay in runs/, so they can be opened in the app. Every figure in the table is read from the files of the runs."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_squad_mode as M  # noqa: E402

SQ = ROOT / "tests" / "squads"
CASES = [("RR's own squad", M.Q.RR_DEFAULT), ("GT (smallest purse)", SQ / "gt"), ("PBKS (weakest squad)", SQ / "pbks"), ("DC (nine slots, four overseas)", SQ / "dc"),
         ("Made-up squad (14 players, 11 slots, 4 compulsory)", SQ / "made_up"), ("Messy squad, names settled", None)]
LOG = ROOT / "docs" / "dry_run_faults.md"


def messy():
    """The messy file must stop first; then the two doubtful names are settled, as a user would do in the app."""
    try:
        M.execute(SQ / "messy", "quick", echo=False)
        raise SystemExit("The messy squad should have stopped.")
    except M.SquadProblem as e:
        stopped = str(e).split("\n")
    for d in sorted((ROOT / "runs").glob("20*Messy*")):  # the stopped run is recorded in the table, not kept
        if json.load(open(d / "status.json", encoding="utf8"))["state"] == "stopped":
            shutil.rmtree(d)
    fix = ROOT / "runs" / "_messy_settled"
    shutil.rmtree(fix, ignore_errors=True)
    shutil.copytree(SQ / "messy", fix)
    t = M.pd.read_csv(fix / "squad.csv", dtype=str)
    t.loc[t.player_name == "Virat Kholi", "player_id"] = "47"
    t.loc[t.player_name == "Mukesh Kumar", "player_id"] = "5041"
    t.to_csv(fix / "squad.csv", index=False)
    return fix, stopped


def main():
    rows, steps, stopped = [], {}, []
    for name, folder in CASES:
        if folder is None:
            folder, stopped = messy()
        rec = {}
        for mode in ("quick", "full"):
            run, X = M.execute(folder, mode, echo=False)
            rec[mode] = json.load(open(run.dir / "status.json", encoding="utf8"))
            print(name, mode, rec[mode]["seconds"], rec[mode]["badge"], flush=True)
        o = {k: json.load(open(run.dir / f"4_plans/out/plan_{k}.json", encoding="utf8")) for k in "ABCD" if (run.dir / f"4_plans/out/plan_{k}.json").exists()}
        a, b = o["A"], rec["full"]["badge"]
        rows.append(f"| {name} | {rec['quick']['seconds']:.0f} s | {rec['full']['seconds']:.0f} s | {b['status']}: {b['pass']} passed, {b['warn']} to read, {b['fail']} failed | {a['buys']} buys, ₹{a['cost_cr']:.2f} crore, gain {a['gain']:.2f}, "
                    f"{M.R.nth(a['rank_before'])} to {M.R.nth(a['rank_after'])} of {a['teams_ranked']} | {o['B']['gain']:.2f} | {o['C']['gain']:.2f} | {o['D']['gain']:.2f} at ₹{o['D']['cost_cr']:.2f} crore |")
        steps[name] = {s["name"]: s["seconds"] for s in rec["full"]["steps"]}
    shutil.rmtree(ROOT / "runs" / "_messy_settled", ignore_errors=True)
    L = ["# Dry runs of squad mode", "", "Written by `tests/record_dry_runs.py` from the files of the runs. The same cases run as automated tests in `tests/`.", "",
         "| Squad | Quick plans | Full run | Checks (full run) | Plan A (Model) | Gain, Plan B | Gain, Plan C | Dream |", "|---|---|---|---|---|---|---|---|", *rows, "",
         "WARN means nothing failed, but some points need reading: a registration that is not confirmed, a player with no IPL match in the data, or a squad player scored at replacement level.", "",
         "The messy squad stopped first, as it should:", "", *[f"- {s}" for s in stopped], "", "Its other two unknown names were scored at replacement level (Assumption), and 'K.L. Rahul' was matched by his initials.", "",
         "## Time of each step in the full run (seconds)", "", "| Step | " + " | ".join(steps) + " |", "|---|" + "---|" * len(steps)]
    for s in next(iter(steps.values())):
        L.append(f"| {s} | " + " | ".join(f"{steps[n][s]:.1f}" for n in steps) + " |")
    L += ["", LOG.read_text(encoding="utf8") if LOG.exists() else ""]
    (ROOT / "docs" / "dry_runs.md").write_text("\n".join(L).rstrip() + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
