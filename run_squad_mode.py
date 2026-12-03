"""Auction plan for any given squad.

    python run_squad_mode.py inputs/custom_squad/            full run: plans, 2,000 simulated auctions, workbook, deck
    python run_squad_mode.py inputs/custom_squad/ --quick    plans and checks only
    python run_squad_mode.py                                 Rajasthan Royals on the official auction list
    python run_squad_mode.py inputs/custom_squad/rr_default  Rajasthan Royals with the Round 2 pool and method
    python run_squad_mode.py <folder> --engine teams_bid_by_need     the plan search and the simulated auctions as one engine
    python run_squad_mode.py <folder> --engine round_2               the Round 2 method

The folder holds squad.csv and squad_config.json (copy the templates). Player ratings, roles, prices and the 2026 test are reused from
the Round 2 engine; only the steps that depend on the squad are run. Every run goes to its own folder in runs/ and nothing in the
Round 2 folders is changed. If a name is doubtful the run stops and lists the players it could be: write the right player_id in the file
(or 'none' if he has no data) and run again."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("RR_ROOT", str(ROOT))
for p in (ROOT / "lib", ROOT / "s5_prices" / "code", ROOT / "deck"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

import market as MK  # noqa: E402
import squad_cards as K  # noqa: E402
import squad_config as Q  # noqa: E402
import squad_report as R  # noqa: E402
from name_match import NameIndex  # noqa: E402
from squad_bench import World  # noqa: E402
from squad_live import LiveState  # noqa: E402
from squad_pool import auction_pool, organiser_scores  # noqa: E402

STEPS = [("squad", "Read the squad and match the names", "1_squad"), ("diagnosis", "Compare the squad with the ten IPL 2027 squads", "2_diagnosis"),
         ("values", "Value every available player for this squad", "3_values"), ("plans", "Search for the plans", "4_plans"),
         ("auction", "Simulate the auction", "5_auction"), ("report", "Check every figure and write the answer", "6_report"),
         ("workbook", "Build the workbook", "6_report"), ("deck", "Build the deck", "7_deck")]
QUICK = ["squad", "diagnosis", "values", "plans", "report"]
MODES = {"quick": QUICK, "export": QUICK + ["workbook", "deck"], "full": [s[0] for s in STEPS]}


class SquadProblem(Exception):
    """The squad file breaks a rule or has an unsettled name; the message lists what to change."""


class Run:
    def __init__(self, folder, mode="full", out_root=None, echo=True, label=None, run_dir=None, engine=None):
        self.folder, self.mode, self.echo = Path(folder), mode, echo
        if not (self.folder / "squad_config.json").exists():
            raise FileNotFoundError(f"{folder} has no squad_config.json. Copy squad_config_template.json and squad_input_template.csv to squad_config.json and squad.csv there, and fill them in.")
        cfg = json.load(open(self.folder / "squad_config.json", encoding="utf-8-sig"))
        if engine:
            cfg["auction_engine"] = engine
        name = re.sub(r"[^A-Za-z0-9]+", "-", str(label or cfg.get("team_label") or "squad")).strip("-")[:40]
        self.stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.dir = Path(run_dir) if run_dir else Path(out_root or ROOT / "runs") / f"{self.stamp}_{name}"
        for _, _, d in STEPS:
            (self.dir / d / "out").mkdir(parents=True, exist_ok=True)
        shutil.copytree(self.folder, self.dir / "input", dirs_exist_ok=True, ignore=shutil.ignore_patterns("rr_default", "rr_official", "*template*"))
        if engine:
            R.dump(cfg, self.dir / "input" / "squad_config.json")
        self.engine = MK.BY_NEED if cfg.get("auction_engine") == MK.BY_NEED and cfg.get("rival_room") != "price_model_only" else MK.ROUND_2
        want = MODES[mode] + (["auction"] if self.engine == MK.BY_NEED and "auction" not in MODES[mode] else [])  # the plans need the simulated auctions
        self.status = {"label": cfg.get("team_label") or name, "mode": mode, "engine": self.engine, "note": cfg.get("run_note") or "", "started": self.stamp, "state": "running", "badge": None, "problems": [],
                       "steps": [{"id": a, "name": b, "state": "waiting" if a in want else "not in this run", "seconds": None} for a, b, _ in STEPS]}
        self.save()

    def out(self, step):
        return self.dir / next(d for a, _, d in STEPS if a == step) / "out"

    def save(self):
        tmp = self.dir / "status.tmp"
        R.dump(self.status, tmp)
        for _ in range(20):  # the app may be reading the file at this moment
            try:
                os.replace(tmp, self.dir / "status.json")
                return
            except PermissionError:
                time.sleep(0.05)

    def log(self, msg):
        with open(self.dir / "run.log", "a", encoding="utf8") as f:
            f.write(f"{dt.datetime.now():%H:%M:%S}  {msg}\n")
        if self.echo:
            print(msg, flush=True)

    def step(self, sid, fn):
        st = next(x for x in self.status["steps"] if x["id"] == sid)
        if st["state"] == "not in this run":
            return None
        st["state"], t = "running", time.time()
        self.save()
        self.log(f"{st['name']} ...")
        try:
            r = fn()
        except Exception as e:
            st["state"], st["seconds"] = "failed", round(time.time() - t, 1)
            self.status["state"] = "stopped" if isinstance(e, SquadProblem) else "failed"
            self.status["problems"] = str(e).split("\n")
            self.save()
            self.log(f"STOPPED: {e}" if isinstance(e, SquadProblem) else traceback.format_exc())
            raise
        st["state"], st["seconds"] = "done", round(time.time() - t, 1)
        self.save()
        self.log(f"   done in {st['seconds']:.1f} s")
        return r


def warm_up():
    """Load what does not depend on the squad (shared by the app between runs)."""
    return World(ROOT), NameIndex(ROOT)


def execute(folder, mode="full", out_root=None, echo=True, world=None, index=None, n_runs=MK.N_RUNS, label=None, run_dir=None, engine=None):
    t0 = time.time()
    run = Run(folder, mode, out_root, echo, label, run_dir, engine)
    X = {}

    def squad_step():
        X["index"] = index or NameIndex(ROOT)
        X["world"] = world or World(ROOT)
        src = run.dir / "input"
        f = next((src / n for n in ("squad.csv", "squad.xlsx") if (src / n).exists()), None)
        if f is None:
            raise SquadProblem(f"{folder} has no squad.csv. Copy squad_input_template.csv to squad.csv and fill it in.")
        cfg = json.load(open(src / "squad_config.json", encoding="utf-8-sig"))
        tab = Q.read_squad_file(f)
        s = Q.build(tab, cfg, X["index"], src)
        o = run.out("squad")
        s.players.drop(columns="candidates").to_csv(o / "squad_matched.csv", index=False)
        un = [{"player_name": r.player_name, "reason": r.note, **c} for r in s.unresolved.itertuples() for c in (r.candidates or [{}])]
        pd.DataFrame(un).to_csv(o / "unresolved.csv", index=False)
        R.dump({"label": s.label, "purse_cr": s.purse, "open_slots": s.slots, "overseas_slots": s.os_slots, "minimum_buys": s.min_buys, "held": s.held, "overseas_held": s.overseas_held,
                "problems": s.problems, "warnings": s.warnings, "notes": s.notes, "status_counts": s.players.status.value_counts().to_dict() if len(s.players) else {}}, o / "squad_facts.json")
        for x in s.notes:
            run.log("   note: " + x)
        for x in s.warnings:
            run.log("   look at: " + x)
        if s.problems:
            for r in s.unresolved.itertuples():
                for c in r.candidates or []:
                    run.log(f"   {r.player_name}: could be player_id {c['player_id']} = {c['name']}, {c['role']}, age {c['age']}, {c['teams'] or 'no team'} ({c['matches']} matches)")
            raise SquadProblem("\n".join(s.problems))
        X["pool"] = auction_pool(X["world"], s, X["index"], o, run.log)
        X["live"] = LiveState(X["world"], tab, cfg, X["index"], lots=cfg.get("lots") or (), folder=src)
        X["tab"], X["cfg"] = tab, cfg

    def diag_step():
        d = X["diag"] = R.diagnosis(X["live"].ctx)
        o = run.out("diagnosis")
        d["weak"].to_csv(o / "departments.csv", index=False)
        d["teams"].to_csv(o / "team_scores.csv", index=False)
        d["heat"].to_csv(o / "department_heatmap.csv", index=False)
        d["squad"].to_csv(o / "squad_ratings.csv", index=False)
        X["live"].ctx.room.reset_index().to_csv(o / "rival_room.csv", index=False)
        R.dump(d["facts"], o / "facts.json")
        for w in d["facts"]["words"]:
            run.log("   " + w)

    def value_step():
        L = X["live"]
        if L.full:
            raise SquadProblem("There is no open slot, so there is nothing to plan.")
        S = L.search()
        X["org_scores"], X["org"], X["org_table"] = organiser_scores(L.squad, X["index"], L.A)
        if X["org"]["given"]:
            S = L.search(organiser=X["org_scores"])
        X["S"] = S
        o = run.out("values")
        A = L.A.copy()
        A["gain_alone"] = [S.singles()[p] for p in A.pid]
        A["value_main_plus_second_discipline"] = [S.val_sum[p] for p in A.pid]
        A.to_csv(o / "pool_values.csv", index=False)
        S.team_gains().reset_index().to_csv(o / "team_gains.csv", index=False)
        X["org_table"].to_csv(o / "organiser_comparison.csv", index=False)
        R.dump({"need_rule": [{"label": n["label"], "minimum": n["min"], "players": sorted(S.name[p] for p in n["members"]) if len(n["members"]) <= 15 else f"{len(n['members'])} pool players"} for n in S.rule["needs"]],
                "max_batters": S.rule["max_batters"], "max_per_role": S.rule["max_per_role"], "rule_source": S.rule["source"], "notes": S.rule["notes"], "players_in_pool": len(S.ids),
                "points_per_crore": S.rate, "calibration": L.A.attrs["calibration"], "hammer_cap_cr": L.ctx.hammer_cap(), "pool": X["pool"], "organisers": {k: v for k, v in X["org"].items()}}, o / "values.json")
        run.log("   rule for weak departments: " + ("; ".join(f"{n['label']} (at least {n['min']})" for n in S.rule["needs"]) or "none"))

    def plan_step():
        S, L = X["S"], X["live"]
        P, T, D = {}, {}, {}
        over = {S.name[p]: p for p in S.ids}
        B, vb, proved = S.best_value()
        if B is None:
            raise SquadProblem("No plan fits the purse, the slots and the compulsory buys. Check the figures given, or remove a locked player.")
        _, vs, _ = S.best_value("val_sum")
        C, ci = S.plan_c(vb, vs)
        A, ai = S.plan_a(starts=[B] + ([C] if C else []))
        g, go = S.greedy()
        if g is not None and go > ai["objective"] + 1e-7:
            A, ai["objective"] = g, go
        Dm, di = S.dream()
        new = L.squad.engine == MK.BY_NEED
        walk_set = {over[k]: float(v) for k, v in (L.what_if.get("walk_away_override_cr") or {}).items() if k in over}
        if new:
            from market_engine import Engine
            quick = mode == "quick"
            E = X["engine"] = Engine(S, n_runs=min(n_runs, 800) if quick else n_runs)
            X["sol"] = E.solve({"A": A, "B": B, "C": C}, S.top_plans(starts=[x for x in (A, B, C) if x], n=3 if quick else 6, quick=quick), quick=quick, fixed=walk_set, log=run.log)
            A = X["sol"]["plans"]["A"][0].pids
        for k, plan, rule, by, extra in [("A", A, "anchor", "gain", {"objective": ai["objective"], "search_seconds": ai.get("seconds")}), ("B", B, "value", "value", {"proved_best": proved}),
                                         ("C", C, "value", "value", ci), ("D", Dm, "anchor", "gain", {"method_a": di["method_a"], "method_b": di["method_b"]})]:
            if plan is None:
                continue
            if new and k != "D":
                pl, sc = X["sol"]["plans"][k]
                P[k], T[k] = plan, E.table(pl, sc, walk_set)
                extra = {**extra, **E.summary_fields(k, X["sol"])}
            else:
                walk = S.walk_aways(plan, rule) if k != "D" else {p: (S.price[p], "No purse limit: the expected price is shown") for p in plan}
                walk.update({p: (walk_set[p], "Set by the user") for p in plan if p in walk_set})
                P[k], T[k] = plan, S.table(plan, rule, by, walk)
            D[k] = S.summary(plan, T[k], k, R.TITLE[k], extra)
            D[k]["value_share_main"], D[k]["value_share_sum"] = S.value(plan) / vb, sum(S.val_sum[p] for p in plan) / vs
            run.log(f"   {R.TITLE[k]}: {R.join(D[k]['players'])}; {R.cr(D[k]['cost_cr'])}; gain {D[k]['gain']:.2f}; {R.nth(D[k]['rank_before'])} to {R.nth(D[k]['rank_after'])} of {D[k]['teams_ranked']}")
        o = run.out("plans")
        for k in P:
            T[k].to_csv(o / f"plan_{k}.csv", index=False)
            R.dump(D[k], o / f"plan_{k}.json")
        X["dept"] = R.department_ranks(L.ctx, P)
        X["dept"].to_csv(o / "department_ranks.csv", index=False)
        pd.DataFrame([{k: (", ".join(v) if isinstance(v, list) and k == "players" else v) for k, v in d.items() if k not in ("pids", "needs_met")} for d in D.values()]).to_csv(o / "plans_overview.csv", index=False)
        K.pool_players(S).to_csv(o / "pool_players.csv", index=False)
        star = T["A"].pid.iloc[0]
        R.dump({"score_example": K.score_example(S, P["A"]), "price_example": K.price_example(S, int(star)), "method": K.method_facts(S, X["pool"])}, o / "slide_facts.json")
        X["small"] = S.small_case_check()
        R.dump({"small_case": X["small"], "dream": di, "greedy_objective": go, "best_value_main": vb, "best_value_sum": vs}, o / "search_checks.json")
        X.update(P=P, T=T, D=D, dream_chk=di, greedy=go)

    def sim_step():
        if X["live"].squad.engine == MK.BY_NEED:
            return need_step()
        from squad_sim import simulate
        tables = {k: X["T"][k] for k in "ABC" if k in X["T"]}
        summ, pb, top, chk, D = simulate(X["S"], tables, n_runs=n_runs)
        o = run.out("auction")
        for f, d in (("summary", summ), ("chance_of_winning", pb), ("common_squads", top), ("runs", D)):
            d.to_csv(o / f"{f}.csv", index=False)
        R.dump(chk, o / "checks.json")
        X["sim"] = (summ, pb, top, chk)
        for r in summ.itertuples():
            run.log(f"   {R.TITLE.get(r.plan, r.plan)}: mean gain {r.gain_mean:.2f}, {r.buys_mean:.1f} buys, {R.cr(r.spend_mean_cr)} spent on average")

    def need_step():
        """The auctions were played while the plans were chosen; their tables are written here."""
        E, sol, o = X["engine"], X["sol"], run.out("auction")
        summ, pb, top, chk = X["sim"] = E.files(sol)
        for f, d in (("summary", summ), ("chance_of_winning", pb), ("common_squads", top), ("rounds", pd.DataFrame(sol["info"]["history"])), ("plans_played", E.played(sol)), ("coherence", sol["coherence"])):
            d.to_csv(o / f"{f}.csv", index=False)
        pd.DataFrame([{"plan": k, **{a: b for a, b in v.items() if a != "rivals"}, **{f"score_{t}": x for t, x in v["rivals"].items()}} for k, v in sol["after"].items()]).to_csv(o / "after_the_auction.csv", index=False)
        R.dump(chk, o / "checks.json")
        a = X["D"]["A"]
        run.log(f"   plan chosen after {chk['repeats']} rounds; expected gain {a['expected_gain']:.2f} (simulation error {a['expected_gain_se']:.2f}), {R.cr(a['expected_spend_cr'])} spent on average; "
                f"1st after the auction in {a['first_after_auction']:.0%} of auctions; coherence tests {'all pass' if chk['coherent'] else 'FAIL'}")

    def report_step():
        C = X["C"] = R.run_checks(X["live"], X["S"], X["P"], X["T"], X["D"], X["dream_chk"], X["small"], X["greedy"], X["pool"], X["org"], X.get("sim"), X.get("sol"))
        write_report()
        b = C.badge()
        run.log(f"   checks: {b['status']} ({b['pass']} passed, {b['warn']} to read, {b['fail']} failed)")

    def write_report():
        C, o = X["C"], run.out("report")
        b = run.status["badge"] = C.badge()
        nm = R.label_of(X["live"].squad)
        pd.DataFrame(C.rows).to_csv(o / "validation.csv", index=False)
        (o / "VALIDATION.md").write_text(R.validation_md(C, nm, run.stamp), encoding="utf8")
        (o / "ANSWER.md").write_text(R.answer_md(X["live"], X["S"], X["T"], X["D"], X["diag"], b, X.get("sim"), X["org"]), encoding="utf8")

    def book_step():
        o = run.out("workbook")
        f = o / f"{re.sub(r'[^A-Za-z0-9 ]+', '', R.label_of(X['live'].squad)).strip()} IPL 2027 auction plan.xlsx"
        ex = R.workbook(f, X["live"], X["S"], X["T"], X["D"], X["diag"], X["dept"], X["C"], X.get("sim"), X["org"], X["org_table"], X["live"].A)
        ok, msg = R.recalc_workbook(f, ex)
        X["C"].add("Workbook", "Formula totals against the engine's figures", msg, bool(ok), warn=ok is None)
        write_report()
        run.log("   " + msg)

    def deck_step():
        try:
            from build_deck import build
        except ImportError:
            run.log("   the deck builder is not installed yet")
            return
        info = build(run.dir, log=run.log)
        for c in info["checks"]:
            X["C"].add("Deck", c["check"], c["result"], c["ok"], warn=c.get("warn", False))
        write_report()

    run.step("squad", squad_step)
    run.step("diagnosis", diag_step)
    run.step("values", value_step)
    run.step("plans", plan_step)
    run.step("auction", sim_step)
    run.step("report", report_step)
    run.step("workbook", book_step)
    run.step("deck", deck_step)
    run.status["state"], run.status["seconds"] = "done", round(time.time() - t0, 1)
    run.save()
    run.log(f"Finished in {run.status['seconds']:.0f} s. Answer: {run.out('report') / 'ANSWER.md'}")
    return run, X


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", nargs="?", default=str(Q.RR_OFFICIAL))
    a.add_argument("--quick", action="store_true", help="plans and checks only (no simulation, workbook or deck)")
    a.add_argument("--export", action="store_true", help="plans, checks, workbook and deck, without the simulation")
    a.add_argument("--run-dir", help="exact folder for this run (used by the app)")
    a.add_argument("--runs", type=int, default=MK.N_RUNS, help="number of simulated auctions")
    a.add_argument("--out", help="folder for the run (default: runs/)")
    a.add_argument("--engine", choices=list(MK.ENGINE_NAMES), help="how the auction is simulated (default: as written in squad_config.json)")
    z = a.parse_args()
    try:
        run, _ = execute(z.folder, "quick" if z.quick else "export" if z.export else "full", z.out, n_runs=z.runs, run_dir=z.run_dir, engine=z.engine)
    except SquadProblem:
        sys.exit(2)
    except FileNotFoundError as e:
        sys.exit(str(e))
    sys.exit(1 if run.status["badge"]["status"] == "FAIL" else 0)


if __name__ == "__main__":
    main()
