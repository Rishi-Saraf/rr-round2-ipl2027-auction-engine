"""Dry runs 2 to 4: three real squads, a made-up squad with compulsory buys, and a messy file. Every run must pass its own report."""
import itertools
import json
import re
import shutil

import numpy as np
import pandas as pd
import pytest

import rr_common as rc
import run_squad_mode as M
import squad_live as LV

SQ = rc.V5 / "tests" / "squads"
WORLD, INDEX = M.warm_up()


def go(folder, tmp, mode="full", n=200):
    return M.execute(folder, mode, tmp, echo=False, world=M.World(rc.V5), index=INDEX, n_runs=n)


def check_run(run, X):
    v = pd.read_csv(run.out("report") / "validation.csv")
    assert not (v.status == "FAIL").any(), v[v.status == "FAIL"].to_string()
    s = X["live"].squad
    for k in "ABC":
        T = pd.read_csv(run.out("plans") / f"plan_{k}.csv")
        assert s.min_buys <= len(T) <= s.slots and T.overseas.sum() <= s.os_slots and round(T.expected_price_cr.sum(), 2) <= s.purse
        assert s.held + len(T) >= 18 and not set(T.pid) & set(s.pids) and T.pid.is_unique
        assert (T.walk_away_cr >= T.expected_price_cr - 1e-9).all()
        assert (T.alt_1.notna() & T.alt_2.notna()).mean() >= 0.6
    a, b, c, d = (X["D"][k] for k in "ABCD")
    assert a["gain"] >= max(b["gain"], c["gain"]) - 1e-3 and b["value_points"] >= max(a["value_points"], c["value_points"]) - 1e-3
    assert d["gain"] >= a["gain"] - 2e-3
    for f in ("ANSWER.md", "VALIDATION.md"):
        t = (run.out("report") / f).read_text(encoding="utf8")
        found = re.findall(r"PACE-[A-E]|BAT-[A-E]|SPIN-[A-E]|X[14]|FINAL\d|v4\.2|v5|lens_\w+|nan|None", t)
        assert not found, found  # no internal code and no empty figure reaches a reader
    assert json.load(open(run.dir / "status.json", encoding="utf8"))["state"] == "done"


@pytest.mark.parametrize("team", ["gt", "pbks", "dc"])
def test_real_squads(team, tmp_path):
    run, X = go(SQ / team, tmp_path)
    check_run(run, X)
    f = json.load(open(run.out("diagnosis") / "facts.json", encoding="utf8"))
    assert f["teams_ranked"] == 10 and X["live"].squad.seat == team.upper()
    if team == "pbks":
        assert f["rank"]["v5"] == 10
    if team == "dc":
        assert X["live"].squad.slots == 9 and X["live"].squad.os_slots == 4 and X["live"].squad.min_buys == 2


@pytest.mark.parametrize("name,mode", [("gt", "full"), ("made_up", "quick")])
def test_a_run_of_the_joined_engine(name, mode, tmp_path):
    """The whole run with each team bidding by its own need and purse: checks, files, answer, workbook and deck."""
    run, X = M.execute(SQ / name, mode, tmp_path, echo=False, world=M.World(rc.V5), index=INDEX, n_runs=200, engine=M.MK.BY_NEED)
    v = pd.read_csv(run.out("report") / "validation.csv")
    assert not (v.status == "FAIL").any(), v[v.status == "FAIL"].to_string()
    s, a = X["live"].squad, json.load(open(run.out("plans") / "plan_A.json", encoding="utf8"))
    T = pd.read_csv(run.out("plans") / "plan_A.csv")
    assert a["engine"] == M.MK.BY_NEED and s.min_buys <= len(T) <= s.slots and T.overseas.sum() <= s.os_slots
    assert (T.walk_away_cr <= T.break_even_cr + 1e-9).all() and T.chance_of_winning.between(0, 1).all()
    sq, spend = X["sol"]["plans"]["A"][1]["squads"], X["sol"]["plans"]["A"][1]["spend"]
    assert max(spend) <= s.purse + 1e-9 and min(len(x) for x in sq) >= s.min_buys
    assert a["expected_spend_cr"] == round(float(np.mean(spend)), 2)
    c = json.load(open(run.out("auction") / "checks.json", encoding="utf8"))
    assert c["coherent"] and c["breaches"] == 0 and c["below_minimum_squad"] == 0
    t = (run.out("report") / "ANSWER.md").read_text(encoding="utf8")
    assert "every team bids by its own need and purse" in t and not re.findall(r"PACE-[A-E]|BAT-[A-E]|SPIN-[A-E]|X[14]|FINAL\d|v4\.2|v5|lens_\w+|nan|None", t)
    if mode == "full":
        assert list(run.out("workbook").glob("*.xlsx")) and (v[v.area == "Deck"].status != "FAIL").all() and (v.check.str.contains("is said only if")).any()


def test_the_default_squad_stays_on_the_round_2_method():
    assert M.Q.load(M.Q.RR_DEFAULT).engine == M.MK.ROUND_2
    c = json.load(open(rc.V5 / "inputs/custom_squad/squad_config_template.json", encoding="utf8"))
    assert c["auction_engine"] == M.MK.BY_NEED


def test_made_up_squad(tmp_path):
    run, X = go(SQ / "made_up", tmp_path)
    check_run(run, X)
    s = X["live"].squad
    assert (s.held, s.slots, s.min_buys) == (14, 11, 4) and X["live"].ctx.n_ranked == 11
    real = X["live"].ctx.real
    assert not any(set(s.pids) & set(v) for v in real.values()) and len(X["live"].ctx.moved) == 14


def test_messy_squad_stops_then_runs(tmp_path):
    with pytest.raises(M.SquadProblem) as e:
        go(SQ / "messy", tmp_path)
    assert "Virat Kholi" in str(e.value) and "Mukesh Kumar" in str(e.value) and "Quillfeather" not in str(e.value)
    d = next(tmp_path.iterdir())
    un = pd.read_csv(d / "1_squad/out/unresolved.csv")
    assert {"Virat Kholi", "Mukesh Kumar"} == set(un.player_name) and 5041 in set(un.player_id)
    fix = tmp_path / "fixed"
    shutil.copytree(SQ / "messy", fix)
    t = pd.read_csv(fix / "squad.csv", dtype=str)
    t.loc[t.player_name == "Virat Kholi", "player_id"] = "47"
    t.loc[t.player_name == "Mukesh Kumar", "player_id"] = "5041"
    t.to_csv(fix / "squad.csv", index=False)
    run, X = go(fix, tmp_path / "r")
    check_run(run, X)
    assert set(X["live"].ctx.unrated) == {"Zorawar Quillfeather", "Keshto Banerjipur"}
    assert "replacement level" in (run.out("report") / "ANSWER.md").read_text(encoding="utf8")


def live(name, lots=(), **wi):
    cfg = json.load(open(SQ / name / "squad_config.json", encoding="utf8"))
    return LV.LiveState(WORLD, M.Q.read_squad_file(SQ / name / "squad.csv"), cfg, INDEX, lots, SQ / name, wi)


def test_small_case_against_every_plan():
    """A four-slot case small enough to list every plan: beam search plus swaps finds the best one, with the need rule on."""
    L = live("gt")
    S = L.search()
    top = list(dict.fromkeys(S.singles().index[:18].tolist() + [p for n in S.rule["needs"] for p in n["members"]]))
    P = [c for r in range(1, S.s.slots + 1) for c in itertools.combinations(sorted(top), r) if S.ok_plan(c)]
    best = S.score_all(P).max()
    A, info = S.plan_a()
    assert info["objective"] >= best - 1e-7


def test_what_if_lock_rule_out_and_price():
    A0 = live("dc").search()
    a, _ = A0.plan_a(quick=True)
    star = max(a, key=lambda p: A0.gain((p,)))
    S = live("dc", rule_out=[A0.name[star]]).search()
    assert star not in S.ids and S.gain(S.plan_a(quick=True)[0]) < A0.gain(a)
    other = next(p for p in A0.singles().index if p not in a and A0.price[p] < 5)
    S = live("dc", lock_in=[A0.name[other]]).search()
    assert other in S.plan_a(quick=True)[0] and other in S.best_value()[0]
    S = live("dc", price_override_cr={A0.name[star]: 39.0}).search()
    assert S.price[star] == 39.0


def test_live_auction_state():
    L0 = live("dc")
    S0 = L0.search()
    a, _ = S0.plan_a(quick=True)
    p, q = a[0], a[1]
    lots = [dict(pid=p, player=S0.name[p], team="US", price_cr=2.0), dict(pid=q, player=S0.name[q], team="LSG", price_cr=10.0)]
    L = live("dc", lots)
    assert L.squad.purse == 37.5 and L.squad.slots == 8 and L.squad.min_buys == 1 and not L.problems
    assert L.ctx.room.purse_cr["LSG"] == pytest.approx(37.45) and L.ctx.room.open_slots["LSG"] == 6 and q in L.ctx.real["LSG"]
    S = L.search()
    assert p not in S.ids and q not in S.ids
    b, _ = S.plan_a(starts=[tuple(x for x in a if x not in (p, q))], quick=True)
    assert S.ok_plan(b)


def test_organiser_scores_are_compared_and_only_blended_on_request(tmp_path):
    d = tmp_path / "s"
    shutil.copytree(SQ / "gt", d)
    pool = pd.read_csv(rc.V5 / "s7_optimiser/out/X4_main_three_lens_pool.csv")
    rng = np.random.default_rng(1)
    pd.DataFrame({"player_name": pool.list_name.head(200), "player_id": pool.pid.head(200), "score": (100 * pool.blend.head(200) + rng.normal(0, 5, 200)).round(1)}).to_csv(d / "scores.csv", index=False)
    c = json.load(open(d / "squad_config.json", encoding="utf8"))
    plans = {}
    for w in (0.0, 0.5):
        c.update(organiser_scores_file="scores.csv", organiser_weight=w)
        json.dump(c, open(d / "squad_config.json", "w", encoding="utf8"))
        run, X = go(d, tmp_path / str(w), "quick")
        v = json.load(open(run.out("values") / "values.json", encoding="utf8"))["organisers"]
        assert v["in_pool"] >= 190 and v["rank_correlation"] > 0.8 and v["weight"] == w
        plans[w] = X["live"].A.set_index("pid").blend
    base, _ = plans[0.0], None
    S = live("gt").search()
    assert np.allclose(base.loc[S.ids], S.info.blend)  # weight 0 leaves our values as they were
    assert not np.allclose(plans[0.5].loc[S.ids], base.loc[S.ids])


@pytest.mark.slow
@pytest.mark.parametrize("auction_list, folder", [("round_2_pool", "s0_setup/out"), ("official_2027", "s11_official_list/out")])
def test_organisers_pool_is_repriced_in_the_run_folder(tmp_path, auction_list, folder):
    kept = [rc.V5 / f for f in ("s5_prices/out/price_2027.csv", "s11_official_list/out/price_2027.csv", "data/external/ipl_2027_register_check.csv")]
    before = [f.read_bytes() for f in kept]
    d = tmp_path / "s"
    shutil.copytree(SQ / "gt", d)
    pool = pd.read_csv(rc.V5 / folder / "pool_2027.csv").dropna(subset=["pid"]).head(150)
    ro = pd.read_csv(rc.V5 / "s4_squad_audit/out/team_rosters_pid.csv")
    ro = ro[ro.team.isin(["MI", "CSK"])]
    pd.concat([pd.DataFrame({"player_name": pool.list_name, "player_id": pool.pid.astype(int), "overseas": pool.overseas, "capped": pool.capped, "role": pool.role, "base_cr": pool.base_cr}),
               pd.DataFrame({"player_name": ro.name, "player_id": ro.pid.astype(int), "overseas": ro.overseas, "capped": True, "role": ro.role, "base_cr": 2.0})]).to_csv(d / "pool.csv", index=False)
    c = json.load(open(d / "squad_config.json", encoding="utf8"))
    c.update(auction_pool_file="pool.csv", auction_list=auction_list)
    json.dump(c, open(d / "squad_config.json", "w", encoding="utf8"))
    run, X = go(d, tmp_path / "r", "quick")
    assert X["pool"]["repriced"] and X["pool"]["new_players"] == len(ro)
    pr = pd.read_csv(run.out("squad") / "price_2027.csv").set_index("pid")
    assert pr.loc[ro.pid, "expected_price"].notna().all() and set(ro.pid) & set(X["S"].ids)
    assert not X["pool"]["official"] and X["pool"]["list"] == auction_list
    assert [f.read_bytes() for f in kept] == before  # the files of the engine are not touched
    assert (rc.V5 / "inputs/data_pack/players.csv").exists() and not (run.out("squad") / "price_model").exists()


def test_live_limits_count_what_we_have_already_bought():
    """RR's rule: two pace options for overs 7 to 20, at most three batters, at most two per role, over the whole auction."""
    d = M.Q.RR_DEFAULT
    cfg = json.load(open(d / "squad_config.json", encoding="utf8"))
    t = M.Q.read_squad_file(d / "squad.csv")
    mk = lambda *p: LV.LiveState(WORLD, t, cfg, INDEX, [dict(pid=x, player=str(x), team="US", price_cr=2.0) for x in p], d).search()  # noqa: E731
    S = mk()
    assert S.rule["needs"][0]["min"] == 2 and S.rule["max_batters"] == 3
    S = mk(8661)  # Pathirana is a late pace option
    assert S.rule["needs"][0]["min"] == 1 and S.rule["max_batters"] == 3
    S = mk(8661, 4246, 7059)  # and two batters of one role (Rana and Wadhera)
    assert S.rule["max_batters"] == 1 and S.rule["have_roles"]["BAT-C"] == 2
    assert not any(S.role[p] == "BAT-C" for p in S.plan_a(quick=True)[0]) and not any(S.role[p] == "BAT-C" for p in S.best_value()[0])


def test_what_if_run_from_a_file_with_workbook_and_deck(tmp_path):
    """What the Plans page and the Export page start: a run with changes written in its settings, then the files without the simulation."""
    d = tmp_path / "s"
    shutil.copytree(M.Q.RR_DEFAULT, d)
    c = json.load(open(d / "squad_config.json", encoding="utf8"))
    c.update(purse_left_cr=20.0, salary_cap_cr=None, salaries_committed_cr=None, run_note="What if: less money",
             what_if={"lock_in": ["Nehal Wadhera"], "rule_out": ["Matheesha Pathirana"], "price_override_cr": {"Trent Boult": 5.0}, "walk_away_override_cr": {"Nehal Wadhera": 4.0}})
    json.dump(c, open(d / "squad_config.json", "w", encoding="utf8"))
    run, X = go(d, tmp_path / "r", "export")
    check_run(run, X)
    v = pd.read_csv(run.out("report") / "validation.csv")
    w = v[(v.area == "Plan A (need-first)") & (v.check == "One pick bought at his walk-away price")].iloc[0]
    assert w.status == "WARN" and "Nehal Wadhera (₹4.00 crore)" in w.result  # the user's own limit can break the purse: said, not hidden
    T = pd.read_csv(run.out("plans") / "plan_A.csv").set_index("player")
    assert "Nehal Wadhera" in T.index and "Matheesha Pathirana" not in T.index and T.walk_away_cr["Nehal Wadhera"] == 4.0
    assert T.expected_price_cr.sum() <= 20.0 and X["S"].price[2320] == 5.0
    assert list(run.out("workbook").glob("*.xlsx")) and list(run.out("deck").glob("*.pptx"))
    s = json.load(open(run.dir / "status.json", encoding="utf8"))
    assert s["note"] == "What if: less money" and s["badge"]["fail"] == 0
