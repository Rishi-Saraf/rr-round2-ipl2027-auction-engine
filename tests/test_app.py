"""The app's pages run without an error on a real run, and show the engine's own figures. No browser is needed."""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

import rr_common as rc

ROOT = Path(rc.V5)
sys.path.insert(0, str(ROOT / "app"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    import run_squad_mode as M
    d = tmp_path_factory.mktemp("runs")
    os.environ["SQUAD_RUNS"] = str(d)
    run, X = M.execute(ROOT / "tests/squads/gt", "full", d, echo=False, n_runs=100)
    shutil.copytree(ROOT / "tests/squads/messy", d / "_draft")
    yield d, run.dir
    os.environ.pop("SQUAD_RUNS")


def page(name, runs):
    from streamlit.testing.v1 import AppTest
    import common
    common.RUNS, common.DRAFT = runs[0], runs[0] / "_draft"
    at = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=180)
    at.run()
    at.switch_page(f"views/{name}.py").run() if name != "squad" else None
    assert not at.exception, at.exception
    return at


def words(at):
    return " ".join(str(x.value) for k in ("markdown", "caption", "title", "subheader", "info", "error", "success", "warning") for x in getattr(at, k))


@pytest.mark.parametrize("name", ["squad", "run", "diagnosis", "plans", "explorer", "live", "export"])
def test_page_runs_without_an_error_or_an_internal_code(runs, name):
    at = page(name, runs)
    t = words(at)
    if name == "squad":  # the frame with the badge is tested on the entry page; the test tool runs the other pages without it
        assert "checks passed" in t and 'class="badge' in t
    for code in ("PACE-", "BAT-", "SPIN-", "FINAL", "lens_", "X4", "v4.2"):
        assert code not in t


def test_squad_page_stops_on_doubtful_names_and_settles_them(runs):
    at = page("squad", runs)
    assert any("Virat Kholi" in e.value for e in at.error)
    box = [s for s in at.selectbox if s.key and s.key.startswith("res_")]
    assert len(box) >= 2
    first = next(s for s in box if any("Virat Kohli" in str(o) for o in s.options))
    first.select_index(1).run()
    assert not at.exception and not any("Virat Kholi" in e.value for e in at.error)
    t = pd.read_csv(runs[0] / "_draft/squad.csv", dtype=str)
    assert t[t.player_name == "Virat Kholi"].player_id.iloc[0] == "47"


def test_plans_page_shows_the_engine_figures(runs):
    at = page("plans", runs)
    a = json.load(open(runs[1] / "4_plans/out/plan_A.json", encoding="utf8"))
    m = [x.value for x in at.metric]
    assert f"+{a['gain']:.2f}" in m and f"₹{a['cost_cr']:.2f} cr" in m
    assert all(p in words(at) for p in a["players"])


def test_live_page_records_a_lot(runs):
    at = page("live", runs)
    purse = next(x.value for x in at.metric if x.label == "Purse left")
    assert purse == "₹8.75 cr"
    assert next(b for b in at.button if b.label == "Record").disabled  # nothing can be recorded before a buyer is chosen
    next(x for x in at.selectbox if x.label == "Sold to").select_index(0).run()
    next(b for b in at.button if b.label == "Record").click().run()
    assert not at.exception, at.exception
    lots = json.load(open(runs[1] / "live_lots.json", encoding="utf8"))
    assert len(lots) == 1 and lots[0]["team"] == "US"
    assert next(x.value for x in at.metric if x.label == "Purse left") == f"₹{8.75 - lots[0]['price_cr']:.2f} cr"
    assert next(x.value for x in at.metric if x.label == "Players held") == "23"
    next(b for b in at.button if b.label == "Undo the last lot").click().run()
    assert json.load(open(runs[1] / "live_lots.json", encoding="utf8")) == []


@pytest.fixture(scope="module")
def need_runs(tmp_path_factory):
    """The same pages on a run in which every team bids by its own need and purse."""
    import run_squad_mode as M
    import market as MK
    d = tmp_path_factory.mktemp("need")
    run, X = M.execute(ROOT / "tests/squads/gt", "quick", d, echo=False, n_runs=300, engine=MK.BY_NEED)
    shutil.copytree(run.dir / "input", d / "_draft")
    return d, run.dir


@pytest.mark.parametrize("name", ["squad", "run", "diagnosis", "explorer", "export"])
def test_other_pages_on_a_run_by_need(need_runs, name):
    t = words(page(name, need_runs))
    for code in ("PACE-", "BAT-", "SPIN-", "FINAL", "lens_", "X4", "v4.2", "by_need"):
        assert code not in t


def test_plans_page_shows_the_simulated_chances_and_the_rival_who_beats_us(need_runs):
    at = page("plans", need_runs)
    a = json.load(open(need_runs[1] / "4_plans/out/plan_A.json", encoding="utf8"))
    T = pd.read_csv(need_runs[1] / "4_plans/out/plan_A.csv")
    m = [x.value for x in at.metric]
    assert f"+{a['expected_gain']:.2f}" in m and f"₹{a['expected_spend_cr']:.2f} cr" in m
    d = next(x.value for x in at.dataframe if "Beaten most by" in x.value.columns)
    assert d["Player"].tolist() == T.player.tolist()
    assert (d["Our chance of winning him"] / 100 - T.chance_of_winning).abs().max() < 1e-9
    assert (d["Likely price"].astype(float) - T.price_paid_mean_cr).abs().max() < 1e-9
    assert d["Beaten most by"].tolist() == T.beaten_most_by.fillna("").tolist()
    assert any("Simulation error" in x.value.columns for x in at.dataframe)  # the rounds between the plan search and the simulator
    assert all(x == "PASS" for y in at.dataframe if "Status" in y.value.columns for x in y.value["Status"])


def test_live_page_plays_the_rest_of_the_auction_from_the_present_state(need_runs):
    at = page("live", need_runs)
    t0 = next(x.value for x in at.metric if x.label == "Expected further gain")
    own = pd.read_csv(need_runs[1] / "4_plans/out/plan_A.csv")  # before the first lot: the plan and the walk-away prices of the run itself
    d = next(x.value for x in at.dataframe if "Next targets" in x.value.columns)
    assert "No lot is recorded yet" in words(at) and d["Next targets"].tolist() == own.player.tolist() and d["Walk away at"].tolist() == own.walk_away_cr.tolist()
    next(x for x in at.selectbox if x.label == "Sold to").select_index(1).run()  # a rival takes our first target
    next(b for b in at.button if b.label == "Record").click().run()
    assert not at.exception, at.exception
    lot = json.load(open(need_runs[1] / "live_lots.json", encoding="utf8"))[0]
    d = next(x.value for x in at.dataframe if "Next targets" in x.value.columns)
    assert lot["player"] not in d["Next targets"].tolist()
    assert "played 400 times from this point" in words(at)
    purse = json.load(open(need_runs[1] / "1_squad/out/squad_facts.json", encoding="utf8"))["purse_cr"]
    assert round(d["Walk away at"].sum(), 2) <= purse + 1e-9  # the new limits fit the money we have
    room = next(x.value for x in at.dataframe if "Highest possible bid" in x.value.columns).set_index("Team")
    r0 = pd.read_csv(need_runs[1] / "2_diagnosis/out/rival_room.csv").set_index("team")
    assert abs(float(room["Purse left"][lot["team"]]) - (float(r0.purse_cr[lot["team"]]) - lot["price_cr"])) < 1e-9
    assert next(x.value for x in at.metric if x.label == "Expected further gain") != t0
    next(b for b in at.button if b.label == "Undo the last lot").click().run()
    next(x for x in at.toggle if x.key == "live_wait").set_value(True).run()
    assert not at.exception and not any("Next targets" in x.value.columns for x in at.dataframe)


def test_the_engine_is_chosen_on_the_run_page(need_runs):
    import market as MK
    f = need_runs[0] / "_draft/squad_config.json"
    at = page("run", need_runs)
    assert at.radio[0].value == MK.BY_NEED
    at.radio[0].set_value(MK.ROUND_2).run()
    assert not at.exception and json.load(open(f, encoding="utf8"))["auction_engine"] == MK.ROUND_2
    at.radio[0].set_value(MK.BY_NEED).run()
    assert json.load(open(f, encoding="utf8"))["auction_engine"] == MK.BY_NEED


def test_run_button_starts_the_engine(runs):
    d = runs[0] / "_draft"
    shutil.rmtree(d)
    shutil.copytree(ROOT / "tests/squads/gt", d)
    at = page("run", runs)
    n = len(list(runs[0].glob("20*")))
    next(b for b in at.button if b.label == "Quick plans").click().run()
    assert not at.exception, at.exception
    new = sorted(runs[0].glob("20*"))[-1]
    assert len(list(runs[0].glob("20*"))) == n + 1
    for _ in range(120):
        s = json.load(open(new / "status.json", encoding="utf8")) if (new / "status.json").exists() else {"state": "running"}
        if s["state"] != "running":
            break
        time.sleep(1)
    assert s["state"] == "done" and s["badge"]["fail"] == 0


def test_first_start_with_no_squad_and_no_run(tmp_path):
    """The app opens on an empty squad with no run: no error on any page."""
    from streamlit.testing.v1 import AppTest
    import common
    common.RUNS, common.DRAFT = tmp_path, tmp_path / "_draft"
    for name in ["squad", "run", "diagnosis", "plans", "explorer", "live", "export"]:
        at = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60).run()
        if name != "squad":
            at.switch_page(f"views/{name}.py").run()
        assert not at.exception, (name, at.exception)
    at = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60).run()
    assert "NO RUN" in words(at)
    next(b for b in at.button if b.label.startswith("Rajasthan Royals")).click().run()
    assert not at.exception and any("ready to run" in x.value for x in at.success)


def test_no_folder_named_pages():
    """Streamlit turns a folder called pages into its own menu, and a page opened by its link would then lose the badge."""
    assert not (ROOT / "app" / "pages").exists() and len(list((ROOT / "app" / "views").glob("*.py"))) == 7
