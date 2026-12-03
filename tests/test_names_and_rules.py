"""Name matching (never a wrong guess) and the squad, overseas and purse rules."""
import json

import numpy as np
import pandas as pd
import pytest

import rr_common as rc
import squad_config as Q
from name_match import NameIndex


@pytest.fixture(scope="module")
def ix():
    return NameIndex()


def test_known_names_are_never_matched_to_the_wrong_player(ix):
    ro = pd.read_csv(rc.V5 / "s4_squad_audit/out/team_rosters_pid.csv")
    po = pd.read_csv(rc.V5 / "s0_setup/out/pool_2027.csv").dropna(subset=["pid"])
    rows = list(zip(ro.name, ro.overseas, ro.role, ro.pid)) + list(zip(po.list_name, po.overseas, po.role, po.pid))
    right = wrong = 0
    for nm, o, r, p in rows:
        m = ix.match(nm, None, bool(o), r)
        right += m["pid"] == int(p)
        wrong += m["pid"] is not None and m["pid"] != int(p)
        if m["status"] == "unresolved":  # the right man is always on the list shown to the user
            assert int(p) in [c["player_id"] for c in m["candidates"]], nm
    assert wrong == 0 and right >= 565, (right, wrong, len(rows))


def test_shared_names_are_listed_not_guessed(ix):
    m = ix.match("Mukesh Kumar", None, False, "Bowler")
    assert m["status"] == "unresolved" and {5041, 46006} <= {c["player_id"] for c in m["candidates"]}
    assert ix.match("Mukesh Kumar", "5041", False, "Bowler")["pid"] == 5041
    m = ix.match("Abdul Samad", None, False, "Batter")  # one is Indian, one is from Pakistan
    assert (m["status"], m["pid"]) == ("check", 7446)
    assert ix.match("Abdul Samad", None, True, "Batter")["pid"] == 6922


def test_spelling_initials_and_missing_players(ix):
    assert ix.match("K.L. Rahul", None, False, "Wicketkeeper")["pid"] == 953
    assert ix.match("Virat Kholi", None, False, "Batter")["status"] == "unresolved"
    assert ix.match("Virat Kholi", None, False, "Batter")["candidates"][0]["player_id"] == 47
    assert ix.match("Zorawar Quillfeather", None, False, "Batter")["status"] == "no_data"
    assert ix.match("Virat Kohli", "none", False, "Batter")["status"] == "no_data"
    assert ix.match("Virat Kohli", "999999999", False, "Batter")["status"] == "unresolved"
    assert ix.match("Virat Kohli", "953", False, "Batter")["status"] == "check"  # the ID belongs to someone else


def squad(ix, n=19, n_os=5, cfg=None, sal=1.0):
    ro = pd.read_csv(rc.V5 / "s4_squad_audit/out/team_rosters_pid.csv")
    d = pd.concat([ro[ro.overseas].head(n_os), ro[~ro.overseas].head(n - n_os)])
    t = pd.DataFrame({"player_name": d.name, "player_id": d.pid.astype(int).astype(str), "overseas": np.where(d.overseas, "Yes", "No"), "role_as_given": d.role, "salary_cr": sal})
    return Q.build(t, {"team_label": "T", "purse_left_cr": 30, **(cfg or {})}, ix)


def test_slots_minimum_buys_and_reserve(ix):
    s = squad(ix, 14, 3)
    assert (s.slots, s.os_slots, s.min_buys) == (11, 5, 4) and not s.problems
    assert s.reserve(0) == 1.20 and s.reserve(1) == 0.90 and s.reserve(4) == 0 and s.max_bid(0, 0) == 29.10
    assert squad(ix, 19, 5).min_buys == 0
    assert squad(ix, 22, 8).os_slots == 0


def test_broken_rules_are_reported(ix):
    bad = lambda **k: " ".join(squad(ix, **k).problems)  # noqa: E731
    assert "maximum is 25" in bad(n=26, n_os=5)
    assert "maximum is 8" in bad(n=20, n_os=9)
    assert "would take the squad to" in bad(cfg={"open_slots": 8})
    assert "overseas players; the maximum" in bad(cfg={"overseas_slots_left": 5})
    assert "cannot fill the 4 compulsory slots" in bad(n=14, cfg={"purse_left_cr": 1.0})
    assert "add up to" in bad(cfg={"salaries_committed_cr": 50})
    assert "Check whether the brief states the purse or the cap" in bad(cfg={"salary_cap_cr": 130})
    assert "Give the purse left" in bad(cfg={"purse_left_cr": None})
    assert "Rival room" in bad(cfg={"rival_room": "everyone"})


def test_purse_from_cap(ix):
    s = squad(ix, 19, 5, {"purse_left_cr": None, "salary_cap_cr": 49.5})
    assert s.purse == 30.5 and any("cap less" in n for n in s.notes)


def test_duplicate_player(ix):
    t = pd.DataFrame({"player_name": ["Virat Kohli", "Virat Kohli"], "overseas": "No", "role_as_given": "Batter"})
    assert any("appears twice" in p for p in Q.build(t, {"purse_left_cr": 30}, ix).problems)


def test_templates_load():
    d = rc.V5 / "inputs" / "custom_squad"
    c = json.load(open(d / "squad_config_template.json", encoding="utf8"))
    assert c["min_squad"] == 18 and c["purse_left_cr"] is None
    assert len(Q.read_squad_file(d / "squad_input_template.csv")) == 0  # the example row is dropped
