"""The official IPL 2027 auction list: read from the PDF, matched by date of birth, priced at the official reserve prices, and used by new runs."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

import rr_common as rc
import squad_config as Q
from squad_bench import World
from squad_pool import world_of_run

ROOT = rc.V5
OUT = ROOT / "s11_official_list/out"
sys.path.insert(0, str(ROOT / "s11_official_list/code"))


@pytest.fixture(scope="module")
def lst():
    return pd.read_csv(OUT / "official_list_matched.csv")


def test_counts_agree_with_the_published_ones(lst):
    """As published on 03.12.2026: 282 players, 208 Indian (12 capped) and 74 overseas (64 capped, 2 associate), 25 of them at ₹2 crore."""
    assert len(lst) == 282 and lst.list_no.tolist() == list(range(1, 283))
    ind = lst[~lst.overseas]
    assert (len(ind), int(ind.capped.sum()), int((~ind.capped).sum())) == (208, 12, 196)
    ovs = lst[lst.overseas]
    assert (len(ovs), int(ovs.capped.sum()), int((~ovs.capped).sum()), int((lst.status == "Associate").sum())) == (74, 64, 10, 2)
    assert int((lst.base_lakh == 200).sum()) == 25


def test_the_saved_table_is_what_the_pdf_says(lst):
    import shutil
    if not shutil.which("pdftotext"):
        pytest.skip("pdftotext is not installed here")
    import o1_read_list as O1
    d = O1.read("-raw")
    for c in ("player_name", "date_of_birth", "set_no", "base_lakh", "status", "country"):
        assert d[c].astype(str).tolist() == lst[c].astype(str).tolist(), c


def test_every_match_is_one_record_and_fits_the_date_of_birth(lst):
    m = lst[lst.pid.notna()]
    assert m.pid.is_unique
    pl = pd.read_csv(ROOT / "inputs/data_pack/players.csv").set_index("player_id")
    dob = pd.to_datetime(pl.date_of_birth, errors="coerce").dt.strftime("%Y-%m-%d")
    by_date = m[m.rule.isin([1, 2])]
    assert len(by_date) >= 220 and all(dob[int(p)] == d for p, d in zip(by_date.pid, by_date.date_of_birth))


def test_prices_use_the_official_reserve_prices(lst):
    p = pd.read_csv(OUT / "price_2027.csv")
    assert p.base_cr.tolist() == pytest.approx((lst.base_lakh / 100).tolist())
    q = pd.read_csv(OUT / "price_2027_pmf.csv")
    base = p.set_index("list_name").base_cr
    assert (q.price_cr >= q.list_name.map(base) - 1e-9).all() and np.allclose(q.groupby("list_name").prob_if_sold.sum(), 1, atol=1e-4)


def test_new_squads_get_the_official_list_and_round_2_keeps_its_pool():
    assert Q.DEFAULTS["auction_list"] == Q.OFFICIAL
    assert json.load(open(ROOT / "inputs/custom_squad/squad_config_template.json", encoding="utf8"))["auction_list"] == Q.OFFICIAL
    assert Q.load(Q.RR_DEFAULT).cfg["auction_list"] == Q.ROUND_2_POOL and Q.load(Q.RR_OFFICIAL).cfg["auction_list"] == Q.OFFICIAL
    a, b = Q.load(Q.RR_DEFAULT), Q.load(Q.RR_OFFICIAL)
    assert a.pids == b.pids and (a.purse, a.slots, a.os_slots) == (b.purse, b.slots, b.os_slots)


def test_a_world_can_change_its_list_and_change_back():
    w = World()
    old = (w.pool, w.price, w.pmf, w.neigh)
    w.use_list(Q.OFFICIAL)
    assert len(w.pool) == 282 and 4807 not in set(w.pool.pid.dropna()) and 8661 in set(w.pool.pid.dropna())  # Joshua Little is out, Matheesha Pathirana is in
    w.use_list(Q.ROUND_2_POOL)
    assert all(x is y for x, y in zip(old, (w.pool, w.price, w.pmf, w.neigh)))


def test_a_run_on_the_official_list(tmp_path):
    import run_squad_mode as M
    run, X = M.execute(Q.RR_OFFICIAL, "quick", tmp_path, echo=False, n_runs=200)
    v = json.load(open(run.dir / "3_values/out/values.json", encoding="utf8"))["pool"]
    assert v["official"] and v["rows"] == 282
    on = set(pd.read_csv(OUT / "official_list_matched.csv").pid.dropna().astype(int))
    assert all(int(p) in on for P in X["P"].values() for p in P)
    assert "Data" in X["sim"][3]["lot_order"]
    T = X["T"]["A"]
    assert (T.comes_up.str.startswith("Set ")).all()
    # sets come up in their order in every simulated auction
    E = X["engine"]
    sets = E._sets()[0][E.draws.ORDER]
    assert (np.diff(sets, axis=1) >= 0).all()
    # the run can be opened again from its own files
    w = world_of_run(World(), run.dir)
    assert len(w.pool) == 282 and w.price.base_cr.tolist() == pytest.approx(X["world"].price.base_cr.tolist())
    assert X["C"].badge()["fail"] == 0


def test_an_unknown_list_is_refused():
    cfg = json.load(open(Q.RR_OFFICIAL / "squad_config.json", encoding="utf8"))
    s = Q.build(Q.read_squad_file(Q.RR_OFFICIAL / "squad.csv"), {**cfg, "auction_list": "last_year"})
    assert any("Auction list" in p for p in s.problems)


def test_the_purses_are_those_on_the_ipl_page():
    """Same purses, players and overseas players; only Marco Jansen (retired) is already off Punjab Kings here."""
    t = pd.read_csv(ROOT / "s0_setup/out/teams_2027.csv").set_index("team")
    p = pd.read_csv(ROOT / "inputs/auctions/official_2027/team_purses_iplt20.csv").set_index("team")
    assert set(t.index) == set(p.index)
    d = t.join(p.rename(columns={"purse_cr": "purse_cr_page"}))
    assert (d.purse_cr == d.purse_cr_page).all()
    slots, os_ = d.open_slots - (25 - d.players_held), d.open_os_slots - (8 - d.overseas_held)
    assert slots[slots != 0].to_dict() == {"PBKS": 1} and os_[os_ != 0].to_dict() == {"PBKS": 1}
