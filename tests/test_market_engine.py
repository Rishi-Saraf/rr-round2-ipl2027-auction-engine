"""The auction in which every team bids by its own need and purse: the price rule on hand-checked cases, and the coherence of the two sides."""
import json

import numpy as np
import pandas as pd
import pytest

import market as MK
import market_engine as ME
import market_sim as MS
import rr_common as rc
import squad_config as Q
from squad_bench import Context, World
from squad_search import Search, need_rule
from squad_value import three_lens

UP, DOWN = MK.ladder_tables()
WORLD = World()


def tiny(market, opinion, purse, slots=None, os_slots=None, base=2.0, overseas=False, limit=0.0, w=0.0, gain=None, k=0.0, tie=0.9, at_base=False, held=20, minsq=18, value=None):
    """One lot, a few rivals and our team (last). opinion: each rival's own factor on the market price; prices in crore. Returns (buyer, price).
    value: the market value of the players still to come (crore); with it the room factor is on."""
    R = len(opinion)
    T = R + 1
    t = lambda x: np.asarray(MK.to_ticks(x), np.int64)  # noqa: E731
    eps = np.zeros((1, 1, T), np.float32)
    eps[0, 0, :R] = np.log(opinion)
    U = np.zeros((1, 9))
    z1, o1 = np.zeros(1, np.int64), np.ones(1, np.int64)
    G = np.zeros((T, 1))
    G[:R, 0] = gain or [0.0] * R
    r = MS.run(np.zeros((1, 1), np.int64), t([[market]]), np.array([[at_base]]), eps, np.array([[tie]]), t([base]), np.array([overseas]), np.array([-1]), z1, t(list(purse)), np.array(slots or [3] * T),
               np.array(os_slots or [2] * T), np.full(T, held), np.full(T, minsq), np.zeros((T, 1), np.int64), np.zeros(T, np.int64), np.zeros(T), G, np.full((T, 4), 0.25), U, z1, np.ones((9, 4)), np.full(9, 4),
               np.ones(9), np.full((4, 9), 1 / 9), 4, 12, UP, DOWN, int(t(MK.MIN_PRICE)), w, float(k) * MK.TICKS_PER_CRORE, False, 0.0, 1.0, 1.0, np.zeros(T + 1), MS.BLEND_GATED, MS.ROOM_LIVE, R, t([limit]),
               z1, np.full((1, 1), -1), z1, np.array([False]), 9, 9, o1 * 0, np.zeros(1), z1, np.array([float(t(value or 0))]), 1.0, 0.0 if value is None else 1.0)
    return int(r[0][0, 0]), float(MK.to_crore(r[1][0, 0]))


def test_price_is_one_step_above_the_second_highest_bid():
    assert tiny(10, [1.0, 0.8, 0.5], [50, 50, 50, 50]) == (0, 8.2)         # 10, 8 and 5 crore: one step above 8
    assert tiny(10, [1.0, 1.0, 0.5], [50, 50, 50, 50])[1] == 10.0          # two equal highest bids: sold at that bid
    assert tiny(10, [0.21, 0.1, 0.1], [50, 50, 50, 50]) == (0, 2.0)        # only one team reaches the base price
    assert tiny(10, [0.1, 0.1, 0.1], [50, 50, 50, 50]) == (-1, 0.0)        # nobody at base: unsold
    assert tiny(1.6, [1.0, 0.9], [50] * 3, base=0.5) == (0, 1.5)           # 1.60 and 1.44 (snapped to 1.40): the next bid is 1.50


def test_purse_slots_and_overseas_places_limit_a_bid():
    assert tiny(10, [1.0, 0.8], [6.0, 50, 50]) == (1, 6.2)                 # the keenest team has 6 crore: the other wins one step above it
    assert tiny(10, [1.0, 0.8], [6.0, 50, 50], held=12) == (1, 4.6)        # and it must keep back 5 x 0.30 for its compulsory slots: 4.50, snapped to 4.40
    assert tiny(10, [1.0, 0.8], [50, 50, 50], slots=[0, 3, 3]) == (1, 2.0)
    assert tiny(10, [1.0, 0.8], [50, 50, 50], os_slots=[0, 2, 2], overseas=True) == (1, 2.0)
    assert tiny(10, [1.0, 0.8], [50, 50, 50], os_slots=[0, 2, 2], overseas=False) == (0, 8.2)


def test_our_limit_is_one_more_bid():
    assert tiny(10, [1.0, 0.8], [50, 50, 50], limit=12.0) == (2, 10.2)     # we pay one step above the highest rival
    assert tiny(10, [1.0, 0.8], [50, 50, 50], limit=9.0) == (0, 9.2)       # we lose, but push the price above our limit
    assert tiny(10, [1.0, 0.8], [50, 50, 50], limit=10.0, tie=0.9) == (2, 10.0)
    assert tiny(10, [1.0, 0.8], [50, 50, 50], limit=10.0, tie=0.1) == (0, 10.0)
    assert tiny(0, [1.0, 0.8], [50, 50, 50], limit=2.0) == (2, 2.0)        # nobody else is interested: base price


def test_need_moves_who_bids_and_how_high():
    a = dict(market=10, opinion=[1.0, 1.0], purse=[50, 50, 50], w=0.5, k=2.0)
    assert tiny(**a, gain=[0.0, 8.0]) == (1, 5.2)                          # 0.5 x 10 = 5 against 0.5 x 2 x 8 + 0.5 x 10 = 13
    assert tiny(market=0, opinion=[1.0, 1.0], purse=[50, 50, 50], w=0.5, k=2.0, gain=[0.0, 8.0]) == (-1, 0.0)  # no interest in the market: need alone does not bid
    assert tiny(market=2, opinion=[1.0, 1.0], purse=[50, 50, 50], w=0.5, k=2.0, gain=[0.0, 0.0], at_base=True)[1] == 2.0  # an interested team pays at least the base price


def test_the_room_factor_is_money_over_players_to_come():
    a = dict(market=10, opinion=[1.0, 0.8], purse=[50, 50, 50])
    assert tiny(**a)[1] == 8.2
    assert tiny(**a, value=100) == (0, 8.2)                                 # the rivals hold 100 crore and the player is worth 100: factor 1
    assert tiny(**a, value=50) == (0, 16.2)                                 # twice the money: 20 and 16, one step above 16
    assert tiny(**a, value=200) == (0, 4.2)                                 # half the money: 5 and 4
    assert tiny(**a, value=1) == (0, 32.2)                                  # the factor stops at 4: 40 and 32
    assert tiny(market=10, opinion=[1.0, 0.8, 1.0], purse=[50, 50, 900, 50], slots=[3, 3, 0, 3], value=100) == (0, 8.2)  # a team with no open slot has no money in the room
    assert tiny(market=2, opinion=[1.0, 0.8], purse=[50, 50, 50], at_base=True, value=10)[1] == 2.0                      # a player the market gives to one bidder stays at his base price


def ours(H, share, limit, purse=10.0, base=2.0, n=None):
    """Our own buying against known rival bids, lots in the order given (crore). Returns {lot: price}."""
    t = lambda x: np.asarray(MK.to_ticks(x), np.int64)  # noqa: E731
    L = len(H)
    z = np.zeros(L, np.int64)
    B, PAY, SP = MS.policy(np.arange(L)[None, :], t([H]), np.full((1, L), 0.1), t([base] * L), np.zeros(L, np.bool_), UP, int(t(MK.MIN_PRICE)), int(t(purse)), L, L, 20, 18, t(limit), z, np.full((L, 1), -1), z,
                           np.zeros(L, np.bool_), 99, 99, np.zeros(1, np.int64), np.zeros(L), z, z, L, t(share))
    return {int(i): float(MK.to_crore(x)) for i, x in zip(B[0], PAY[0]) if i >= 0}


def test_saved_money_moves_to_the_next_target_and_never_back():
    s, lim = [6.0, 4.0], [9.0, 8.0]
    assert ours([7.0, 3.0], s, lim) == {1: 3.2}              # the first target would need 7.20; only 10 - 4 = 6 is his. He is lost
    assert ours([7.0, 7.0], s, lim) == {1: 7.2}              # his 6 crore moves on: the second may now cost up to his ceiling of 8
    assert ours([7.0, 8.0], s, lim) == {}                    # but not more than the ceiling
    assert ours([4.0, 5.6], s, lim) == {0: 4.2, 1: 5.8}      # the first costs 4.20: 5.80 is left, and the second takes all of it
    assert ours([4.0, 5.8], s, lim) == {0: 4.2}              # 6.00 is more than is left
    assert ours([5.0, 5.0], [0.0, 0.0], lim) == {0: 5.2}     # without shares only the limits and the purse bind (the older rule)


def build(folder):
    s = Q.load(folder)
    ctx = Context(WORLD, s)
    A = three_lens(ctx)
    return Search(ctx, A, three_lens(ctx, "sum"), need_rule(ctx, A))


SQ = rc.V5 / "tests" / "squads"


@pytest.fixture(scope="module")
def rr():
    S = build(Q.RR_DEFAULT)
    A, _ = S.plan_a()
    E = ME.Engine(S, n_runs=600)
    return S, E, E.set_walk_aways(E.make_plan(A), runs=300, passes=1)


def test_coherence_for_rr(rr):
    S, E, pl = rr
    C = E.coherence(pl, runs=300)
    assert C.passed.all(), C[~C.passed].to_string()


@pytest.mark.parametrize("q", ["gt", "pbks", "dc", "made_up"])
def test_coherence_for_other_squads(q):
    S = build(SQ / q)
    A, _ = S.plan_a(quick=True)
    E = ME.Engine(S, n_runs=200)
    C = E.coherence(E.make_plan(A), runs=200)
    assert C.passed.all(), C[~C.passed].to_string()


def test_seeds_repeat_exactly_and_results_are_stable(rr):
    S, E, pl = rr
    a, b = E.score(pl), ME.Engine(S, n_runs=600).score(pl)
    assert a["gain_mean"] == b["gain_mean"] and (a["res"]["price"] == b["res"]["price"]).all() and a["squads"] == b["squads"]
    c = ME.Engine(S, n_runs=1200, seed=5).score(pl)
    assert abs(a["gain_mean"] - c["gain_mean"]) < 4 * np.hypot(a["gain_se"], c["gain_se"])


def test_gains_only_fall_as_a_squad_fills(rr):
    """The simulator skips a team whose first gain from a player is too small to matter: right only if buying never raises another player's gain."""
    S, E, _ = rr
    rng = np.random.default_rng(2)
    j, worse = E.j, 0
    for _ in range(40):
        t = E.teams[int(rng.integers(0, len(E.teams)))]
        add = [int(x) for x in rng.choice(E.ids, 3, replace=False)]
        p = [int(x) for x in rng.choice(E.ids, 25, replace=False) if x not in add]
        j.set_mix(t.mix / t.mix.sum())
        g0 = j.many([t.squad + [x] for x in p], full_only=True)[1] - j.score(t.squad)
        g1 = j.many([t.squad + add + [x] for x in p], full_only=True)[1] - j.score(t.squad + add)
        worse += int((g1 > g0 + 0.05).sum())
    j.set_mix(E.ctx.mix)
    assert worse <= 8  # of about 900: the overseas limit can make a home player matter more once overseas men are bought


def test_ceiling_is_where_the_replacement_becomes_the_better_buy(rr):
    S, E, pl = rr
    p = max(pl.pids, key=lambda x: pl.limit[x])
    be = E.break_even(pl, p, 300)
    lose = E.replay(pl, lose=(p,), runs=300)[0].mean()
    assert E.replay(pl, win={p: be}, runs=300)[0].mean() >= lose - 1e-9
    g = [x for x in E.bids_from(p) if x > be + 1e-9]
    assert not g or E.replay(pl, win={p: g[0]}, runs=300)[0].mean() < lose
    assert all(pl.limit[x] <= pl.break_even[x] + 1e-9 for x in pl.pids)


def test_walk_away_prices_fit_the_purse_together(rr):
    S, E, pl = rr
    assert set(pl.share) == set(pl.pids)
    assert round(sum(pl.share.values()), 2) <= E.us_team.purse + 1e-9
    assert all(S.prices.base(p) - 1e-9 <= pl.share[p] <= pl.limit[p] + 1e-9 for p in pl.pids)
    even = pl.copy()
    even.share = E.equal_chance(pl.pids, top=pl.limit)
    assert E.replay(pl, runs=300)[0].mean() >= E.replay(even, runs=300)[0].mean() - 0.05  # the split chosen is no worse than the same chance for everybody
    low = E.likely_prices(pl, None)
    assert all(pl.share[p] >= min(low[p], pl.limit[p]) - 1e-9 for p in pl.pids)            # and each walk-away price covers what we are likely to pay


def test_a_walk_away_set_by_the_user_is_kept(rr):
    S, E, _ = rr
    A, _ = S.plan_a()
    q = E.set_walk_aways(E.make_plan(A), runs=200, passes=1, fixed={A[0]: S.prices.base(A[0])})
    assert q.share[A[0]] == q.limit[A[0]] == S.prices.base(A[0]) and round(sum(q.share.values()), 2) <= E.us_team.purse + 1e-9


def test_calibration_was_fitted_on_2024_and_tested_on_2026():
    J = json.load(open(rc.V5 / ME.CAL_FILE, encoding="utf8"))
    C = pd.read_csv(rc.V5 / "s10_market_engine/out/calibration_comparison.csv").set_index(["auction", "model"])
    a, b = C.loc[(2026, "Named rivals by need, set on 2024")], C.loc[(2026, "Price model alone")]
    assert J["kept"] and a.price_error_mean <= b.price_error_mean and a.price_and_sale_error <= 1.01 * b.price_and_sale_error
    assert J["for_2027"]["press"] == 1.0
    for y in ("2024", "2026"):  # the simulated teams spend closer to the real ones than without the money in the room, and within a tenth of their money
        x = J["share_of_money_spent"][y]
        assert abs(x["simulated"] - x["real"]) < min(0.10, abs(x["without_the_room_factor"] - x["real"]))
    g = pd.read_csv(rc.V5 / "s10_market_engine/out/calibration_grid.csv")
    ok = g[g.price_and_sale_error_2024 <= g[g.w == 0].price_and_sale_error_2024.min() + 1e-5]
    best = ok.sort_values("team_log_chance_2024", ascending=False).iloc[0]
    f = J["refit_with_the_room_factor"]
    assert (f["on_2024"]["w"], f["on_2024"]["k"], f["on_2024"]["sigma"]) == (best.w, best.k, best.sigma)
    # the setting in use was not reopened: the rule's own choices are better than it by less than three times the noise of the figure that decides
    assert all(f[k]["log_chance_to_true_buyers"] - f[k]["the_kept_setting_there"] < 3 * f["noise_of_the_log_chance"] for k in ("on_2024", "on_both"))
    chk = pd.read_csv(rc.V5 / "s10_market_engine/out/past_squads_check.csv")
    s = chk[chk.auction == 2026]
    assert abs(s.squad_rebuilt.sum() - s.squad_on_record.sum()) <= 5
