"""Dry run 1: RR's own squad must reproduce Round 2 figure for figure: ranks before the auction, the plan search on the main quality
measure, the fallback plan, the Dream 6 and the team gains."""
import json
import re

import numpy as np
import pandas as pd
import pytest

import rr_common as rc
import squad_config as Q
from squad_bench import DEPTS, Context, World
from squad_search import Search, need_rule
from squad_value import three_lens

O = rc.V5 / "s7_optimiser" / "out"
J = lambda f: json.load(open(O / f, encoding="utf8"))  # noqa: E731


@pytest.fixture(scope="module")
def rr():
    ctx = Context(World(), Q.load())
    A, B = three_lens(ctx, "primary"), three_lens(ctx, "sum")
    return ctx, A, B, Search(ctx, A, B, need_rule(ctx, A))


def test_default_config_holds_the_round_2_limits():
    s = Q.load()
    assert (s.purse, s.slots, s.os_slots, s.held, s.overseas_held) == (rc.PURSE_CR, rc.MAX_BUYS, rc.MAX_OS_BUYS, 19, 5)
    assert s.cfg["salaries_committed_cr"] == rc.COMMITTED_CR and set(s.pids) == set(rc.RR_IDS)
    assert set(s.players[s.players.overseas].pid) == rc.RR_OS and not s.problems and not s.warnings


def test_ranks_before_and_after(rr):
    ctx = rr[0]
    plans = {"FINAL8": "FINAL8_final_plan.csv", "FINAL7": "FINAL7_final_plan.csv", "FINAL7B": "FINAL7B_final_plan.csv", "DREAM6": "dream6_plan.csv"}
    for tag, f in plans.items():
        ref = pd.read_csv(O / f"{tag}_rr_vs_all10_before_after.csv")
        ids = pd.read_csv(O / f).pid.astype(int).tolist()
        for state, plan in (("before", []), ("after", ids)):
            st = ctx.state(plan)
            for e in ("v5", "v42"):
                r = ref[(ref.engine == e) & (ref.rr_state == state)].iloc[0]
                assert abs(st.expected[e] - r.rr_expected) < 6e-4 and abs(st.full[e] - r.rr_full) < 6e-4
                assert st.rank_expected[e] == r.rr_rank_expected and st.rank_full[e] == r.rr_rank_full
                assert {d: st.loc[e, f"rank_{d}"] for d in DEPTS} == {d: r[f"rank_{d}"] for d in DEPTS}


def test_player_values(rr):
    for A, tag in ((rr[1], "X4"), (rr[2], "X1")):
        R = pd.read_csv(O / f"{tag}_main_three_lens_pool.csv").set_index("pid").loc[A.pid]
        for c in ("price", "fit", "lens_fit", "lens_quality", "lens_market", "blend", "value_above_floor"):
            assert np.nanmax(np.abs(A[c].to_numpy(float) - R[c].to_numpy(float))) < 1e-9, c
        assert (A.role.to_numpy() == R.role.to_numpy()).all() and (A.late_pace.to_numpy() == R.gap_bowler.to_numpy()).all()
        s = J(f"{tag}_main_summary.json")
        assert abs(A.attrs["rate"] - s["market_pts_per_cr"]) < 6e-5 and abs(A.attrs["calibration"]["b"] - s["calibration"]["b"]) < 6e-5


def test_plan_search(rr):
    S = rr[3]
    ref = J("FINAL6_final_summary.json")
    E = S.enumerate_band()
    assert len(E) == ref["n_within_tol"] == 261 and round(E.value.max(), 4) == ref["best_value"]
    B, vb, proved = S.best_value()  # the integer programme over the whole pool finds the same best plan
    assert proved and round(vb, 4) == ref["best_value"] and {S.name[p] for p in B} == set(ref["best_value_plan"].split(" + "))
    g = S.gains(list(E.pids))
    i = min(range(len(E)), key=lambda i: (-round(g[i][2], 2), -E.value[i], -S.p_within(E.pids[i])))
    assert {S.name[p] for p in E.pids[i]} == set(ref["final_plan"].split(" + ")) and round(E.value[i], 4) == ref["final_value"]
    assert (round(g[i][0], 3), round(g[i][1], 3)) == (ref["b12_gain_v5"], ref["b12_gain_v42"])
    assert abs(S.p_within(E.pids[i]) - ref["p_within_purse"]) < 0.01  # exact sum here, 20,000 draws in Round 2


def test_plan_c_is_the_round_2_fallback(rr):
    S = rr[3]
    _, vb, _ = S.best_value()
    _, vs, _ = S.best_value("val_sum")
    C, info = S.plan_c(vb, vs)
    ref = pd.read_csv(O / "FINAL7_final_plan.csv").set_index("pid")
    assert set(C) == set(ref.index)
    T = S.table(C, "value", "value").set_index("pid")
    for p in C:
        assert T.expected_price_cr[p] == ref.expected_price_cr[p] and T.walk_away_cr[p] == ref.walk_away_cr[p]
        assert [T.alt_1[p], T.alt_2[p]] == [re.sub(r" \(₹.*$", "", x) for x in (ref.alt_1[p], ref.alt_2[p])]


def test_dream_six(rr):
    S, ref = rr[3], J("dream6_summary.json")
    D, info = S.dream()
    assert {S.name[p] for p in D} == set(ref["players"]) and round(S.gain(D), 3) == ref["b12_gain_mean"] and S.cost(D) == ref["cost_expected_cr"]
    assert round(info["method_a"], 4) == ref["gain_method_A"] and round(info["method_b"], 4) == ref["gain_method_B"]
    T = pd.read_csv(O / "dream6_plan.csv").set_index("pid")
    X = S.table(D, "anchor", "gain", {p: (S.price[p], "") for p in D}).set_index("pid")
    assert all(abs(X.adds_to_strength[p] - T.adds_to_best12_mean[p]) < 1.1e-3 for p in D)


def test_team_gains(rr):
    G = rr[0].team_gains(rr[3].ids)
    R = pd.read_csv(rc.V5 / "s6_auction_sim" / "out" / "team_gain_matrix.csv").set_index("pid").loc[G.index]
    teams = [t for t in R.columns if t != "RR"]
    assert np.abs(G[teams] - R[teams]).to_numpy().max() < 1e-9 and np.abs(G["Given squad"] - R.RR).max() < 1e-3


def test_plan_a_beats_the_submitted_plan_under_the_same_rules(rr):
    S = rr[3]
    A, _ = S.plan_a()
    sub = tuple(pd.read_csv(O / "FINAL8_final_plan.csv").pid.astype(int))
    assert S.ok_plan(A) and S.ok_plan(sub) and S.gain(A) >= S.gain(sub)
    assert abs(S.gain(sub) - J("dream6_summary.json")["planA_b12_gain_mean"]) < 1e-3


def test_chance_of_winning_formula_and_simulation(rr):
    from squad_sim import simulate
    S = rr[3]
    P = pd.read_csv(O / "FINAL8_final_plan.csv").set_index("pid")
    T = S.table(tuple(P.index), "anchor", "value")
    T["walk_away_cr"] = T.pid.map(P.walk_away_cr)
    n2p = {v: k for k, v in S.name.items()}
    for k in ("alt_1", "alt_2"):
        T[k + "_pid"] = T.pid.map(P[k]).map(lambda x: n2p.get(re.sub(r" \(₹.*$", "", str(x)))).astype("Int64")
    S.s.cfg["rival_room"] = "price_model_only"
    try:
        _, pb, _, chk, _ = simulate(S, {"X": T}, value_policy=False)
    finally:
        S.s.cfg["rival_room"] = "nine_real_ipl_2027_rivals"
    ref = pd.read_csv(rc.V5 / "s6_auction_sim/out/FINAL8_sim_p_buy.csv", index_col=0).iloc[:, 0]
    t = pb[pb.kind == "Target"]
    assert np.abs(t.chance_simulated.to_numpy() - t.player.map(ref).to_numpy()).max() < 0.03 and chk["breaches"] == 0
