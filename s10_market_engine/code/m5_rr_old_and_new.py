"""What the joined engine changes for Rajasthan Royals: the submitted Round 2 plan, the plan of the Round 2 method in squad mode, and the plan of the
new engine, each played in the old simulator and in the new one (Model).

  old simulator  a rival's last bid is a market price; the buyer is drawn by his gain at the start (lib/squad_sim.py, the Round 2 method)
  new simulator  each team bids by its own need and purse (lib/market_engine.py)

The submitted Round 2 files are only read. Writes out/rr_plans_old_and_new.csv, out/rr_players_old_and_new.csv and out/RR_OLD_AND_NEW.md.

    .venv/Scripts/python -X utf8 s10_market_engine/code/m5_rr_old_and_new.py"""
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("RR_ROOT", str(ROOT))
for p in (ROOT / "lib", ROOT):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import market as MK  # noqa: E402
import market_engine as ME  # noqa: E402
import squad_config as Q  # noqa: E402
from squad_bench import Context, World  # noqa: E402
from squad_search import Search, need_rule  # noqa: E402
from squad_sim import simulate  # noqa: E402
from squad_value import three_lens  # noqa: E402

OUT = ROOT / "s10_market_engine" / "out"


def main(n_runs=MK.N_RUNS):
    t0 = time.time()
    s = Q.load(Q.RR_DEFAULT)
    ctx = Context(World(), s)
    A = three_lens(ctx)
    S = Search(ctx, A, three_lens(ctx, "sum"), need_rule(ctx, A))
    by = {v: k for k, v in S.name.items()}

    # the submitted plan, from the Round 2 files: players, walk-away prices and named alternatives
    r2 = pd.read_csv(ROOT / "s7_optimiser/out/FINAL8_final_plan.csv")
    r2_sum = json.load(open(ROOT / "s7_optimiser/out/FINAL8_final_summary.json", encoding="utf8"))
    r2_p = pd.read_csv(ROOT / "s6_auction_sim/out/FINAL8_sim_p_buy.csv", index_col=0).iloc[:, 0]
    r2_pol = pd.read_csv(ROOT / "s6_auction_sim/out/FINAL8_sim_policy_summary.csv").iloc[0]
    sub = tuple(sorted(r2.pid.astype(int)))
    name = lambda t: by[re.sub(r" \(₹.*", "", t)]  # noqa: E731
    sub_alts = {int(r.pid): [name(r.alt_1), name(r.alt_2)] for r in r2.itertuples()}
    sub_walk = dict(zip(r2.pid.astype(int), r2.walk_away_cr))

    # the Round 2 method in squad mode
    B, vb, _ = S.best_value()
    old, _ = S.plan_a(starts=[B])
    old_walk = {p: v[0] for p, v in S.walk_aways(old, "anchor").items()}

    # the new engine
    E = ME.Engine(S, n_runs=n_runs)
    C, _ = S.plan_c(vb, S.best_value("val_sum")[1])
    sol = E.solve({"A": old, "B": B, "C": C}, S.top_plans(starts=[x for x in (old, B, C) if x]))
    new_plan, new_sc = sol["plans"]["A"]
    new = new_plan.pids

    def in_old(pids, walk, alts=None):
        """The old simulator with these walk-away prices: (summary row, chance for each target)."""
        W = {p: (walk[p], "given") for p in pids}
        T = S.table(pids, None, None, W, alts=alts) if alts else S.table(pids, "anchor", "gain", W)
        summ, pb, _, _, _ = simulate(S, {"A": T}, n_runs=n_runs)
        return summ.iloc[0], pb[pb.kind == "Target"].set_index("pid").chance_simulated

    def in_new(plan):
        sc = E.score(plan)
        af, hot = E.after_auction(sc), E.hot_room(plan, sol["hot_factor"])
        return sc, af, hot["gain_mean"]

    as_sent = ME.Plan(sub, sub_walk, sub_alts, {q: MK.snap_down(round(S.price[q] * 1.25, 2), S.prices.base(q)) for v in sub_alts.values() for q in v})
    reset = E.set_walk_aways(E.make_plan(sub))
    old_in_new = E.set_walk_aways(E.make_plan(old))
    new_walk_old = {p: new_plan.walk_away(p) for p in new}

    rows, chance = [], {}
    for label, pids, walk, alts, plan in (("Submitted Round 2 plan, its own walk-away prices", sub, sub_walk, sub_alts, as_sent), ("Submitted Round 2 plan, walk-away prices set again", sub, None, None, reset),
                                          ("Round 2 method in squad mode", old, old_walk, None, old_in_new), ("New engine", new, new_walk_old, {p: new_plan.repl[p] for p in new}, new_plan)):
        sc, af, hot = in_new(plan)
        row = {"plan": label, "players": ", ".join(S.name[p] for p in pids), "cost_at_expected_prices_cr": round(sum(S.price[p] for p in pids), 2), "gain_if_all_won": S.gain(pids)}
        if walk:
            o, ch = in_old(pids, walk, alts)
            row.update(old_gain=o.gain_mean, old_spend_cr=o.spend_mean_cr)
            chance[label] = ch
        row.update(new_gain=sc["gain_mean"], new_gain_error=sc["gain_se"], new_gain_worst_tenth=sc["gain_p10"], new_spend_cr=sc["spend_mean"], new_hot_room_gain=hot, new_first_after_auction=af["first"], new_mean_rank_after_auction=af["mean_rank"])
        rows.append(row)
        chance[label + " (new)"] = sc["players"][sc["players"].kind == "Target"].set_index("pid")
    R = pd.DataFrame(rows)
    R.round(4).to_csv(OUT / "rr_plans_old_and_new.csv", index=False)

    pl = []
    ks = list(R.plan)
    for p in sorted(set(sub) | set(old) | set(new), key=lambda p: -S.singles()[p]):
        d = {"player": S.name[p], "expected_price_cr": S.price[p], "in_submitted_plan": p in sub, "in_round_2_method_plan": p in old, "in_new_plan": p in new}
        if p in sub:
            d.update(submitted_walk_away_cr=sub_walk[p], submitted_chance_round_2_simulation=float(r2_p[S.name[p]]), submitted_chance_new_simulator=float(chance[ks[0] + " (new)"].chance_simulated[p]))
        if p in old:
            d.update(round_2_method_walk_away_cr=old_walk[p], round_2_method_chance=float(chance[ks[2]][p]))
        if p in new:
            x = chance[ks[3] + " (new)"].loc[p]
            d.update(new_walk_away_cr=new_plan.walk_away(p), new_ceiling_cr=new_plan.limit[p], new_break_even_cr=new_plan.break_even[p], new_chance=float(x.chance_simulated), new_likely_price_cr=x.price_paid_mean_cr, new_beaten_most_by=x.beaten_most_by, new_beaten_share=x.beaten_most_by_share)
        pl.append(d)
    P = pd.DataFrame(pl)
    P.round(4).to_csv(OUT / "rr_players_old_and_new.csv", index=False)

    # checks against the Round 2 files, by another route
    chk = [("Submitted plan: cost at expected prices", R.cost_at_expected_prices_cr[0], r2_sum["final_cost_mean_prices"], 0.005),
           ("Submitted plan: gain if every target is won (mean of both rating sets)", R.gain_if_all_won[0], (r2_sum["b12_gain_v5"] + r2_sum["b12_gain_v42"]) / 2, 0.001),
           ("Submitted plan: mean spend in the old simulator against the Round 2 simulation", R.old_spend_cr[0], float(r2_pol.spend_mean), 0.6),
           ("Submitted plan: mean chance of its targets in the old simulator against the Round 2 simulation", float(chance[ks[0]].mean()), float(r2_p[[S.name[p] for p in sub]].mean()), 0.03)]
    f = lambda x, n=2: "" if x is None or pd.isna(x) else f"{x:.{n}f}"  # noqa: E731
    c = lambda x: "" if x is None or pd.isna(x) else f"₹{x:.2f}"  # noqa: E731
    pc = lambda x: "" if x is None or pd.isna(x) else f"{x:.0%}"  # noqa: E731
    L = ["# Rajasthan Royals: old engine and new engine (Model)", "", "Money is in ₹ crore. The submitted Round 2 entry is not changed; its files are only read here.", "",
         "## Plans", "", "| Plan | Players | Cost at expected prices | Gain if every target is won | Old simulator: mean gain, mean spend | New simulator: mean gain (error) | New: worst tenth | New: mean spend | New: hot room gain | New: 1st after the auction |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        L.append(f"| {r.plan} | {r.players} | {c(r.cost_at_expected_prices_cr)} | {f(r.gain_if_all_won)} | {'' if pd.isna(r.old_gain) else f(r.old_gain) + ', ' + c(r.old_spend_cr)} | {f(r.new_gain)} ({f(r.new_gain_error)}) | {f(r.new_gain_worst_tenth)} | {c(r.new_spend_cr)} | {f(r.new_hot_room_gain)} | {pc(r.new_first_after_auction)} |")
    L += ["", f"All plans are played on the provisional pool of Round 2, because two players of the submitted plan are not on the official list (see s11_official_list/out/PLANS_ON_THE_LIST.md). The new walk-away prices fit the purse together. Hot room: market prices {sol['hot_factor']:.2f} times as high. The new plan settled after {sol['info']['repeats']} rounds between the plan search and the simulator (at most {ME.MAX_REPEATS}).", "",
          "## Players", "", "| Player | Average price if sold | Submitted: walk-away, chance | Round 2 method: walk-away, chance | New: walk-away, chance | New: likely price | New: with saved money, up to | New: beaten most by |", "|---|---|---|---|---|---|---|---|"]
    g = lambda a, b: "" if a is None or pd.isna(a) else f"₹{a:.2f}, {b:.0%}"  # noqa: E731
    for r in P.itertuples():
        L.append(f"| {r.player} | {c(r.expected_price_cr)} | {g(r.submitted_walk_away_cr, r.submitted_chance_round_2_simulation)} | {g(r.round_2_method_walk_away_cr, r.round_2_method_chance)} | {g(r.new_walk_away_cr, r.new_chance)} | {c(r.new_likely_price_cr)} | {c(r.new_ceiling_cr)} | {r.new_beaten_most_by + f' ({r.new_beaten_share:.0%})' if isinstance(r.new_beaten_most_by, str) and r.new_beaten_most_by else ''} |")
    L += ["", "## Plans as good as the new one", "", "| Plan | Mean gain | Gap to the new plan | Error of the gap |", "|---|---|---|---|"]
    for r in E.played(sol).head(6).itertuples():
        L.append(f"| {r.players}{' (chosen)' if r.chosen else ''} | {r.mean_gain:.2f} | {r.gap_to_chosen:+.3f} | {r.error_of_the_gap:.3f} |")
    L += ["", "A gap within twice its error is no real difference.", "", "## Checks", "", "| Check | Here | Round 2 files | Status |", "|---|---|---|---|"]
    for t, a, b, tol in chk:
        L.append(f"| {t} | {a:.3f} | {b:.3f} | {'PASS' if abs(a - b) <= tol else 'WARN'} |")
    L += ["", f"Time: {time.time() - t0:.0f} s.", ""]
    (OUT / "RR_OLD_AND_NEW.md").write_text("\n".join(L), encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
