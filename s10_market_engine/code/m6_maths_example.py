"""Worked figures for the maths guide, chapter on the joined engine. Every figure is worked out twice: by the engine, and by plain arithmetic here.

  one lot       a simulated auction in which the star target comes up first: each rival's bid by hand, the highest, the second-highest and the price
  one limit     the star target's ceiling and break-even price from the replayed auctions, and the split of the purse
  one chance    the share of auctions in which the price to beat is within the limit, against the full simulation

Writes out/maths_joined_engine.json (figures and checks). Run after m3, m4 and m5.

    .venv/Scripts/python -X utf8 s10_market_engine/code/m6_maths_example.py"""
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("RR_ROOT", str(ROOT))
for p in (ROOT / "lib", ROOT):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import ipl_rules as IR  # noqa: E402
import market as MK  # noqa: E402
import market_engine as ME  # noqa: E402
import squad_config as Q  # noqa: E402
from squad_bench import Context, World  # noqa: E402
from squad_search import Search, need_rule  # noqa: E402
from squad_value import three_lens  # noqa: E402

OUT = ROOT / "s10_market_engine" / "out"


def main():
    s, w_ = Q.load(Q.RR_OFFICIAL), World()
    w_.use_list(s.cfg["auction_list"])
    ctx = Context(w_, s)
    A = three_lens(ctx)
    S = Search(ctx, A, three_lens(ctx, "sum"), need_rule(ctx, A))
    E = ME.Engine(S)
    B, vb, _ = S.best_value()
    C, _ = S.plan_c(vb, S.best_value("val_sum")[1])
    old, _ = S.plan_a(starts=[B])
    sol = E.solve({"A": old, "B": B, "C": C}, S.top_plans(starts=[x for x in (old, B, C) if x]))
    plan, sc = sol["plans"]["A"]
    star = max(plan.pids, key=lambda p: plan.share[p])
    i, nm = E.pos[star], S.name[star]
    d, cal, base = E.draws, E.cal, S.prices.base(star)
    checks = []

    # ---------------------------------------------------------------- one lot by hand
    # the first lot of the auction that shows the arithmetic well: the rivals still have their starting squads and purses
    R = E.rivals_alone()
    bids = None
    riv = [t for t in E.teams if t.name != E.us_team.name and t.slots > 0]
    money, value = sum(t.purse for t in riv), float(E.ev.sum()) / MK.TICKS_PER_CRORE
    heat = min(4.0, max(0.25, E.room_scale * money / value)) if E.press else 1.0
    cand = sorted((p for p in E.ids if S.name[p] != ""), key=lambda p: -S.price[p])
    cand = [p for p in cand if (d.ORDER[:, 0] == E.pos[p]).any()]
    i = E.pos[cand[0]]
    nm1, lot_pid, base = S.name[cand[0]], cand[0], S.prices.base(cand[0])
    first = np.flatnonzero((d.ORDER[:, 0] == i) & (d.MK[:, i] > E.base[i]))
    for r in first:
        m0 = d.MK[r, i] / MK.TICKS_PER_CRORE
        can = [t for t in E.teams if t.can_take(S.os[lot_pid]) and t.max_bid >= base]
        n, rows = len(can), []
        for k, t in enumerate(E.rivals):
            if t not in can:
                rows.append({"team": t.name, "can_bid": False, "bid_cr": 0.0})
                continue
            rate = cal["k"] * t.purse / t.slots                                    # rupees per strength point: its own money per open slot
            gain = max(0.0, float(E.gain_table[k, i]))
            need = rate * gain
            opinion = math.exp(cal["sigma"] * (float(d.EPS[r, i, k]) - float(E.q2[n])))
            market = max(m0 * heat, base) * opinion if heat >= 1 else m0 * heat * opinion
            raw = cal["w"] * need + (1 - cal["w"]) * market
            raw = max(raw, base) if market >= base - 1e-9 else raw                 # a team the market says is interested pays at least the base price
            top = min(raw, t.max_bid)
            bid = 0.0 if top < base - 1e-9 else IR.snap_down(round(math.floor(top * 20 + 1e-6) / 20, 2), base)
            rows.append({"team": t.name, "can_bid": True, "purse_cr": t.purse, "slots": t.slots, "held": t.held, "kept_back_cr": MK.reserve(t.min_squad, t.held + 1), "max_bid_cr": t.max_bid, "gain_points": gain, "rupees_per_point_cr": rate,
                         "need_part_cr": need, "opinion": opinion, "market_part_cr": market, "blend_cr": raw, "bid_cr": bid})
        o = sorted(rows, key=lambda x: -x["bid_cr"])
        if o[2]["bid_cr"] > base and 4 <= o[1]["bid_cr"] <= 18 and o[0]["bid_cr"] > o[1]["bid_cr"] + 0.2:
            bids = (r, m0, n, o)
            break
    r, m0, n, o = bids
    price = min(round(IR.next_bid(o[1]["bid_cr"]), 2), o[0]["bid_cr"])
    eng = {"highest_bid_cr": float(MK.to_crore(R["rival_bid"][r, i])), "team": E.teams[int(R["rival"][r, i])].name, "price_cr": float(MK.to_crore(R["price"][r, i])), "buyer": E.teams[int(R["owner"][r, i])].name}
    checks += [("Highest rival bid on the lot", o[0]["bid_cr"], eng["highest_bid_cr"]), ("Price one step above the second-highest bid", price, eng["price_cr"]),
               ("Buyer of the lot", o[0]["team"], eng["buyer"])]
    ours = round(IR.next_bid(o[0]["bid_cr"]), 2)
    checks.append(("What we would have to pay for him", ours, float(E.bids_to_beat(lot_pid)[r])))
    lot = {"auction_number": int(r) + 1, "player": nm1, "base_cr": base, "market_price_cr": m0, "rivals_money_cr": money, "market_value_cr": value, "room_scale": E.room_scale, "room_factor": heat, "teams_that_can_bid": n, "expected_second_of_n": float(E.q2[n]), "bids": o, "second_cr": o[1]["bid_cr"], "price_cr": price, "buyer": o[0]["team"],
           "we_would_pay_cr": ours, "is_target": lot_pid in plan.pids}
    base = S.prices.base(star)

    # ---------------------------------------------------------------- his limit
    w, be = plan.limit[star], plan.break_even[star]  # ceiling and break-even price
    lose = float(E.replay(plan, lose=(star,))[0].mean())
    nxt = round(IR.next_bid(be), 2)
    at = [{"price_cr": x, "strength_if_we_have_him": float(E.replay(plan, win={star: x})[0].mean())} for x in sorted({round(MK.snap_down(float(sc["players"].set_index("pid").price_paid_mean_cr[star]), base), 2), w, be, nxt}) if x <= E.us_team.max_bid + 1e-9]
    lim = []
    for x in sorted({MK.snap_down(x, base) for x in (plan.share[star] * .5, plan.share[star], w, be)}):
        q = plan.copy()
        q.limit[star] = x
        g, sp, _ = E.replay(q)
        lim.append({"limit_cr": x, "chance": E.curve(star, x)[0], "mean_gain": float(g.mean()), "mean_spend_cr": float(sp.mean())})
    g0 = {x["limit_cr"]: x["mean_gain"] for x in lim}
    checks += [("At the ceiling at most 0.01 points are given up (on all 2,000 auctions; set on 600)", bool(g0[be] - g0[w] <= ME.GIVE_UP + 0.02), True)]
    even = plan.copy()
    even.share = E.equal_chance(plan.pids, top=plan.limit)
    split = []
    for title, q in (("The split used", plan), ("The same chance for every target", even)):
        g, sp, _ = E.replay(q)
        split.append({"split": title, "shares_cr": {S.name[p]: q.share[p] for p in sorted(plan.pids, key=lambda p: -plan.share[p])}, "total_cr": round(sum(q.share.values()), 2), "mean_gain": float(g.mean())})
    fixed_ = plan.copy()
    fixed_.limit = dict(plan.share)
    split.append({"split": "The split used, if saved money did not move on", "shares_cr": split[0]["shares_cr"], "total_cr": split[0]["total_cr"], "mean_gain": float(E.replay(fixed_)[0].mean())})
    checks += [("The walk-away prices fit the purse together", bool(split[0]["total_cr"] <= s.purse + 1e-9), True)]

    # ---------------------------------------------------------------- his chance
    pay = E.bids_to_beat(star)
    w = plan.share[star]
    k = int((pay <= w + 1e-9).sum())
    full = float(sc["players"].set_index("pid").chance_simulated[star])
    formula = S.p_win(star, w)
    chance = {"limit_cr": w, "auctions_within_limit": k, "auctions": len(pay), "chance_from_rival_bids": k / len(pay), "chance_full_simulation": full, "chance_formula_market_prices": float(formula)}
    checks.append(("Chance from the rival bids, counted by hand", round(sum(1 for x in pay if x <= w + 1e-9) / len(pay), 4), round(E.curve(star, w)[0], 4)))

    ok = [{"check": a, "by_hand": b, "engine": c, "passed": bool(b == c if isinstance(b, (str, bool)) else abs(b - c) < 5e-3)} for a, b, c in checks]
    J = {"setting": cal, "plan": [S.name[p] for p in plan.pids], "rounds": sol["info"]["history"], "lot": lot,
         "split": split, "purse_cr": s.purse, "limit": {"player": nm, "walk_away_cr": plan.share[star], "ceiling_cr": plan.limit[star], "break_even_cr": be, "replacements": [S.name[q] for q in plan.repl[star]], "strength_if_lost": lose, "at_price": at, "limits": lim}, "chance": chance,
         "summary": {"gain": sc["gain_mean"], "gain_se": sc["gain_se"], "p10": sc["gain_p10"], "spend": sc["spend_mean"], "hot": sol["hot"]["A"], "hot_factor": sol["hot_factor"], "first": sol["after"]["A"]["first"]},
         "coherence": [{"test": x.test, "result": x.result, "passed": bool(x.passed)} for x in sol["coherence"].itertuples()], "checks": ok}
    json.dump(J, open(OUT / "maths_joined_engine.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: J[k] for k in ("lot", "limit", "chance", "checks")}, indent=1, ensure_ascii=False))
    print("ALL PASS" if all(x["passed"] for x in ok) else "SOME FAIL")


if __name__ == "__main__":
    main()
