"""Simulated auctions for a given squad's plans (Model). Market rules as in s6_auction_sim/code/s6c_simulate_three_lens.py:
lots come in base-price sets, highest first, in random order within a set; a lot goes unsold with the price model's chance and then
returns at base price; the top rival's last bid is drawn from the player's price distribution on the IPL bid grid; if he stops at h,
we pay h when we hold that bid, otherwise one step more (each with chance 0.5).

Rival room 'rivals' (default): the rivals are named teams with their own purses, slots and overseas slots. The last bid belongs to one
of them, more often to a team that gains more from the player (Assumption); he cannot bid more than he can afford, and what he buys
comes off his purse. Room 'price_model_only': the last bid is a market price with no named owner (the Round 2 simulation)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import market as MK



def simulate(S, tables, n_runs=2000, seed=MK.SEED, value_policy=True):
    """S: Search; tables: {plan code: plan table}. Returns summary, chance of buying each target, common squads and checks."""
    ctx, s, info = S.ctx, S.s, S.info
    named = s.room == "rivals"
    wanted = {int(x) for T in tables.values() for c in ("pid", "alt_1_pid", "alt_2_pid") for x in T[c].dropna()}
    ids = [p for p in S.ids if S.val[p] > 0 or p in wanted]  # a need-first target may have no three-lens value
    n = len(ids)
    pos = {p: i for i, p in enumerate(ids)}
    base = np.array([float(info.base_cr[p]) for p in ids])
    ps = np.array([float(info.p_sold[p]) if pd.notna(info.p_sold[p]) else 0.9 for p in ids])
    osea = np.array([S.os[p] for p in ids])
    val = np.array([S.val[p] for p in ids])
    rng = np.random.default_rng(seed)
    H = np.zeros((n_runs, n))
    for i, p in enumerate(ids):
        v, w = S.dist(p)
        H[:, i] = rng.choice(v, size=n_runs, p=w)
    H[rng.random((n_runs, n)) > ps] = np.nan
    HOLD = rng.random((n_runs, n)) < 0.5
    ORDER = np.argsort(-base[None, :] * 1000 + rng.random((n_runs, n)), axis=1)
    teams = list(ctx.room.index)
    G = S.team_gains().loc[ids, teams].to_numpy() + 0.1 if named else None
    PICK = rng.random((n_runs, n))
    nxt = {}

    def step(h):
        h = float(h)
        if h not in nxt:
            nxt[h] = MK.next_bid(h)
        return nxt[h]

    pol = {}
    for code, T in tables.items():
        tg = {int(r.pid): float(r.walk_away_cr) for r in T.itertuples()}
        lad = {int(r.pid): [int(x) for x in (r.alt_1_pid, r.alt_2_pid) if pd.notna(x)] for r in T.itertuples()}
        pol[code] = ("target", tg, lad)
    if value_policy:
        pol["Value bidding"] = ("value", {}, {})
    needs = S.rule["needs"]
    rows, paid_all, squads = [], [], []
    for code, (kind, tg, lad) in pol.items():
        for r in range(n_runs):
            sq, sp, nos, nb, roles, unsold = [], 0.0, 0, 0, dict(S.have), []
            limit = dict(tg)
            if named:
                purse = ctx.room.purse_cr.to_numpy(float).copy()
                slots = ctx.room.open_slots.to_numpy(int).copy()
                oslots = ctx.room.open_os_slots.to_numpy(int).copy()
                held = ctx.room.held.to_numpy(int).copy()

            def can(i):
                p = ids[i]
                return (len(sq) < s.slots and not (osea[i] and nos >= s.os_slots) and roles.get(S.role[p], 0) < S.rule["max_per_role"]
                        and not (kind == "value" and S.bat[p] and nb >= S.rule["max_batters"]))

            def buy(i, price):
                nonlocal sp, nos, nb
                p = ids[i]
                sq.append(p)
                sp = round(sp + price, 2)
                nos += int(osea[i])
                nb += int(S.bat[p])
                roles[S.role[p]] = roles.get(S.role[p], 0) + 1
                paid_all.append((price, base[i]))
            for i in ORDER[r]:
                h = H[r, i]
                p = ids[i]
                if np.isnan(h):
                    unsold.append(i)
                    continue
                who = -1
                if named:
                    mb = np.where((slots > 0) & ((oslots > 0) | ~osea[i]), purse - MK.MIN_PRICE * np.maximum(0, MK.MIN_SQUAD - held - 1), -1.0)
                    top = mb.max()
                    if top < base[i] - 1e-9:
                        unsold.append(i)
                        continue
                    h = min(h, MK.snap_down(round(float(top), 2), float(base[i]))) if h > top else h
                    w = np.where(mb >= h - 1e-9, G[i], 0.0)
                    who = int(np.searchsorted(np.cumsum(w) / w.sum(), PICK[r, i]))
                W = limit.get(p) if kind == "target" else val[i] / S.rate
                won = False
                if W is not None and can(i):
                    W = min(W, s.max_bid(sp, len(sq)))
                    price = h if HOLD[r, i] and W + 1e-9 >= h else step(h) if W + 1e-9 >= step(h) else None
                    if price is not None:
                        buy(i, price)
                        won = True
                    elif kind == "target" and p in tg:  # target lost: open the first unused alternative at a quarter above his expected price
                        for q in lad[p]:
                            if q not in limit and q in pos:
                                limit[q] = round(S.price[q] * 1.25, 2)
                                break
                if not won and named:
                    purse[who] -= h
                    slots[who] -= 1
                    held[who] += 1
                    oslots[who] -= int(osea[i])
            for i in unsold:  # accelerated round: no rival, base price
                W = limit.get(ids[i]) if kind == "target" else val[i] / S.rate
                if W is not None and can(i) and min(W, s.max_bid(sp, len(sq))) + 1e-9 >= base[i]:
                    buy(i, float(base[i]))
            if len(sq) < s.min_buys:  # compulsory slots: the best-value unsold players at base price
                for i in sorted(unsold, key=lambda i: -val[i]):
                    if len(sq) >= s.min_buys:
                        break
                    if ids[i] not in sq and can(i) and s.max_bid(sp, len(sq)) + 1e-9 >= base[i]:
                        buy(i, float(base[i]))
            squads.append(tuple(sorted(sq)))
            rows.append({"plan": code, "run": r, "buys": len(sq), "spend_cr": sp, "overseas_buys": nos, "value_points": sum(S.val[p] for p in sq),
                         "needs_met": all(sum(p in q["members"] for p in sq) >= q["min"] for q in needs)})
    D = pd.DataFrame(rows)
    D["squad"] = squads
    g = S.gains(squads)
    D["gain"] = [x[2] for x in g]
    D["breach"] = (D.spend_cr > s.purse + 1e-9) | (D.buys > s.slots) | (D.overseas_buys > s.os_slots)
    D["short"] = D.buys < s.min_buys
    q = lambda k: (lambda x: x.quantile(k))  # noqa: E731
    summ = D.groupby("plan", sort=False).agg(runs=("run", "size"), gain_mean=("gain", "mean"), gain_p10=("gain", q(.1)), gain_p90=("gain", q(.9)),
                                             spend_mean_cr=("spend_cr", "mean"), buys_mean=("buys", "mean"), value_mean=("value_points", "mean"),
                                             needs_met_share=("needs_met", "mean"), breaches=("breach", "sum"), below_minimum_squad=("short", "sum")).reset_index()
    pb = []
    for code, (kind, tg, lad) in pol.items():
        sub = D[D.plan == code]
        if kind != "target":
            continue
        T = tables[code].set_index("pid")
        for p in tg:
            x = float(np.mean([p in q for q in sub.squad]))
            pb.append({"plan": code, "pid": p, "player": S.name[p], "kind": "Target", "for_target": S.name[p], "walk_away_cr": tg[p],
                       "chance_formula": float(T.chance_of_winning[p]), "chance_simulated": round(x, 4)})
            for a in lad[p]:
                pb.append({"plan": code, "pid": a, "player": S.name[a], "kind": "Alternative", "for_target": S.name[p], "walk_away_cr": round(S.price[a] * 1.25, 2),
                           "chance_formula": None, "chance_simulated": round(float(np.mean([a in q for q in sub.squad])), 4)})
    top = (D.groupby(["plan", "squad"], sort=False).agg(runs=("run", "size"), gain=("gain", "first"), spend_mean_cr=("spend_cr", "mean")).reset_index()
           .sort_values(["plan", "runs"], ascending=[True, False], kind="stable").groupby("plan", sort=False).head(5))
    top["players"] = top.squad.map(lambda t: ", ".join(S.name[p] for p in t))
    ok = [MK.on_ladder(float(a), float(b)) for a, b in dict.fromkeys(paid_all)]
    chk = {"runs_per_plan": n_runs, "room": s.room, "prices_paid": len(paid_all), "share_on_bid_ladder": float(np.mean(ok)) if ok else 1.0,
           "breaches": int(D.breach.sum()), "below_minimum_squad": int(D.short.sum()), "lots": n}
    return summ, pd.DataFrame(pb), top.drop(columns="squad"), chk, D.drop(columns="squad")
