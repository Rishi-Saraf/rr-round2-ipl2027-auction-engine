"""The plan search and the simulated auctions as one engine (Model). Both read lib/market.py, so they use the same values, rules, prices and teams.

  1. The nine rivals are simulated without us. That gives the highest rival bid for every player in every auction.
  2. The plan search proposes plans, each with replacements.
  3. For each plan the simulator sets the walk-away prices: the price above which buying the target leaves a weaker squad, on average, than
     losing him and going to the best replacement left at that point. The replacements are chosen the same way, by trying them.
  4. Each plan is then played in full: the rivals react to what we buy. It is scored by the mean squad strength after the auction.
  5. The price we pay when we win a player, and the chance of winning him, go back into the plan search, until the chosen plan stays the same.

With the rivals off, or with every price fixed, the simulator gives exactly the plan search's own figures (see `coherence`)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import market as MK
import market_sim as MS

MAX_REPEATS = 5
N_REPL = 2            # replacements named for each target
SHARE_GAIN = 0.003      # strength points: money is moved between two targets only for more than this
GIVE_UP = 0.01        # strength points: a walk-away is the lowest limit that gives up no more than this
CAL_FILE = "s10_market_engine/out/calibration.json"


def calibration(root):
    f = Path(root) / CAL_FILE
    return json.load(open(f, encoding="utf8")) if f.exists() else None


def calibration_facts(root):
    """The test of the rival model on the 2026 auction, for the reports and the deck (from the calibration tables)."""
    f = Path(root) / "s10_market_engine/out/calibration_comparison.csv"
    c = pd.read_csv(f)
    a = c[c.auction == 2026].set_index("model")
    m, p = a.loc["Named rivals by need, set on 2024"], a.loc["Price model alone"]
    spent = (calibration(root) or {}).get("share_of_money_spent") or {}
    return {"price_error_cr": round(float(m.price_error_mean), 3), "price_error_price_model_cr": round(float(p.price_error_mean), 3), "price_and_sale_error_cr": round(float(m.price_and_sale_error), 3),
            "price_and_sale_error_price_model_cr": round(float(p.price_and_sale_error), 3), "chance_given_to_the_true_buyer": round(float(m.team_mean_chance), 3), "even_chance": round(1 / MK.SEATS, 3),
            "share_of_money_spent": {y: {k: round(v, 3) for k, v in d.items()} for y, d in spent.items()}}


class Plan:
    """What our team takes into the room: targets, and replacements that open when a target is lost.
    share   each target's walk-away price. The shares fit the purse together. Money saved on one player moves to the next
    limit   each target's ceiling: the most we pay for him even if money has been saved on the others
    Without shares (a plan of another method) only the limits and the purse bind."""

    def __init__(self, pids, limit, repl=None, repl_limit=None, share=None):
        self.pids = tuple(sorted(int(p) for p in pids))
        self.limit = {int(p): float(limit[p]) for p in self.pids}
        self.share = {int(p): float(v) for p, v in (share or {}).items()}
        self.break_even = {}  # the price above which a target is worth less than his best replacement
        self.repl = {int(p): [int(q) for q in (repl or {}).get(p, [])] for p in self.pids}
        self.repl_limit = {int(q): float(v) for q, v in (repl_limit or {}).items()}

    def copy(self):
        q = Plan(self.pids, self.limit, self.repl, self.repl_limit, self.share)
        q.break_even = dict(self.break_even)
        return q

    def walk_away(self, p):
        return self.share.get(p, self.limit[p])


class Engine:
    def __init__(self, S, n_runs=MK.N_RUNS, seed=MK.SEED, setting=None, passed=()):
        """passed: players who have already come up and gone unsold (auction day). They come back last, and no rival is interested (Assumption)."""
        self.S, self.ctx, self.s, self.n_runs, self.seed = S, S.ctx, S.s, int(n_runs), seed
        cal = setting or (calibration(S.ctx.w.root) or {}).get("for_2027")
        if cal is None:
            raise FileNotFoundError(f"{CAL_FILE} is missing. Run s10_market_engine/code/m3_calibrate.py first.")
        self.cal = cal
        self.ids = list(S.ids)
        self.pos = {p: i for i, p in enumerate(self.ids)}
        L = len(self.ids)
        self.rivals = self.ctx.rival_teams()
        self.us_team = self.ctx.our_team()
        self.teams = self.rivals + [self.us_team]
        self.us = len(self.rivals)
        self.base = MK.to_ticks([S.prices.base(p) for p in self.ids])
        self.expected = MK.to_ticks([S.price[p] for p in self.ids])
        self.osea = np.array([S.os[p] for p in self.ids])
        self.up, self.down = MK.ladder_tables()
        j = self.j = self.ctx.sc["v42"]
        self.lotrow = np.array([j.row.get(p, -1) for p in self.ids])
        G, self.B0 = MK.team_gain_table(j, self.teams, self.ids)
        self.gain_table = G                       # what each team would gain from each player at the start (the team gain table)
        self.G0 = np.maximum(G, 0.0)
        mx = max([len(t.squad) for t in self.teams] + [1])
        self.IDX, self.N = np.zeros((len(self.teams), mx), np.int64), np.zeros(len(self.teams), np.int64)
        for i, t in enumerate(self.teams):
            r = [j.row[p] for p in sorted(t.squad) if p in j.row]
            self.IDX[i, :len(r)], self.N[i] = r, len(r)
        names = sorted(set(S.role.values()) | set(S.have))
        self.rolepos = {r: k for k, r in enumerate(names)}
        self.role = np.array([self.rolepos[S.role[p]] for p in self.ids])
        self.have = np.array([S.have.get(r, 0) for r in names])
        self.bat = np.array([S.bat[p] for p in self.ids])
        self.worth = np.array([S.val[p] for p in self.ids])
        self.sets, self.order_note = self._sets()
        passed = {int(p) for p in passed}
        if passed:
            key = np.array([float(x) for x in (self.sets if self.sets is not None else -self.base)])
            self.sets = np.where([p in passed for p in self.ids], key.max() + 1.0, key)
        self.draws = MS.Draws(self.n_runs, self.base, [(MK.to_ticks(S.prices.dist(p)[0]), S.prices.dist(p)[1]) for p in self.ids], [0.0 if p in passed else S.prices.sold(p) for p in self.ids],
                              len(self.teams), seed, self.sets)
        self.ev = np.array([float(S.prices.dist(p)[0] @ S.prices.dist(p)[1]) * S.prices.sold(p) * (0.0 if p in passed else 1.0) for p in self.ids]) * MK.TICKS_PER_CRORE  # market value of each lot
        self.press, self.room_scale = float(cal.get("press", 0.0)), self._room_scale()
        self.q2 = MS.second_of(len(self.teams))
        self.lam = float(cal["k"]) if cal["own_money"] else float(cal["k"]) * MK.TICKS_PER_CRORE * self.league_money_per_slot()
        self.minp = int(MK.to_ticks(MK.MIN_PRICE))
        self._rivals_alone = None
        self.paid, self.win = {}, {}  # what the simulator last said we pay when we win a target, and how often we win him
        self.seconds = {}

    def league_money_per_slot(self):
        return sum(t.purse for t in self.teams) / max(1, sum(t.slots for t in self.teams))

    def _room_scale(self):
        """The room factor is (money of the rivals who can still buy x this scale) / (market value of the players still to come). The scale makes it
        all the teams' money against all the players at the start: it allows for our own purse, and for the players on the list whom the simulator
        cannot bring up (no record in the data, or no recent match), who will take some of the money."""
        P, act = self.ctx.w.price, self.ctx.w.pool
        act = set(act[(act.active_12m == True) & act.pid.notna()].pid.astype(int))  # noqa: E712
        v = P.p_sold * P.mean_price_if_sold
        seen = float(v[P.pid.isin(act)].sum() / v.sum()) if v.sum() > 0 else 1.0
        riv, own = sum(t.purse for t in self.rivals if t.slots > 0), self.us_team.purse if self.us_team.slots > 0 else 0.0
        return seen * (riv + own) / riv if riv > 0 else 1.0

    def _sets(self):
        """Set number of each lot (from the pool), and how the order is described."""
        d = self.ctx.w.pool
        key = d[d.pid.notna() & d.set_no.notna()].drop_duplicates("pid").set_index("pid").set_no.astype(float) if "set_no" in d.columns else pd.Series(dtype=float)
        if not len(key):
            return None, "Base-price sets, highest first, in random order within a set (Assumption: this pool has no official sets)"
        last = float(key.max()) + 1
        return np.array([float(key.get(p, last)) for p in self.ids]), "The set order of the official auction list (Data), in random order within a set (Assumption)"

    # ---------------------------------------------------------------- one set of simulated auctions
    def arrays(self, plan):
        L = len(self.ids)
        lim, altl, altn, share = np.zeros(L, np.int64), np.zeros(L, np.int64), np.full((L, max(1, N_REPL * 2)), -1, np.int64), np.zeros(L, np.int64)
        if plan is not None:
            for p in plan.pids:
                lim[self.pos[p]] = int(MK.to_ticks(plan.limit[p]))
                share[self.pos[p]] = int(MK.to_ticks(plan.share.get(p, 0.0)))
                for a, q in enumerate(plan.repl[p][:altn.shape[1]]):
                    altn[self.pos[p], a] = self.pos[q]
            for q, v in plan.repl_limit.items():
                altl[self.pos[q]] = int(MK.to_ticks(v))
        return lim, altl, altn, share

    def play(self, plan=None, room=MS.ROOM_LIVE, runs=None, draws=None, weight=None):
        """The whole auction, rivals reacting. plan None: our team stays away."""
        d, T, j = draws or self.draws, self.teams, self.j
        k = slice(None if runs is None else runs)
        lim, altl, altn, share = self.arrays(plan)
        w = self.cal["w"] if weight is None else weight
        r = MS.run(d.ORDER[k], d.MK[k], d.ATB[k], d.EPS[k], d.TIE[k], self.base, self.osea, self.lotrow, self.expected,
                   MK.to_ticks([t.purse for t in T]), np.array([t.slots for t in T]), np.array([t.os_slots for t in T]), np.array([t.held for t in T]), np.array([t.min_squad for t in T]),
                   self.IDX, self.N, self.B0, self.G0, np.array([t.mix / t.mix.sum() for t in T]), j.M, j.isos, j.W, j.kl, j.taus, j.pw, j.max_os, j.size, self.up, self.down, self.minp,
                   float(w), self.lam, bool(self.cal["own_money"]), float(self.cal.get("money_power", 0.0)), self.league_money_per_slot() * MK.TICKS_PER_CRORE, float(self.cal["sigma"]), self.q2, MS.BLEND_GATED, room, self.us, lim, altl, altn, self.role, self.bat,
                   self.S.rule["max_per_role"], self.S.rule["max_batters"], self.have, self.worth, share, self.ev, float(self.room_scale), self.press)
        return dict(zip(("owner", "price", "rival_bid", "rival", "seen", "end"), r))

    def squads(self, res):
        """The players we bought in each auction, and what we spent."""
        mine = res["owner"] == self.us
        a = np.array(self.ids)
        return [tuple(sorted(a[m].tolist())) for m in mine], MK.to_crore(np.where(mine, res["price"], 0).sum(1))

    def rivals_alone(self):
        """The highest rival bid for every player in every auction when we stay away: the price we would have to beat."""
        if self._rivals_alone is None:
            t = time.time()
            self._rivals_alone = self.play(None)
            self.seconds["rivals simulated without us"] = round(time.time() - t, 1)
        return self._rivals_alone

    # ---------------------------------------------------------------- our own buying against known rival bids (fast)
    def replay(self, plan, win=None, lose=(), runs=None):
        """win: {player: price we get him at}; lose: players we do not get. Returns the mean strength gain of the squads we end with."""
        H = self.rivals_alone()["rival_bid"]
        k = slice(None if runs is None else runs)
        lim, altl, altn, share = self.arrays(plan)
        fm, fp = np.zeros(len(self.ids), np.int64), np.zeros(len(self.ids), np.int64)
        for p, x in (win or {}).items():
            fm[self.pos[p]], fp[self.pos[p]] = 1, int(MK.to_ticks(x))
        for p in lose:
            fm[self.pos[p]] = 2
        u = self.us_team
        B, PAY, SP = MS.policy(self.draws.ORDER[k], H[k], self.draws.TIE[k], self.base, self.osea, self.up, self.minp, int(MK.to_ticks(u.purse)), u.slots, u.os_slots, u.held, u.min_squad,
                               lim, altl, altn, self.role, self.bat, self.S.rule["max_per_role"], self.S.rule["max_batters"], self.have, self.worth, fm, fp, max(1, u.slots), share)
        a = np.array(self.ids + [-1])
        keys = [tuple(x[x >= 0]) for x in np.sort(a[B], axis=1)]
        self.last_buys = (a[B], MK.to_crore(PAY))
        return np.array([g[2] for g in self.S.gains(keys)]), MK.to_crore(SP), keys

    def bids_to_beat(self, p):
        """What we must pay for a player in each simulated auction (one step above the highest rival bid; the base price if nobody bids)."""
        i = self.pos[p]
        h = self.rivals_alone()["rival_bid"][:, i]
        return MK.to_crore(np.where(h == 0, self.base[i], self.up[h]))

    def curve(self, p, limit):
        """(chance of winning, mean price when we win) for a limit, from the rivals' bids."""
        x = self.bids_to_beat(p)
        ok = x <= limit + 1e-9
        return float(ok.mean()), float(x[ok].mean()) if ok.any() else float(limit)

    # ---------------------------------------------------------------- replacements and walk-away prices
    def replacements(self, plan, p, n=N_REPL):
        """The best men to turn to if `p` is lost: the largest expected strength with the money and the slot he leaves. The money is what is left
        on average after the other targets, at the chances and prices our limits give."""
        S, u = self.S, self.us_team
        rest = tuple(x for x in plan.pids if x != p)
        spend = sum(c * x for c, x in (self.curve(q, plan.walk_away(q)) for q in rest))
        money = min(round(u.purse - spend, 2), u.max_bid)
        c = [q for q in S.useful(short=True) if q not in plan.pids and S.prices.base(q) <= money + 1e-9 and S.ok_rules(tuple(sorted(rest + (q,))))]
        if not c:
            return []
        g0 = S.gain(rest)
        g = np.array([x[2] for x in S.gains([tuple(sorted(rest + (q,))) for q in c])])
        ch = np.array([self.curve(q, money)[0] for q in c])
        v = g0 + ch * (g - g0) + 0.001 * np.array([S.val[q] for q in c])
        return [c[i] for i in np.argsort(-v, kind="stable")[:n]]

    def refine_replacements(self, plan, runs, fixed, n_try=8):
        """Name the replacements by trying them: the auctions are replayed with the target lost, and the man who leaves the strongest squad is
        first to turn to; the second is the best once the first is lost too. A man may stand behind more than one target."""
        u = self.us_team
        keys = self.replay(plan, runs=runs)[2]
        for p in sorted(plan.pids, key=lambda p: -plan.limit[p]):
            cand, chosen = self.replacements(plan, p, n_try), []
            gone = max(0.2, 1 - float(np.mean([p in k for k in keys])))  # how often he is lost. His replacement matters only then, so the same GIVE_UP over all auctions allows him more
            while cand and len(chosen) < N_REPL:
                best = None
                for q in cand:
                    one = plan.copy()
                    one.repl[p] = chosen + [q]
                    one.repl_limit.setdefault(q, MK.snap_down(round(min(max(2 * self.S.price[q], self.S.prices.base(q)), u.max_bid), 2), self.S.prices.base(q)))
                    v = float(self.replay(one, lose=(p, *chosen), runs=runs)[0].mean())
                    if best is None or v > best[0] + 1e-9:
                        best = (v, q, one)
                q, one = best[1], best[2]
                plan.repl_limit[q] = fixed.get(q) or plan.repl_limit.get(q) or self.limit_for(one, q, runs, lost=(p, *chosen), give=GIVE_UP / gone)[0]
                chosen.append(q)
                cand.remove(q)
            plan.repl[p] = chosen
        used = {q for v in plan.repl.values() for q in v}
        plan.repl_limit = {q: x for q, x in plan.repl_limit.items() if q in used}

    def first_limits(self, pids):
        """Starting limits, before the simulator has had its say: the expected price, or more for a player who carries more of the gain."""
        S, purse = self.S, self.us_team.purse
        full = max(S.gain(pids), 1e-9)
        out = {}
        for p in pids:
            share = full - S.gain(tuple(x for x in pids if x != p))
            x = min(max(S.price[p], purse * share / full), MK.max_bid(purse, self.us_team.min_squad, self.us_team.held))
            out[p] = MK.snap_down(round(max(x, S.prices.base(p)), 2), S.prices.base(p))
        return out

    def make_plan(self, pids):
        pl = Plan(pids, self.first_limits(pids))
        order = sorted(pl.pids, key=lambda p: -pl.limit[p])
        for p in order:
            pl.repl[p] = self.replacements(pl, p)
        for q in {q for v in pl.repl.values() for q in v}:
            pl.repl_limit[q] = MK.snap_down(round(min(self.S.price[q] * 1.25, self.us_team.max_bid), 2), self.S.prices.base(q))
        pl.share = self.equal_chance(pl.pids)
        pl.limit = {p: self.top_bid(p) for p in pl.pids}
        return pl

    def top_bid(self, p):
        return MK.snap_down(round(self.us_team.max_bid, 2), self.S.prices.base(p))

    # ---------------------------------------------------------------- sharing the purse among the targets
    def money_to_share(self, n):
        """The purse, less the lowest price for every compulsory slot that the n targets do not fill."""
        u = self.us_team
        return round(u.purse - MK.MIN_PRICE * max(0, u.min_squad - u.held - n), 2)

    def equal_chance(self, pids, fixed=None, top=None):
        """Shares that give every target the same chance against the rivals' bids and use the whole purse. The starting point of `share_out`."""
        S, fixed, top = self.S, fixed or {}, top or {}
        money, base = self.money_to_share(len(pids)), {p: S.prices.base(p) for p in pids}
        x = {p: np.sort(self.bids_to_beat(p)) for p in pids}

        def at(q):
            return {p: fixed[p] if p in fixed else MK.snap_down(round(max(base[p], min(float(x[p][min(len(x[p]) - 1, int(q * len(x[p])))]), top.get(p, 1e9), self.us_team.max_bid)), 2), base[p]) for p in pids}
        tot = lambda d: round(sum(d.values()), 2)  # noqa: E731
        if tot(at(0.0)) > money + 1e-9:  # not even the base prices fit together: the targets who add most come first, the rest live on what is saved
            full, out, left = S.gain(tuple(pids)), {}, money
            for p in sorted(pids, key=lambda p: S.gain(tuple(y for y in pids if y != p)) - full):
                b = fixed.get(p, base[p])
                out[p] = b if b <= left + 1e-9 else 0.0
                left = round(left - out[p], 2)
            return out
        lo, hi = 0.0, 1.0
        for _ in range(12):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if tot(at(m)) <= money + 1e-9 else (lo, m)
        return at(lo)

    def likely_prices(self, plan, runs):
        """The mean price in the replayed auctions in which we win each target, as a valid bid (rounded up; the base price if he is always had for it)."""
        self.replay(plan, runs=runs)
        who, pay = self.last_buys
        return {p: MK.snap_up(round(float(pay[who == p].mean()) + 0.005, 2), self.S.prices.base(p)) if (pay[who == p] > self.S.prices.base(p) + 1e-9).any() else self.S.prices.base(p) for p in plan.pids}

    def cover_likely_prices(self, plan, runs, own):
        """A walk-away price below the likely price would make no sense to anybody. It happens when a target is mostly bought with money saved earlier.
        Then either his share is raised, or his ceiling is lowered until we no longer chase him: whichever leaves the stronger squad."""
        mean = lambda q: float(self.replay(q, runs=runs)[0].mean())  # noqa: E731
        for _ in range(3 * len(plan.pids)):
            low = self.likely_prices(plan, None)
            bad = [p for p in plan.pids if p not in own and plan.share[p] < low[p] - 1e-9 and plan.share[p] < plan.limit[p] - 1e-9]
            if not bad:
                break
            p = max(bad, key=lambda p: low[p] - plan.share[p])
            up, cut = plan.copy(), plan.copy()
            self.share_out(up, runs, own, low={q: low[q] if q == p else min(low[q], plan.share[q]) for q in plan.pids})
            g = [x for x in self.bids_from(p) if plan.share[p] - 1e-9 <= x <= plan.limit[p] + 1e-9]
            lo, hi = 0, len(g) - 1  # the highest ceiling at which he costs us no more than his share, on average
            while hi - lo > 1:
                m = (lo + hi) // 2
                cut.limit[p] = g[m]
                lo, hi = (m, hi) if self.likely_prices(cut, None)[p] <= plan.share[p] + 1e-9 else (lo, m)
            cut.limit[p] = g[lo]
            best = up if up.share[p] >= low[p] - 1e-9 and mean(up) > mean(cut) else cut
            plan.share, plan.limit = best.share, best.limit

    def share_out(self, plan, runs, fixed=None, start=None, low=None):
        """The shares of the purse that leave the strongest squad on average. Money is moved from one target to another, in smaller and smaller steps,
        as long as the replayed auctions gain from it. A share is never above the ceiling, and the shares never add up to more than the purse.
        low: the least each share may be (what we are likely to pay for him), as far as the purse allows."""
        fixed, money, ids = fixed or {}, self.money_to_share(len(plan.pids)), list(plan.pids)
        grid = {p: [x for x in self.bids_from(p) if x <= plan.limit[p] + 1e-9] or [self.S.prices.base(p)] for p in ids}
        down = lambda p, x: max([g for g in grid[p] if g <= x + 1e-9], default=0.0)  # noqa: E731
        tot = lambda d: round(sum(d.values()), 2)  # noqa: E731

        def value(d):
            plan.share = d
            return float(self.replay(plan, runs=runs)[0].mean())
        cur = {p: fixed[p] if p in fixed else down(p, v) for p, v in (start or plan.share or self.equal_chance(plan.pids, fixed)).items()}
        free = [p for p in ids if p not in fixed]
        low = {p: down(p, (low or {}).get(p, grid[p][0])) for p in ids}
        if sum(low[p] for p in free) + sum(cur[p] for p in ids if p in fixed) > money + 1e-9:
            low = {p: min(grid[p][0], cur[p]) for p in ids}  # the purse does not cover every likely price
        cur = {p: cur[p] if p in fixed else max(cur[p], low[p]) for p in ids}
        while tot(cur) > money + 1e-9:  # make room: the largest share above its least value gives way
            p = max((q for q in free if cur[q] > low[q] + 1e-9), key=lambda q: cur[q] - low[q], default=None)
            if p is None:
                break
            cur[p] = max(low[p], down(p, cur[p] - max(0.05, round(tot(cur) - money, 2))))
        best = value(cur)
        for step in (6.0, 3.0, 1.5, 0.6):
            moved, n = True, 0
            while moved and n < 4:
                moved, n = False, n + 1
                for a in free:
                    for b in [None] + [x for x in free if x != a]:
                        new = dict(cur)
                        if b is not None:
                            new[b] = down(b, max(cur[b] - step, low[b]))
                            if new[b] >= cur[b] - 1e-9:
                                continue
                        new[a] = down(a, min(cur[a] + step, cur[a] + round(money - tot(new), 2)))
                        if new[a] <= cur[a] + 1e-9 or tot(new) > money + 1e-9:
                            continue
                        v = value(new)
                        if v > best + SHARE_GAIN:
                            cur, best, moved = new, v, True
        # money that no target needs so far goes to the one who adds most and can still use it: the rule of the saved money would give it to him anyway
        full = self.S.gain(plan.pids)
        for p in sorted(free, key=lambda p: self.S.gain(tuple(x for x in plan.pids if x != p)) - full):
            new = dict(cur)
            new[p] = down(p, cur[p] + round(money - tot(cur), 2))
            if new[p] > cur[p] + 1e-9 and value(new) >= best - SHARE_GAIN:
                cur = new
        plan.share = cur
        return best

    def bids_from(self, p):
        """Every valid bid for a player, from his base price to the most we could pay."""
        b = self.S.prices.base(p)
        top = MK.snap_down(round(self.us_team.max_bid, 2), b)
        return [b] + [x for x in MK.to_crore(np.unique(self.down[int(MK.to_ticks(b)):int(MK.to_ticks(top)) + 1])).tolist() if x > b + 1e-9]

    def break_even(self, plan, p, runs, lost=()):
        """The highest valid bid at which having `p` leaves at least as strong a squad, on average, as losing him and going to his replacement."""
        g = self.bids_from(p)
        vl = float(self.replay(plan, lose=(*lost, p), runs=runs)[0].mean())
        return self._last(g, lambda x: float(self.replay(plan, win={p: x}, lose=lost, runs=runs)[0].mean()) >= vl - 1e-9)

    @staticmethod
    def _last(g, ok):
        """The last value of g that passes; g is in rising order and the test changes from yes to no once."""
        if not ok(g[0]):
            return g[0]
        if ok(g[-1]):
            return g[-1]
        lo, hi = 0, len(g) - 1
        while hi - lo > 1:
            m = (lo + hi) // 2
            lo, hi = (m, hi) if ok(g[m]) else (lo, m)
        return g[lo]

    def limit_for(self, plan, p, runs, lost=(), give=GIVE_UP):
        """(ceiling, break-even). The ceiling is the lowest limit that gives up no more than GIVE_UP points of expected strength against
        bidding up to the break-even price. Without this step a man who comes up last could be chased to any price, because money left at the
        end has no other use in the model."""
        be = self.break_even(plan, p, runs, lost)
        table = plan.limit if p in plan.limit else plan.repl_limit
        keep = table[p]

        def f(x):
            table[p] = x
            return float(self.replay(plan, lose=lost, runs=runs)[0].mean())
        g = [x for x in self.bids_from(p) if x <= be + 1e-9] or [be]
        goal = f(be) - give
        lo, hi = -1, len(g) - 1
        while hi - lo > 1:
            m = (lo + hi) // 2
            lo, hi = (lo, m) if f(g[m]) >= goal else (m, hi)
        table[p] = keep
        return g[hi], be

    def set_walk_aways(self, plan, runs=600, passes=2, fixed=None):
        """The shares of the purse (the walk-away prices), then the ceilings and the replacements, then the shares again, until a pass changes nothing.
        fixed: walk-away prices set by the user; such a target has the same share and ceiling."""
        fixed = {p: v for p, v in (fixed or {}).items() if p in plan.pids or p in plan.repl_limit}
        own = {p: v for p, v in fixed.items() if p in plan.pids}
        plan.limit = {p: own.get(p, self.top_bid(p)) for p in plan.pids}
        self.share_out(plan, runs, own, self.equal_chance(plan.pids, own))
        for k in range(passes):
            old = (dict(plan.limit), dict(plan.share))
            for p in sorted(plan.pids, key=lambda p: -plan.share[p]):
                w, plan.break_even[p] = self.limit_for(plan, p, runs)
                plan.limit[p] = own.get(p, w)  # the shares are worked out again below and stay at or under the ceilings
            if k == 0:
                plan.repl_limit = {}
                self.refine_replacements(plan, max(100, runs // 2), fixed)
            self.share_out(plan, runs, own)
            if old == (plan.limit, plan.share):
                break
        self.cover_likely_prices(plan, runs, own)
        return plan

    # ---------------------------------------------------------------- scoring
    def score(self, plan, res=None, runs=None):
        """The plan played in full, with the rivals reacting: strength after the auction, spend, chances and prices."""
        res = res or self.play(plan, runs=runs)
        sq, spend = self.squads(res)
        g = np.array([x[2] for x in self.S.gains(sq)])
        n = len(g)
        own, price = res["owner"], res["price"]
        rows = []
        for kind, p, forp in [("Target", p, p) for p in plan.pids] + [("Replacement", q, p) for p in plan.pids for q in plan.repl[p]]:
            i = self.pos[p]
            won = own[:, i] == self.us
            lost = res["seen"][:, i] == 2
            beat = pd.Series(own[lost & (own[:, i] >= 0), i]).value_counts()
            paid = MK.to_crore(price[won, i])
            rows.append({"pid": p, "player": self.S.name[p], "kind": kind, "for_target": self.S.name[forp], "walk_away_cr": plan.walk_away(p) if kind == "Target" else plan.repl_limit.get(p), "ceiling_cr": plan.limit.get(p, plan.repl_limit.get(p)),
                         "chance_simulated": float(won.mean()), "price_paid_mean_cr": float(paid.mean()) if won.any() else None, "price_paid_p25_cr": float(np.quantile(paid, .25)) if won.any() else None,
                         "price_paid_p75_cr": float(np.quantile(paid, .75)) if won.any() else None, "beaten_most_by": self.teams[int(beat.index[0])].name if len(beat) else "",
                         "beaten_most_by_share": float(beat.iloc[0] / n) if len(beat) else 0.0, "lost_share": float(lost.mean()),
                         "never_in_play_share": float(((res["seen"][:, i] == 0)).mean())})
        return {"gain_mean": float(g.mean()), "gain_se": float(g.std(ddof=1) / np.sqrt(n)), "gain_p10": float(np.quantile(g, .1)), "gain_p90": float(np.quantile(g, .9)),
                "spend_mean": float(spend.mean()), "spend_p90": float(np.quantile(spend, .9)), "buys_mean": float(np.mean([len(x) for x in sq])), "runs": n,
                "all_targets_won": float(np.mean([set(plan.pids) <= set(x) for x in sq])), "players": pd.DataFrame(rows), "gains": g, "squads": sq, "spend": spend, "res": res}

    # ---------------------------------------------------------------- the loop between the search and the simulator
    def loop(self, first, n_keep=3, walk_runs=600, play_runs=None, max_repeats=MAX_REPEATS, log=lambda m: None, fixed=None, always=None):
        """first: plans proposed by the plan search at expected prices. always: a plan that is played in full whatever its first try says.
        Returns the chosen plan, its score and the history."""
        S = self.S
        t0 = time.time()
        self.paid, self.win = {}, {}
        done, hist, chosen, cand = {}, [], None, list(dict.fromkeys(tuple(sorted(x)) for x in first if x))
        for rep in range(1, max_repeats + 1):
            quick = {}
            for x in cand:
                if x not in done:
                    pl = self.make_plan(x)
                    quick[x] = (float(self.replay(pl, runs=walk_runs)[0].mean()), pl)
            for x in sorted(quick, key=lambda x: (x != always, -quick[x][0]))[:n_keep + (always in quick)]:
                pl = self.set_walk_aways(quick[x][1], runs=walk_runs, fixed=fixed)
                done[x] = (pl, self.score(pl, runs=play_runs))
            best = max(done, key=lambda x: done[x][1]["gain_mean"])
            pl, sc = done[best]
            T = sc["players"]
            hist.append({"repeat": rep, "plans_tried": len(cand), "plans_played": len(done), "players": ", ".join(S.name[p] for p in best), "mean_gain": sc["gain_mean"], "standard_error": sc["gain_se"],
                         "mean_spend_cr": sc["spend_mean"], "seconds": round(time.time() - t0, 1)})
            log(f"   round {rep}: {hist[-1]['players']}; mean gain {sc['gain_mean']:.2f} (standard error {sc['gain_se']:.2f}), {sc['spend_mean']:.2f} crore spent on average")
            if best == chosen:
                break
            chosen = best
            for r in T[T.kind == "Target"].itertuples():
                if r.price_paid_mean_cr is not None and not pd.isna(r.price_paid_mean_cr):
                    self.paid[r.pid], self.win[r.pid] = r.price_paid_mean_cr, r.chance_simulated
            cand = self.propose(best)
        self.seconds["loop"] = round(time.time() - t0, 1)
        return chosen, done[chosen][0], done[chosen][1], {"history": hist, "repeats": rep, "settled": best == chosen and (rep < max_repeats or hist[-1]["players"] == hist[-2]["players"] if len(hist) > 1 else True), "done": done}

    def propose(self, around, n=6):
        """The plan search again, with the simulator's prices and chances in place of the expected prices. Targets of the last plan use their own
        simulated figures; every other player uses the price we would pay, and the chance of winning him, at the limit his share of the gain allows."""
        S = self.S
        purse, full = self.us_team.purse, max(S.gain(around), 1e-9)
        cost, win = {}, {}
        g = S.singles()
        for p in self.ids:
            if p in self.paid:
                cost[p], win[p] = self.paid[p], self.win[p]
            else:
                lim = min(max(S.price[p], purse * float(g[p]) / full), self.us_team.max_bid)
                win[p], cost[p] = self.curve(p, lim)
        S.use_prices(cost, win)
        try:
            return [x for x in S.top_plans(starts=[around], n=n)]
        finally:
            S.use_prices(None, None)

    # ---------------------------------------------------------------- what is shown for a plan
    def table(self, plan, score, fixed=None):
        """One row per target: the plan search's own columns, with the simulator's prices, chances, walk-aways, replacements and rivals."""
        S, fixed = self.S, fixed or {}
        walk = {p: (plan.walk_away(p), "Set by the user" if p in fixed else "His share of the purse: the walk-away prices of all targets fit the purse together") for p in plan.pids}
        T = S.table(plan.pids, None, None, walk, alts={p: plan.repl[p] for p in plan.pids})
        X = score["players"]
        t = X[X.kind == "Target"].set_index("pid")
        T["chance_formula"] = T.pid.map(lambda p: round(self.curve(int(p), plan.walk_away(int(p)))[0], 4))  # at the walk-away itself, before any saved money
        T["ceiling_cr"] = T.pid.map(plan.limit)
        for c, q in (("sale_price_p25_cr", .25), ("sale_price_p50_cr", .5), ("sale_price_p75_cr", .75)):
            T[c] = T.pid.map(lambda p, q=q: round(float(np.quantile(self.bids_to_beat(int(p)), q)), 2))
        T["chance_of_winning"] = T.pid.map(t.chance_simulated).round(4)
        for c in ("price_paid_mean_cr", "price_paid_p25_cr", "price_paid_p75_cr"):
            T[c] = T.pid.map(t[c]).astype(float).round(2)
        T["break_even_cr"] = T.pid.map(plan.break_even)
        T["beaten_most_by"], T["beaten_most_by_share"], T["lost_share"] = T.pid.map(t.beaten_most_by), T.pid.map(t.beaten_most_by_share).round(4), T.pid.map(t.lost_share).round(4)
        for k in ("alt_1", "alt_2"):
            T[k + "_walk_away_cr"] = T[k + "_pid"].map(lambda q: plan.repl_limit.get(int(q)) if pd.notna(q) else None)
        return T

    def after_auction(self, score, runs=400):
        """Our rank once everyone has bought: every team's strength (current ratings, with the allowance for missed matches) at the end of each auction."""
        res, j, ctx = score["res"], self.ctx.sc["v5"], self.ctx
        n = min(runs, score["runs"])
        a = np.array(self.ids)
        E = np.zeros((n, len(self.teams)))
        keep = j.fw.copy()
        for t, tm in enumerate(self.teams):
            j.set_mix(tm.mix / tm.mix.sum())
            E[:, t] = j.many([list(tm.squad) + a[res["owner"][r] == t].tolist() for r in range(n)])[0]
        j.set_mix(keep)
        rank = (E > E[:, [self.us]] + 1e-9).sum(1) + 1
        return {"auctions": n, "mean_rank": float(rank.mean()), "first": float((rank == 1).mean()), "top_three": float((rank <= 3).mean()), "teams": len(self.teams),
                "our_mean_score": float(E[:, self.us].mean()), "best_rival_mean_score": float(np.delete(E, self.us, 1).max(1).mean()), "rivals": {tm.name: float(E[:, t].mean()) for t, tm in enumerate(self.teams) if t != self.us}}

    def hot_room(self, plan, factor, runs=None):
        """The same plan and the same limits if every rival bid were `factor` times as high."""
        d = self.draws
        keep = d.MK
        try:
            d.MK = np.where(d.ATB | (d.MK == 0), d.MK, np.rint(d.MK * factor).astype(np.int64))
            return self.score(plan, runs=runs)
        finally:
            d.MK = keep

    # ---------------------------------------------------------------- coherence of the model and the simulator
    def coherence(self, plan, first=None, runs=300):
        """Tests that the two sides are one engine. Each row: test, result, passed. first: the plan search's own plan at expected prices."""
        S, out = self.S, []
        n = min(runs, self.n_runs)
        wide = Plan(plan.pids, {p: MK.snap_down(round(self.us_team.max_bid, 2), S.prices.base(p)) for p in plan.pids})
        full = S.gain(plan.pids)

        # 1. rivals off, no randomness: the plan at base prices
        r = self.play(wide, room=MS.ROOM_EMPTY, runs=n)
        sq, spend = self.squads(r)
        want = round(sum(S.prices.base(p) for p in plan.pids), 2)
        fits = want <= self.us_team.purse + 1e-9
        g = S.gains(sq)
        ok = all(set(plan.pids) == set(x) for x in sq) and abs(max(x[2] for x in g) - full) < 1e-12 and abs(min(x[2] for x in g) - full) < 1e-12 and np.allclose(spend, want)
        out.append(("Rivals off, no randomness: we buy the whole plan at base prices and end with the plan search's own strength",
                    f"gain {g[0][2]:.6f} in every auction against {full:.6f}; spend {spend.mean():.2f} against {want:.2f} crore", bool(ok and fits)))

        # 2. every price fixed at the expected price: the plan search's cost and gain
        first = tuple(sorted(first or plan.pids))
        base_plan = self.fixed_price_plan(first)
        r = self.play(Plan(base_plan, {p: S.price[p] for p in base_plan}), room=MS.ROOM_FIXED, runs=n)
        sq, spend = self.squads(r)
        c, g1 = round(sum(S.price[p] for p in base_plan), 2), S.gain(base_plan)
        g = [x[2] for x in S.gains(sq)]
        out.append(("Prices fixed at the price model's expected values: the simulator gives the plan search's own cost and gain",
                    f"{len(base_plan)} of {len(first)} targets{'' if set(base_plan) == set(first) else ' (the ones that fit the purse at those prices)'}; cost {spend.min():.2f} to {spend.max():.2f} against {c:.2f} crore; gain {min(g):.6f} to {max(g):.6f} against {g1:.6f}", bool(np.allclose(spend, c) and np.allclose(g, g1, atol=1e-12))))

        # 3. the gains a rival uses on its first bid are the team gain table, worked out again by the Round 2 scorer
        tab = self.S.team_gains()
        mine = pd.DataFrame(self.gain_table.T, index=self.ids, columns=[t.name for t in self.rivals] + ["Given squad"])
        d1 = float(np.abs(mine[tab.columns].to_numpy() - tab.to_numpy()).max())
        d2 = self._second_scorer_gap()
        out.append(("The gains a rival uses on its first bid equal the team gain table, value for value", f"{mine.size:,} gains; largest difference {d1:.1e}; against the Round 2 scorer on a sample {d2:.1e}", bool(d1 == 0.0 and d2 < 1e-9)))

        # 4. nobody breaks a limit
        bad, txt = self.breaches(self.play(plan, runs=n))
        out.append(("No team breaks its purse, squad size, overseas places or slots", txt, bad == 0))

        # the fast replay used for walk-away prices against the full simulation
        a, b = self.replay(plan, runs=n)[0], np.array([x[2] for x in S.gains(self.squads(self.play(plan, runs=n))[0])])
        out.append(("The fast replay used to set walk-away prices agrees with the full simulation", f"mean gain {a.mean():.3f} and {b.mean():.3f}", bool(abs(a.mean() - b.mean()) < 0.1)))
        return pd.DataFrame(out, columns=["test", "result", "passed"])

    def fixed_price_plan(self, pids):
        """The targets that fit the purse together at expected prices, the most valuable first (the whole plan if it fits)."""
        S, u = self.S, self.us_team
        full = S.gain(pids)
        keep, left, held = [], u.purse, u.held
        for p in sorted(pids, key=lambda p: S.gain(tuple(x for x in pids if x != p)) - full):
            if S.price[p] <= MK.max_bid(left, u.min_squad, held) + 1e-9:
                keep.append(p)
                left, held = round(left - S.price[p], 2), held + 1
        # the simulator takes lots in order, so a plan that fits as a whole always fits lot by lot
        return tuple(sorted(keep))

    def _second_scorer_gap(self, n=12):
        from fastscore import load_fast
        rng = np.random.default_rng(4)
        fo = load_fast(self.ctx.w.root / "inputs/engine/engine_state.pkl", extra_os=self.j.os_map)[0]
        gap = 0.0
        for t in rng.integers(0, len(self.teams), n):
            tm = self.teams[int(t)]
            p = self.ids[int(rng.choice(np.flatnonzero(self.G0[int(t)] > 0)))] if (self.G0[int(t)] > 0).any() else self.ids[0]
            fo.fs.fw = tm.mix / tm.mix.sum()
            fo.fs._cache.clear()
            gap = max(gap, abs(fo.fs.score(list(tm.squad) + [p]) - fo.fs.score(list(tm.squad)) - self.gain_table[int(t), self.pos[p]]))
        return float(gap)

    def breaches(self, res):
        """Every team's purse, slots and overseas places counted again from the sales themselves."""
        own, pr = res["owner"], MK.to_crore(res["price"])
        bad = 0
        for t, tm in enumerate(self.teams):
            m = own == t
            n, o, sp = m.sum(1), (m & self.osea[None, :]).sum(1), np.where(m, pr, 0).sum(1)
            bad += int((n > tm.slots).sum() + (o > tm.os_slots).sum() + (sp > tm.purse + 1e-6).sum() + (tm.held + n > MK.MAX_SQUAD).sum())
        sold = own >= 0
        bad += int((pr[sold] < np.broadcast_to(MK.to_crore(self.base), pr.shape)[sold] - 1e-9).sum())
        grid = np.unique(pr[sold])
        off = [x for x in grid if not (any(abs(x - b) < 1e-9 for b in MK.BASES) or MK.on_ladder(float(x), 0.0))]
        short = int(sum((tm.held + (own == t).sum(1) < tm.min_squad).sum() for t, tm in enumerate(self.teams)))
        return bad + len(off), (f"{bad} breaches by {len(self.teams)} teams in {own.shape[0]:,} auctions; {int(sold.sum()):,} sales, {len(off)} prices off the bid ladder; "
                                f"{short} squads left below their minimum")

    # ---------------------------------------------------------------- everything a run needs
    def solve(self, plans, proposals, quick=False, fixed=None, log=lambda m: None):
        """plans: {"A": first proposal, "B": ..., "C": ...} from the plan search at expected prices. Plan A is chosen again by the loop; B and C
        keep their players and get their walk-away prices, chances and scores from the same simulated auctions."""
        fixed = fixed or {}
        t0 = time.time()
        a, pl, sc, info = self.loop([plans["A"]] + list(proposals), n_keep=1 if quick else 3, walk_runs=300 if quick else 600, max_repeats=2 if quick else MAX_REPEATS, log=log, fixed=fixed)
        out = {"A": (pl, sc)}
        start = tuple(sorted(plans["A"]))
        for k in ("B", "C"):
            if plans.get(k):
                x = tuple(sorted(plans[k]))
                out[k] = info["done"][x] if x in info["done"] else None
                if out[k] is None:
                    q = self.set_walk_aways(self.make_plan(x), runs=300 if quick else 600, fixed=fixed, passes=1 if quick else 2)
                    out[k] = (q, self.score(q))
        factor = (calibration(self.ctx.w.root) or {}).get("hot_room_factor", 1.0)
        hot, hot5 = {}, {}
        for k, (p, _) in out.items():
            h = self.hot_room(p, factor)
            hot[k], hot5[k] = h["gain_mean"], float(np.mean([g[0] for g in self.S.gains(h["squads"])]))  # both rating sets; current ratings
        self.seconds["all plans"] = round(time.time() - t0, 1)
        return {"plans": out, "order": self.draws.ORDER, "info": info, "first": start, "first_played": info["done"].get(start), "hot": hot, "hot_v5": hot5, "hot_factor": factor, "after": {k: self.after_auction(x) for k, (_, x) in out.items()},
                "coherence": self.coherence(out["A"][0], start)}

    def live(self, plans, follow=(), walk_runs=200, log=lambda m: None, fixed=None):
        """Auction day: the best remaining plan from the state as it is now. plans: a function that gives the plan search's proposals at expected
        prices, used only if nothing is left of the plan we are following. follow: that plan. The search starts from it, with the prices and chances
        of the auctions just played, and it is dropped only for one that is better by more than the simulation's own error (two standard errors of the difference in the same auctions)."""
        follow = tuple(sorted(p for p in follow or () if p in self.pos))
        ok = lambda x: self.S.ok_rules(x) and self.S.unmet(x) == 0 and set(self.S.lock) <= set(x)  # noqa: E731
        pids, pl, sc, info = self.loop([follow] if follow and ok(follow) else [follow] * bool(follow and self.S.ok_rules(follow)) + [tuple(x) for x in plans() if x], n_keep=2, walk_runs=min(walk_runs, self.n_runs), max_repeats=2, log=log, fixed=fixed or {}, always=follow)
        if follow in info["done"] and pids != follow:
            p0, s0 = info["done"][follow]
            d = sc["gains"] - s0["gains"]
            if len(follow) == len(pids) and d.mean() <= 2 * d.std(ddof=1) / np.sqrt(len(d)):
                pids, pl, sc = follow, p0, s0
        return pids, pl, sc, self.after_auction(sc, runs=200), info

    def summary_fields(self, k, sol):
        """What the simulated auctions add to the summary of a plan."""
        p, sc = sol["plans"][k]
        g = np.array(self.S.gains(sc["squads"]))
        af = sol["after"][k]
        more = {}
        if k == "A":
            q = self.played(sol)
            more = {"plans_played": len(q), "equally_good_plans": "; ".join(q[q.as_good_as_chosen & ~q.chosen].players)}
        return {**more, "engine": MK.BY_NEED, "expected_gain": round(sc["gain_mean"], 3), "expected_gain_se": round(sc["gain_se"], 4), "gain_p10": round(sc["gain_p10"], 3), "gain_p90": round(sc["gain_p90"], 3),
                "expected_gain_v5": round(float(g[:, 0].mean()), 3), "expected_gain_v42": round(float(g[:, 1].mean()), 3), "expected_score_after": round(self.ctx.base["v5"] + float(g[:, 0].mean()), 2),
                "expected_spend_cr": round(sc["spend_mean"], 2), "spend_p90_cr": round(sc["spend_p90"], 2), "simulated_auctions": sc["runs"], "all_targets_won": round(sc["all_targets_won"], 4),
                "hot_room_gain": round(sol["hot"][k], 3), "hot_room_gain_v5": round(sol["hot_v5"][k], 3), "hot_room_factor": round(sol["hot_factor"], 3), "walk_aways_total_cr": round(sum(p.walk_away(q) for q in p.pids), 2), "mean_rank_after_auction": round(af["mean_rank"], 2), "first_after_auction": round(af["first"], 4),
                "top_three_after_auction": round(af["top_three"], 4), "rank_counted_on_auctions": af["auctions"]}

    def played(self, sol):
        """Every plan that was played in full, best first, with its gap to the chosen plan in the same auctions. A gap within two errors is no real difference."""
        a, out = sol["plans"]["A"][0].pids, []
        g = sol["plans"]["A"][1]["gains"]
        for x, (p, sc) in sol["info"]["done"].items():
            d = sc["gains"] - g
            se = float(d.std(ddof=1) / np.sqrt(len(d)))
            out.append({"players": ", ".join(self.S.name[q] for q in x), "chosen": x == a, "mean_gain": sc["gain_mean"], "gain_p10": sc["gain_p10"], "mean_spend_cr": sc["spend_mean"], "gap_to_chosen": float(d.mean()),
                        "error_of_the_gap": se, "as_good_as_chosen": bool(abs(d.mean()) <= 2 * se)})
        return pd.DataFrame(out).sort_values("mean_gain", ascending=False)

    def files(self, sol):
        """The tables of the simulation step, with the names the reports, the app and the deck already use."""
        S, needs = self.S, self.S.rule["needs"]
        summ, pl, top = [], [], []
        for k, (p, sc) in sol["plans"].items():
            res = sc["res"]
            met = [all(sum(x in n["members"] for x in q) >= n["min"] for n in needs) for q in sc["squads"]]
            summ.append({"plan": k, "runs": sc["runs"], "gain_mean": sc["gain_mean"], "gain_p10": sc["gain_p10"], "gain_p90": sc["gain_p90"], "spend_mean_cr": sc["spend_mean"], "buys_mean": sc["buys_mean"],
                         "value_mean": float(np.mean([sum(S.val[x] for x in q) for q in sc["squads"]])), "needs_met_share": float(np.mean(met)), "breaches": self.breaches(res)[0],
                         "below_minimum_squad": int(sum(self.us_team.held + len(q) < self.us_team.min_squad for q in sc["squads"])), "gain_se": sc["gain_se"], "hot_room_gain": sol["hot"][k]})
            X = sc["players"].copy()
            f = {q: self.curve(q, w)[0] for q, w in zip(X.pid, X.walk_away_cr)}
            X.insert(0, "plan", k)
            X["chance_formula"] = X.pid.map(f)
            X["kind"] = X.kind.replace("Replacement", "Alternative")
            pl.append(X)
            c = pd.Series(sc["squads"]).value_counts().head(5)
            for q, n in c.items():
                m = [i for i, x in enumerate(sc["squads"]) if x == q]
                top.append({"plan": k, "runs": int(n), "gain": float(sc["gains"][m[0]]), "spend_mean_cr": float(sc["spend"][m].mean()), "players": ", ".join(S.name[x] for x in q)})
        a = sol["plans"]["A"][1]
        sold = a["res"]["owner"] >= 0
        grid = np.unique(MK.to_crore(a["res"]["price"][sold]))
        chk = {"runs_per_plan": a["runs"], "room": "rivals", "engine": MK.BY_NEED, "prices_paid": int(sold.sum()), "share_on_bid_ladder": float(np.mean([any(abs(x - b) < 1e-9 for b in MK.BASES) or MK.on_ladder(float(x), 0.0) for x in grid])),
               "breaches": int(sum(x["breaches"] for x in summ)), "below_minimum_squad": int(sum(x["below_minimum_squad"] for x in summ)), "lots": len(self.ids), "lot_order": self.order_note, "setting": self.cal,
               "hot_room_factor": sol["hot_factor"], "repeats": sol["info"]["repeats"], "settled": sol["info"]["settled"], "seconds": self.seconds,
               "rivals_spend_mean_cr": float(MK.to_crore(np.where(sold & (a["res"]["owner"] != self.us), a["res"]["price"], 0).sum(1)).mean()), "rivals_money_cr": float(sum(t.purse for t in self.rivals)),
               "coherent": bool(sol["coherence"].passed.all()), "calibration_test_2026": calibration_facts(self.ctx.w.root)}
        return pd.DataFrame(summ), pd.concat(pl, ignore_index=True), pd.DataFrame(top), chk


def standard_error_text(sc):
    return f"{sc['gain_mean']:.2f} points, with a simulation error of {sc['gain_se']:.2f}"
