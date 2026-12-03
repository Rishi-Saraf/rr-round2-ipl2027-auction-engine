"""Plan search for a given squad (Model).

  Plan A  need-first: the largest squad-strength gain inside the purse, with the squad's weakest departments covered
  Plan B  value-first: the best three-lens value (an exact integer programme)
  Plan C  holds under both quality measures: at least 93% of the best value on each, then the largest squad-strength gain
  Dream   the largest squad-strength gain with no purse limit (squad rules only)

Every plan obeys the squad rules, the overseas limit and the compulsory buys. Plans A, B and C also obey the need rule, the batter
limit and the role limit. Gain = mean over the two rating sets of the rise in the availability-weighted squad strength score."""
from __future__ import annotations

import itertools
import math
import time
from decimal import Decimal

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import csr_matrix

import market as MK
from squad_bench import DEPT_NAME

TOL = 0.93
VALUE_TIE = 0.001  # weight of three-lens value in the need-first objective: it only separates plans with the same gain
THIN_BALLS = 120   # below this a player's record is only indicative (the Round 2 sample rule)
STARTER = 0.05     # a pick who adds less than this to the squad strength score is cover


# ---------------------------------------------------------------- the need rule
def need_rule(ctx, A, weak=None, bought=None):
    """Needs, batter limit and role limit. 'auto' builds them from the squad's own weakest departments (Assumption).
    bought: traits of the players already bought at this auction; the limits cover the whole auction, not only what is left."""
    s = ctx.s
    cfg = s.cfg.get("need_rule") or "auto"
    n0 = 0 if bought is None else len(bought)
    slots = s.slots + n0
    out = {"notes": [], "needs": [], "max_batters": max(1, math.ceil(slots / 2)), "max_per_role": max(2, math.ceil(slots / 3)), "source": "auto",
           "have_roles": bought.role.value_counts().to_dict() if n0 else {}}
    out = _need_rule(ctx, A, weak, s, cfg, out, int(bought.late_pace.sum()) if n0 else 0)
    if n0:
        out["max_batters"] = max(0, out["max_batters"] - int(bought.batter.sum()))
    return out


def _need_rule(ctx, A, weak, s, cfg, out, late_bought):
    if isinstance(cfg, dict):
        out["source"] = "fixed in the squad file"
        out["max_batters"] = int(cfg.get("max_batters") or out["max_batters"])
        out["max_per_role"] = int(cfg.get("max_per_role") or out["max_per_role"])
        for n in cfg.get("needs", []):
            late = n.get("players") == "pace_overs_7_to_20"
            mem = set(A[A.late_pace].pid) if late else _fillers(ctx, A, n["departments"][0])[0]
            if late and int(n["min"]) <= late_bought:
                continue
            out["needs"].append({"label": n.get("label") or DEPT_NAME[n["departments"][0]], "departments": n["departments"],
                                 "min": int(n["min"]) - (late_bought if late else 0), "members": mem})
        return out
    weak = ctx.weak_departments() if weak is None else weak
    k = 1 if s.slots <= 2 else 2 if s.slots <= 4 else 3
    low = weak[weak.mean_rank > (ctx.n_ranked + 1) / 2].head(k)
    doubled = False
    for d in low.department:
        mem, note = _fillers(ctx, A, d)
        n = 1
        if not doubled and d != "wk_depth" and s.slots >= 6:  # two players for the weakest job that more than one man does
            n, doubled = 2, True
        n = min(n, len(mem))
        if note:
            out["notes"].append(note)
        if n:
            out["needs"].append({"label": DEPT_NAME[d], "departments": [d], "min": n, "members": mem})
    if not len(low):
        out["notes"].append("No department is in the weaker half, so no department is compulsory.")
    return out


def _fillers(ctx, A, dept, n=10):
    """The n best players in a department who can be afforded (mean of the two rating sets, each against the average team)."""
    avg = ctx.bench()[1].groupby("engine")[dept].mean()
    r = np.zeros(len(A))
    for e, j in ctx.sc.items():
        r += j.M[[j.row[p] for p in A.pid], j.skills.index(dept)] / avg[e] / len(ctx.sc)
    R = pd.Series(r, index=A.pid.to_numpy())
    afford = (A.set_index("pid").price <= ctx.s.max_bid(0, 0) + 1e-9) & ~(A.set_index("pid").overseas.astype(bool) & (ctx.s.os_slots == 0))
    top = set(R[afford & (R > 0)].sort_values(ascending=False, kind="stable").head(n).index)
    return top, "" if len(top) >= 3 else f"{DEPT_NAME[dept]}: only {len(top)} affordable players in the pool do this job."


def relax(rule, why):
    last = rule["needs"].pop()
    rule["notes"].append(f"The rule for '{last['label']}' was dropped: {why}.")
    return rule


# ---------------------------------------------------------------- search engine
class Search:
    def __init__(self, ctx, A, A_sum, rule, lock=()):
        self.ctx, self.s, self.rule = ctx, ctx.s, rule
        self.A, self.info = A, A.set_index("pid")
        self.ids = A.pid.astype(int).tolist()
        self.prices = MK.Prices(ctx.w.pmf, self.info, ctx.hammer_cap())  # the shared price distributions (lib/market.py)
        self.price = {int(p): self.prices.expected(int(p)) for p in A.pid}
        self.pay, self.win = self.price, None  # what a plan is costed at: expected prices, unless the simulator has fed its own back
        self.os = {int(p): bool(v) for p, v in zip(A.pid, A.overseas)}
        self.bat = {int(p): bool(v) for p, v in zip(A.pid, A.batter)}
        self.role = {int(p): str(v) for p, v in zip(A.pid, A.role)}
        self.val = {int(p): float(v) for p, v in zip(A.pid, A.value_above_floor)}
        self.val_sum = {int(p): float(v) for p, v in zip(A_sum.pid, A_sum.value_above_floor)}
        self.name = {int(p): str(v) for p, v in zip(A.pid, A.list_name)}
        self.lock = tuple(sorted(int(x) for x in lock))
        self.have = rule.get("have_roles") or {}  # roles already bought at this auction
        self._g = {}
        self.rate = float(A.attrs["rate"])

    # ---- money and probabilities
    def dist(self, p):
        return self.prices.dist(p)

    def p_within(self, plan, limit=None):
        """Chance that the plan's total price stays inside the purse if every pick goes at a market price. Exact: the price
        distributions are added up on the 5-lakh grid (Assumption: lots are independent)."""
        limit = self.s.purse if limit is None else limit
        d = np.ones(1)
        for p in plan:
            v, w = self.dist(p)
            k = np.rint(v * 20).astype(int)
            x = np.zeros(k.max() + 1)
            np.add.at(x, k, w)
            d = np.convolve(d, x)
        return float(d[: int(math.floor(limit * 20 + 1e-6)) + 1].sum())

    def p_win(self, p, W):
        """Chance of buying him with a limit of W: unsold (then bought at base), or the top rival stops at h and we hold h, or
        we bid one step more."""
        ps = self.prices.sold(p)
        v, w = self.dist(p)
        win = sum(wi * (0.5 * (h <= W + 1e-9) + 0.5 * (MK.next_bid(float(h)) <= W + 1e-9)) for h, wi in zip(v, w))
        return float((1 - ps) + ps * win)

    # ---- rules
    def cost(self, S):
        return round(sum(self.pay[p] for p in S), 2)

    def value(self, S):
        return sum(self.val[p] for p in S)

    def unmet(self, S):
        return sum(max(0, n["min"] - sum(p in n["members"] for p in S)) for n in self.rule["needs"])

    def ok_squad(self, S):
        return len(S) <= self.s.slots and sum(self.os[p] for p in S) <= self.s.os_slots

    def ok_part(self, S):
        return self.ok_squad(S) and self.cost(S) + self.s.reserve(len(S)) <= self.s.purse + 1e-9 and self.ok_rules(S, squad=False)

    def ok_rules(self, S, squad=True):
        """The squad limits, the batter limit and the role limit, whatever the plan costs."""
        if (squad and not self.ok_squad(S)) or sum(self.bat[p] for p in S) > self.rule["max_batters"]:
            return False
        r = dict(self.have)
        for p in S:
            r[self.role[p]] = r.get(self.role[p], 0) + 1
            if r[self.role[p]] > self.rule["max_per_role"]:
                return False
        return True

    def ok_plan(self, S):
        return len(S) >= self.s.min_buys and self.unmet(S) == 0 and all(p in S for p in self.lock) and self.ok_part(S)

    # ---- gains, worked out in batches and remembered
    def gains(self, plans):
        keys = [tuple(sorted(p)) for p in plans]
        new = [k for k in dict.fromkeys(keys) if k not in self._g]
        if new:
            for k, g in zip(new, self.ctx.gains(new)):
                self._g[k] = (float(g[0]), float(g[1]), float(g[2]))
        return [self._g[k] for k in keys]

    def gain(self, S):
        return self.gains([S])[0][2]

    # ---- exact programme for additive values
    def _solve(self, c, floors=(), exclude=(), need=True):
        n = len(self.ids)
        rows, lo, hi = [], [], []

        def add(v, a, b):
            rows.append(np.asarray(v, float))
            lo.append(a)
            hi.append(b)
        add(np.ones(n), self.s.min_buys, self.s.slots)
        add([self.os[p] for p in self.ids], 0, self.s.os_slots)
        add([self.pay[p] for p in self.ids], 0, self.s.purse + 1e-9)
        if need:
            add([self.bat[p] for p in self.ids], 0, self.rule["max_batters"])
            for r in sorted(set(self.role.values())):
                add([self.role[p] == r for p in self.ids], 0, max(0, self.rule["max_per_role"] - self.have.get(r, 0)))
            for q in self.rule["needs"]:
                add([p in q["members"] for p in self.ids], q["min"], n)
        for v, a in floors:
            add(v, a, np.inf)
        ub = np.array([0.0 if p in exclude else 1.0 for p in self.ids])
        lb = np.array([1.0 if p in self.lock and p not in exclude else 0.0 for p in self.ids])
        r = milp(-np.asarray(c, float), constraints=LinearConstraint(csr_matrix(np.array(rows)), lo, hi), integrality=np.ones(n),
                 bounds=(lb, ub), options={"mip_rel_gap": 0.0, "time_limit": 20})
        if r.x is None:
            return None, False
        return tuple(sorted(self.ids[i] for i in np.flatnonzero(r.x > 0.5))), r.status == 0

    def best_value(self, which="val", exclude=()):
        v = getattr(self, which)
        S, exact = self._solve([v[p] for p in self.ids], exclude=exclude)
        return S, (sum(v[p] for p in S) if S is not None else 0.0), exact

    # ---- the Round 2 listing of every plan near the best value (six slots or fewer)
    def enumerate_band(self, tol=TOL, which="val", node_limit=3_000_000):
        """Every plan within `tol` of the best value over the 45 best-value players and the 15 best who fill a need.
        None if there are too many to list."""
        v = getattr(self, which)
        A = self.A.assign(v=[v[int(p)] for p in self.A.pid])
        c = A[(A.v > 0) & (A.price <= self.s.purse)].sort_values("v", ascending=False, kind="stable")
        need_ids = set().union(*[n["members"] for n in self.rule["needs"]]) if self.rule["needs"] else set()
        c = pd.concat([c.head(45), c[c.pid.isin(need_ids)].head(15)]).drop_duplicates("pid")
        C = sorted([(int(p), self.price[int(p)], self.os[int(p)], v[int(p)], self.role[int(p)], self.bat[int(p)]) for p in c.pid], key=lambda x: -x[3])
        needs = [(n["members"], n["min"]) for n in self.rule["needs"]]
        out, best, nodes = [], [0.0], [0]
        s, mb, mr = self.s, self.rule["max_batters"], self.rule["max_per_role"]
        cum = np.r_[0, np.cumsum([x[3] for x in C])]

        def dfs(i, S, sp, nos, val, roles, nbat):
            nodes[0] += 1
            if nodes[0] > node_limit:
                raise OverflowError
            if (len(S) >= s.min_buys and val >= tol * best[0] - 1e-12 and all(sum(p in m for p in S) >= k for m, k in needs)
                    and all(p in S for p in self.lock)):
                out.append((val, sp, tuple(S)))
                best[0] = max(best[0], val)
            if len(S) >= s.slots:
                return
            left = s.slots - len(S)
            for j in range(i, len(C)):
                pid, p, o, g, rl, bt = C[j]
                if val + cum[min(j + left, len(C))] - cum[j] < tol * best[0] - 1e-12:
                    break
                if sp + p > s.purse + 1e-9 or nos + o > s.os_slots or roles.get(rl, 0) >= mr or (bt and nbat >= mb):
                    continue
                r2 = dict(roles)
                r2[rl] = r2.get(rl, 0) + 1
                dfs(j + 1, S + [pid], sp + p, nos + o, val + g, r2, nbat + bt)
        try:
            dfs(0, [], 0.0, 0, 0.0, dict(self.have), 0)
        except OverflowError:
            return None
        E = pd.DataFrame(out, columns=["value", "cost", "pids"])
        if not len(E):
            return E
        return E[E.value >= tol * E.value.max() - 1e-12].sort_values("value", ascending=False, kind="stable").reset_index(drop=True)

    # ---- heuristic search on squad strength
    def objective(self, S, g):
        return g[2] + VALUE_TIE * self.value(S) - 0.5 * self.unmet(S)

    def score_all(self, T):
        G = self.gains(T)
        o = np.array([self.objective(t, g) for t, g in zip(T, G)])
        if self.win is None or not len(T):
            return o
        # the simulator's chances: a target is won with chance q, and what he adds is lost with chance 1 - q (first order, as in the allowance for missed matches)
        k = np.argsort(-o, kind="stable")[:150]
        out = np.full(len(T), -1e9)
        need = [T[i][:a] + T[i][a + 1:] for i in k for a in range(len(T[i]))]
        W = iter(self.gains(need))
        for i in k:
            out[i] = o[i] - sum((1 - self.win[p]) * (G[i][2] - next(W)[2]) for p in T[i])
        return out

    def use_prices(self, cost, win):
        """Cost plans at the simulator's prices and count its chances of winning each player; None puts the expected prices back."""
        self.pay, self.win = cost or self.price, win

    def local(self, S, ok, pairs=0, pool=None):
        """Steepest one-for-one swaps, additions and removals over the whole pool, then two-for-two swaps among the `pairs` best."""
        pool = self.ids if pool is None else pool
        S = tuple(sorted(S))
        best = float(self.score_all([S])[0])
        while True:
            T = [S[:i] + S[i + 1:] for i in range(len(S)) if S[i] not in self.lock]
            for p in pool:
                if p in S:
                    continue
                if len(S) < self.s.slots:
                    T.append(tuple(sorted(S + (p,))))
                T += [tuple(sorted(S[:i] + S[i + 1:] + (p,))) for i in range(len(S)) if S[i] not in self.lock]
            move, best = self._step(T, ok, best)
            if move is None and pairs:
                out = [p for p in pool if p not in S]
                G = self.gains([tuple(sorted(S + (p,))) for p in out])
                near = [p for p, _ in sorted(zip(out, G), key=lambda x: -x[1][2])[:pairs]]
                near += sorted([p for p in out if p not in near], key=lambda p: -self.val[p] / max(self.price[p], MK.MIN_PRICE))[:8]
                T = []
                for a, b in itertools.combinations([i for i in range(len(S)) if S[i] not in self.lock], 2):
                    rest = tuple(x for k, x in enumerate(S) if k not in (a, b))
                    T += [tuple(sorted(rest + q)) for q in itertools.combinations(near, 2)]
                move, best = self._step(T, ok, best)
            if move is None:
                return S, best
            S = move

    def _step(self, T, ok, best):
        T = [t for t in dict.fromkeys(T) if ok(t)]
        if not T:
            return None, best
        o = self.score_all(T)
        i = int(np.argmax(o))
        return (T[i], float(o[i])) if o[i] > best + 1e-7 else (None, best)

    def beam(self, ok_part, width=30, ncand=60, pool=None):
        """Beam search on squad strength. Returns the best complete plans found at any depth."""
        if pool is None:
            single = self.singles()
            C = single.index[:ncand].tolist()
            for n in self.rule["needs"]:
                C += [p for p in single.index if p in n["members"]][:10]
            C += sorted(self.ids, key=lambda p: -self.val[p] / max(self.price[p], MK.MIN_PRICE))[:10]
        else:
            C = list(pool)
        C = [p for p in dict.fromkeys(C) if p not in self.lock]
        beam, done = [self.lock], []
        for _ in range(self.s.slots - len(self.lock)):
            T = [t for t in dict.fromkeys(tuple(sorted(S + (p,))) for S in beam for p in C if p not in S)
                 if ok_part(t) and self.unmet(t) <= self.s.slots - len(t)]
            if not T:
                break
            o = self.score_all(T)
            top = np.argsort(-o, kind="stable")[:width]
            beam = [T[i] for i in top]
            done += [(o[i], T[i]) for i in top if self.ok_plan(T[i])]
        return [t for _, t in sorted(done, key=lambda x: -x[0])[:6]]

    def singles(self):
        if not hasattr(self, "_single"):
            self._single = pd.Series([g[2] for g in self.gains([(p,) for p in self.ids])], index=self.ids).sort_values(ascending=False, kind="stable")
        return self._single

    def useful(self, short=False):
        """Players who add something alone, or have three-lens value, or can fill a need. short: the best of each, for a quick replan."""
        g = self.singles()
        need = set().union(*[n["members"] for n in self.rule["needs"]]) if self.rule["needs"] else set()
        if short:
            need = {p for n in self.rule["needs"] for p in sorted(n["members"], key=lambda p: -g[p])[:12]}
            return list(dict.fromkeys(g.index[:55].tolist() + sorted(self.ids, key=lambda p: -self.val[p] / max(self.price[p], MK.MIN_PRICE))[:15] + sorted(need)))
        return [p for p in self.ids if g[p] > 1e-6 or self.val[p] > 0 or p in need]

    def linear_starts(self, floors=()):
        """Integer programmes on each player's gain alone, with and without a price on money: good, varied starting plans."""
        g = self.singles()
        out = []
        for lam in (0.0, 0.05, 0.15):
            S, _ = self._solve([g[p] + 0.02 * self.val[p] - lam * self.price[p] for p in self.ids], floors=floors)
            if S is not None:
                out.append(S)
        return list(dict.fromkeys(out))

    # ---- the plans
    def plan_a(self, starts=(), quick=False):
        t = time.time()
        cand = [tuple(sorted(x)) for x in starts] + self.linear_starts() + ([] if quick else self.beam(self.ok_part))
        cand = [S for S in dict.fromkeys(cand) if self.ok_plan(S)]
        if not cand:
            S, _, _ = self.best_value()
            if S is None:
                return None, {}
            cand = [S]
        cand = [cand[i] for i in np.argsort(-self.score_all(cand), kind="stable")]
        res = dict(self.local(S, self.ok_plan, pool=self.useful(short=quick)) for S in cand[:2 if quick else 5])
        if not quick:  # the best plan once more: the whole pool, and two-for-two swaps (slow, and they rarely move)
            T, o = self.local(max(res, key=res.get), self.ok_plan, pairs=20)
            res[T] = o
        best = max(res, key=res.get)
        return best, {"seconds": round(time.time() - t, 1), "starts": len(cand), "objective": res[best]}

    def top_plans(self, starts=(), n=6, quick=False):
        """Several good and different plans for the simulator to play: the best ends of the search, and the best plans without each of the two
        players who carry most of the gain."""
        cand = [tuple(sorted(x)) for x in starts] + self.linear_starts() + ([] if quick else self.beam(self.ok_part, width=20, ncand=45))
        cand = [S for S in dict.fromkeys(cand) if self.ok_plan(S)]
        if not cand:
            return []
        cand = [cand[i] for i in np.argsort(-self.score_all(cand), kind="stable")]
        pool = self.useful(short=True)
        res = dict(self.local(S, self.ok_plan, pool=pool) for S in cand[:2 if quick else 4])
        best = max(res, key=res.get)
        full = self.gain(best)
        stars = sorted((p for p in best if p not in self.lock), key=lambda p: self.gain(tuple(x for x in best if x != p)) - full)[:1 if quick else 2]
        for p in stars:
            rest = tuple(x for x in best if x != p)
            if len(rest) >= self.s.min_buys and self.unmet(rest) == 0:
                T, o = self.local(rest, self.ok_plan, pool=[x for x in pool if x != p])
                res[T] = o
        for S in cand[:n]:
            res.setdefault(S, float(self.score_all([S])[0]))
        return sorted(res, key=res.get, reverse=True)[:n]

    def greedy(self):
        """Second method for Plan A: add the best affordable player one at a time, then one-for-one swaps."""
        S = self.lock
        while len(S) < self.s.slots:
            T = [tuple(sorted(S + (p,))) for p in self.ids if p not in S]
            T = [t for t in T if self.ok_part(t) and self.unmet(t) <= self.s.slots - len(t)]
            if not T:
                break
            S = T[int(np.argmax(self.score_all(T)))]
        return self.local(S, self.ok_plan) if self.ok_plan(S) else (None, -1e9)

    def plan_c(self, vb, vs, tol=TOL):
        """At least tol of the best value on both quality measures; among those the largest squad-strength gain, then value, then
        the chance of fitting the purse. Six slots or fewer: every such plan is listed. More: search from several starts."""
        E = self.enumerate_band(tol) if self.s.slots <= 6 else None
        E1 = self.enumerate_band(tol, "val_sum") if E is not None and len(E) else None
        if E1 is not None and len(E1):
            b4, b1 = E.value.max(), E1.value.max()
            P = list(dict.fromkeys([tuple(sorted(p)) for p in E.pids] + [tuple(sorted(p)) for p in E1.pids]))
            f = [(sum(self.val[p] for p in S) / b4, sum(self.val_sum[p] for p in S) / b1) for S in P]
            keep = [(S, x) for S, x in zip(P, f) if min(x) >= tol - 1e-9]
            if keep:
                g = self.gains([S for S, _ in keep])
                i = min(range(len(keep)), key=lambda i: (-round(g[i][2], 2), -sum(keep[i][1]) / 2, -self.p_within(keep[i][0])))
                S, x = keep[i]
                return S, dict(method=f"every plan listed ({len(E)} within {tol:.0%} of the best on the main measure)", n_band=len(E),
                               n_both=len(keep), share_main=x[0], share_sum=x[1], tol=tol)
        for t in (tol, 0.90, 0.85, 0.80):
            fl = [([self.val[p] for p in self.ids], t * vb), ([self.val_sum[p] for p in self.ids], t * vs)]

            def ok(S, t=t):
                return self.ok_plan(S) and self.value(S) >= t * vb - 1e-9 and sum(self.val_sum[p] for p in S) >= t * vs - 1e-9
            st = [S for S in self.linear_starts(fl) if ok(S)]
            if st:
                res = dict(self.local(S, ok, pool=self.useful()) for S in st)
                S = self.local(max(res, key=res.get), ok, pairs=15)[0]
                return S, dict(method=f"search from {len(st)} starts (too many plans to list)", n_band=None, n_both=None,
                               share_main=self.value(S) / vb, share_sum=sum(self.val_sum[p] for p in S) / vs, tol=t)
        return None, {}

    def dream(self):
        """Best buys with no purse limit: the Dream 6 method of s7m_dream_six.py, for any number of slots."""
        single, N, ok = self.singles(), self.s.slots, self.ok_squad

        def swaps(S, pool):
            best = self.gain(S)
            while True:
                T = [tuple(sorted(S[:i] + S[i + 1:] + (p,))) for i in range(len(S)) for p in pool if p not in S]
                T = [t for t in dict.fromkeys(T) if ok(t)]
                g = [x[2] for x in self.gains(T)]
                i = int(np.argmax(g)) if g else -1
                if i < 0 or g[i] <= best + 1e-9:
                    return tuple(sorted(S)), best
                S, best = T[i], g[i]
        C, beam = single.index[:45].tolist(), [()]
        for _ in range(N):
            T = [t for t in dict.fromkeys(tuple(sorted(S + (p,))) for S in beam for p in C if p not in S) if ok(t)]
            g = np.array([x[2] for x in self.gains(T)])
            beam = [T[i] for i in np.argsort(-g, kind="stable")[:25]]
        SA, vA = swaps(beam[0], self.ids)
        S = ()
        for _ in range(N):
            T = [t for t in (tuple(sorted(S + (p,))) for p in self.ids if p not in S) if ok(t)]
            S = T[int(np.argmax([x[2] for x in self.gains(T)]))]
        SB, vB = swaps(S, single.index[:120].tolist())
        D = SA if vA >= vB else SB
        for p in sorted(D, key=lambda p: -self.price[p]):  # a buy who adds nothing is not part of the dream
            rest = tuple(x for x in D if x != p)
            if self.gain(rest) >= max(vA, vB) - 5e-4:
                D = rest
        return D, dict(method_a=vA, method_b=vB, a_not_beaten=bool(vA >= vB - 1e-9), same=SA == SB)

    def small_case_check(self, n=20, k=4):
        """On a small case every plan can be listed. The search must find the same best plan value."""
        pool = sorted(self.singles().index[:n].tolist())
        old = (self.s.slots, self.s.min_buys, self.rule["needs"], self.lock)
        try:
            self.s.slots, self.s.min_buys, self.rule["needs"], self.lock = min(k, old[0]), 0, [], ()
            slots = self.s.slots
            P = [c for r in range(1, slots + 1) for c in itertools.combinations(pool, r) if self.ok_part(c)]
            if not P:
                return dict(players=len(pool), slots=slots, plans=0, listed_best=0.0, search_best=0.0, ok=True)
            full = float(self.score_all(P).max())
            got = max(self.local(S, self.ok_part, pairs=20, pool=pool)[1] for S in self.beam(self.ok_part, width=20, pool=pool)[:3])
        finally:
            self.s.slots, self.s.min_buys, self.rule["needs"], self.lock = old
        return dict(players=len(pool), slots=slots, plans=len(P), listed_best=full, search_best=got, ok=bool(got >= full - 1e-7))

    # ---------------------------------------------------------------- what is shown for a plan
    def alternatives(self, S, p, W, by):
        """Two replacements for a pick. by='gain': the largest squad strength with him in the slot. by='value': look-alikes by
        value per crore, then the same role (the Round 2 rule)."""
        rest = tuple(x for x in S if x != p)
        if by == "gain":
            grp = self.role[p].split("-")[0]
            c = [x for x in self.ids if x not in S and self.price[x] <= W + 1e-9 and self.role[x].split("-")[0] == grp]
            c = [x for x in c if self.ok_plan(tuple(sorted(rest + (x,))))] or [x for x in c if self.ok_part(tuple(sorted(rest + (x,))))]
            a = [c[i] for i in np.argsort(-self.score_all([rest + (x,) for x in c]), kind="stable")[:2]] if c else []
            return self._any_other(S, rest, W, a)
        nb = self.ctx.w.neigh
        os_full = (not self.os[p]) and sum(self.os[x] for x in S) >= self.s.os_slots

        def rank(ids):
            ids = [x for x in ids if self.price[x] <= W + 1e-9 and not (os_full and self.os[x])]
            return sorted(ids, key=lambda x: -self.val[x] / self.price[x])
        a = rank([int(x) for x in nb[nb.target_pid == p].nb_pid if int(x) in self.price and int(x) not in S])
        if len(a) < 2:
            a += rank([x for x in self.ids if self.role[x] == self.role[p] and x not in S and x not in a and self.val[x] > 0])
        return self._any_other(S, rest, W, a[:2])

    def _any_other(self, S, rest, W, a):
        """If a role has fewer than two affordable replacements, the best affordable player of any role who keeps the plan valid."""
        if len(a) >= 2:
            return a
        c = [x for x in self.ids if x not in S and x not in a and self.price[x] <= W + 1e-9 and self.ok_plan(tuple(sorted(rest + (x,))))]
        return a + [c[i] for i in np.argsort(-self.score_all([rest + (x,) for x in c]), kind="stable")[:2 - len(a)]] if c else a

    def walk_aways(self, S, rule):
        """rule='anchor': the pick who adds most may use the money left after the others at expected prices; the rest stop at their
        expected price. rule='value': the overpay that still beats the best plan without him, never above his market upper quartile."""
        s, cost, out = self.s, self.cost(S), {}
        cap = self.ctx.hammer_cap()
        if rule == "anchor":
            full = self.gain(S)
            share = {p: full - self.gain(tuple(x for x in S if x != p)) for p in S}
            anchor = max(share, key=share.get)
            for p in S:
                if p != anchor:
                    out[p] = (self.price[p], "Stop at the expected price")
                    continue
                lim = min(s.purse - (cost - self.price[p]), max(cap, self.price[p]))
                out[p] = (round(max(MK.snap_down(round(lim, 2), float(self.info.base_cr[p])), self.price[p]), 2),
                          "Anchor: the purse less the other picks at expected prices")
            return out
        v = self.value(S)
        for p in S:
            _, v_wo, _ = self.best_value(exclude=(p,))
            q75 = float(self.info.q75[p]) if pd.notna(self.info.q75[p]) else self.price[p]
            W = min(self.price[p] + (v - v_wo) / self.rate, MK.snap_up(q75, float(self.info.base_cr[p])), s.purse - (cost - self.price[p]))
            out[p] = (round(MK.snap_down(round(max(W, self.price[p]), 6), float(self.info.base_cr[p])), 2),
                      "Value rule: worth against the best plan without him, his market upper quartile and the purse")
        return out

    def team_gains(self):
        if not hasattr(self, "_tg"):
            self._tg = self.ctx.team_gains(self.ids)
        return self._tg

    def table(self, S, rule, by, walk=None, alts=None):
        """One row per pick: prices, walk-away, alternatives, chance of winning and what he adds."""
        S = tuple(S)
        walk = walk or self.walk_aways(S, rule)
        full = self.gains([S])[0]
        tg = self.team_gains()
        rows = []
        for p in S:
            r = self.info.loc[p]
            wo = self.gains([tuple(x for x in S if x != p)])[0]
            add = full[2] - wo[2]
            alt = (alts[p] if alts else self.alternatives(S, p, walk[p][0], by)) + [None, None]
            rv = tg.loc[p].drop("Given squad").sort_values(ascending=False)
            rows.append({"pid": p, "player": r.list_name, "role_code": r.role, "role": r.role_name, "overseas": bool(r.overseas),
                         "base_cr": float(r.base_cr), "expected_price_cr": self.price[p], "q25_cr": _f(r.q25), "q50_cr": _f(r.q50),
                         "q75_cr": _f(r.q75), "q90_cr": _f(r.q90), "walk_away_cr": walk[p][0], "walk_away_rule": walk[p][1],
                         "chance_of_winning": round(self.p_win(p, walk[p][0]), 4),
                         "adds_to_strength": round(add, 3), "adds_v5": round(full[0] - wo[0], 3), "adds_v42": round(full[1] - wo[1], 3),
                         "squad_role": "Starter" if add >= STARTER else "Cover",
                         "fills": "; ".join(n["label"] for n in self.rule["needs"] if p in n["members"]),
                         "value_points": round(self.val[p], 4), "lens_fit": round(float(r.lens_fit), 3),
                         "lens_quality": round(float(r.lens_quality), 3), "lens_market": round(float(r.lens_market), 3),
                         "alt_1": self.name.get(alt[0], ""), "alt_1_pid": alt[0], "alt_1_price_cr": self.price.get(alt[0]),
                         "alt_2": self.name.get(alt[1], ""), "alt_2_pid": alt[1], "alt_2_price_cr": self.price.get(alt[1]),
                         "top_rival": rv.index[0] if len(rv) and rv.iloc[0] > 0.1 else "", "rivals_wanting_him": int((rv > 0.1).sum()),
                         "top_rival_max_bid_cr": round(float(self.ctx.room.max_bid[rv.index[0]]), 2) if len(rv) else None,
                         "set_no": int(r.set_no) if pd.notna(r.get("set_no")) else None, "comes_up": f"Set {int(r.set_no)} ({r.set_name})" if pd.notna(r.get("set_no")) and isinstance(r.get("set_name"), str) else "",
                         "registration_confirmed": "registration_unconfirmed" not in str(r.pool_source),
                         "balls_in_data": int(self.ctx.w.balls.get(p, 0)), "ipl_matches": int(self.ctx.w.ipl_matches.get(p, 0)),
                         "thin_record": bool(self.ctx.w.balls.get(p, 0) < THIN_BALLS),
                         "batting_hand": r.batting_type if isinstance(r.batting_type, str) else ""})
        T = pd.DataFrame(rows)
        for c in ("alt_1_pid", "alt_2_pid"):
            T[c] = T[c].astype("Int64")
        return T.sort_values(["adds_to_strength", "expected_price_cr"], ascending=False, kind="stable").reset_index(drop=True)

    def summary(self, S, T, code, title, extra=None):
        st0, st1 = self.ctx.state(), self.ctx.state(S)
        g = self.gains([S])[0]
        c0 = Decimal(str(self.cost(S)))
        worst = max([c0 - Decimal(str(a)) + Decimal(str(b)) for a, b in zip(T.expected_price_cr, T.walk_away_cr)] or [Decimal(0)])
        d = {"plan": code, "title": title, "pids": [int(x) for x in T.pid], "players": T.player.tolist(), "buys": len(S),
             "overseas_buys": int(sum(self.os[p] for p in S)), "cost_cr": self.cost(S), "purse_cr": self.s.purse,
             "purse_left_cr": round(self.s.purse - self.cost(S), 2), "cost_median_cr": round(float(T.q50_cr.sum()), 2),
             "chance_within_purse": round(self.p_within(S), 4), "worst_case_one_walk_away_cr": float(worst),
             "gain_v5": round(g[0], 3), "gain_v42": round(g[1], 3), "gain": round(g[2], 3), "teams_ranked": self.ctx.n_ranked,
             "value_points": round(self.value(S), 4), "value_points_sum": round(sum(self.val_sum[p] for p in S), 4),
             "batters": int(sum(self.bat[p] for p in S)), "max_in_one_role": int(T.role_code.value_counts().max()) if len(T) else 0,
             "needs_met": {n["label"]: int(sum(p in n["members"] for p in S)) for n in self.rule["needs"]}}
        for e, sfx in (("v5", ""), ("v42", "_v42")):
            d["score_before" + sfx], d["score_after" + sfx] = round(float(st0.expected[e]), 2), round(float(st1.expected[e]), 2)
            d["rank_before" + sfx], d["rank_after" + sfx] = int(st0.rank_expected[e]), int(st1.rank_expected[e])
        d.update(extra or {})
        return d


def _f(x):
    return round(float(x), 2) if pd.notna(x) else None
