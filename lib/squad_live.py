"""The squad and the room after some lots have been sold. Used by the live auction page and by what-if runs.

A lot is {"pid", "player", "team", "price_cr"}; team is "US" for the given squad, an IPL team code for a rival, or "UNSOLD".
When we buy, the player joins the squad and the price comes off the purse. When a rival buys, the player leaves the pool, joins that
team's squad, and the price and a slot come off that team."""
from __future__ import annotations

import copy

import pandas as pd

import squad_bench as SB
import squad_config as Q
from squad_search import Search, need_rule, relax
from squad_value import three_lens, traits

US = "US"


def _int(x):
    return int(x) if x is not None and not pd.isna(x) else None


class LiveState:
    def __init__(self, world, table, cfg, index, lots=(), folder=None, what_if=None):
        self.world, self.index, self.lots = world, index, [dict(x) for x in lots]
        self.what_if = what_if or cfg.get("what_if") or {}
        base = Q.build(table, cfg, index, folder)
        self.start = base
        ours = [x for x in self.lots if x["team"] == US]
        t = table.copy()
        for c in ("player_id",):
            if c in t.columns:
                t[c] = t[c].astype(object)
        pool = world.pool[world.pool.pid.notna()].copy()
        pool["pid"] = pool.pid.astype(int)
        pool = pool.drop_duplicates("pid").set_index("pid")
        if ours:
            t = pd.concat([t, pd.DataFrame([{"player_name": x["player"], "player_id": str(x["pid"]), "overseas": "Yes" if bool(pool.overseas[x["pid"]]) else "No",
                                             "role_as_given": pool.role[x["pid"]], "salary_cr": x["price_cr"], "wicketkeeper": "Yes" if pool.role[x["pid"]] == "Wicketkeeper" else "No"}
                                            for x in ours])], ignore_index=True)
        c = copy.deepcopy(cfg)
        spent = round(sum(x["price_cr"] for x in ours), 2)
        c["purse_left_cr"] = round(base.purse - spent, 2)
        c["salary_cap_cr"] = c["salaries_committed_cr"] = None
        c["open_slots"] = base.slots - len(ours)
        c["overseas_slots_left"] = base.os_slots - sum(bool(pool.overseas[x["pid"]]) for x in ours)
        self.squad = Q.build(t, c, index, folder)
        self.spent = spent
        self.problems = [p for p in self.squad.problems if not p.startswith("There is no open slot")]
        self.full = self.squad.slots == 0
        self.ctx = SB.Context(world, self.squad)
        for x in self.lots:
            tm = x["team"]
            if tm in self.ctx.room.index:
                o = bool(pool.overseas[x["pid"]])
                self.ctx.room.loc[tm, "purse_cr"] = round(self.ctx.room.purse_cr[tm] - x["price_cr"], 2)
                self.ctx.room.loc[tm, "open_slots"] -= 1
                self.ctx.room.loc[tm, "held"] += 1
                self.ctx.room.loc[tm, "open_os_slots"] -= int(o)
                if tm in self.ctx.real:
                    self.ctx.real[tm] = self.ctx.real[tm] + [x["pid"]]
        self.ctx.refresh_room()
        self.gone = {x["pid"] for x in self.lots if x["team"] != "UNSOLD"}

    def resolve(self, names):
        """Names or IDs of pool players, from the what-if controls."""
        A = self.world.pool
        out = []
        for n in names or []:
            if str(n).strip().isdigit():
                out.append(int(n))
                continue
            hit = A[A.list_name.astype(str).str.lower() == str(n).strip().lower()].pid.dropna()
            if not len(hit):
                raise ValueError(f"{n} is not in the auction pool.")
            out.append(int(hit.iloc[0]))
        return out

    def search(self, organiser=None):
        wi = self.what_if
        out = set(self.resolve(wi.get("rule_out"))) | self.gone
        w = float(self.squad.cfg.get("organiser_weight") or 0)
        A, A1 = (three_lens(self.ctx, q, exclude=out, organiser=organiser, weight=w) for q in ("primary", "sum"))
        for n, v in (wi.get("price_override_cr") or {}).items():
            p = self.resolve([n])[0]
            for X in (A, A1):
                X.loc[X.pid == p, "price"] = float(v)
        lock = [p for p in self.resolve(wi.get("lock_in")) if p not in self.gone]
        missing = [p for p in lock if p not in set(A.pid)]
        if missing:
            raise ValueError(f"A locked player is not available to buy (ID {missing}).")
        rule = need_rule(self.ctx, A, bought=traits(self.world, [x["pid"] for x in self.lots if x["team"] == US]))
        S = Search(self.ctx, A, A1, rule, lock=lock)
        while S.best_value()[0] is None and rule["needs"]:  # the money or the slots cannot cover every weak department
            relax(rule, "no plan inside the purse and the slots can meet it together with the others")
        if S.best_value()[0] is None and not lock:  # very little money: the limits on batters and roles are eased before giving up
            rule["max_batters"], rule["max_per_role"], S.have = self.squad.slots, self.squad.slots, {}
            rule["notes"].append("The batter and role limits were lifted: no plan inside the purse can meet them.")
        self.A, self.A1, self.rule = A, A1, rule
        return S
