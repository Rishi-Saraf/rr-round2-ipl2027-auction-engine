"""The one shared source for everything the plan search and the auction simulator both use.

  rules      the IPL bid ladder, base prices, squad and overseas limits, and the money a team must keep back for its compulsory slots
  scorer     the squad strength score (with the allowance for missed matches), through fastscore_jit
  prices     the price model's distribution for each player
  values     what a player is worth to each team: the rise in that team's own squad strength
  teams      the live state of a team: squad, purse, open slots, overseas slots

Neither side keeps its own copy of any of these. tests/test_one_source.py fails if a rule or a constant is defined a second time.
Money inside the simulator is counted in steps of 5 lakh ("ticks"), so that bids are whole numbers; `to_ticks` and `to_crore` convert."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import ipl_rules as IR
import rr_common as rc

# ---------------------------------------------------------------- the two auction engines (the name goes into squad_config.json, "auction_engine")
ROUND_2 = "round_2"                  # the price model's prices; plans are chosen at expected prices
BY_NEED = "teams_bid_by_need"        # every team bids by its own need and purse; plans are chosen on simulated auctions
ENGINE_NAMES = {BY_NEED: "Each team bids by its own need and purse", ROUND_2: "Round 2 method (market prices)"}

# ---------------------------------------------------------------- rules: every limit is read from here
MIN_SQUAD = IR.MIN_SQUAD
MAX_SQUAD = rc.MAX_SQUAD
MAX_SQUAD_OVERSEAS = rc.MAX_SQUAD_OS
MAX_PLAYING_OVERSEAS = rc.MAX_PLAYING_OS
BASES = IR.BASE_SLABS
MIN_PRICE = min(BASES)
MIN_PRICE_CAPPED = min(IR.CAPPED_SLABS)
TICKS_PER_CRORE = 20  # 5 lakh
SEATS = 10            # teams in the room
SEED = 2027           # fixed, so that a run can be repeated exactly
N_RUNS = 2000         # simulated auctions per plan

next_bid, snap_up, snap_down, on_ladder, hammer_cap = IR.next_bid, IR.snap_up, IR.snap_down, IR.on_ladder, IR.hammer_cap


def reserve(min_squad, held_after):
    """Money a team must keep back when it holds `held_after` players: the minimum price for every compulsory slot still empty."""
    return round(MIN_PRICE * max(0, int(min_squad) - int(held_after)), 2)


def max_bid(purse, min_squad, held):
    """The most a team can bid for one more player and still fill its compulsory slots."""
    return round(float(purse) - reserve(min_squad, held + 1), 2)


def to_ticks(crore):
    return np.rint(np.asarray(crore, float) * TICKS_PER_CRORE).astype(np.int64)


def to_crore(ticks):
    return np.round(np.asarray(ticks, float) / TICKS_PER_CRORE, 2)


def ladder_tables(ladder=IR.LADDER_2027, min_price=MIN_PRICE):
    """up[t] = the smallest valid bid above t; down[t] = the largest valid bid at or below t (both in ticks), from the ladder in ipl_rules."""
    g = to_ticks(IR.build_grid(ladder))
    top = int(g[-1])
    up, down = np.zeros(top + 1, np.int64), np.zeros(top + 1, np.int64)
    j = np.searchsorted(g, np.arange(top + 1), side="right")
    up[:] = g[np.minimum(j, len(g) - 1)]
    down[:] = g[np.maximum(j - 1, 0)]
    return up, down


# ---------------------------------------------------------------- prices
class Prices:
    """The price model's distribution for each player: price if sold, and the chance of a sale. `cap` is the most anyone in the room can pay."""

    def __init__(self, pmf, info, cap):
        """pmf: table pid, price_cr, prob_if_sold. info: table indexed by player ID with base_cr, price (expected price) and p_sold."""
        self.info, self.cap, self._d = info, float(cap), {}
        P = pmf.dropna(subset=["pid"])
        P = P[P.pid.isin(info.index)]
        for p, g in P.groupby("pid"):
            b = float(info.base_cr[int(p)])
            v, w = np.minimum(g.price_cr.to_numpy(float), max(self.cap, b)), g.prob_if_sold.to_numpy(float)
            self._d[int(p)] = (v, w / w.sum())

    def dist(self, p):
        return self._d.get(p) or (np.array([self.expected(p)]), np.ones(1))

    def expected(self, p):
        return round(float(self.info.price[p]), 2)

    def base(self, p):
        return float(self.info.base_cr[p])

    def sold(self, p):
        v = self.info.p_sold[p]
        return float(v) if pd.notna(v) else 0.9


# ---------------------------------------------------------------- teams
@dataclass
class Team:
    """A team's live state. The simulator moves it on after every sale; the plan search reads the given squad's."""
    name: str
    squad: list
    purse: float
    slots: int
    os_slots: int
    held: int
    min_squad: int = MIN_SQUAD
    mix: np.ndarray = field(default=None, repr=False)  # pitch mix of its fixtures

    @property
    def max_bid(self):
        return max_bid(self.purse, self.min_squad, self.held) if self.slots > 0 else 0.0

    def can_take(self, overseas):
        return self.slots > 0 and (self.os_slots > 0 or not overseas)

    def buy(self, pid, price, overseas):
        self.squad = self.squad + [int(pid)]
        self.purse = round(self.purse - float(price), 2)
        self.slots -= 1
        self.held += 1
        self.os_slots -= int(bool(overseas))


# ---------------------------------------------------------------- what a player is worth to each team
def team_gain_table(scorer, teams, pids):
    """Rise in each team's own full-strength score (checkpoint ratings) if it adds one player: rows are teams, columns are players.
    This is the team gain table of the Round 2 engine (s6_auction_sim/code/s6a_team_gains.py), and the first bid of every rival uses it."""
    keep = scorer.fw.copy()
    G, B = np.zeros((len(teams), len(pids))), np.zeros(len(teams))
    for i, t in enumerate(teams):
        scorer.set_mix(t.mix / t.mix.sum())
        B[i] = scorer.score(t.squad)
        G[i] = scorer.many([t.squad + [int(p)] for p in pids], full_only=True)[1] - B[i]
    scorer.set_mix(keep)
    return G, B
