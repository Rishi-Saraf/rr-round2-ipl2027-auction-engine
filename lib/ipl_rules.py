"""IPL auction price rules used by every v5 step (S5 prices, S6 simulator, S7 plan).

Base-price slabs (Data): eight reserve prices in the 2026 auction list - INR 2 crore, 1.5 crore, 1.25 crore, 1 crore,
75 lakh, 50 lakh, 40 lakh and 30 lakh (iplt20.com, "TATA IPL 2026 Player Auction List announced"; Sportskeeda, same list).
Category pattern (Data, soft): since the 2025 cycle capped players register at INR 75 lakh or more and uncapped players at
INR 30, 40 or 50 lakh (reports of the 2025 rule; 2025 and 2026 registers). The 2027 register has exceptions, so it is a
check, not a hard rule.
Bid ladder: the increment depends on the current bid. Verified on every sold price in our auction files (s5_00_rules_check):
  2023: 5 lakh to 1 crore, 10 lakh to 2 crore, 20 lakh to 5 crore, 25 lakh above
  2024: 5 lakh to 1 crore, 10 lakh to 2 crore, 20 lakh to 10 crore, 25 lakh above
  2025 (mega): as 2023 (also the published 2025 rule)
  2026: 5 lakh to 1 crore, 10 lakh to 2 crore, 20 lakh above (13 of 13 lots above 5 crore on the 20-lakh grid)
2027 (Assumption until the auction briefing on 15.12.2026): the 2026 ladder, the latest mini-auction. Sensitivity: 2025 ladder.
Bids sit on a fixed grid: the next bid after a base of 1.25 crore is 1.30 crore, not 1.35 crore (2025 rules note)."""
import math

BASE_SLABS = (0.30, 0.40, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00)
CAPPED_SLABS = (0.75, 1.00, 1.25, 1.50, 2.00)
UNCAPPED_SLABS = (0.30, 0.40, 0.50)
# (upper end of the band in crore, increment in crore); the last band is open-ended
LADDERS = {
    2023: ((1.0, 0.05), (2.0, 0.10), (5.0, 0.20), (math.inf, 0.25)),
    2024: ((1.0, 0.05), (2.0, 0.10), (10.0, 0.20), (math.inf, 0.25)),
    2025: ((1.0, 0.05), (2.0, 0.10), (5.0, 0.20), (math.inf, 0.25)),
    2026: ((1.0, 0.05), (2.0, 0.10), (math.inf, 0.20)),
}
LADDERS[2027] = LADDERS[2026]  # Assumption
LADDER_2027 = LADDERS[2027]
TOP = 70.0  # grid built up to INR 70 crore (above any team's purse)


def build_grid(ladder=LADDER_2027, lo=0.0, top=TOP):
    """All valid bid values: multiples of each band's increment, counted from the band's lower end."""
    pts, start = [], 0.0
    for hi, inc in ladder:
        end = min(hi, top)
        k = 0
        while True:
            v = round(start + k * inc, 2)
            if v > end + 1e-9:
                break
            if v >= lo - 1e-9:
                pts.append(v)
            k += 1
        start = end
        if end >= top:
            break
    return sorted(set(pts))


_GRIDS = {}


def grid(ladder=LADDER_2027):
    key = id(ladder)
    if key not in _GRIDS:
        _GRIDS[key] = build_grid(ladder)
    return _GRIDS[key]


def increment(price, ladder=LADDER_2027):
    for hi, inc in ladder:
        if price < hi - 1e-9:
            return inc
    return ladder[-1][1]


def next_bid(price, ladder=LADDER_2027):
    """The smallest valid bid strictly above the current bid (works from an off-grid base such as 1.25 crore)."""
    g = grid(ladder)
    for v in g:
        if v > price + 1e-9:
            return v
    return round(price + ladder[-1][1], 2)


def snap_up(price, base, ladder=LADDER_2027):
    """A hammer price: the base itself, or the smallest valid bid at or above the price."""
    if price <= base + 1e-9:
        return round(base, 2)
    g = grid(ladder)
    for v in g:
        if v >= price - 1e-9 and v > base + 1e-9:
            return v
    return round(price, 2)


def on_ladder(price, base, ladder=LADDER_2027):
    """True if a price could be a hammer price for this base."""
    return abs(price - base) < 1e-6 or (price > base and any(abs(price - v) < 1e-6 for v in grid(ladder)))


def base_ok(base):
    return any(abs(base - s) < 1e-6 for s in BASE_SLABS)


def base_category_ok(base, capped):
    slabs = CAPPED_SLABS if capped else UNCAPPED_SLABS
    return any(abs(base - s) < 1e-6 for s in slabs)


MIN_SQUAD = 18


def team_max_bid(purse_cr, squad_before, min_price=0.30, min_squad=MIN_SQUAD):
    """Most a team can bid for one player and still fill its minimum squad at the minimum base price."""
    return purse_cr - min_price * max(0, min_squad - squad_before - 1)


def hammer_cap(max_bids, ladder=LADDER_2027):
    """No lot can sell above the second-highest team maximum plus one increment, nor above the highest maximum."""
    s = sorted(max_bids, reverse=True)
    if len(s) < 2:
        return s[0]
    return min(next_bid(s[1], ladder), s[0])


def snap_down(limit, base, ladder=LADDER_2027):
    """The highest valid bid at or below a limit (a walk-away must never exceed the money available)."""
    if limit <= base + 1e-9:
        return round(base, 2)
    best = round(base, 2)
    for v in grid(ladder):
        if v > limit + 1e-9:
            break
        if v > base + 1e-9:
            best = v
    return best
