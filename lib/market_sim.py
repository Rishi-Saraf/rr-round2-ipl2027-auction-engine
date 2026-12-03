"""Simulated auctions in which every team bids by its own need and purse (Model). Rules, prices, teams and gains come from lib/market.py.

For each player who comes up, each team's highest bid is worked out from its state at that moment:
  need part     the rise in its own squad strength from this player x its rupees per strength point
  market part   a draw from the price model, the same for all teams in that auction, times each team's own opinion (random noise) and its
                own money: (its money per open slot now / the league's at the start) to a fitted power
  room          the market part of a contested player moves with the money in the room: the money of the teams that can still buy, divided by
                the market value of the players still to come. Money left over at the end is lost, so teams that have saved bid up the next man
  bid           weight x need part + (1 - weight) x market part, never more than its purse less the money it must keep back,
                and nothing without a slot, or without an overseas slot for an overseas player
The highest bid wins. The price is the next valid bid above the second-highest, never above the winner's own limit; the base price if
only one team bids. A team the market part says is interested pays at least the base price; where the market part is nothing in that auction,
no rival bids. Nobody at base: unsold, and he comes back in the accelerated round. The price model's chance of a sale covers the whole auction,
so a man unsold in the main round is bought there only by us, or by a team that must still fill a compulsory slot, at his base price.
After a sale the buyer's squad, purse and slots change, and its gains are worked out again from the new squad.

Our own team follows its plan. Each target has a share of the purse (his walk-away price; the shares fit the purse together) and a ceiling. For the
man who comes up we may bid what is left after keeping the shares of the targets still to come, up to his ceiling. So money saved on one player
moves to the next. Replacements open when a target is lost."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from fastscore_jit import _best

HEAT_LOW, HEAT_HIGH = 0.25, 4.0  # the room factor never goes outside these
BLEND_PLAIN, BLEND_ABOVE_BASE, BLEND_FLOOR, BLEND_GATED = 0, 1, 2, 3
ROOM_LIVE, ROOM_EMPTY, ROOM_FIXED = 0, 1, 2  # rivals bid; no rivals; every price fixed at the expected price


def second_of(n, reps=200_000, seed=3):
    """Expected second-largest of n standard normal draws, for n = 0 to `n`. It centres the noise, so that with weight 0 the price has
    the price model's own distribution."""
    rng = np.random.default_rng(seed)
    z = np.sort(rng.standard_normal((reps, n)), axis=1) if n else np.zeros((1, 0))
    out = np.zeros(n + 1)
    z = rng.standard_normal((reps, n))
    for k in range(2, n + 1):
        out[k] = np.partition(z[:, :k], k - 2, axis=1)[:, k - 2].mean()
    return out


@njit(cache=True)
def _full(M, isos, idx, n, W, kl, taus, pw, fw, maxos, size, chosen):
    s = 0.0
    t = np.zeros(n, np.bool_)
    for p in range(4):
        v, _ = _best(M, isos, idx, n, -1, W, kl, taus, pw[p], maxos, size, chosen, t)
        s += fw[p] * v
    return s


@njit(cache=True)
def _bid(need, mk, at_base, base, w, blend, alone):
    """Highest bid of one team before its purse limit (in ticks, not yet a valid bid); 0 = no interest."""
    if blend == 3 and mk <= 0.0:
        return 0.0  # the market has no interest in him in this auction: need decides who bids and how high, not whether he is wanted
    if at_base and not alone:
        mk = 0.0
    if blend != 1:
        x = w * need + (1.0 - w) * mk
        return max(x, float(base)) if blend >= 2 and mk >= base - 1e-9 else x  # a team the market says is interested pays at least the base price
    if mk < base - 1e-9 and need < base - 1e-9:
        return 0.0
    return base + w * max(0.0, need - base) + (1.0 - w) * max(0.0, mk - base)


@njit(parallel=True, cache=True)
def run(ORDER, MK, ATB, EPS, TIE, base, osea, lotrow, fixed, purse0, slots0, os0, held0, minsq0, IDX0, N0, B0, G0, FW,
        M, isos, W, kl, taus, pw, maxos, size, up, down, minp, w, lam, own_money, mpow, pps0, sigma, q2, blend, room,
        us, limit, altl, altn, role, bat, role_cap, bat_cap, have, worth, share, ev, room_scale, press):
    """One row per simulated auction. Returns owner (team, or -1 if unsold), price, highest rival bid and the team that made it, for every lot,
    and the state of every team at the end. Our own limits: limit[lot] (ceiling) and share[lot] for targets, altl[lot] for replacements (used once
    opened). ev[lot]: his expected spend at market prices. press: power of the room factor (0 = off). room_scale: see Engine.room_scale."""
    R, L, T = ORDER.shape[0], ORDER.shape[1], len(purse0)
    OWN = np.full((R, L), -1, np.int8)
    PRICE = np.zeros((R, L), np.int32)
    HB = np.zeros((R, L), np.int32)
    HT = np.full((R, L), -1, np.int8)
    FIN = np.zeros((R, T, 4), np.int64)  # purse, slots, overseas slots, held
    SEEN = np.zeros((R, L), np.int8)     # our team wanted him when he came up (1), and lost him (2)
    nrole = len(have)
    for r in prange(R):
        purse, slots, os_, held = purse0.copy(), slots0.copy(), os0.copy(), held0.copy()
        IDX = np.zeros((T, IDX0.shape[1] + 30), np.int64)
        IDX[:, :IDX0.shape[1]] = IDX0
        n = N0.copy()
        B = B0.copy()
        changed = np.zeros(T, np.bool_)
        seen_now = np.zeros(T, np.int64)
        lim = limit.copy()
        roles = have.copy()
        bats = 0
        chosen = np.zeros(size, np.int64)
        g = np.zeros(T)
        done = np.zeros(T, np.bool_)
        raw = np.zeros(T)
        rate = np.zeros(T)
        rich = np.zeros(T)
        unsold = np.zeros(L, np.int64)
        nun = 0
        back = 0       # the shares of our targets still to come
        to_come = 0.0  # market value of the players still to come
        for i in range(L):
            back += share[i]
            to_come += ev[i]
        for rnd in range(2):
            cnt = L if rnd == 0 else nun
            for c in range(cnt):
                i = ORDER[r, c] if rnd == 0 else unsold[c]
                if OWN[r, i] >= 0:
                    continue
                b = base[i]
                o = osea[i]
                heat = 1.0
                if rnd == 0:
                    back -= share[i]
                    if press > 0.0 and room == 0:
                        money = 0.0
                        for t in range(T):
                            if t != us and slots[t] > 0:
                                money += purse[t]
                        heat = min(HEAT_HIGH, max(HEAT_LOW, (room_scale * money / max(1.0, to_come)) ** press))
                    to_come -= ev[i]
                # ---- the rivals
                h1 = 0
                h2 = 0
                t1 = -1
                if room == 0:
                    elig = 0
                    best_e = -1e9
                    lone = -1
                    for t in range(T):
                        ok = slots[t] > 0 and (os_[t] > 0 or not o) and purse[t] - minp * max(0, minsq0[t] - held[t] - 1) >= b
                        done[t] = not ok or t == us
                        if ok:
                            elig += 1
                            rich[t] = mpow * np.log(max(1e-6, purse[t] / slots[t] / pps0)) if mpow > 0.0 else 0.0
                            z = sigma * EPS[r, i, t] + rich[t]
                            if t != us and z > best_e:
                                best_e = z
                                lone = t
                    m0 = 0.0 if rnd == 1 else float(MK[r, i])
                    at = rnd == 0 and ATB[r, i]
                    if press > 0.0 and m0 > 0.0 and not at:
                        m0 = max(m0 * heat, float(b)) if heat >= 1.0 else m0 * heat
                    for t in range(T):
                        if done[t]:
                            continue
                        rate[t] = lam * purse[t] / slots[t] if own_money else lam
                        mk = m0 if at or m0 == 0.0 else m0 * np.exp(sigma * (EPS[r, i, t] - q2[elig]) + rich[t])
                        g[t] = mk
                        raw[t] = _bid(rate[t] * G0[t, i], mk, at, float(b), w, blend, t == lone)  # an upper bound: gains fall as a squad fills
                    while True:
                        k = -1
                        u = 0.0
                        for t in range(T):
                            if not done[t] and raw[t] > u:
                                u = raw[t]
                                k = t
                        if k < 0 or u < b - 1e-9 or u <= h2:
                            break
                        done[k] = True
                        v = u
                        if changed[k] and G0[k, i] > 1e-9 and w > 0.0 and lotrow[i] >= 0:
                            IDX[k, n[k]] = lotrow[i]
                            s = _full(M, isos, IDX[k], n[k] + 1, W, kl, taus, pw, FW[k], maxos, size, chosen)
                            v = _bid(rate[k] * max(0.0, s - B[k]), g[k], at, float(b), w, blend, k == lone)
                        cap = purse[k] - minp * max(0, minsq0[k] - held[k] - 1)
                        x = int(min(v + 1e-6, float(cap)))
                        if x < b:
                            continue
                        x = b if x == b else max(b, down[min(x, len(down) - 1)])
                        if x > h1 or (x == h1 and TIE[r, i] < 0.5):
                            h2 = h1
                            h1 = x
                            t1 = k
                        elif x > h2:
                            h2 = x
                HB[r, i] = h1
                HT[r, i] = t1
                # ---- our team
                mine = 0
                if us >= 0 and lim[i] >= b and slots[us] > 0 and (os_[us] > 0 or not o) and roles[role[i]] < role_cap and not (bat[i] and bats >= bat_cap):
                    cap = purse[us] - minp * max(0, minsq0[us] - held[us] - 1)
                    x = min(lim[i], cap, max(min(share[i], purse[us]), purse[us] - back))
                    if x >= b:
                        mine = b if x == b else max(b, down[min(x, len(down) - 1)])
                win = -1
                pr = 0
                if room == 2:
                    if mine >= fixed[i]:
                        win, pr = us, fixed[i]
                elif mine == 0:
                    if t1 >= 0:
                        win = t1
                        pr = b if h2 == 0 else min(up[h2], h1)
                elif mine > h1 or (mine == h1 and TIE[r, i] >= 0.5):
                    win = us
                    pr = b if h1 == 0 else min(up[h1], mine)
                else:
                    win = t1
                    pr = min(up[max(mine, h2)], h1)
                if mine > 0:
                    SEEN[r, i] = 1 if win == us else 2
                if win == us and us >= 0 and win >= 0:
                    roles[role[i]] += 1
                    bats += 1 if bat[i] else 0
                elif mine > 0 and (win >= 0 or room == 2):  # a target is lost: open his first replacement who is still to come
                    for a in range(altn.shape[1]):
                        q = altn[i, a]
                        if q >= 0 and lim[q] == 0 and OWN[r, q] < 0:
                            lim[q] = altl[q]
                            break
                if win < 0:
                    if rnd == 0:
                        unsold[nun] = i
                        nun += 1
                    continue
                OWN[r, i] = win
                PRICE[r, i] = pr
                purse[win] -= pr
                slots[win] -= 1
                held[win] += 1
                if o:
                    os_[win] -= 1
                if lotrow[i] >= 0:
                    IDX[win, n[win]] = lotrow[i]
                    n[win] += 1
                    if win != us and w > 0.0 and room == 0:
                        B[win] = _full(M, isos, IDX[win], n[win], W, kl, taus, pw, FW[win], maxos, size, chosen)
                        changed[win] = True
        # ---- compulsory slots: any team below the minimum squad takes the unsold players it values most, at base price
        for t in range(T):
            if room != 0 and t != us:
                continue
            while held[t] < minsq0[t] and slots[t] > 0:
                k = -1
                u = -1e18
                for c in range(nun):
                    i = unsold[c]
                    if OWN[r, i] >= 0 or (osea[i] and os_[t] <= 0) or base[i] > purse[t] - minp * max(0, minsq0[t] - held[t] - 1):
                        continue
                    if t == us and (roles[role[i]] >= role_cap or (bat[i] and bats >= bat_cap)):
                        continue
                    v = worth[i] if t == us else G0[t, i] - 1e-4 * base[i] + 1e-7 * EPS[r, i, t]
                    if v > u:
                        u = v
                        k = i
                if k < 0:
                    break
                OWN[r, k] = t
                PRICE[r, k] = base[k]
                purse[t] -= base[k]
                slots[t] -= 1
                held[t] += 1
                if osea[k]:
                    os_[t] -= 1
                if t == us:
                    roles[role[k]] += 1
                    bats += 1 if bat[k] else 0
        for t in range(T):
            FIN[r, t, 0], FIN[r, t, 1], FIN[r, t, 2], FIN[r, t, 3] = purse[t], slots[t], os_[t], held[t]
    return OWN, PRICE, HB, HT, SEEN, FIN


@njit(parallel=True, cache=True)
def policy(ORDER, H, TIE, base, osea, up, minp, purse0, slots0, os0, held0, minsq, limit, altl, altn, role, bat, role_cap, bat_cap, have, worth,
           fmode, fprice, nmax, share):
    """Our own buying against rival bids H already known from simulated auctions (the rivals do not react to what we buy here). It is fast, so
    it can be run hundreds of times to find walk-away prices. fmode[lot]: 1 = we get him at fprice[lot], 2 = we lose him, 0 = by the bids.
    Returns the lots we buy in each auction, what we pay for each, and the total."""
    R, L = ORDER.shape
    BUY = np.full((R, nmax), -1, np.int32)
    PAY = np.zeros((R, nmax), np.int32)
    SP = np.zeros(R, np.int64)
    for r in prange(R):
        lim = limit.copy()
        roles = have.copy()
        purse, slots, os_, held, bats, nb = purse0, slots0, os0, held0, 0, 0
        back = 0
        for i in range(L):
            back += share[i]
        gone = np.zeros(L, np.bool_)
        late = np.zeros(L, np.bool_)  # unsold in the main round: he can still be had at base price in the accelerated round
        for rnd in range(2):
            for c in range(L):
                i = ORDER[r, c]
                if gone[i] or (rnd == 1 and not late[i]):
                    continue
                b = base[i]
                if rnd == 0:
                    back -= share[i]
                cap = purse - minp * max(0, minsq - held - 1)
                can = slots > 0 and (os_ > 0 or not osea[i]) and roles[role[i]] < role_cap and not (bat[i] and bats >= bat_cap) and cap >= b
                h = H[r, i] if rnd == 0 else 0
                win, pr = False, 0
                wanted = lim[i] >= b or fmode[i] > 0
                if fmode[i] == 1:
                    win, pr = can and fprice[i] <= cap, fprice[i]
                elif fmode[i] == 0 and can and lim[i] >= b:
                    x = min(lim[i], cap, max(min(share[i], purse), purse - back))
                    if h == 0:
                        win, pr = x >= b, b
                    elif x >= up[h]:
                        win, pr = True, up[h]
                    elif x == h and TIE[r, i] >= 0.5:
                        win, pr = True, h
                if win:
                    gone[i] = True
                    BUY[r, nb], PAY[r, nb] = i, pr
                    nb += 1
                    purse -= pr
                    SP[r] += pr
                    slots -= 1
                    held += 1
                    os_ -= 1 if osea[i] else 0
                    bats += 1 if bat[i] else 0
                    roles[role[i]] += 1
                    continue
                if rnd == 0 and h == 0 and fmode[i] != 2:
                    late[i] = True
                else:
                    gone[i] = True
                if wanted and gone[i]:
                    for a in range(altn.shape[1]):
                        q = altn[i, a]
                        if q >= 0 and lim[q] == 0 and not gone[q]:
                            lim[q] = altl[q]
                            break
        while held < minsq and slots > 0:
            k, u = -1, -1e18
            for i in range(L):
                if late[i] and not gone[i] and (os_ > 0 or not osea[i]) and base[i] <= purse - minp * max(0, minsq - held - 1) and roles[role[i]] < role_cap and not (bat[i] and bats >= bat_cap) and worth[i] > u:
                    u, k = worth[i], i
            if k < 0:
                break
            gone[k] = True
            BUY[r, nb], PAY[r, nb] = k, base[k]
            nb += 1
            purse -= base[k]
            SP[r] += base[k]
            slots -= 1
            held += 1
            os_ -= 1 if osea[k] else 0
            bats += 1 if bat[k] else 0
            roles[role[k]] += 1
    return BUY, PAY, SP


class Draws:
    """Random numbers of a set of simulated auctions: the order of the lots, the market part, each team's opinion and the ties.
    Every plan and every weight meets the same auctions, so differences between them are not luck."""

    def __init__(self, n_runs, base, dists, p_sold, n_teams, seed, sets=None):
        """dists: list of (prices in ticks, probabilities) per lot; sets: official set number per lot, or None for base-price sets."""
        rng = np.random.default_rng(seed)
        L = len(base)
        u, s = rng.random((n_runs, L)), rng.random((n_runs, L))
        self.MK = np.zeros((n_runs, L), np.int64)
        self.ATB = np.zeros((n_runs, L), np.bool_)
        for i, (v, p) in enumerate(dists):
            o = np.argsort(v, kind="stable")
            v, p = np.asarray(v)[o], np.asarray(p)[o]
            k = np.searchsorted(np.cumsum(p), u[:, i] * p.sum(), side="right")
            self.MK[:, i] = v[np.minimum(k, len(v) - 1)]
            self.ATB[:, i] = self.MK[:, i] <= base[i]
        self.MK[s > np.asarray(p_sold)[None, :]] = 0
        self.ATB &= self.MK > 0
        self.EPS = rng.standard_normal((n_runs, L, n_teams)).astype(np.float32)
        self.TIE = rng.random((n_runs, L))
        key = -np.asarray(base, float) if sets is None else np.asarray(sets, float)
        self.ORDER = np.argsort(key[None, :] * 1000 + rng.random((n_runs, L)), axis=1)
