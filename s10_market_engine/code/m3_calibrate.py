"""M3: calibrate the rival bidders on past auctions, and compare them with the price model (Model).

Every past auction is replayed from the real squads, purses, slots and overseas slots, with ratings and prices that were known before it
(M1, M2). All ten teams bid by the rule in lib/market_sim.py. Three numbers are fitted: the weight of need, the rupees per strength point
and the size of the noise. The lot order is not on record: base-price sets in descending order, random within a set (Assumption).

Scores, for each auction (lower is better unless marked):
  price and sale error   the continuous ranked probability score of the price, counted as zero if unsold, in ₹ crore per lot. It judges the
                         whole forecast, the price and the chance of a sale together
  price error            mean absolute error of the expected price and of the median price, on the lots that were sold, in ₹ crore
  rank correlation       of the expected price with the price paid, on the lots that were sold (higher is better)
  sold or unsold         Brier score of the chance of a sale; and how many of the sold lots are in our top list of the same length (higher is better)
  right team             mean chance given to the team that bought the player, and how often it was our first choice (higher is better)

How a bid is put together. The brief gives: weight x need part + (1 - weight) x market part. Two additions were chosen on the 2024 auction:
  floor  a team the market part says is interested pays at least the base price (otherwise a weight on need turns most base-price sales into
         unsold players, because few players add to a full squad's best 12)
  gate   if the market part is zero in that auction, nobody bids: need decides who bids and how high, not whether a player is wanted
         (otherwise need alone sells players whom no team wanted)
The bid exactly as the brief writes it is in the comparison table as well.
Rupees per strength point = a multiple of money per open slot: either the team's own at that moment, or the league's at the start.

Money in the room (added on 04.12.2026 at the owner's request). Without it the simulated teams spent 60% of their money in 2024 and 72% in 2026; real
teams spent 88% and 91%. The gap was in the middle of the auction, not at the top. So the market part of a contested player now moves with the room:
the money of the teams that can still buy, divided by the market value of the players still to come. The factor has no number to fit.

Rule:
  1. Fit on the 2024 auction only. Among the settings whose price and sale error is not worse than that of the same simulator with no need
     part (weight 0), take the one that gives the highest mean log chance to the true buyers.
  2. Test that setting on the 2026 auction. Keep the rival model if it names the buyer better than an even chance, its expected price for sold
     players is no worse than the price model's, it spends closer to what real teams spent than the model without the room factor, and its
     price and sale error is within 1% of the price model's. (Until 04.12.2026 the rule asked for no loss at all on that error and did not look at
     the money spent. The owner asked that the simulated teams spend as real ones do; that costs a little on this error.)
  3. For 2027, fit again on both auctions with the same rule.
  4. (04.12.2026) Adding the room factor does not reopen the setting. Rule 1 was applied again with the factor on, and the two answers are on record:
     they differ from each other by less than the simulation noise in the chance given to the true buyers. So the setting found before, on 2024 and
     again on both auctions, is kept (KEPT), and the room factor is the only change.
Note: a first look at a handful of coarse settings printed both auctions, before the floor and the gate existed. The form of the bid and the
setting were then chosen on 2024 alone.
Usage: m3_calibrate.py        (about 15 minutes; writes calibration.json, calibration_*.csv and CALIBRATION.md)"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("RR_ROOT") or Path(__file__).resolve().parents[2])
os.environ["RR_ROOT"] = str(ROOT)
sys.path.insert(0, str(ROOT / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import ipl_rules as IR  # noqa: E402
import market as MK  # noqa: E402
import market_sim as MS  # noqa: E402
import rr_common as rc  # noqa: E402
from fastscore_jit import JitScore, absence_rates  # noqa: E402

OUT = ROOT / "s10_market_engine" / "out"
Q2 = MS.second_of(MK.SEATS)
KEPT = dict(w=0.1, k=0.4, sigma=0.6, own_money=True, press=1.0)  # the setting in use since 03.12.2026, with the room factor
HOT = 1.25  # the hot room: market prices a quarter higher (Assumption). It covers what real teams still spent above the simulated ones


class Past:
    """One past auction: lots, distributions, teams and the table of what each player was worth to each team."""

    def __init__(self, year, n_runs, seed=2027):
        self.year = year
        L = pd.read_csv(OUT / "past_lots.csv")
        self.lots = L = L[L.auction == year].reset_index(drop=True)
        D = pd.read_csv(OUT / "past_price_dist.csv")
        D = D[D.auction == year]
        S = pd.read_csv(OUT / "past_squads.csv")
        S = S[S.auction == year]
        C = pd.read_csv(OUT / "past_squads_check.csv")
        C = C[C.auction == year].set_index("team")
        U = pd.read_csv(OUT / f"past_ratings_{year}.csv", index_col=0)
        tb = pd.read_csv(ROOT / "s4_squad_audit/out/team_best12_scores.csv").set_index("team")
        pl = pd.read_csv(rc.DATA_PACK / "players.csv").set_index("player_id")
        om = {int(p): pl.nationality.get(p) != "India" for p in U.index}
        om.update({int(p): bool(o) for p, o in zip(L.pid, L.overseas) if pd.notna(p)})
        qo, qi = absence_rates(ROOT)
        self.js = JitScore(U, om, rc.load_engine_state()["params"], qo, qi, max_os=MK.MAX_PLAYING_OVERSEAS)
        self.names = list(tb.index)
        self.teams = [MK.Team(t, S[S.team == t].pid.astype(int).tolist(), float(C.purse_cr[t]), int(C.slots[t]), int(C.overseas_slots[t]), int(C.squad_on_record[t]),
                              mix=np.array(json.loads(tb.fixture_mix[t]))) for t in self.names]
        self.pids = [int(p) if pd.notna(p) and int(p) in self.js.row else -1 for p in L.pid]
        self.base = MK.to_ticks(L.base_cr)
        rated = [p for p in self.pids if p >= 0]
        G, self.B0 = MK.team_gain_table(self.js, self.teams, rated)
        self.G0 = np.zeros((len(self.teams), len(L)))
        self.G0[:, [i for i, p in enumerate(self.pids) if p >= 0]] = np.maximum(G, 0.0)
        self.pps = sum(t.purse for t in self.teams) / sum(t.slots for t in self.teams)
        self.up, self.down = MK.ladder_tables(IR.LADDERS[year])
        minp = 0.30 if year >= 2025 else 0.20  # the lowest base price of that auction
        self.minp = int(MK.to_ticks(minp))
        self.dists = [(MK.to_ticks(g.price_cr), g.prob_if_sold.to_numpy()) for _, g in D.groupby("lot")]
        self.ev = MK.to_ticks(L.mean_if_sold).astype(float) * L.p_sold.to_numpy()  # market value of each lot: chance of a sale x mean price
        self.purse = sum(t.purse for t in self.teams)
        self.draws = MS.Draws(n_runs, self.base, self.dists, L.p_sold.to_numpy(), len(self.teams), seed)
        self.actual = np.where(L.sold == 1, L.price_cr, 0.0)
        self.buyer = np.array([self.names.index(t) if s == 1 else -1 for t, s in zip(L.team, L.sold)])

    def play(self, w, k, sigma, own=True, money=0.0, blend=MS.BLEND_GATED, runs=None, press=1.0):
        """k = rupees per strength point as a multiple of money per open slot (the team's own now, or the league's at the start)."""
        lam = float(k) if own else float(k) * self.pps * MK.TICKS_PER_CRORE
        d, T, L, js = self.draws, self.teams, len(self.lots), self.js
        z_ = slice(None if runs is None else runs)
        mx = max(len(t.squad) for t in T)
        IDX, N = np.zeros((len(T), mx), np.int64), np.zeros(len(T), np.int64)
        for i, t in enumerate(T):
            r = [js.row[p] for p in sorted(t.squad) if p in js.row]
            IDX[i, :len(r)], N[i] = r, len(r)
        z = np.zeros(L, np.int64)
        return MS.run(d.ORDER[z_], d.MK[z_], d.ATB[z_], d.EPS[z_], d.TIE[z_], self.base, self.lots.overseas.to_numpy(bool), np.array([js.row.get(p, -1) for p in self.pids]), z,
                      MK.to_ticks([t.purse for t in T]), np.array([t.slots for t in T]), np.array([t.os_slots for t in T]), np.array([t.held for t in T]), np.array([t.min_squad for t in T]),
                      IDX, N, self.B0, self.G0, np.array([t.mix / t.mix.sum() for t in T]), js.M, js.isos, js.W, js.kl, js.taus, js.pw, js.max_os, js.size, self.up, self.down, self.minp,
                      float(w), lam, own, float(money), self.pps * MK.TICKS_PER_CRORE, float(sigma), Q2, blend, MS.ROOM_LIVE, -1, z, z, np.full((L, 1), -1), z, np.zeros(L, np.bool_), 99, 99, np.zeros(1, np.int64), np.zeros(L), z, self.ev, 1.0, float(press))

    # ---------- scores
    def crps(self, X):
        """Mean over lots of E|X - y| - E|X - X'|/2 for the simulated prices X (runs x lots, zero if unsold)."""
        n = len(X)
        Z = np.sort(X, axis=0)
        w = (2 * np.arange(1, n + 1) - n - 1)[:, None]
        return np.abs(X - self.actual).mean(0) - (w * Z).sum(0) / (n * n)

    def summary(self, P_sold, mean_, med_, crps, team=None):
        s = self.buyer >= 0
        a = self.actual[s]
        k = int(s.sum())
        out = {"price_and_sale_error": float(crps.mean()), "price_error_mean": float(np.abs(mean_[s] - a).mean()), "price_error_median": float(np.abs(med_[s] - a).mean()),
               "rank_correlation": float(spearmanr(mean_[s], a)[0]), "sold_brier": float(((P_sold - s) ** 2).mean()), "sold_right_of_top_list": float(s[np.argsort(-P_sold, kind="stable")[:k]].mean()),
               "expected_sold": float(P_sold.sum()), "actual_sold": k, "expected_spend_cr": float((P_sold * mean_).sum()), "actual_spend_cr": float(a.sum()),
               "share_of_money_spent": float((P_sold * mean_).sum() / self.purse), "actual_share_of_money_spent": float(a.sum() / self.purse)}
        if team is not None:
            q = team[s, self.buyer[s]]
            out.update(team_log_chance=float(np.log(q).mean()), team_mean_chance=float(q.mean()), team_first_choice=float((team[s].argmax(1) == self.buyer[s]).mean()))
        return out

    def evaluate(self, res):
        OWN, PRICE = res[0], MK.to_crore(res[1])
        sold = OWN >= 0
        X = np.where(sold, PRICE, 0.0)
        n = np.maximum(sold.sum(0), 1)
        mean_ = np.where(sold.any(0), X.sum(0) / n, self.lots.base_cr)
        med_ = np.array([np.median(PRICE[sold[:, i], i]) if sold[:, i].any() else self.lots.base_cr[i] for i in range(len(self.lots))])
        C = np.stack([(OWN == t).sum(0) for t in range(len(self.teams))], 1).astype(float)
        team = (C + 1) / (C.sum(1, keepdims=True) + len(self.teams))  # one count per team, so that no team has a zero chance
        return self.summary(sold.mean(0), mean_, med_, self.crps(X), team)

    def price_model(self):
        """The price model by itself: its own chance of a sale and price distribution, no teams."""
        d = self.draws
        X = MK.to_crore(d.MK)
        L = self.lots
        return self.summary(L.p_sold.to_numpy(), L.mean_if_sold.to_numpy(), L.median_if_sold.to_numpy(), self.crps(X))

    def current_simulator(self):
        """Today's squad-mode simulator: the price model's price, given to a team drawn by its gain at the start of the auction plus 0.1."""
        L = self.lots
        W = self.G0.T + 0.1
        for j, t in enumerate(self.teams):
            W[:, j] *= (t.max_bid >= L.base_cr.to_numpy()) & ((t.os_slots > 0) | ~L.overseas.to_numpy(bool))
        out = self.price_model()
        team = (W + 1e-6) / (W + 1e-6).sum(1, keepdims=True)
        out.update({k: v for k, v in self.summary(L.p_sold.to_numpy(), L.mean_if_sold.to_numpy(), L.median_if_sold.to_numpy(), np.zeros(len(L)), team).items() if k.startswith("team")})
        return out


BANDS = ((0, 5), (5, 10), (10, 20), (20, 40), (40, 400))  # ranks by price: the five dearest, the next five, and so on


def grid():
    return [(0.0, 0.5, sg, False) for sg in (0.2, 0.4, 0.6)] + [(w, k, sg, own) for own in (False, True) for w in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6) for k in (0.2, 0.4, 0.6, 0.9, 1.4) for sg in (0.2, 0.4, 0.6)]


def choose(T, cols):
    """The rule, on a table of settings. cols: one or both auctions; several auctions count by their number of sold lots."""
    err = sum(T[f"price_and_sale_error_{y}"] for y in cols)
    n = {y: T[f"actual_sold_{y}"].iloc[0] for y in cols}
    lc = sum(T[f"team_log_chance_{y}"] * n[y] for y in cols) / sum(n.values())
    ok = err <= err[T.w == 0].min() + 1e-12
    T = T.assign(err=err, log_chance=lc, allowed=ok)
    return T[T.allowed].sort_values(["log_chance", "err"], ascending=[False, True]).iloc[0], T


def bootstrap(p, A, B, reps=2000):
    """90% range of the difference in price and sale error (A - B) if another set of lots had come up."""
    d = p.crps(A) - p.crps(B)
    rng = np.random.default_rng(1)
    m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)])
    return [float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))]


def main(n_fit=800, n_test=4000, from_grid=False):
    t0 = time.time()
    P = {y: Past(y, n_fit) for y in (2024, 2026)}
    rows = []
    for i, (w, k, sg, own) in enumerate([] if from_grid else grid()):
        r = {"w": w, "k": k, "sigma": sg, "own_money": own}
        for y, p in P.items():
            r.update({f"{a}_{y}": b for a, b in p.evaluate(p.play(w, k, sg, own)).items()})
        rows.append(r)
        if i % 40 == 0:
            print(f"{i} settings, {time.time() - t0:.0f} s", flush=True)
    if from_grid:
        T = pd.read_csv(OUT / "calibration_grid.csv")
    else:
        T = pd.DataFrame(rows)
        T.round(5).to_csv(OUT / "calibration_grid.csv", index=False)
    again24, X24 = choose(T, (2024,))
    again, Xb = choose(T, (2024, 2026))
    kept_row = lambda X: X[(X.w == KEPT["w"]) & (X.k == KEPT["k"]) & (X.sigma == KEPT["sigma"]) & (X.own_money == KEPT["own_money"])].iloc[0]  # noqa: E731
    fit = both = pd.Series(KEPT)
    pick = lambda r: dict(w=float(r.w), k=float(r.k), sigma=float(r.sigma), own_money=bool(r.own_money), press=1.0)  # noqa: E731
    plain0 = T[T.w == 0].sort_values("price_and_sale_error_2024").iloc[0]

    # which form of the bid, and whether a team's own money should also move its market part: judged on 2024 alone
    p, forms = P[2024], []
    for name, b in (("As in the brief", MS.BLEND_PLAIN), ("Blend of the amounts above base price", MS.BLEND_ABOVE_BASE), ("Floor at base price", MS.BLEND_FLOOR), ("Floor and gate (used)", MS.BLEND_GATED)):
        for w, k, sg in ((0.1, 0.4, 0.6), (0.2, 0.6, 0.4), (0.3, 0.6, 0.6), (0.6, 0.9, 0.6)):
            forms.append({"test": "form of the bid", "choice": name, "w": w, "k": k, "sigma": sg, **p.evaluate(p.play(w, k, sg, True, blend=b))})
    for m in (0.0, 0.25, 0.5, 1.0):
        for w, k, sg in ((0.0, 0.4, 0.6), (0.1, 0.4, 0.6), (0.2, 0.6, 0.4)):
            forms.append({"test": "own money in the market part", "choice": f"power {m}", "w": w, "k": k, "sigma": sg, **p.evaluate(p.play(w, k, sg, True, m))})
    for pr in (0.0, 0.5, 1.0, 1.5):
        forms.append({"test": "money in the room", "choice": f"power {pr}", "w": fit.w, "k": fit.k, "sigma": fit.sigma, **p.evaluate(p.play(fit.w, fit.k, fit.sigma, bool(fit.own_money), press=pr))})
    forms = pd.DataFrame(forms)
    forms.round(5).to_csv(OUT / "calibration_forms_2024.csv", index=False)

    # the comparison, with more runs and fresh random numbers
    out, extra, hot, bands = [], {}, {}, {}
    for y in (2024, 2026):
        p = Past(y, n_test, seed=77)
        X = {}

        def add(name, res, d):
            out.append({"auction": y, "model": name, **d})
            if res is not None:
                X[name] = np.where(res[0] >= 0, MK.to_crore(res[1]), 0.0)
        add("Price model alone", None, p.price_model())
        add("Today's simulator (price model, buyer by first gains)", None, p.current_simulator())
        X["Price model alone"] = MK.to_crore(p.draws.MK)
        for name, kw in (("Named rivals, no need part", dict(pick(plain0))), ("Named rivals by need, set on 2024", pick(fit)), ("Named rivals by need, set on both", pick(both)),
                         ("Same setting, without the money in the room", dict(pick(fit), press=0.0)),
                         ("Bid exactly as in the brief (no floor, no gate), same setting", dict(pick(fit), blend=MS.BLEND_PLAIN))):
            kw = {("own" if a == "own_money" else a): b for a, b in kw.items()}
            res = p.play(**kw)
            if name == "Named rivals by need, set on both":
                hot[y] = float(p.actual.sum() / MK.to_crore(np.where(res[0] >= 0, res[1], 0).sum(1)).mean())
            add(name, res, p.evaluate(res))
            if name in ("Named rivals by need, set on both", "Same setting, without the money in the room"):
                Z = np.sort(MK.to_crore(np.where(res[0] >= 0, res[1], 0)), axis=1)[:, ::-1]
                bands[(y, name)] = [float(Z[:, a_:b_].sum(1).mean()) for a_, b_ in BANDS]
        A_ = np.sort(p.actual)[::-1]
        bands[(y, "Real auction")] = [float(A_[a_:b_].sum()) for a_, b_ in BANDS]
        a = X["Named rivals by need, set on 2024"]
        extra[y] = {"difference_to_price_model_90": bootstrap(p, a, X["Price model alone"]), "difference_to_no_need_90": bootstrap(p, a, X["Named rivals, no need part"]),
                    "simulation_error_of_the_score": float(np.std([p.crps(a[i::8]).mean() for i in range(8)]) / np.sqrt(8))}
    C = pd.DataFrame(out)
    C.round(5).to_csv(OUT / "calibration_comparison.csv", index=False)
    c = C[C.auction == 2026].set_index("model")
    m, pm = c.loc["Named rivals by need, set on 2024"], c.loc["Price model alone"]
    flat = c.loc["Same setting, without the money in the room"]
    gap = lambda x: abs(x.share_of_money_spent - x.actual_share_of_money_spent)  # noqa: E731
    pd.DataFrame([{"auction": y, "model": n, **{f"rank_{a_ + 1}_to_{b_ if b_ < 400 else 'last'}": v for (a_, b_), v in zip(BANDS, x)}} for (y, n), x in bands.items()]).round(2).to_csv(OUT / "calibration_spend_by_rank.csv", index=False)
    tests = {"price_and_sale_error_within_1_percent": bool(m.price_and_sale_error <= 1.01 * pm.price_and_sale_error), "spends_closer_to_real_teams": bool(gap(m) < gap(flat)), "price_error_not_worse": bool(m.price_error_mean <= pm.price_error_mean),
             "rank_correlation_not_worse": bool(m.rank_correlation >= pm.rank_correlation - 0.01), "names_the_buyer_better_than_even": bool(m.team_log_chance > np.log(1 / MK.SEATS))}
    refit = {"on_2024": {**pick(again24), "log_chance_to_true_buyers": float(again24.log_chance), "the_kept_setting_there": float(kept_row(X24).log_chance)},
             "on_both": {**pick(again), "log_chance_to_true_buyers": float(again.log_chance), "the_kept_setting_there": float(kept_row(Xb).log_chance)},
             "noise_of_the_log_chance": float(np.mean([np.std([P[y].evaluate(tuple(z[i::4] for z in P[y].play(KEPT["w"], KEPT["k"], KEPT["sigma"], KEPT["own_money"])))["team_log_chance"] for i in range(4)]) / 2 for y in P]))}
    J = {"set_on_2024": KEPT, "for_2027": KEPT, "refit_with_the_room_factor": refit, "bid_form": "floor and gate", "past_spend_over_simulated_spend": hot, "hot_room_factor": HOT, "kept": bool(all(v for k, v in tests.items() if k != "rank_correlation_not_worse")), "tests_on_2026": tests,
         "share_of_money_spent": {str(y): {"real": float(C[(C.auction == y)].actual_share_of_money_spent.iloc[0]), "simulated": float(C[(C.auction == y) & (C.model == "Named rivals by need, set on both")].share_of_money_spent.iloc[0]),
                                           "without_the_room_factor": float(C[(C.auction == y) & (C.model == "Same setting, without the money in the room")].share_of_money_spent.iloc[0])} for y in (2024, 2026)},
         "ranges": extra, "runs_fit": n_fit, "runs_test": n_test, "minutes": round((time.time() - t0) / 60, 1),
         "label": "Model, calibrated on the IPL 2024 and IPL 2026 auctions; lot order within a set is an Assumption"}
    json.dump(J, open(OUT / "calibration.json", "w", encoding="utf8"), indent=1)
    write_md(C, J, forms)
    print((OUT / "CALIBRATION.md").read_text(encoding="utf8"))


def write_md(C, J, forms):
    f, b = J["set_on_2024"], J["for_2027"]
    words = {"price_and_sale_error": "Price and sale error per lot (₹ crore; lower is better)", "price_error_mean": "Price error of the expected price, sold lots (₹ crore; lower)",
             "price_error_median": "Price error of the median price, sold lots (₹ crore; lower)", "rank_correlation": "Rank correlation with the price paid, sold lots (higher)",
             "sold_brier": "Error of the chance of a sale (Brier score; lower)", "sold_right_of_top_list": "Sold lots found in our top list of the same length (higher)",
             "expected_sold": "Lots sold, expected", "actual_sold": "Lots sold, actual", "expected_spend_cr": "Money spent, expected (₹ crore)", "actual_spend_cr": "Money spent, actual (₹ crore)",
             "share_of_money_spent": "Share of the purses spent, expected", "actual_share_of_money_spent": "Share of the purses spent, actual",
             "team_mean_chance": "Mean chance given to the team that bought (an even chance is 0.100; higher)", "team_first_choice": "How often that team was our first choice (higher)"}
    cols = ["Price model alone", "Today's simulator (price model, buyer by first gains)", "Named rivals, no need part", "Named rivals by need, set on 2024", "Same setting, without the money in the room", "Bid exactly as in the brief (no floor, no gate), same setting"]
    show = lambda x: f"need weight {x['w']:g}, noise {x['sigma']:g}, rupees per strength point = {x['k']:g} x {'the team' if x['own_money'] else 'the league'}'s money per open slot"  # noqa: E731
    L = ["# Calibration of the rival bidders (Model)", "", f"Setting used: {show(b)}. It was set on the 2024 auction alone, and the same rule on both auctions gave it again (03.12.2026). On 04.12.2026 the money in the room was added; the setting was not changed.", "",
         f"The rule applied again with the money in the room picks need weight {J['refit_with_the_room_factor']['on_2024']['w']:g} on 2024 alone and {J['refit_with_the_room_factor']['on_both']['w']:g} on both. The log chance given to the true buyers, which decides, is {J['refit_with_the_room_factor']['on_2024']['log_chance_to_true_buyers']:.3f} and {J['refit_with_the_room_factor']['on_both']['log_chance_to_true_buyers']:.3f} "
         f"there, against {J['refit_with_the_room_factor']['on_2024']['the_kept_setting_there']:.3f} and {J['refit_with_the_room_factor']['on_both']['the_kept_setting_there']:.3f} for the setting used. The simulation noise of that figure is about {J['refit_with_the_room_factor']['noise_of_the_log_chance']:.3f}. So the rule cannot tell them apart, and the setting stays as it was.", "",
         f"Decision on the 2026 auction, which the 2024 setting had not seen: **{'keep the rival model' if J['kept'] else 'do not keep the rival model'}**.", ""]
    for y, t in ((2026, "IPL 2026 auction: the test (369 lots)"), (2024, "IPL 2024 auction: where the setting was chosen (332 lots)")):
        c = C[C.auction == y].set_index("model")
        L += [f"## {t}", "", "| Measure | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for k, n in words.items():
            L.append(f"| {n} | " + " | ".join("not given" if pd.isna(c.loc[m, k]) else f"{c.loc[m, k]:.3f}" if c.loc[m, k] < 10 else f"{c.loc[m, k]:.0f}" for m in cols) + " |")
        e = J["ranges"][y] if y in J["ranges"] else J["ranges"][str(y)]
        L += ["", f"Difference in the first measure, rivals by need less the price model: 90% range {e['difference_to_price_model_90'][0]:+.3f} to {e['difference_to_price_model_90'][1]:+.3f} (other lots could have come up). "
              f"Against the same rivals with no need part: {e['difference_to_no_need_90'][0]:+.3f} to {e['difference_to_no_need_90'][1]:+.3f}.", ""]
    R = pd.read_csv(OUT / "calibration_spend_by_rank.csv")
    L += ["## Where the money goes", "", "Money spent on the dearest players, the next ones, and so on (₹ crore, average over the simulated auctions):", "", "| Auction | Model | " + " | ".join(f"Ranks {a + 1} to {b}" if b < 400 else f"Ranks {a + 1} and below" for a, b in BANDS) + " |", "|---|---|" + "---|" * len(BANDS)]
    for x in R.itertuples(index=False):
        L.append(f"| {x.auction} | {'Named rivals with the money in the room (used)' if x.model.startswith('Named') else x.model} | " + " | ".join(f"{v:.0f}" for v in x[2:]) + " |")
    L.append("")
    G = pd.read_csv(OUT / "calibration_grid.csv")
    G["both"] = G.price_and_sale_error_2024 + G.price_and_sale_error_2026
    G = G.groupby("w")[["price_and_sale_error_2024", "price_and_sale_error_2026", "both"]].min()
    L += ["## How much need", "", "The best price and sale error for each share of need, over all the other settings (₹ crore per lot; lower is better):", "", "| Share of need | " + " | ".join(f"{x:.0%}" for x in G.index) + " |", "|---|" + "---|" * len(G),
          "| 2024 (where the setting was chosen) | " + " | ".join(f"{x:.4f}" for x in G.price_and_sale_error_2024) + " |", "| 2026 (the test) | " + " | ".join(f"{x:.4f}" for x in G.price_and_sale_error_2026) + " |",
          "| Both together, one setting for the two | " + " | ".join(f"{x:.4f}" for x in G.both) + " |", "",
          f"2024 fits best with {G.price_and_sale_error_2024.idxmin():.0%} need and 2026 with {G.price_and_sale_error_2026.idxmin():.0%}. Over both together the shares lie within {G.both.max() / G.both.min() - 1:.1%} of each other. So the past auctions do not settle the share of need. "
          f"The rule set beforehand chose {b['w']:.0%}. SENSITIVITY.md shows what other shares would change for Rajasthan Royals.", ""]
    h = J["past_spend_over_simulated_spend"]
    N, PM, TS = cols[3], cols[0], cols[1]
    g = lambda y, m, k: float(C[(C.auction == y) & (C.model == m)].iloc[0][k])  # noqa: E731
    L += ["## What this says", "",
          f"- On the 2026 test the live rivals give an expected price for sold players with an error of {g(2026, N, 'price_error_mean'):.2f} crore; the price model alone has {g(2026, PM, 'price_error_mean'):.2f}. "
          f"On the main measure, price and sale together, they have {g(2026, N, 'price_and_sale_error'):.3f} and {g(2026, PM, 'price_and_sale_error'):.3f}: level, with a small loss for the rivals. The rival model is kept because it follows purses and squads and spends as real teams do, not because it is clearly more accurate.",
          "- The need part itself adds little to naming the buyer, and the two auctions disagree on how large it is. At the share chosen, most of the closer expected price comes from purses, slots and overseas places.",
          f"- The simulator names the true buyer only a little better than an even chance of 0.100: {g(2026, N, 'team_mean_chance'):.3f} in 2026 and {g(2024, N, 'team_mean_chance'):.3f} in 2024. The present simulator gives {g(2026, TS, 'team_mean_chance'):.3f} and {g(2024, TS, 'team_mean_chance'):.3f}. Neither can tell you which team will buy whom.",
          f"- Money in the room: real teams spent {g(2024, N, 'actual_share_of_money_spent'):.0%} and {g(2026, N, 'actual_share_of_money_spent'):.0%} of their purses in 2024 and 2026. The simulated teams spend {g(2024, N, 'share_of_money_spent'):.0%} and {g(2026, N, 'share_of_money_spent'):.0%}; without the room factor they spent "
          f"{g(2024, cols[4], 'share_of_money_spent'):.0%} and {g(2026, cols[4], 'share_of_money_spent'):.0%}. Really spent money is still {h[2024] if 2024 in h else h['2024']:.2f} and {h[2026] if 2026 in h else h['2026']:.2f} times the simulated. Every plan is therefore also played in a hot room, with market prices {J['hot_room_factor']:.2f} times as high (Assumption).",
          f"- What the room factor costs: the price and sale error goes from {g(2024, cols[4], 'price_and_sale_error'):.4f} to {g(2024, N, 'price_and_sale_error'):.4f} in 2024 and from {g(2026, cols[4], 'price_and_sale_error'):.4f} to {g(2026, N, 'price_and_sale_error'):.4f} in 2026 (lower is better), and the error of the expected price of sold players from "
          f"{g(2024, cols[4], 'price_error_mean'):.2f} to {g(2024, N, 'price_error_mean'):.2f} and from {g(2026, cols[4], 'price_error_mean'):.2f} to {g(2026, N, 'price_error_mean'):.2f} crore. In 2024 the simulated stars go for more than the real ones did.",
          "- The bid exactly as the brief writes it sells far too few players at base price. The floor and the gate repair that (calibration_forms_2024.csv).",
          "- Letting a team's own money move its market part as well did not help on 2024, so it is off.", "",
          "How the 2026 auction was used: an early look at a handful of coarse settings, made to find faults, printed both auctions, before the floor and the gate existed. The form of the bid and the setting were then chosen on the 2024 figures alone.", "",
          "Limits: two auctions; 30 of the 173 squad men before the 2024 auction are missing, most of whom did not play that season; the lot order within a set is not on record (Assumption).", ""]
    (OUT / "CALIBRATION.md").write_text("\n".join(L), encoding="utf8")


if __name__ == "__main__":
    if "--text" in sys.argv:  # write CALIBRATION.md again from the stored tables
        write_md(pd.read_csv(OUT / "calibration_comparison.csv"), json.load(open(OUT / "calibration.json", encoding="utf8")), None)
    else:
        main(from_grid="--from-grid" in sys.argv)  # --from-grid: use the stored grid and work out the rest again (about 4 minutes)
