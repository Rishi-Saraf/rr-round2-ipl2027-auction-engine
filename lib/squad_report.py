"""Squad-mode outputs: diagnosis in plain words, two-route checks, the one-page answer and the workbook.

Every figure is read from the engine objects or from the step files of the run. Words follow DECK_BRIEF.md: no stage, lens, plan or
role code appears in anything a reader sees."""
from __future__ import annotations

import json
import os
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

import market as MK
from squad_bench import DEPTS, DEPT_NAME, DEPT_OVERS, ENGINE_NAME, ENGINES, PITCH
from squad_config import ROUND_2_POOL

ROOT = Path(os.environ.get("RR_ROOT") or Path(__file__).resolve().parents[1])
TITLE = {"A": "Plan A (need-first)", "B": "Plan B (value-first)", "C": "Plan C (holds on both quality measures)", "D": "Dream (no purse limit)"}


def nth(n):
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def cr(x):
    return f"₹{float(x):.2f} crore"


def short_role(r):
    """Role name without the explanation in brackets."""
    return str(r).split(" (")[0]


def join(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1] if xs else ""


def label_of(s):
    return "Rajasthan Royals" if s.label == "RR" else s.label


# ---------------------------------------------------------------- diagnosis
def diagnosis(ctx):
    """Tables and plain-word findings on the squad held."""
    s, w = ctx.s, ctx.w
    st = ctx.state()
    weak = ctx.weak_departments(st)
    S, K = ctx.bench()
    teams = []
    for e in ENGINES:
        x = S[S.engine == e][["team", "expected", "full"]].copy()
        x.loc[len(x)] = [s.label, st.expected[e], st.full[e]]
        x["rank"] = x.expected.round(3).rank(ascending=False, method="min").astype(int)
        x["ratings"] = ENGINE_NAME[e]
        x["given"] = x.team == s.label
        teams.append(x.sort_values("rank"))
    heat = []
    for e in ENGINES:
        k = K[K.engine == e].set_index("team")[DEPTS].copy()
        k.loc[s.label] = [st.loc[e, f"cap_{d}"] for d in DEPTS]
        r = k.round(3).rank(ascending=False, method="min").astype(int)
        for t in k.index:
            for d in DEPTS:
                heat.append({"ratings": ENGINE_NAME[e], "team": t, "department": DEPT_NAME[d], "code": d, "overs": DEPT_OVERS[d], "rank": int(r.loc[t, d]),
                             "rating": float(k.loc[t, d]), "given": t == s.label})
    j = ctx.sc["v5"]
    role = w.roles.sort_values(["pid", "balls"], ascending=[True, False], kind="stable").drop_duplicates("pid").set_index("pid")
    rows = []
    sides = {p: set(j.best_k(ctx.roster, p)[1]) for p in range(4)}
    for r in s.players.itertuples():
        p = None if pd.isna(r.pid) else int(r.pid)
        rated = p is not None and p in j.row
        hand = w.players.batting_type.get(p, "") if p is not None else ""
        rows.append({"player": r.player_name, "pid": p, "overseas": bool(r.overseas), "role": role.role_name.get(p, "No settled role") if p is not None else "No data",
                     "role_code": role.role_id.get(p, "") if p is not None else "", "keeper": bool(r.wicketkeeper), "salary_cr": r.salary_cr,
                     "batting_hand": hand if isinstance(hand, str) else "", "rated": rated,
                     **{PITCH[q]: p in sides[q] for q in range(4)},
                     **{DEPT_NAME[d]: round(float(j.M[j.row[p], j.skills.index(d)]), 3) if rated else 0.0 for d in DEPTS}})
    squad = pd.DataFrame(rows)
    main = int(np.argmax(ctx.mix))
    side = squad[squad[PITCH[main]]]
    top = side[side.role_code.astype(str).str.startswith("BAT")]
    left = int(top.batting_hand.str.lower().str.startswith("left").sum())
    os_by = [int(squad[squad[PITCH[q]]].overseas.sum()) for q in range(4)]
    keep = squad[squad.keeper].player.tolist()
    low, high = weak.head(3), weak.tail(2).iloc[::-1]
    words = [f"The squad strength score is {st.expected['v5']:.2f} out of 100, {nth(st.rank_expected['v5'])} of {ctx.n_ranked} squads (Model). "
             f"On the checkpoint ratings it is {st.expected['v42']:.2f}, {nth(st.rank_expected['v42'])}.",
             "The weakest departments are " + join([f"{r.name.lower()} ({_ranks(r)})" for r in _rows(low)]) + " (Model).",
             "The strongest are " + join([f"{r.name.lower()} ({_ranks(r)})" for r in _rows(high)]) + " (Model).",
             f"The squad holds {s.held} players, {s.overseas_held} of them overseas. The best 12 uses {_span(os_by)} overseas players{', depending on the pitch' if min(os_by) != max(os_by) else ' on every pitch type'}; the limit is {s.max_play_os} (Model).",
             (f"Keeper cover: {join(keep)} (Data)." if keep else "No wicket-keeper is held (Data).") + (" There is no second keeper." if len(keep) == 1 else ""),
             f"The best 12 on the most common pitch ({PITCH[main].lower()}) has {len(top)} specialist batters, {left} of them left-handed (Data and Model)."]
    if ctx.unrated:
        words.append(f"Scored at replacement level because the data pack has no usable record: {join(ctx.unrated)} (Assumption).")
    if ctx.moved:
        nm = w.rost.set_index("pid").name
        words.append("Taken off real IPL 2027 squads in the comparison because the given squad holds them: " + join([f"{nm[p]} ({t})" for t, p in ctx.moved]) + " (Assumption).")
    facts = {"label": s.label, "held": s.held, "overseas_held": s.overseas_held, "purse_cr": s.purse, "open_slots": s.slots, "overseas_slots": s.os_slots,
             "minimum_buys": s.min_buys, "maximum_squad": int(float(s.cfg["max_squad"])), "fixture_mix": dict(zip(PITCH, [round(float(x), 4) for x in ctx.mix])),
             "fixture_note": ctx.mix_note, "main_pitch": PITCH[main], "teams_ranked": ctx.n_ranked, "seat": s.seat, "room": s.room,
             "score": {e: round(float(st.expected[e]), 2) for e in ENGINES}, "rank": {e: int(st.rank_expected[e]) for e in ENGINES},
             "overseas_in_best12": os_by, "keepers": keep, "left_handers": left, "top_batters": len(top), "words": words, "unrated": ctx.unrated,
             "moved": [f"{t}:{p}" for t, p in ctx.moved]}
    return dict(weak=weak, teams=pd.concat(teams), heat=pd.DataFrame(heat), squad=squad, facts=facts)


def _rows(df):
    class R:  # itertuples would rename the column "name" clash-free only by position
        def __init__(self, d):
            self.__dict__.update(d)
    return [R(d) for d in df.to_dict("records")]


def _ranks(r):
    return nth(r.rank_v5) if r.rank_v5 == r.rank_v42 else f"{nth(r.rank_v5)} on current ratings, {nth(r.rank_v42)} on checkpoint ratings"


def _span(v):
    return f"{min(v)}" if min(v) == max(v) else f"{min(v)} to {max(v)}"


def department_ranks(ctx, plans):
    """Rank of the given squad in each department now and after each plan, on both rating sets."""
    st = {"Now": ctx.state()}
    st.update({TITLE[k]: ctx.state(v) for k, v in plans.items()})
    rows = []
    for e in ENGINES:
        for d in DEPTS:
            rows.append({"ratings": ENGINE_NAME[e], "department": DEPT_NAME[d], "overs": DEPT_OVERS[d], "code": d, **{k: int(v.loc[e, f"rank_{d}"]) for k, v in st.items()}})
        rows.append({"ratings": ENGINE_NAME[e], "department": "Overall squad strength", "overs": "All", "code": "overall", **{k: int(v.rank_expected[e]) for k, v in st.items()}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- checks
class Checks:
    def __init__(self):
        self.rows = []

    def add(self, area, check, detail, ok, warn=False, standing=False):
        self.rows.append({"area": area, "check": check, "result": detail, "status": "PASS" if ok else "WARN" if warn else "FAIL", "standing_limit": standing})

    def note(self, area, check, detail, standing=False):
        self.add(area, check, detail, False, warn=True, standing=standing)

    def badge(self):
        r = [x for x in self.rows if not x["standing_limit"]]
        f, w = sum(x["status"] == "FAIL" for x in r), sum(x["status"] == "WARN" for x in r)
        return {"status": "FAIL" if f else "WARN" if w else "PASS", "fail": f, "warn": w, "pass": sum(x["status"] == "PASS" for x in r), "checks": len(r)}


def run_checks(live, S, plans, tables, sums, dream_chk, small, greedy_obj, pool_facts, org, sim=None, sol=None):
    """Second-route checks on everything that is shown."""
    from fastscore import load_fast  # the Round 2 scorer: a separate code path from the compiled one
    C, s, ctx = Checks(), live.squad, live.ctx
    w = ctx.w
    n_un = int((s.players.status == "unresolved").sum())
    C.add("Squad", "Every player is matched to the data pack or marked", f"{int(s.players.pid.notna().sum())} of {s.held} matched; {n_un} unresolved", n_un == 0)
    for r in s.players[s.players.status == "check"].itertuples():
        C.note("Squad", f"Look at the match for {r.player_name}", r.note)
    if ctx.unrated:
        C.note("Squad", "Players scored at replacement level", join(ctx.unrated) + " (Assumption)")
    C.add("Squad", "Squad size, overseas and purse rules", "; ".join(s.problems) if s.problems and not live.full else
          f"{s.held} held + {s.slots} open slots; {s.overseas_held} overseas + {s.os_slots} slots; {s.min_buys} compulsory buys; purse {cr(s.purse)}", not live.problems or live.full)
    pool_ids, mine = set(S.ids), set(s.pids)
    C.add("Pool", "No squad player is in the auction pool", f"{len(pool_ids & mine)} overlaps among {len(pool_ids)} players", not pool_ids & mine)
    if pool_facts.get("list") == ROUND_2_POOL and "source_file" not in pool_facts:
        on = set(pd.read_csv(w.root / "s11_official_list/out/official_list_matched.csv").pid.dropna().astype(int))
        off = {S.name[int(p)] for P in plans.values() for p in P if int(p) not in on}
        if off:
            C.note("Pool", "This run uses the provisional pool of Round 2. These players of its plans are not on the official auction list", join(sorted(off)))
    if pool_facts.get("official"):
        on = set(pd.read_csv(w.root / "s11_official_list/out/official_list_matched.csv").pid.dropna().astype(int))
        all_p = {int(p) for P in plans.values() for p in P} | {int(q) for T in tables.values() for c in ("alt_1_pid", "alt_2_pid") for q in T[c].dropna()}
        C.add("Pool", "Every player in every plan, and every replacement, is on the official auction list", f"{len(all_p & on)} of {len(all_p)}", all_p <= on)
    if pool_facts.get("unresolved"):
        C.note("Pool", "Names in the organisers' pool that are not settled and were left out", join(pool_facts["unresolved"]))
    if pool_facts.get("no_data"):
        C.note("Pool", "Names in the organisers' pool with no data and left out", join(pool_facts["no_data"]))
    t0 = pd.read_csv(w.root / "s0_setup/out/teams_2027.csv")
    p0 = t0.purse_cr.sum() / t0.open_slots.sum()
    p1 = (ctx.room.purse_cr.sum() + s.purse) / (ctx.room.open_slots.sum() + s.slots)
    if not live.lots:
        C.add("Prices", "Money per open slot in the room against the price model's", f"₹{p1:.2f} crore now, ₹{p0:.2f} crore when the prices were made", pool_facts.get("repriced") or abs(p1 / p0 - 1) <= 0.05, warn=True)

    eo = {**w._base_os, **{int(r.pid): bool(r.overseas) for r in s.players.itertuples() if not pd.isna(r.pid)}}
    fo = {e: load_fast(w.root / f, extra_os=eo, fixture_mix=ctx.mix)[0] for e, f in ENGINES.items()}
    base = {e: fo[e].expected(ctx.roster)[0] for e in fo}
    C.add("Scores", "Squad strength now: compiled scorer against the Round 2 scorer", "; ".join(f"{ENGINE_NAME[e]} {ctx.base[e]:.3f} and {base[e]:.3f}" for e in fo),
          max(abs(ctx.base[e] - base[e]) for e in fo) < 1e-6)
    for k, P in plans.items():
        T, d, nm = tables[k], sums[k], TITLE[k]
        tot = sum(Decimal(str(x)) for x in T.expected_price_cr)
        free = k == "D"
        g = np.mean([fo[e].expected(ctx.roster + list(P))[0] - base[e] for e in fo])
        C.add(nm, "Squad-strength gain by a second scorer", f"{d['gain']:.3f} and {g:.3f}", abs(d["gain"] - g) < 0.0006)
        need = sol is not None and not free  # this plan was chosen and priced on simulated auctions in which every team bids
        C.add(nm, "Cost added up again in decimal arithmetic", f"{cr(tot)}" + (" at expected prices, if every target is won at them; the simulated spend is checked below" if need else f" against a purse of {cr(s.purse)}" if not free else " (no purse limit)"),
              abs(float(tot) - d["cost_cr"]) < 1e-9 and (free or need or tot <= Decimal(str(s.purse))))
        n, o = len(T), int(T.overseas.sum())
        C.add(nm, "Squad limits recounted", f"{n} buys (minimum {s.min_buys}, maximum {s.slots}); {o} overseas buys (maximum {s.os_slots}); squad {s.held + n}, overseas {s.overseas_held + o}",
              (s.min_buys <= n <= s.slots or free) and n <= s.slots and o <= s.os_slots and T.pid.is_unique and not set(T.pid) & mine)
        act = w.pool[w.pool.pid.isin(T.pid)]
        C.add(nm, "Every pick is in the pool and played a T20 match in the last 12 months", f"{int(act.active_12m.astype(bool).sum())} of {n}", int(act.active_12m.astype(bool).sum()) == n)
        bx = [fo["v5"].fs.best_k(sorted(ctx.roster + list(P)), fo["v5"].fs.pitch_w[:, q])[1] for q in range(4)]
        mo = max(sum(fo["v5"].fs.os_map.get(x, False) for x in b) for b in bx)
        C.add(nm, "Overseas players in the best 12", f"at most {mo} (limit {s.max_play_os}); with {s.max_play_os} overseas starters the Impact Player is Indian", mo <= s.max_play_os)
        if need:
            need_checks(C, nm, k, live, S, T, d, sol, fo, base)
        elif not free:
            left, worst, ok = Decimal(str(s.purse)), [], True
            for i, x in enumerate(sorted(T.expected_price_cr, reverse=True), 1):
                left -= Decimal(str(x))
                ok &= left >= Decimal(str(s.reserve(i)))
                worst.append(left - Decimal(str(s.reserve(i))))
            C.add(nm, "After every buy the purse covers the compulsory slots still empty", f"smallest margin {cr(min(worst))}", ok)
            own = T.walk_away_rule == "Set by the user"
            at = {r.Index: float(tot) - r.expected_price_cr + r.walk_away_cr for r in T.itertuples()}
            bad_ = [i for i, x in at.items() if x > s.purse + 1e-9]
            mine_ok = not any(not own[i] for i in bad_)  # a limit the engine set may never break the purse; the user's own limit is pointed out
            txt = f"at most {cr(max(at.values()))}" + ("" if not bad_ else "; over the purse with the walk-away price you set for " + join([f"{T.player[i]} ({cr(T.walk_away_cr[i])})" for i in bad_ if own[i]]) + ", so drop another pick if you pay it")
            C.add(nm, "One pick bought at his walk-away price", txt, not bad_, warn=mine_ok)
            on = all(MK.on_ladder(round(float(v), 2), round(float(b), 2)) for c in ("q25_cr", "q50_cr", "q75_cr", "walk_away_cr") for v, b in zip(T[c], T.base_cr) if pd.notna(v))
            C.add(nm, "Prices and walk-away prices are valid IPL bids", "all on the 2027 bid ladder or at base price" if on else "some are off the ladder", on or bool((live.what_if or {}).get("price_override_cr")), warn=bool((live.what_if or {}).get("price_override_cr")))
            met = all(d["needs_met"][q["label"]] >= q["min"] for q in S.rule["needs"])
            C.add(nm, "Weak departments, batter limit and role limit", "; ".join([f"{q['label']}: {d['needs_met'][q['label']]} (need {q['min']})" for q in S.rule["needs"]] +
                  [f"{d['batters']} batters (limit {S.rule['max_batters']})", f"at most {d['max_in_one_role']} in one role (limit {S.rule['max_per_role']})"]),
                  met and d["batters"] <= S.rule["max_batters"] and d["max_in_one_role"] <= S.rule["max_per_role"])
            rng = np.random.default_rng(5)
            mc = np.zeros(200_000)
            for p in P:
                v, q = S.dist(p)
                mc += rng.choice(v, size=len(mc), p=q)
            mc = float((mc <= s.purse + 1e-9).mean())
            C.add(nm, "Chance that the plan fits the purse: exact sum against 2,00,000 random draws", f"{d['chance_within_purse']:.3f} and {mc:.3f}", abs(mc - d["chance_within_purse"]) < 0.006)
        un = T[~T.registration_confirmed].player.tolist()
        if un and not free:
            C.note(nm, "Registration for IPL 2027 is not confirmed", join(un) + ". Check the official list")
        th = T[T.thin_record].player.tolist()
        if th and not free:
            C.note(nm, "Thin record (under 120 balls in the data): the rating is only indicative", join(th))
        new = T[(T.ipl_matches == 0)].player.tolist()
        if new and not free:
            C.note(nm, "No IPL match in the data (2022 to 2026): the rating comes from other T20 cricket", join(new))
    for r in S.rule["notes"]:
        C.note("Need rule", "How the rule was built", r)
    if "A" in plans:
        C.add("Search", "The plan search at expected prices is not beaten by a greedy search" if sol else "Plan A is not beaten by a greedy search", f"objective {sums['A']['objective']:.4f} against {greedy_obj:.4f}" if greedy_obj > -1e8 else "the greedy search finds no valid plan", sums["A"]["objective"] >= greedy_obj - 1e-6)
    if small:
        C.add("Search", "Small case: the search against every possible plan", f"{small['plans']:,} plans of up to {small['slots']} from {small['players']} players; best {small['listed_best']:.4f}, found {small['search_best']:.4f}", small["ok"])
    if "B" in plans:
        d = sums["B"]
        E = S.enumerate_band(0.999) if s.slots <= 6 else None
        if E is not None and len(E):
            C.add("Search", "Plan B: integer programme against a listing of every plan", f"{d['value_points']:.4f} and {E.value.max():.4f}", d["value_points"] >= round(E.value.max(), 4) - 1e-4)
        else:
            alt = max([S.value(P) for P in plans.values() if S.ok_plan(tuple(sorted(P)))] + [0])
            C.add("Search", "Plan B: proved best by the integer programme; no other plan beats it", f"{d['value_points']:.4f} against {alt:.4f}", bool(d.get("proved_best")) and d["value_points"] >= alt - 1e-4)
    if "C" in plans:
        d = sums["C"]
        C.add("Search", "Plan C holds on both quality measures", f"{d['share_main']:.1%} and {d['share_sum']:.1%} of the best value (target 93%)", min(d["share_main"], d["share_sum"]) >= 0.93 - 1e-9, warn=True)
    if dream_chk:
        C.add("Search", "Dream: beam search is not beaten by a greedy search", f"{dream_chk['method_a']:.4f} against {dream_chk['method_b']:.4f}", dream_chk["a_not_beaten"])
    if org.get("given"):
        C.note("Organisers' scores", "Compared with our ratings", f"{org['in_pool']} pool players scored; rank correlation {org['rank_correlation']:.2f}; weight in our value {org['weight']:.0%}")
        if org["unresolved"]:
            C.note("Organisers' scores", "Names not settled", join(org["unresolved"][:20]))
    if sim:
        summ, pb, _, chk = sim
        C.add("Simulation", "Purse, slot and overseas limits in every simulated auction", f"{chk['breaches']} breaches in {chk['runs_per_plan']:,} auctions per plan", chk["breaches"] == 0)
        C.add("Simulation", "Compulsory slots filled in every simulated auction", f"{chk['below_minimum_squad']} auctions below the minimum squad", chk["below_minimum_squad"] == 0, warn=True)
        C.add("Simulation", "Every price paid is a valid IPL bid", f"{chk['share_on_bid_ladder']:.1%}", chk["share_on_bid_ladder"] == 1)
        t = pb[(pb.kind == "Target")]
        gap = (t.chance_formula - t.chance_simulated).abs()
        if sol is None:
            C.add("Simulation", "Chance of winning each target: formula against simulation", f"largest difference {gap.max():.3f} ({t.player[gap.idxmax()]})", gap.max() <= 0.05, warn=True)
        else:
            short = (t.chance_formula - t.chance_simulated)
            C.add("Simulation", "Chance of winning each target: the simulated figure is used; the share of auctions in which the rivals stop below his walk-away price is the check", f"simulated less check: mean {-short.mean():+.3f}, between {-short.max():+.3f} and {-short.min():+.3f}. "
                  "The simulated chance is higher where money saved on earlier players lets us go above the walk-away price. It is lower where our slots are full", short.max() <= 0.15, warn=True)
            for r in sol["coherence"].itertuples():
                C.add("Model and simulator", r.test, r.result, r.passed)
            C.add("Simulation", "The chosen plan stopped changing", f"after {chk['repeats']} rounds between the plan search and the simulator (at most 5)", chk["settled"], warn=True)
            sh = chk["calibration_test_2026"].get("share_of_money_spent") or {}
            C.note("Standing limits", "Simulated rivals spend somewhat less than real teams did in the last two auctions", f"{cr(chk['rivals_spend_mean_cr'])} of {cr(chk['rivals_money_cr'])} here ({chk['rivals_spend_mean_cr'] / chk['rivals_money_cr']:.0%})"
                   + (f"; real teams spent {sh['2024']['real']:.0%} in 2024 and {sh['2026']['real']:.0%} in 2026, and the same model gives {sh['2024']['simulated']:.0%} and {sh['2026']['simulated']:.0%} for them" if sh else "") + f". Each plan is also played with market prices {chk['hot_room_factor']:.2f} times as high", standing=True)
            C.note("Standing limits", "How much of a rival's bid is its own need", f"{chk['setting']['w']:.0%}, chosen by a rule on the 2024 auction. The past auctions do not settle it (s10_market_engine/out/CALIBRATION.md and SENSITIVITY.md)", standing=True)
            C.note("Standing limits", "How the lots come up", chk["lot_order"], standing=True)
    q = pd.read_csv(w.root / "s8_backtest/out/backtest_2026_quality_variants.csv")
    v = q[(q.target == "realised_gain") & (q.subset == "all") & q.variant.astype(str).str.contains("primary|main", case=False)]
    if len(v):
        r = v.sort_values("spearman", ascending=False).iloc[0]
        C.note("Standing limits", "The player value score explains the 2026 auction only modestly", f"rank correlation {r.spearman:.3f} on the 2026 test", standing=True)
    if pool_facts.get("official"):
        out = w.pool[~(w.pool.active_12m == True) | w.pool.pid.isna()]  # noqa: E712
        C.note("Standing limits", "Players on the official list who cannot be in a plan", f"{len(out)} of {len(w.pool)}: no record in the data pack, or no T20 match in the 12 months to 26.11.2026. The dearest by reserve price: "
               + join(out.sort_values("base_cr", ascending=False).list_name.head(8)) + ". They do not come up in the simulated auctions either", standing=True)
        C.note("Standing limits", "The ten IPL 2027 squads are used as retained, with the purses on iplt20.com on 04.12.2026", "Marco Jansen has retired: his place at Punjab Kings is open, but his ₹7.00 crore is not added to their purse, as on the IPL's page. Trades stay open until 09.12.2026", standing=True)
    else:
        C.note("Standing limits", "The ten IPL 2027 squads are used as retained, with the league purses known on 02.12.2026", "Assumption until the official list", standing=True)
    C.note("Standing limits", "The 2027 bid ladder is taken to be the 2026 ladder", "Assumption until the auction briefing", standing=True)
    return C


def need_checks(C, nm, k, live, S, T, d, sol, fo, base):
    """Checks on a plan chosen on simulated auctions. The second route counts again from the sales and scores squads with the Round 2 scorer."""
    s, ctx = live.squad, live.ctx
    pl, sc = sol["plans"][k]
    n = sc["runs"]
    C.add(nm, "Money spent in every simulated auction", f"{cr(d['expected_spend_cr'])} on average, {cr(max(sc['spend']))} at most, against a purse of {cr(s.purse)}", max(sc["spend"]) <= s.purse + 1e-9)
    pay = MK.to_crore(sc["res"]["price"])
    own = sc["res"]["owner"] == len(ctx.room)
    again = np.array([sum(Decimal(str(x)) for x in pay[r][own[r]]) for r in range(min(200, n))], float)
    C.add(nm, "Spend added up again from the sales in decimal arithmetic", f"{len(again)} auctions; largest difference {np.abs(again - sc['spend'][:len(again)]).max():.2f}", bool(np.abs(again - sc["spend"][:len(again)]).max() < 1e-9))
    i = np.linspace(0, n - 1, 12).astype(int)
    g2 = [np.mean([fo[e].expected(ctx.roster + list(sc["squads"][j]))[0] - base[e] for e in fo]) for j in i]
    C.add(nm, "Strength after the auction by a second scorer", f"{len(i)} squads; largest difference {np.abs(np.array(g2) - sc['gains'][i]).max():.1e}", bool(np.abs(np.array(g2) - sc["gains"][i]).max() < 1e-6))
    C.add(nm, "Mean gain and its error", f"{d['expected_gain']:.3f} with a simulation error of {d['expected_gain_se']:.3f}; first and second half of the auctions {sc['gains'][:n // 2].mean():.3f} and {sc['gains'][n // 2:].mean():.3f}",
          bool(abs(sc["gains"][:n // 2].mean() - sc["gains"][n // 2:].mean()) < 5 * 2 * d["expected_gain_se"]))
    mine = T.walk_away_rule == "Set by the user"
    total = float(sum(Decimal(str(x)) for x in T.walk_away_cr))
    keep = Decimal(str(MK.MIN_PRICE)) * max(0, s.min_buys - len(T))
    C.add(nm, "The walk-away prices fit the purse together", f"{cr(total)} for {len(T)} targets" + (f" and {cr(float(keep))} for the other compulsory slots" if keep else "") + f"; purse {cr(s.purse)}", total + float(keep) <= s.purse + 1e-9, warn=bool(mine.any()))
    thin = T[(T.walk_away_cr + 0.10 < T.price_paid_mean_cr) & ~mine]
    C.add(nm, "Each walk-away price covers what we are likely to pay", f"{len(T) - len(thin)} of {len(T)} targets" + (f"; not for {join(thin.player)}, who would mostly be bought with saved money" if len(thin) else ""), not len(thin), warn=True)
    on = all(v < 1e-9 or MK.on_ladder(round(float(v), 2), round(float(b), 2)) for c in ("walk_away_cr", "ceiling_cr", "break_even_cr") for v, b in zip(T[c], T.base_cr) if pd.notna(v))
    C.add(nm, "Walk-away prices are valid IPL bids, at most the ceiling; the ceiling is at most the break-even price and the purse", f"{len(T)} targets",
          bool(on and (T.walk_away_cr <= T.ceiling_cr + 1e-9).all() and ((T.ceiling_cr <= T.break_even_cr + 1e-9) | mine).all() and (T.ceiling_cr <= s.max_bid(0, 0) + 1e-9).all()), warn=bool(mine.any()))
    # the rule of the shares, counted again from the sales: what we paid never passes the purse less the walk-away prices of the targets still to come
    pos, hb = {p: i for i, p in enumerate(S.ids)}, sc["res"]["rival_bid"]
    ok, order = True, sol["order"]
    for r in range(min(300, n)):
        left, wait = Decimal(str(s.purse)), {int(p): Decimal(str(w)) for p, w in zip(T.pid, T.walk_away_cr)}
        rank = {i: k for k, i in enumerate(order[r])}
        for p in sorted([*wait, *[q for q in sc["squads"][r] if q not in wait]], key=lambda p: rank[pos[p]]):
            w = wait.pop(p, Decimal(0))
            if own[r][pos[p]]:
                x = Decimal(str(round(float(pay[r][pos[p]]), 2)))
                if hb[r][pos[p]] == 0:  # nobody else bid: he may have come back at the end, at his base price
                    continue
                ok &= x <= max(min(w, left), left - sum(wait.values())) + Decimal("0.001")
                left -= x
    C.add(nm, "No target is bought with money kept for the targets still to come", f"{min(300, n)} auctions followed sale by sale in decimal arithmetic", bool(ok))
    met = all(d["needs_met"][q["label"]] >= q["min"] for q in S.rule["needs"])
    C.add(nm, "Weak departments, batter limit and role limit", "; ".join([f"{q['label']}: {d['needs_met'][q['label']]} (need {q['min']})" for q in S.rule["needs"]] +
          [f"{d['batters']} batters (limit {S.rule['max_batters']})", f"at most {d['max_in_one_role']} in one role (limit {S.rule['max_per_role']})"]),
          met and d["batters"] <= S.rule["max_batters"] and d["max_in_one_role"] <= S.rule["max_per_role"])


def validation_md(C, label, stamp):
    b = C.badge()
    L = [f"# Validation report: {label}", "", f"Run: {stamp}. Result: **{b['status']}** ({b['pass']} passed, {b['warn']} to read, {b['fail']} failed).", ""]
    for title, flag in (("Checks on this run", False), ("Standing limits of the method", True)):
        rows = [r for r in C.rows if r["standing_limit"] == flag]
        L += [f"## {title}", "", "| Area | Check | Result | Status |", "|---|---|---|---|"] + [f"| {r['area']} | {r['check']} | {str(r['result']).replace('|', '/')} | {r['status']} |" for r in rows] + [""]
    return "\n".join(L)


# ---------------------------------------------------------------- one-page answer
def answer_md(live, S, tables, sums, diag, badge, sim=None, org=None):
    s, f = live.squad, diag["facts"]
    nm = label_of(s)
    L = [f"# {nm}: auction answer", ""]
    if "A" in sums:
        d, T = sums["A"], tables["A"]
        starters = T[T.squad_role == "Starter"].player.tolist()
        if d.get("engine") == MK.BY_NEED:
            L += [f"**Go for {join(d['players'])}.** In {d['simulated_auctions']:,} simulated auctions, in which every team bids by its own need and purse, this plan ends {d['expected_gain']:.2f} points stronger on average "
                  f"(between {d['gain_p10']:.2f} and {d['gain_p90']:.2f} in the middle 80%) and spends {cr(d['expected_spend_cr'])} of {cr(s.purse)}. The squad ranks 1st after the auction in {d['first_after_auction']:.0%} of them and in the top three in "
                  f"{d['top_three_after_auction']:.0%}, with the rivals' buys counted (Model).", "",
                  f"If every target is won, squad strength rises from {d['score_before']:.2f} to {d['score_after']:.2f} out of 100. That happens in {d['all_targets_won']:.0%} of the auctions, so the replacements matter.", "",
                  "## Plan A, player by player", "", "| Player | Role | Walk away at | With saved money, up to | We are likely to pay | Chance | Adds | Beaten most by | If lost |", "|---|---|---|---|---|---|---|---|---|"]
            for r in T.itertuples():
                alts = " or ".join([f"{a} (up to ₹{p:.2f})" for a, p in ((r.alt_1, r.alt_1_walk_away_cr), (r.alt_2, r.alt_2_walk_away_cr)) if a])
                paid = f"₹{r.price_paid_mean_cr:.2f}" if pd.notna(r.price_paid_mean_cr) else "not won"
                by = f"{r.beaten_most_by} ({r.beaten_most_by_share:.0%})" if r.beaten_most_by else "nobody often"
                L.append(f"| {r.player}{' (overseas)' if r.overseas else ''} | {short_role(r.role)} | ₹{r.walk_away_cr:.2f} | ₹{r.ceiling_cr:.2f} | {paid} | {r.chance_of_winning:.0%} | {r.adds_to_strength:.2f} | {by} | {alts or 'none in the pool'} |")
            tot = sum(Decimal(str(x)) for x in T.walk_away_cr)
            spare = Decimal(str(s.purse)) - tot - Decimal(str(MK.MIN_PRICE)) * max(0, s.min_buys - len(T))
            L += [f"| Not assigned: for the first target who needs more | | ₹{spare:.2f} | | | | | | |"] if spare > 0 else []
            L.append(f"| **All targets{' and the money not assigned' if spare > 0 else ''}** | | **₹{tot + max(spare, Decimal(0)):.2f}** | | | | | | |")
            L += ["", f"Money is in ₹ crore. **The walk-away prices fit the purse of ₹{s.purse:.2f} crore together.** If a target costs less, or is lost, the money saved moves to the next target. Even then we stop at the price in the next column, and we always keep the walk-away prices of the targets still to come. "
                  "The app works out the new limits after each sale. The likely price and the chance are counted with this rule. 'Adds' is the fall in squad strength without him (Model)."]
            if (T.comes_up != "").all():
                L += ["", "## When they come up", "", "The official list fixes the order of the sets (Data). The order within a set is not known.", ""] + [f"- {a}: {join(g.player)}" for a, g in T.sort_values("set_no", kind="stable").groupby("comes_up", sort=False)]
        else:
          L += [f"**Buy {join(d['players'])}.** The plan costs {cr(d['cost_cr'])} at expected prices and leaves {cr(d['purse_left_cr'])}. "
              f"Squad strength rises from {d['score_before']:.2f} to {d['score_after']:.2f} out of 100, from {nth(d['rank_before'])} to {nth(d['rank_after'])} of {d['teams_ranked']} (Model).", "",
              f"Most of the gain comes from {join(starters[:3])}. " + (f"{join(T[T.squad_role == 'Cover'].player)} {'is' if (T.squad_role == 'Cover').sum() == 1 else 'are'} cover." if (T.squad_role == "Cover").any() else "Every pick improves the best 12."), "",
              "## Plan A, player by player", "", "| Player | Role | Expected | Walk away at | Chance | Adds | If lost |", "|---|---|---|---|---|---|---|"]
          for r in T.itertuples():
            alts = " or ".join([f"{a} (₹{p:.2f})" for a, p in ((r.alt_1, r.alt_1_price_cr), (r.alt_2, r.alt_2_price_cr)) if a])
            L.append(f"| {r.player}{' (overseas)' if r.overseas else ''} | {short_role(r.role)} | ₹{r.expected_price_cr:.2f} | ₹{r.walk_away_cr:.2f} | {r.chance_of_winning:.0%} | {r.adds_to_strength:.2f} | {alts or 'none in the pool'} |")
          L += ["", "Money is in ₹ crore. 'Adds' is the fall in squad strength without him (Model)."]
    L += ["", "## Why: the squad today", ""] + [f"- {x}" for x in f["words"]]
    by_need = sums.get("A", {}).get("engine") == MK.BY_NEED
    same = sums["A"].get("equally_good_plans") if by_need else None
    if same:
        L += ["", "## Equally good plans", "", "The simulator cannot tell these from Plan A: the gap is within twice its error. Cricket judgment can choose (Model).", ""] + [f"- {x}" for x in same.split("; ")]
    L += ["", "## The other options", ""]
    L += (["Averages over the simulated auctions. The Dream is not played: it is shown at expected prices.", "", "| Option | Players | Spend | Gain | 1st after the auction |", "|---|---|---|---|---|"] if by_need
          else ["| Option | Players | Cost | Gain | Rank after |", "|---|---|---|---|---|"])
    for k in ("B", "C", "D"):
        if k in sums and by_need:
            d = sums[k]
            L.append(f"| {TITLE[k]} | {join(d['players'])} | " + (f"{cr(d['expected_spend_cr'])} | {d['expected_gain']:.2f} | {d['first_after_auction']:.0%} |" if k != "D" else f"{cr(d['cost_cr'])} | {d['gain']:.2f} | not played |"))
        elif k in sums:
            d = sums[k]
            L.append(f"| {TITLE[k]} | {join(d['players'])} | {cr(d['cost_cr'])} | {d['gain']:.2f} | {nth(d['rank_after'])} |")
    if "A" in sums:
        L += ["", "## Risks", ""]
        d, T = sums["A"], tables["A"]
        low = T.sort_values("chance_of_winning").iloc[0]
        L.append(f"- {low.player} is the hardest to win: {low.chance_of_winning:.0%} at {cr(low.walk_away_cr)} (Model).")
        if "sale_price_p75_cr" in T.columns:
            x = T.sort_values("walk_away_cr", ascending=False).iloc[0]
            L.append(f"- The likely prices count only the auctions in which we win the player, so they are lower than his usual price. To win {x.player} we would need more than {cr(x.sale_price_p50_cr)} in half of the auctions and more than {cr(x.sale_price_p75_cr)} in one of four (Model).")
        if d.get("engine") == MK.BY_NEED:
            sh = (sim[3].get("calibration_test_2026") or {}).get("share_of_money_spent") if sim else None
            L.append(f"- The rivals spend {sim[3]['rivals_spend_mean_cr'] / sim[3]['rivals_money_cr']:.0%} of their money in these auctions" + (f"; real teams spent {sh['2024']['real']:.0%} and {sh['2026']['real']:.0%} in the last two" if sh else "") + f". With market prices {d['hot_room_factor']:.2f} times as high the plan would still gain {d['hot_room_gain']:.2f} points on average (Model).")
            L.append("- The rank after the auction uses our own ratings, which the plan was chosen to raise. Read it as the size of the gain against the other squads, not as a forecast of the table (Model).")
            L.append("- Which rival wants a player is a weak forecast: on the last two auctions the simulator named the true buyer only a little better than an even chance (Model).")
        else:
            L.append(f"- The whole plan fits the purse at market prices with a chance of {d['chance_within_purse']:.0%} (Model).")
        if sim and d.get("engine") != MK.BY_NEED:
            r = sim[0].set_index("plan").loc["A"]
            L.append(f"- Over {int(r.runs):,} simulated auctions the plan gains {r.gain_mean:.2f} points on average, between {r.gain_p10:.2f} and {r.gain_p90:.2f} in the middle 80% (Model).")
        new = T[(T.ipl_matches == 0) | T.thin_record].player.tolist()
        if new:
            L.append(f"- {join(new)} {'has' if len(new) == 1 else 'have'} no IPL match or a thin record in the data. The scouts should confirm (Data).")
        un = T[~T.registration_confirmed].player.tolist()
        if un:
            L.append(f"- Registration is not confirmed for {join(un)}. Check the official list (Data).")
    if org and org.get("given"):
        L.append(f"- The organisers' scores agree with ours with a rank correlation of {org['rank_correlation']:.2f}; they carry a weight of {org['weight']:.0%} here.")
    L += ["", f"Checks on this run: **{badge['status']}** ({badge['pass']} passed, {badge['warn']} to read, {badge['fail']} failed). See the validation report.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- workbook
def workbook(path, live, S, tables, sums, diag, dept, C, sim=None, org=None, org_table=None, pool=None):
    """Workbook with live formulas for every total. Returns the list of (sheet, cell, expected value) used to check it after a recalculation."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    s = live.squad
    wb = Workbook()
    grey, thin = PatternFill("solid", start_color="E7E6E6"), Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    F = lambda **k: Font(name="Arial", size=10, **k)  # noqa: E731
    expect = []

    def sheet(name, title, unit="(₹ in crore unless stated)"):
        ws = wb.create_sheet(name)
        ws.sheet_view.showGridLines = False
        ws.page_setup.orientation, ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = "landscape", 1, 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws["A1"], ws["A1"].font = title, F(bold=True)
        ws["A2"], ws["A2"].font = unit, F(italic=True)
        return ws

    def table(ws, df, r0, fmt=None):
        for j, c in enumerate(df.columns, 1):
            x = ws.cell(r0, j, c)
            x.font, x.fill, x.border, x.alignment = F(bold=True), grey, box, Alignment(horizontal="center", vertical="center", wrap_text=True)
        for i, row in enumerate(df.itertuples(index=False), 1):
            for j, v in enumerate(row, 1):
                v = None if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) else v.item() if isinstance(v, np.generic) else v
                v = ("Yes" if v else "No") if isinstance(v, bool) else v
                x = ws.cell(r0 + i, j, v)
                x.font, x.border = F(), box
                if isinstance(v, (int, float)):
                    x.alignment, x.number_format = Alignment(horizontal="right"), (fmt or {}).get(df.columns[j - 1], "0.00" if isinstance(v, float) else "0")
        for j, c in enumerate(df.columns, 1):
            L = get_column_letter(j)
            w = min(max([len(str(c)) * 0.75] + [len(str(x)) for x in df[c].head(300)]) + 3, 58)
            ws.column_dimensions[L].width = max(ws.column_dimensions[L].width or 0, w)
        return r0 + len(df)

    wb.remove(wb.active)
    ws = sheet("Summary", f"{label_of(s)}: IPL 2027 auction plan", "(₹ in crore unless stated; Model unless marked)")
    put = lambda r, c, v, **k: (ws.cell(r, c, v), setattr(ws.cell(r, c), "font", F(**k)))  # noqa: E731
    put(4, 1, "Purse (input)", bold=True)
    put(4, 2, s.purse, color="0000FF")
    put(5, 1, "Open slots (input)", bold=True)
    put(5, 2, s.slots, color="0000FF")
    put(6, 1, "Overseas slots (input)", bold=True)
    put(6, 2, s.os_slots, color="0000FF")
    put(7, 1, "Compulsory buys (input)", bold=True)
    put(7, 2, s.min_buys, color="0000FF")
    ws["B4"].number_format = "0.00"
    need = sums.get("A", {}).get("engine") == MK.BY_NEED and sim is not None
    heads = ["Option", "Players", "Buys", "Overseas", "Cost", "Purse left", "Inside the purse", "Gain in squad strength", "Score before", "Score after", "Rank before", "Rank after", "Chance of fitting the purse"]

    def head(r, names_):
        for j, h in enumerate(names_, 1):
            x = ws.cell(r, j, h)
            x.font, x.fill, x.border, x.alignment = F(bold=True), grey, box, Alignment(horizontal="center", vertical="center", wrap_text=True)
    if need:
        put(8, 1, "If every target is won at his expected price", bold=True)
    head(9, heads)
    names = {"A": "Plan A", "B": "Plan B", "C": "Plan C", "D": "Dream"}
    for i, k in enumerate([k for k in "ABCD" if k in sums]):
        d, r, sh = sums[k], 10 + i, names[k]
        last = 4 + len(tables[k])
        vals = [TITLE[k], "; ".join(d["players"]), f"=COUNTA('{sh}'!A5:A{last})", f"=COUNTIF('{sh}'!C5:C{last},\"Yes\")", f"=SUM('{sh}'!E5:E{last})", f"=$B$4-E{r}",
                f'=IF(E{r}<=$B$4,"Yes","No")', d["gain"], d["score_before"], d["score_after"], d["rank_before"], d["rank_after"], d["chance_within_purse"]]
        for j, v in enumerate(vals, 1):
            x = ws.cell(r, j, v)
            x.font, x.border = F(), box
            x.number_format = {5: "0.00", 6: "0.00", 8: "0.00", 9: "0.00", 10: "0.00", 13: "0%"}.get(j, "General")
        expect += [("Summary", f"C{r}", d["buys"]), ("Summary", f"D{r}", d["overseas_buys"]), ("Summary", f"E{r}", d["cost_cr"]), ("Summary", f"F{r}", d["purse_left_cr"])]
    for c, w in zip("ABCDEFGHIJKLM", [40, 70, 8, 10, 10, 11, 12, 13, 10, 10, 9, 9, 13]):
        ws.column_dimensions[c].width = w
    r = 16
    if need:  # the figures that decide: averages over the simulated auctions, in which some targets are lost and the rest often go for less than their expected price
        put(15, 1, "On average over the simulated auctions, in which each team bids by its own need and purse (these figures decide)", bold=True)
        head(16, ["Option", "How to read it", "Auctions", "Average gain", "Average spend", "Gain, worst tenth", "Gain, best tenth", "Gain in a hot room", "Average score after", "Chance to rank 1st", "Chance of the top three", "Every target won", "Simulation error of the gain"])
        S_ = sim[0].set_index("plan")
        for i, k in enumerate([k for k in "ABC" if k in sums]):
            d, r, q = sums[k], 17 + i, 5 + list(S_.index).index(k)
            vals = [TITLE[k], f"Hot room: every rival bid {d['hot_room_factor']:.2f} times as high. Ranks count what the rivals buy."] + [f"='Simulated auctions'!{c}{q}" for c in "BCFDEM"] + [d["expected_score_after"], d["first_after_auction"], d["top_three_after_auction"], d["all_targets_won"], f"='Simulated auctions'!L{q}"]
            for j, v in enumerate(vals, 1):
                x = ws.cell(r, j, v)
                x.font, x.border = F(), box
                x.number_format = {3: "0", 10: "0%", 11: "0%", 12: "0%"}.get(j, "0.00" if j > 2 else "General")
            expect += [("Summary", f"D{r}", d["expected_gain"]), ("Summary", f"E{r}", d["expected_spend_cr"]), ("Summary", f"H{r}", d["hot_room_gain"])]
        r = 22
    for x in diag["facts"]["words"]:
        put(r, 1, x)
        r += 1
    b = C.badge()
    put(r + 1, 1, f"Checks on this run: {b['status']} ({b['pass']} passed, {b['warn']} to read, {b['fail']} failed)", bold=True)

    ren = {"player": "Player", "role": "Role", "overseas": "Overseas", "base_cr": "Base price", "expected_price_cr": "Expected price", "walk_away_cr": "Walk-away price", "ceiling_cr": "With saved money, up to", "q25_cr": "Lower quartile", "q50_cr": "Median price", "q75_cr": "Upper quartile",
           "chance_of_winning": "Chance of winning him", "adds_to_strength": "Adds to squad strength", "squad_role": "Starter or cover", "fills": "Gap he fills", "alt_1": "Alternative 1", "alt_1_price_cr": "Price of alternative 1",
           "alt_2": "Alternative 2", "alt_2_price_cr": "Price of alternative 2", "top_rival": "Team that gains most from him", "rivals_wanting_him": "Teams that gain from him", "balls_in_data": "Balls in the data", "ipl_matches": "IPL matches, 2022-26", "registration_confirmed": "Registration confirmed", "walk_away_rule": "How the walk-away is set", "price_paid_mean_cr": "Price we are likely to pay", "break_even_cr": "Break-even price", "sale_price_p25_cr": "Price to beat, lower quartile", "sale_price_p50_cr": "Price to beat, median", "sale_price_p75_cr": "Price to beat, upper quartile", "chance_formula": "Chance at the walk-away price alone (check)",
           "beaten_most_by": "Rival who beats us most", "beaten_most_by_share": "How often he does", "comes_up": "Comes up in"}
    order = ["player", "role", "overseas", "base_cr", "expected_price_cr", "walk_away_cr"] + [k for k in ren if k not in ("player", "role", "overseas", "base_cr", "expected_price_cr", "walk_away_cr")]
    for k in [k for k in "ABCD" if k in tables]:
        T = tables[k]
        ws = sheet(names[k], TITLE[k])
        end = table(ws, T[[c for c in order if c in T.columns]].rename(columns=ren), 4, {"Chance of winning him": "0%", "Chance at the walk-away price alone (check)": "0%", "How often he does": "0%"})
        cols = [c for c in order if c in T.columns]
        for name, v in (("expected_price_cr", T.expected_price_cr.sum()), ("walk_away_cr", T.walk_away_cr.sum()), ("adds_to_strength", T.adds_to_strength.sum())):
            if k == "D" and name != "expected_price_cr" or name == "walk_away_cr" and "ceiling_cr" not in T.columns:
                continue
            c = get_column_letter(cols.index(name) + 1)
            x = ws[f"{c}{end + 1}"]
            x.value, x.font, x.number_format = f"=SUM({c}5:{c}{end})", F(bold=True), "0.00"
            expect.append((names[k], f"{c}{end + 1}", round(float(v), 4)))
        ws[f"A{end + 1}"], ws[f"A{end + 1}"].font = "Total", F(bold=True)
        ws[f"A{end + 3}"] = "The single contributions add up to less or more than the plan's gain, because players share departments."
        ws[f"A{end + 3}"].font = F(italic=True)
        ws.freeze_panes = "B5"
    ws = sheet("Departments", "Rank in each department now and after each option", "(1 = best; Model)")
    table(ws, dept.drop(columns="code").rename(columns={"ratings": "Ratings", "department": "Department", "overs": "Overs"}), 4)
    ws = sheet("Squad today", "The squad held, with department ratings", "(runs per match above a replacement player; Model)")
    sq = diag["squad"].drop(columns=["pid", "role_code"]).rename(columns={"player": "Player", "overseas": "Overseas", "role": "Role", "keeper": "Keeper", "salary_cr": "Salary", "batting_hand": "Batting hand", "rated": "Has a rating"})
    end = table(ws, sq, 4)
    if s.players.salary_cr.notna().all():
        c = get_column_letter(list(sq.columns).index("Salary") + 1)
        ws[f"{c}{end + 1}"], ws[f"{c}{end + 1}"].number_format = f"=SUM({c}5:{c}{end})", "0.00"
        expect.append(("Squad today", f"{c}{end + 1}", round(float(s.players.salary_cr.sum()), 2)))
    ws.freeze_panes = "B5"
    ws = sheet("Ten teams", "Squad strength of every team", "(0 to 100, with the allowance for missed matches; Model)")
    table(ws, diag["teams"][["ratings", "team", "expected", "full", "rank"]].rename(columns={"ratings": "Ratings", "team": "Team", "expected": "Score", "full": "Score with everyone fit", "rank": "Rank"}), 4)
    if sim:
        summ, pb, top, _ = sim
        ws = sheet("Simulated auctions", "Simulated auctions: results and chance of winning each target")
        x = summ.copy()
        x["plan"] = x.plan.map(lambda p: TITLE.get(p, p))
        e = table(ws, x.rename(columns={"plan": "Plan", "runs": "Auctions", "gain_mean": "Mean gain", "gain_p10": "Gain, worst 10%", "gain_p90": "Gain, best 10%", "spend_mean_cr": "Mean spend", "buys_mean": "Mean buys",
                                        "value_mean": "Mean value points", "needs_met_share": "Weak departments covered", "breaches": "Limits broken", "below_minimum_squad": "Below minimum squad", "gain_se": "Simulation error of the mean gain", "hot_room_gain": "Mean gain in a hot room"}), 4, {"Weak departments covered": "0%"})
        y = pb[[c for c in ("plan", "player", "kind", "for_target", "walk_away_cr", "ceiling_cr", "chance_formula", "chance_simulated", "price_paid_mean_cr", "beaten_most_by", "beaten_most_by_share") if c in pb.columns]].copy()
        y["plan"] = y.plan.map(lambda p: TITLE.get(p, p))
        table(ws, y.rename(columns={"plan": "Plan", "player": "Player", "kind": "Target or alternative", "for_target": "Slot of", "walk_away_cr": "Limit", "ceiling_cr": "With saved money, up to", "chance_formula": "Chance at the limit alone" if "ceiling_cr" in y.columns else "Chance by formula", "chance_simulated": "Chance in simulation", "price_paid_mean_cr": "Price we are likely to pay",
                                  "beaten_most_by": "Rival who beats us most", "beaten_most_by_share": "How often"}), e + 3, {"Chance by formula": "0%", "Chance at the limit alone": "0%", "Chance in simulation": "0%", "How often": "0%"})
    if org and org.get("given"):
        ws = sheet("Organisers' scores", f"Our ratings against the organisers' scores: rank correlation {org['rank_correlation']:.2f}")
        table(ws, org_table.drop(columns="pid").rename(columns={"list_name": "Player", "role_name": "Role", "blend_ours": "Our value (0 to 1)", "price": "Expected price", "organiser_score": "Organisers' score", "our_rank": "Our rank", "their_rank": "Their rank", "rank_gap": "Rank difference"}), 4)
    if pool is not None:
        ws = sheet("Player pool", "Every available player: value for this squad and price")
        x = pool[["list_name", "role_name", "overseas", "base_cr", "price", "q50", "p_sold", "lens_fit", "lens_quality", "lens_market", "blend", "value_above_floor"]].copy()
        x["gain_alone"] = [S.singles()[p] for p in pool.pid]
        end = table(ws, x.rename(columns={"list_name": "Player", "role_name": "Role", "overseas": "Overseas", "base_cr": "Base price", "price": "Expected price", "q50": "Median price", "p_sold": "Chance of a sale", "lens_fit": "Fit (0 to 1)",
                                          "lens_quality": "Quality (0 to 1)", "lens_market": "Market (0 to 1)", "blend": "Value (0 to 1)", "value_above_floor": "Value points", "gain_alone": "Adds to squad strength alone"}), 4, {"Chance of a sale": "0%"})
        ws.auto_filter.ref = f"A4:M{end}"
        ws.freeze_panes = "B5"
    ws = sheet("Checks", "Validation report", "(a second method for every figure shown)")
    x = pd.DataFrame(C.rows)
    x["standing_limit"] = x.standing_limit.map({True: "Standing limit", False: "This run"})
    end = table(ws, x.rename(columns={"area": "Area", "check": "Check", "result": "Result", "status": "Status", "standing_limit": "Kind"}), 4)
    for r in range(5, end + 1):
        col = {"PASS": "C6E0B4", "WARN": "FFE699", "FAIL": "F8CBAD"}[ws.cell(r, 4).value]
        ws.cell(r, 4).fill = PatternFill("solid", start_color=col)
    wb.save(path)
    return expect


def recalc_workbook(path, expect):
    """Recalculate in Excel, so that formula results are stored, and compare them with the engine's figures."""
    import office_com
    cells = Path(path).with_suffix(".cells.json")
    dump(expect, cells)
    try:
        ok, why = office_com.call("recalc", path, cells)
        if not ok:
            return None, f"Formula results are worked out when the file is opened ({why})"
        got = json.load(open(cells, encoding="utf8"))
        bad = [f"{a}!{c}" for (a, c, v), (_, _, x) in zip(expect, got) if abs(float(x or 0) - float(v)) > 0.005]
        return not bad, f"{len(expect) - len(bad)} of {len(expect)} totals agree after a recalculation in Excel" + (f"; not {', '.join(bad)}" if bad else "")
    finally:
        cells.unlink(missing_ok=True)


def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_json(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if o is pd.NA or (isinstance(o, float) and np.isnan(o)):
        return None
    return o


def dump(o, path):
    json.dump(to_json(o), open(path, "w", encoding="utf8"), indent=1, ensure_ascii=False)
