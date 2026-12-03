import json
import time

import pandas as pd
import streamlit as st

import common as C
from market_engine import Engine
from squad_live import US, LiveState
from squad_pool import organiser_scores

st.title("Auction day")
run = C.need_run()
table, cfg = C.load_folder(run / "input")
world, ix = C.world_for(str(run)), C.index()
store = run / "live_lots.json"
lots = json.load(open(store, encoding="utf8")) if store.exists() else []
A0 = C.csv(run, "4_plans/out/plan_A.csv")
pool = C.csv(run, "4_plans/out/pool_players.csv").set_index("pid")


def save(x):
    json.dump(x, open(store, "w", encoding="utf8"), indent=1, ensure_ascii=False)


@st.cache_resource(show_spinner=False, max_entries=8)
def state(run_, key, _lots):
    """Our squad and the nine rivals after the lots recorded so far."""
    return LiveState(world, table, cfg, ix, _lots, run / "input")


@st.cache_resource(show_spinner="Working out the best remaining plan ...", max_entries=8)
def replan(run_, key, full, _lots, _prev):
    """The engine on the squad and the room as they stand after the lots recorded so far."""
    t = time.time()
    L = state(run_, key, _lots)
    out = {"live": L, "plan": None, "seconds": 0.0}
    own = C.csv(C.Path(run_), "4_plans/out/plan_A.csv")
    if not L.full and not _lots and not full and L.squad.engine == C.MK.BY_NEED and own is not None and "ceiling_cr" in own.columns:
        d = C.js(C.Path(run_), "4_plans/out/plan_A.json")  # nothing has happened yet: the plan of the run itself, worked out on all its auctions
        out.update(plan=tuple(own.pid.astype(int)), table=own.fillna({"alt_1": "", "alt_2": "", "beaten_most_by": ""}), summary=d, first=True, after={"first": d["first_after_auction"]},
                   sim={"gain_mean": d["expected_gain"], "spend_mean": d["expected_spend_cr"], "all_targets_won": d["all_targets_won"], "runs": d["simulated_auctions"], "gain_se": d["expected_gain_se"]})
        return out
    if not L.full:
        S = L.search()
        if cfg.get("organiser_scores_file") and float(cfg.get("organiser_weight") or 0) > 0:
            S = L.search(organiser=organiser_scores(L.squad, ix, L.A)[0])
        start = tuple(p for p in _prev if p in S.price)
        P, _ = S.plan_a(starts=[start] if start else [], quick=not full)
        if P and L.squad.engine == C.MK.BY_NEED:
            E = Engine(S, n_runs=C.MK.N_RUNS if full else LIVE_RUNS, passed=[x["pid"] for x in _lots if x["team"] == "UNSOLD"])
            by = {v: k for k, v in S.name.items()}
            mine = {by[n]: float(v) for n, v in (L.what_if.get("walk_away_override_cr") or {}).items() if n in by}
            P, pl, sc, after, _ = E.live(lambda: [P] + S.top_plans(starts=[P], n=3, quick=True), start, walk_runs=600 if full else LIVE_RUNS // 2, fixed=mine)
            T = E.table(pl, sc, mine)
            out.update(plan=P, table=T, summary=S.summary(P, T, "A", "Best remaining plan"), rule=S.rule, sim=sc, after=after)
        elif P:
            T = S.table(P, "anchor", "gain")
            out.update(plan=P, table=T, summary=S.summary(P, T, "A", "Best remaining plan"), rule=S.rule)
    out["seconds"] = time.time() - t
    return out


LIVE_RUNS = 400  # simulated auctions after each lot; the full search uses as many as a run
gone = {x["pid"] for x in lots if x["team"] != "UNSOLD"}
avail = [p for p in pool.sort_values("expected_price_cr", ascending=False).index if p not in gone]
key = json.dumps([[x["pid"], x["team"], x["price_cr"]] for x in lots])
full = st.session_state.get("live_full") == key
prev = st.session_state.get("live_prev") or A0.pid.astype(int).tolist()
L = state(str(run), key, lots)
s = L.squad
wait = st.session_state.get("live_wait", False)
targets = [p for p in prev if p not in gone]  # the plan we are following; the form and the purse do not wait for the new one

for c, (a, b) in zip(st.columns(5), [("Purse left", f"₹{s.purse:.2f} cr"), ("Players held", s.held), ("Open slots", s.slots), ("Overseas slots", s.os_slots), ("Compulsory buys left", s.min_buys)]):
    c.metric(a, b)
for p in L.problems:
    st.error(p)

st.subheader("Record a lot")
name = {p: f"{pool.player[p]}" + (" (target)" if p in targets else "") for p in avail}
who = [US] + list(L.ctx.room.index) + ["UNSOLD"]
wn = {US: f"We buy ({s.label})", "UNSOLD": "Unsold"}
a, b, c, d = st.columns([3, 2, 2, 1], vertical_alignment="bottom")
lot = a.selectbox("Player", [p for p in targets if p in name] + [p for p in avail if p not in targets], format_func=name.get, key=f"lot_{len(lots)}")
team = b.selectbox("Sold to", who, index=None, placeholder="Choose", format_func=lambda t: wn.get(t, t), key=f"team_{len(lots)}")
price = c.number_input("Price (₹ crore)", min_value=0.0, step=0.05, value=float(pool.base_cr[lot]), format="%.2f", key=f"price_{len(lots)}_{lot}", disabled=team == "UNSOLD")
err = None
if team == US:
    if price > s.max_bid(0, 0) + 1e-9:
        err = f"We can pay at most ₹{s.max_bid(0, 0):.2f} crore and still fill the compulsory slots."
    elif s.slots == 0:
        err = "We have no open slot."
    elif bool(pool.overseas[lot]) and s.os_slots == 0:
        err = "We have no overseas slot left."
elif team in L.ctx.room.index and price > float(L.ctx.room.max_bid[team]) + 1e-9:
    err = f"{team} can pay at most ₹{L.ctx.room.max_bid[team]:.2f} crore. Check the price or the team."
if team != "UNSOLD" and price < float(pool.base_cr[lot]) - 1e-9:
    err = f"His base price is ₹{pool.base_cr[lot]:.2f} crore."
if d.button("Record", type="primary", disabled=bool(err) or team is None):
    save(lots + [{"pid": int(lot), "player": pool.player[lot], "team": team, "price_cr": round(float(price), 2) if team != "UNSOLD" else 0.0}])
    st.rerun()
if err:
    st.error(err)

st.toggle("Enter several lots first, and work out the plan after the last one", key="live_wait")
try:
    R = {"plan": None} if wait else replan(str(run), key, full, lots, prev)
except ValueError as e:
    st.error(str(e))
    st.stop()
if R["plan"] and list(R["plan"]) != list(prev):  # draw the page once more, with the new targets first in the list of players
    st.session_state.live_prev = list(R["plan"])
    st.rerun()

if L.full:
    st.success("Every slot is filled.")
elif wait:
    st.info("The plan is not worked out while this is on. Turn it off after the last lot.")
elif not R["plan"]:
    st.error("No plan fits the money, the slots and the compulsory buys that are left.")
else:
    S, T = R["summary"], R["table"]
    st.subheader("Best remaining plan")
    X = R.get("sim")
    if X:
        boxes = [("Expected further gain", f"+{X['gain_mean']:.2f}"), ("Expected spend", f"₹{X['spend_mean']:.2f} cr"), ("Every target won", f"{X['all_targets_won']:.0%}"), ("1st after the auction", f"{R['after']['first']:.0%}")]
        for c, (x, y) in zip(st.columns(4), boxes):
            c.metric(x, y)
        st.caption(f"No lot is recorded yet, so this is the plan of the open run, from {X['runs']:,} simulated auctions (Model). After the first lot the plan is worked out again from the state of every team." if R.get("first") else
                   f"The rest of the auction was played {X['runs']:,} times from this point, with every team's squad, purse and slots as they are now (Model). It took {R['seconds']:.0f} seconds. Simulation error of the gain: {X['gain_se']:.2f}."
                   + (" A player already unsold comes back at the end, at his base price (Assumption)." if any(x["team"] == "UNSOLD" for x in lots) else ""))
        st.info(f"The walk-away prices fit the ₹{L.squad.purse:.2f} crore we have now: together ₹{T.walk_away_cr.sum():.2f} crore. Record each lot, and the limits are worked out again.")
        V = T.assign(role=T.role.map(C.short_role), win=T.chance_of_winning * 100, beat=T.beaten_most_by_share * 100, beaten_most_by=T.beaten_most_by.fillna(""))
        C.show(V[["player", "base_cr", "walk_away_cr", "ceiling_cr", "price_paid_mean_cr", "win", "beaten_most_by", "beat", "adds_to_strength", "alt_1", "alt_1_walk_away_cr", "alt_2", "alt_2_walk_away_cr", "break_even_cr", "role", "overseas"]].rename(columns={
            "player": "Next targets", "role": "Role", "overseas": "Overseas", "base_cr": "Base price", "price_paid_mean_cr": "Likely price", "walk_away_cr": "Walk away at", "ceiling_cr": "With saved money, up to", "break_even_cr": "Break-even price", "win": "Chance of winning",
            "beaten_most_by": "Beaten most by", "beat": "How often", "adds_to_strength": "Adds", "alt_1": "If lost, first", "alt_1_walk_away_cr": "Up to", "alt_2": "If lost, second", "alt_2_walk_away_cr": "Up to "}),
            column_config={**C.rupees("Base price", "Likely price", "Walk away at", "With saved money, up to", "Break-even price", "Up to", "Up to "), "Chance of winning": st.column_config.NumberColumn(format="%.0f%%"),
                           "How often": st.column_config.NumberColumn(format="%.0f%%"), "Adds": st.column_config.NumberColumn(format="%.2f")})
    else:
        for c, (x, y) in zip(st.columns(4), [("Cost", f"₹{S['cost_cr']:.2f} cr"), ("Further gain", f"+{S['gain']:.2f}"), (f"Rank of {S['teams_ranked']}, now to after", C.move(S['rank_before'], S['rank_after'])), ("Purse after", f"₹{S['purse_left_cr']:.2f} cr")]):
            c.metric(x, y)
        st.caption(f"Worked out in {R['seconds']:.1f} seconds" + (" with the full search." if full else " with the quick search. Weak departments to cover now: " + ("; ".join(n["label"] for n in R["rule"]["needs"]) or "none") + "."))
        V = T.assign(role=T.role.map(C.short_role), win=T.chance_of_winning * 100)
        C.show(V[["player", "role", "overseas", "base_cr", "expected_price_cr", "walk_away_cr", "win", "adds_to_strength", "alt_1", "alt_2", "top_rival"]].rename(columns={
            "player": "Next targets", "role": "Role", "overseas": "Overseas", "base_cr": "Base price", "expected_price_cr": "Expected price", "walk_away_cr": "Walk away at", "win": "Chance of winning", "adds_to_strength": "Adds",
            "alt_1": "If lost, first", "alt_2": "If lost, second", "top_rival": "Team that gains most"}),
            column_config={**C.rupees("Base price", "Expected price", "Walk away at"), "Chance of winning": st.column_config.NumberColumn(format="%.0f%%"), "Adds": st.column_config.NumberColumn(format="%.2f")})
    if not full and st.button("Search again in full (slower)"):
        st.session_state.live_full = key
        st.rerun()

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Lots recorded")
    if lots:
        C.show(pd.DataFrame(lots)[::-1].assign(team=lambda x: x.team.map(lambda t: wn.get(t, t)))[["player", "team", "price_cr"]].rename(columns={"player": "Player", "team": "Sold to", "price_cr": "Price"}), column_config=C.rupees("Price"))
        c1, c2 = st.columns(2)
        if c1.button("Undo the last lot"):
            save(lots[:-1])
            st.rerun()
        if c2.checkbox("Clear all lots"):
            if c2.button("Yes, clear them"):
                save([])
                st.session_state.live_prev = None
                st.rerun()
    else:
        st.caption("No lot yet. Lots are saved with this run, so a refresh or a restart loses nothing.")
with b:
    st.subheader("The rivals' money")
    r = L.ctx.room.reset_index()[["team", "purse_cr", "open_slots", "open_os_slots", "max_bid"]].sort_values("purse_cr", ascending=False)
    C.show(r.rename(columns={"team": "Team", "purse_cr": "Purse left", "open_slots": "Open slots", "open_os_slots": "Overseas slots", "max_bid": "Highest possible bid"}), column_config=C.rupees("Purse left", "Highest possible bid"))
