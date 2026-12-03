import copy
import shutil

import pandas as pd
import streamlit as st

import common as C

st.title("Plans")
run = C.need_run()
facts = C.js(run, "2_diagnosis/out/facts.json")
vals = C.js(run, "3_values/out/values.json")
keys = [k for k in "ABCD" if (run / f"4_plans/out/plan_{k}.json").exists()]
P = {k: C.js(run, f"4_plans/out/plan_{k}.json") for k in keys}
T = {k: C.csv(run, f"4_plans/out/plan_{k}.csv") for k in keys}
sim = C.csv(run, "5_auction/out/chance_of_winning.csv")
simsum = C.csv(run, "5_auction/out/summary.csv")
inp = C.js(run, "input/squad_config.json")

new = C.by_need(P["A"])
if new:
    st.caption("Plan A was chosen on simulated auctions in which each team bids by its own need and purse. The gain, the spend and the chances below are counted from those auctions (Model).")

for c, k in zip(st.columns(len(keys), gap="medium"), keys):
    d = P[k]
    with c.container(border=True):
        st.markdown(f"**{d['title']}**")
        if C.by_need(d):
            st.metric("Expected gain in squad strength", f"+{d['expected_gain']:.2f}", help=f"Average over {d['simulated_auctions']:,} simulated auctions, replacements included. Simulation error {d['expected_gain_se']:.2f}.")
            st.metric("Expected spend", f"₹{d['expected_spend_cr']:.2f} cr")
            st.markdown(f"In a bad auction (worst tenth): **+{d['gain_p10']:.2f}** or less")
            st.markdown(f"If market prices are {d['hot_room_factor']:.2f} times as high: **+{d['hot_room_gain']:.2f}**")
            st.markdown(f"1st after the auction: **{d['first_after_auction']:.0%}**; top three: **{d['top_three_after_auction']:.0%}**")
            st.markdown(f"Every target won: **{d['all_targets_won']:.0%}** of auctions, gain +{d['gain']:.2f}")
            st.markdown("\n".join(f"- {r.player}{' (overseas)' if r.overseas else ''}" for r in T[k].itertuples()))
            continue
        st.metric("Gain in squad strength", f"+{d['gain']:.2f}", help="Mean of the two rating sets (Model)")
        st.metric("Expected cost", f"₹{d['cost_cr']:.2f} cr")
        left = d["purse_left_cr"]
        st.markdown(f"Purse left: **₹{left:.2f} crore**" if left >= 0 else f"Over the purse by **₹{-left:.2f} crore**")
        st.markdown(f"Rank: **{C.move(d['rank_before'], d['rank_after'])}** of {d['teams_ranked']}")
        st.markdown(f"Score: {d['score_before']:.2f} to {d['score_after']:.2f}")
        if k != "D":
            st.markdown(f"Fits the purse at market prices: **{d['chance_within_purse']:.0%}**")
        st.markdown("\n".join(f"- {r.player}{' (overseas)' if r.overseas else ''}" for r in T[k].itertuples()))
need = "; ".join(f"{n['label']} (at least {n['minimum']})" for n in vals["need_rule"]) or "none"
st.caption(f"Plans A, B and C obey the squad rules, at most {vals['max_batters']} batters, at most {vals['max_per_role']} buys in one role, and the weak departments to cover: {need}."
           + (" This rule is built from the squad's own ranks (Assumption)." if vals["rule_source"] == "auto" else " This rule is fixed in the squad file."))

st.subheader("Player by player")
for tab, k in zip(st.tabs([P[k]["title"] for k in keys]), keys):
    with tab:
        t = T[k].copy()
        if sim is not None and k != "D":
            s = sim[(sim.plan == k) & (sim.kind == "Target")].set_index("pid").chance_simulated
            t["sim"] = t.pid.map(s) * 100
        t["role"] = t.role.map(C.short_role)
        t["win"] = t.chance_of_winning * 100
        if "comes_up" not in t.columns or t.comes_up.isna().all():  # a run on a pool without official sets
            t = t.drop(columns="comes_up", errors="ignore")
        if C.by_need(P[k]):
            t["beat"] = t.beaten_most_by_share * 100
            t["beaten_most_by"] = t.beaten_most_by.fillna("")
            t["range"] = [f"₹{a:.2f} to ₹{b:.2f}" for a, b in zip(t.price_paid_p25_cr, t.price_paid_p75_cr)]
            cols = {"player": "Player", "comes_up": "Comes up in", "win": "Our chance of winning him", "price_paid_mean_cr": "Likely price", "walk_away_cr": "Walk away at", "ceiling_cr": "With saved money, up to", "beaten_most_by": "Beaten most by", "beat": "How often", "adds_to_strength": "Adds",
                    "alt_1": "If lost, first", "alt_1_walk_away_cr": "Up to", "alt_2": "If lost, second", "alt_2_walk_away_cr": "Up to ", "break_even_cr": "Break-even price", "range": "Middle half of the prices",
                    "role": "Role", "overseas": "Overseas", "squad_role": "Starter or cover", "fills": "Gap he fills", "base_cr": "Base price", "expected_price_cr": "Average price if sold", "ipl_matches": "IPL matches",
                    "balls_in_data": "Balls in data", "registration_confirmed": "Registration confirmed"}
            C.show(t[[a for a in cols if a in t.columns]].rename(columns=cols), column_config={
                **C.rupees("Walk away at", "With saved money, up to", "Break-even price", "Up to", "Up to ", "Base price", "Average price if sold"), "Adds": st.column_config.NumberColumn(format="%.2f", help="Squad strength lost without him (Model)"),
                "Likely price": st.column_config.NumberColumn(format="₹%.2f", help="What we pay on average in the auctions where we win him"),
                "Our chance of winning him": st.column_config.NumberColumn(format="%.0f%%", help="Share of the simulated auctions in which we win him. Money saved on earlier players may be used for him."),
                "How often": st.column_config.NumberColumn(format="%.0f%%", help="Share of all simulated auctions in which that team takes him from us"),
                "Walk away at": st.column_config.NumberColumn(format="₹%.2f", help="His share of the purse. The walk-away prices of all targets fit the purse together." if "ceiling_cr" in t.columns else "The lowest limit that gives up almost nothing in expected squad strength. In this older run the limits were set one by one and do not fit the purse together."),
                **({"With saved money, up to": st.column_config.NumberColumn(format="₹%.2f", help="The most he is worth to us. Use it only with money already saved on other players, and keep the walk-away prices of the targets still to come.")} if "ceiling_cr" in t.columns else {}),
                "Break-even price": st.column_config.NumberColumn(format="₹%.2f", help="Above this price he is worth less to us than the best man left at that point, with the money saved.")})
            r = simsum[simsum.plan == k].iloc[0]
            if "ceiling_cr" in t.columns:
                spare = facts["purse_cr"] - t.walk_away_cr.sum()
                rest = "the whole purse" if spare < 0.1 else f"inside the purse of ₹{facts['purse_cr']:.2f} crore. The rest goes to the first target who needs more"
                st.info(f"The walk-away prices add up to ₹{t.walk_away_cr.sum():.2f} crore, {rest}. Money saved on one player moves to the next. The Auction day page works out the new limits after each sale.")
            else:
                st.warning("This run is older than the rule that the walk-away prices must fit the purse together. Run the squad again before you use these prices.")
            st.caption(f"In {int(r.runs):,} simulated auctions this plan gained {r.gain_mean:.2f} points on average, between {r.gain_p10:.2f} and {r.gain_p90:.2f} in the middle 80%, with {r.buys_mean:.1f} buys and ₹{r.spend_mean_cr:.2f} crore spent (Model).")
            continue
        cols = {"player": "Player", "comes_up": "Comes up in", "role": "Role", "overseas": "Overseas", "expected_price_cr": "Expected price", "q50_cr": "Median price", "walk_away_cr": "Walk away at", "win": "Chance of winning",
                "sim": "Chance in simulation", "adds_to_strength": "Adds", "squad_role": "Starter or cover", "fills": "Gap he fills", "alt_1": "If lost, first", "alt_1_price_cr": "His price", "alt_2": "If lost, second",
                "alt_2_price_cr": "His price ", "top_rival": "Team that gains most", "ipl_matches": "IPL matches", "balls_in_data": "Balls in data", "registration_confirmed": "Registration confirmed"}
        if k == "D":
            cols = {a: b for a, b in cols.items() if a not in ("walk_away_cr", "win", "sim", "fills")}
        C.show(t[[a for a in cols if a in t.columns]].rename(columns=cols), column_config={
            **C.rupees("Expected price", "Median price", "Walk away at", "His price", "His price "), "Adds": st.column_config.NumberColumn(format="%.2f", help="Squad strength lost without him (Model)"),
            **{x: st.column_config.NumberColumn(format="%.0f%%") for x in ("Chance of winning", "Chance in simulation")}})
        if simsum is not None and (simsum.plan == k).any():
            r = simsum[simsum.plan == k].iloc[0]
            st.caption(f"In {int(r.runs):,} simulated auctions this plan gained {r.gain_mean:.2f} points on average, between {r.gain_p10:.2f} and {r.gain_p90:.2f} in the middle 80%, with {r.buys_mean:.1f} buys and ₹{r.spend_mean_cr:.2f} crore spent (Model).")

if new:
    with st.expander("How Plan A was chosen, and whether the plan search and the simulator agree"):
        h, co = C.csv(run, "5_auction/out/rounds.csv"), C.csv(run, "5_auction/out/coherence.csv")
        st.markdown("The plan search proposes plans. The simulator plays them, and tells the search what we really pay and how often we win. They repeat until the plan stays the same.")
        C.show(h[["repeat", "players", "mean_gain", "standard_error", "mean_spend_cr"]].rename(columns={"repeat": "Round", "players": "Best plan so far", "mean_gain": "Average gain", "standard_error": "Simulation error", "mean_spend_cr": "Average spend"}),
               column_config={**C.rupees("Average spend"), "Average gain": st.column_config.NumberColumn(format="%.2f"), "Simulation error": st.column_config.NumberColumn(format="%.2f")})
        q = C.csv(run, "5_auction/out/plans_played.csv")
        if q is not None:
            st.markdown(f"**{len(q)} plans were played in full.** Where the gap to Plan A is within twice its error, the two plans are equally good and cricket judgment can decide.")
            C.show(q.assign(as_good_as_chosen=[("Plan A" if c else "Yes" if g else "") for c, g in zip(q.chosen, q.as_good_as_chosen)])[["players", "mean_gain", "gain_p10", "mean_spend_cr", "gap_to_chosen", "error_of_the_gap", "as_good_as_chosen"]].rename(columns={
                "players": "Plan", "mean_gain": "Average gain", "gain_p10": "Worst tenth", "mean_spend_cr": "Average spend", "gap_to_chosen": "Gap to Plan A", "error_of_the_gap": "Error of the gap", "as_good_as_chosen": "As good as Plan A"}),
                column_config={**C.rupees("Average spend"), **{c: st.column_config.NumberColumn(format="%.2f") for c in ("Average gain", "Worst tenth")}, **{c: st.column_config.NumberColumn(format="%.3f") for c in ("Gap to Plan A", "Error of the gap")}})
        C.show(co.assign(passed=co.passed.map({True: "PASS", False: "FAIL"})).rename(columns={"test": "Test that the two sides are one engine", "result": "Result", "passed": "Status"}))

st.subheader("Rank in each department, now and after each plan")
if new:
    st.caption("After each plan means if every target is won.")
which = st.segmented_control("Ratings", ["Current ratings", "Checkpoint ratings"], default="Current ratings") or "Current ratings"
R = C.csv(run, "4_plans/out/department_ranks.csv")
R = R[R.ratings == which]
opts = ["Now"] + [P[k]["title"] for k in keys]
L = R.melt(id_vars=["department"], value_vars=opts, var_name="option", value_name="rank")
n = facts["teams_ranked"]
st.altair_chart(C.rank_grid(L, "option", opts, n, 360))
st.caption(f"Rank of {n} squads; 1 is the best (Model).")

st.subheader("What if")
st.caption("Change something and run the quick plans again. The result is saved as a new run; the open run is not changed.")
pool = C.csv(run, "4_plans/out/pool_players.csv")
names = pool.sort_values("expected_price_cr", ascending=False).player.tolist()
w0 = inp.get("what_if") or {}
a, b = st.columns(2)
lock = a.multiselect("Must be in the plan", names, default=[x for x in w0.get("lock_in") or [] if x in names])
out = b.multiselect("Rule out", names + [x for x in w0.get("rule_out") or [] if x not in names], default=w0.get("rule_out") or [])
purse = a.number_input("Purse (₹ crore)", value=float(facts["purse_cr"]), min_value=0.0, step=0.05, format="%.2f")
who = b.multiselect("Change a player's price or walk-away", names, default=[x for x in {**(w0.get("price_override_cr") or {}), **(w0.get("walk_away_override_cr") or {})} if x in names])
pr, wk = {}, {}
for x in who:
    r = pool[pool.player == x].iloc[0]
    c1, c2 = st.columns(2)
    v = c1.number_input(f"{x}: expected price (₹ crore)", value=float((w0.get("price_override_cr") or {}).get(x, r.expected_price_cr)), min_value=float(r.base_cr), step=0.05, format="%.2f", key=f"pr_{x}")
    z = c2.number_input(f"{x}: walk-away price, 0 = leave it to the engine", value=float((w0.get("walk_away_override_cr") or {}).get(x, 0)), min_value=0.0, step=0.05, format="%.2f", key=f"wk_{x}")
    if abs(v - r.expected_price_cr) > 1e-9 or x in (w0.get("price_override_cr") or {}):
        pr[x] = v
    if z > 0:
        wk[x] = z
clash = set(lock) & set(out)
if clash:
    st.error(f"{C.join(sorted(clash))} cannot be both in the plan and ruled out.")
changed = bool(lock or out or pr or wk or abs(purse - facts["purse_cr"]) > 1e-9)
if st.button("Run quick plans with these changes", type="primary", disabled=not changed or bool(clash) or bool(st.session_state.get("watching"))):
    d = C.RUNS / "_what_if"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(run / "input", d)
    cfg = copy.deepcopy(inp)
    cfg["what_if"] = {"lock_in": lock, "rule_out": out, "price_override_cr": pr, "walk_away_override_cr": wk}
    note = [f"with {C.join(lock)}"] * bool(lock) + [f"without {C.join(out)}"] * bool(out) + ["changed prices"] * bool(pr or wk)
    if abs(purse - facts["purse_cr"]) > 1e-9:
        cfg["purse_left_cr"], cfg["salary_cap_cr"], cfg["salaries_committed_cr"] = purse, None, None
        note.append(f"purse ₹{purse:.2f} crore")
    C.write_inputs(d, C.load_folder(run / "input")[0], cfg)
    C.start_run(d, "quick", "What if: " + "; ".join(note))
    st.switch_page("views/run.py")
