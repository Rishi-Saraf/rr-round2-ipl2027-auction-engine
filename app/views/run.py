from pathlib import Path

import pandas as pd
import streamlit as st

import common as C

ICON = {"waiting": "⚪ Waiting", "running": "🔵 Running", "done": "🟢 Done", "failed": "🔴 Stopped", "not in this run": "Not in this run"}


def steps(x):
    C.show(pd.DataFrame([{"Step": q["name"], "Status": ICON[q["state"]], "Seconds": "" if q["seconds"] is None else f"{q['seconds']:.1f}"} for q in x["steps"]]))


def log(d):
    f = Path(d) / "run.log"
    st.code(f.read_text(encoding="utf8") if f.exists() else "No log yet.", language=None)


st.title("Run")
table, cfg = C.load_folder(C.DRAFT) if (C.DRAFT / "squad_config.json").exists() else C.draft()
if not (table.player_name.str.strip() != "").any():
    st.info("Enter a squad on the Squad page first.")
else:
    s = C.build_squad(table, cfg)
    st.markdown(f"**{s.label}**: {s.held} players held, ₹{s.purse:.2f} crore, {s.slots} open slots, at most {s.os_slots} overseas.")
    for p in s.problems:
        st.error(p)
    stop = bool(s.problems) or bool(st.session_state.get("watching"))
    names = C.MK.ENGINE_NAMES
    no_rivals = s.room != "rivals"
    now = C.MK.ROUND_2 if no_rivals else (cfg.get("auction_engine") or C.MK.ROUND_2)
    pick = st.radio("How the auction is simulated", list(names), index=list(names).index(now), format_func=names.get, disabled=no_rivals or bool(st.session_state.get("watching")), horizontal=True,
                    help="With the first, the plan is chosen on simulated auctions in which nine rivals bid with their real squads and purses. The second is the method of the Round 2 entry.")
    if no_rivals:
        st.caption("This squad is set to market prices only, so there are no named rivals to simulate.")
    elif pick != now:
        C.write_inputs(C.DRAFT, table, {**cfg, "auction_engine": pick})
        st.session_state.reload_draft = True
        st.rerun()
    a, b, _ = st.columns([1, 1, 2])
    if a.button("Quick plans", type="primary", width="stretch", disabled=stop, help="The plans and all their checks. Usually under a minute; a little longer when each team bids by its own need."):
        C.start_run(C.DRAFT, "quick")
        st.rerun()
    if b.button("Full run", width="stretch", disabled=stop, help="With 2,000 simulated auctions, the workbook and the deck."):
        C.start_run(C.DRAFT, "full")
        st.rerun()


@st.fragment(run_every=1)
def watch():
    d = st.session_state.get("watching")
    if not d:
        return
    x = C.status_of(d)
    if x is None:
        st.info("Starting ...")
        return
    st.subheader("Running" if x["state"] == "running" else "Finishing")
    steps(x)
    with st.expander("Log"):
        log(d)
    if x["state"] != "running":
        st.session_state.watching, st.session_state.last_watched = None, d
        if x["state"] == "done":
            st.session_state.open_run = d
        st.rerun()


if st.session_state.get("watching"):
    watch()
elif st.session_state.get("last_watched"):
    d = st.session_state.last_watched
    x = C.status_of(d)
    if x["state"] == "done":
        st.success(f"Finished in {x['seconds']:.0f} seconds. The run is open.")
        st.page_link("views/plans.py", label="See the plans", icon=":material/arrow_forward:")
    else:
        st.error("The run stopped. " + ("The squad needs a change:" if x["state"] == "stopped" else "The log has the details:"))
        for p in x["problems"]:
            st.markdown("- " + p)
    with st.expander("Steps and times of the last run", expanded=True):
        steps(x)
    with st.expander("Log"):
        log(d)

st.divider()
st.subheader("Saved runs")
runs = [(d, x) for d, x in C.all_runs() if x["state"] == "done"]
if not runs:
    st.caption("No finished run yet.")
    st.stop()
rows = []
for d, x in runs:
    o = C.csv(d, "4_plans/out/plans_overview.csv")
    a = o[o.plan == "A"].iloc[0]
    rows.append({"Squad": x["label"], "When": C.when(x["started"]), "Kind": C.KIND[x["mode"]], "Note": x.get("note") or "", "Checks": (x.get("badge") or {}).get("status"),
                 "Plan A": a.players, "How": "Each team by its own need" if C.by_need(x) else "Market prices", "Spend (₹ crore)": a.expected_spend_cr if C.by_need(x) else a.cost_cr,
                 "Gain": a.expected_gain if C.by_need(x) else a.gain, "Seconds": x.get("seconds")})
C.show(pd.DataFrame(rows), column_config={**C.rupees("Spend (₹ crore)"), "Gain": st.column_config.NumberColumn(format="%.2f"), "Seconds": st.column_config.NumberColumn(format="%.0f")})
st.caption("Where each team bids by its own need, the spend and the gain are averages over the simulated auctions. With market prices they are the plan's cost at expected prices and its gain if every target is won.")
st.markdown("**Compare two runs**")
lab = {str(d): C.run_label(d, x) for d, x in runs}
for i, c in enumerate(st.columns(2)):
    with c:
        r = st.selectbox(("First run", "Second run")[i], list(lab), index=min(i, len(lab) - 1), format_func=lab.get, key=f"cmp{i}")
        for z in C.csv(r, "4_plans/out/plans_overview.csv").itertuples():
            if pd.notna(getattr(z, "expected_gain", None)):
                st.markdown(f"**{z.title}**: gain {z.expected_gain:.2f} and ₹{z.expected_spend_cr:.2f} crore on average over the simulated auctions, 1st after the auction in {z.first_after_auction:.0%}")
            else:
                st.markdown(f"**{z.title}**: ₹{z.cost_cr:.2f} crore, gain {z.gain:.2f}, {C.move(z.rank_before, z.rank_after)}")
            st.caption(z.players)
