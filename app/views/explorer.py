import altair as alt
import pandas as pd
import streamlit as st

import common as C
from squad_bench import DEPTS, DEPT_NAME

st.title("Player explorer")
run = C.need_run("4_plans/out/pool_players.csv")
D = C.csv(run, "4_plans/out/pool_players.csv")
n = len(D)
D = D.sort_values("gain_alone", ascending=False)
lab = {int(r.pid): f"{r.player} ({r.country if isinstance(r.country, str) else 'country not known'}, {C.short_role(r.role)})" for r in D.itertuples()}
pick = st.selectbox(f"Search the {n} available players", list(lab), format_func=lab.get)
p = D[D.pid == pick].iloc[0]
inplan = [C.js(run, f"4_plans/out/plan_{k}.json")["title"] for k in "ABCD" if (run / f"4_plans/out/plan_{k}.json").exists() and pick in C.js(run, f"4_plans/out/plan_{k}.json")["pids"]]


def rs(x):
    return "not known" if pd.isna(x) else f"₹{x:.2f} cr"


st.subheader(p.player)
bits = [p.country if isinstance(p.country, str) else "", f"age {int(p.age)} on auction day" if pd.notna(p.age) else "", p.batting_hand if isinstance(p.batting_hand, str) else "",
        p.bowling_style if isinstance(p.bowling_style, str) else "", "overseas" if p.overseas else "", f"{int(p.ipl_matches)} IPL matches since 2022"]
st.markdown(", ".join(b for b in bits if b) + f"  \n**Role:** {p.role} (Model)" + (f"  \n**In:** {C.join(inplan)}" if inplan else ""))
if not p.registration_confirmed:
    st.warning("His registration for IPL 2027 is not confirmed. Check the official list.")
for c, (a, b, h) in zip(st.columns(5), [("Expected price", rs(p.expected_price_cr), "Mean price if he is sold (Model)"), ("Likely range", (f"₹{p.q25_cr:.2f} to {p.q75_cr:.2f}" if pd.notna(p.q25_cr) else "not known"), "₹ crore: the middle half of the price range (Model)"),
                                        ("Chance of a sale", f"{p.chance_of_a_sale:.0%}", "Model"), ("Adds to this squad alone", f"{p.gain_alone:.2f}", "Squad strength if he were the only buy (Model)"), ("Last contract", rs(p.last_contract_cr), "Data")]):
    c.metric(a, b, help=h)
left, right = st.columns(2, gap="large")
with left:
    st.subheader("His numbers, 2022 to 2026")
    if pd.notna(p.runs) and p.balls_faced > 0:
        st.markdown(f"**Batting:** {int(p.runs):,} runs in {int(p.bat_innings)} innings, strike rate {p.strike_rate:.1f}, {p.runs_above_expected_per_100:+.1f} runs above expected per 100 balls ({int(p.balls_faced):,} balls)")
    if pd.notna(p.wickets) and p.balls_bowled > 0:
        st.markdown(f"**Bowling:** {int(p.wickets)} wickets in {int(p.bowl_innings)} innings, {p.economy:.2f} runs an over, {p.wickets_per_four_overs:.2f} wickets per four overs ({int(p.balls_bowled):,} balls)")
    if pd.notna(p.keeps_share) and p.keeps_share >= 0.05:
        st.markdown(f"**Keeping:** he kept in {p.keeps_share:.0%} of his innings")
    st.caption("Data. Below 120 balls a rate is only indicative.")
    st.subheader("Teams that want him most")
    st.markdown(p.rivals if isinstance(p.rivals, str) else "No rival gains more than 0.1 points from him.")
    st.caption("The rise in each team's own squad strength if it bought him (Model).")
    st.subheader("His nearest look-alikes")
    st.markdown("\n".join(f"- {x}" for x in p.look_alikes.split("; ")) if isinstance(p.look_alikes, str) else "None among the available players.")
with right:
    st.subheader("Department ratings")
    R = pd.DataFrame([{"Department": DEPT_NAME[d], "Rating": p[f"rating_{d}"], "Rank": int(p[f"rank_{d}"]), "text": f"{p[f'rating_{d}']:.2f}  ({C.nth(p[f'rank_{d}'])})" if p[f"rating_{d}"] > 0 else "0.00"} for d in DEPTS])
    b = alt.Chart(R).encode(y=alt.Y("Department:N", sort=None, title=None, axis=alt.Axis(labelLimit=240)), x=alt.X("Rating:Q", title=None, axis=None, scale=alt.Scale(domain=[0, max(1.0, float(R.Rating.max()) * 1.35)])), tooltip=["Department", "Rating", "Rank"])
    st.altair_chart((b.mark_bar(height=18, color=C.PINK) + b.mark_text(align="left", dx=4, color="#1B2540").encode(text="text:N")).properties(height=300))
    st.caption(f"Runs a match above a replacement player in each job, with his rank among the {n} available players (Model).")
    st.markdown(f"**Value for this squad:** {p.value:.2f} (fit {p.fit:.2f}, quality {p.quality:.2f}, market {p.market:.2f}; each from 0 to 1) (Model)")

st.divider()
st.subheader("All available players")
a, b, c = st.columns(3)
job = a.selectbox("Best at", ["Any job"] + [DEPT_NAME[d] for d in DEPTS])
top = b.slider("Expected price up to (₹ crore)", 0.0, float(D.expected_price_cr.max()), float(D.expected_price_cr.max()), 0.5)
os_ = c.segmented_control("Players", ["All", "Indian", "Overseas"], default="All") or "All"
X = D[D.expected_price_cr <= top + 1e-9]
X = X if os_ == "All" else X[X.overseas == (os_ == "Overseas")]
cols = {"player": "Player", "role": "Role", "overseas": "Overseas", "age": "Age", "expected_price_cr": "Expected price", "q50_cr": "Median price", "chance_of_a_sale": "Chance of a sale", "gain_alone": "Adds alone", "value": "Value (0 to 1)"}
if job != "Any job":
    d = next(k for k, v in DEPT_NAME.items() if v == job)
    X = X[X[f"rating_{d}"] > 0].sort_values(f"rating_{d}", ascending=False)
    cols = {**cols, f"rating_{d}": job, f"rank_{d}": "Rank in the pool"}
C.show(X.assign(role=X.role.map(C.short_role), chance_of_a_sale=X.chance_of_a_sale * 100)[list(cols)].rename(columns=cols), height=460,
       column_config={**C.rupees("Expected price", "Median price"), "Chance of a sale": st.column_config.NumberColumn(format="%.0f%%"), **{k: st.column_config.NumberColumn(format="%.2f") for k in ("Adds alone", "Value (0 to 1)", job)}})
