import altair as alt
import streamlit as st

import common as C

st.title("Squad diagnosis")
run = C.need_run("2_diagnosis/out/facts.json")
f = C.js(run, "2_diagnosis/out/facts.json")
teams, heat, dep, sq = (C.csv(run, f"2_diagnosis/out/{x}.csv") for x in ("team_scores", "department_heatmap", "departments", "squad_ratings"))
n = f["teams_ranked"]
for c, (a, b, h) in zip(st.columns(5), [("Squad strength", f'{f["score"]["v5"]:.2f}', "0 to 100, with an allowance for missed matches (Model)"),
                                        (f"Rank of {n}", C.nth(f["rank"]["v5"]), "Against the IPL 2027 squads as retained (Model)"), ("Players held", f["held"], None),
                                        ("Purse", f'₹{f["purse_cr"]:.2f} cr', None), ("Open slots", f["open_slots"], f'{f["overseas_slots"]} of them may be overseas')]):
    c.metric(a, b, help=h)
st.subheader("The squad in plain words")
for w in f["words"]:
    st.markdown("- " + w)
which = st.segmented_control("Ratings", ["Current ratings", "Checkpoint ratings"], default="Current ratings", help="Two versions of the department ratings. Read both where they disagree.") or "Current ratings"
left, right = st.columns([1, 2], gap="large")
t = teams[teams.ratings == which]
with left:
    st.subheader("Squad strength")
    ch = alt.Chart(t).encode(y=alt.Y("team:N", sort="-x", title=None), x=alt.X("expected:Q", title=None, axis=None, scale=alt.Scale(domain=[0, float(t.expected.max()) * 1.15])),
                             tooltip=[alt.Tooltip("team:N", title="Team"), alt.Tooltip("expected:Q", title="Score", format=".2f"), alt.Tooltip("rank:Q", title="Rank")])
    bars = ch.mark_bar(height=18).encode(color=alt.condition("datum.given", alt.value(C.PINK), alt.value("#C9D0DC")))
    st.altair_chart((bars + ch.mark_text(align="left", dx=4, color="#1B2540").encode(text=alt.Text("expected:Q", format=".2f"))).properties(height=31 * len(t)))
with right:
    st.subheader("Rank in the nine departments")
    h = heat[heat.ratings == which]
    st.altair_chart(C.rank_grid(h, "team", [f["label"]] + [x for x in t.sort_values("rank").team if x != f["label"]], n, 330))
    st.caption("1 is the best. Blue is strong, pink is weak. The given squad is the first column (Model).")
st.subheader("Departments, weakest first")
C.show(dep.assign(gap=-100 * dep.shortfall_to_average)[["name", "overs", "rank_v5", "rank_v42", "rating", "league_average", "league_best", "gap"]].rename(columns={
    "name": "Department", "overs": "Overs", "rank_v5": "Rank, current ratings", "rank_v42": "Rank, checkpoint ratings", "rating": "Squad's rating", "league_average": "Average team",
    "league_best": "Best team", "gap": "Against the average team"}),
    column_config={**{k: st.column_config.NumberColumn(format="%.2f") for k in ("Squad's rating", "Average team", "Best team")}, "Against the average team": st.column_config.NumberColumn(format="%+.0f%%")})
st.subheader("The players held")
st.caption("Ratings are runs a match above a replacement player in each job (Model). The pitch columns show who makes the best 12 on each pitch type.")
C.show(sq.drop(columns=["pid", "role_code", "rated"]).rename(columns={"player": "Player", "overseas": "Overseas", "role": "Role", "keeper": "Keeper", "salary_cr": "Salary (₹ crore)", "batting_hand": "Batting hand"}),
       height=min(760, 37 * (len(sq) + 1)))
