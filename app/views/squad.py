import json

import pandas as pd
import streamlit as st

import common as C
from squad_bench import PITCH
from squad_config import LISTS, OFFICIAL, ROOMS, TEAMS

st.title("Squad")
table, cfg = C.draft()
rev = st.session_state.rev

with st.expander("Start from a file or an earlier squad", expanded=not len(table)):
    a, b, c = st.columns(3)
    up = a.file_uploader("Squad file (CSV or Excel)", type=["csv", "xlsx"], help="Columns as in inputs/custom_squad/squad_input_template.csv")
    cf = a.file_uploader("Squad settings (JSON), optional", type=["json"])
    if a.button("Use these files", disabled=up is None):
        d = C.DRAFT / "upload"
        d.mkdir(parents=True, exist_ok=True)
        (d / up.name).write_bytes(up.getvalue())
        try:
            C.set_draft(C.Q.read_squad_file(d / up.name), json.loads(cf.getvalue().decode("utf-8-sig")) if cf else cfg)
            st.rerun()
        except (ValueError, KeyError) as e:
            st.error(f"The file could not be read: {e}")
    b.markdown("**Ready-made**")
    if b.button("Rajasthan Royals, official auction list"):
        C.set_draft(*C.load_folder(C.Q.RR_OFFICIAL))
        st.rerun()
    if b.button("Rajasthan Royals, Round 2 settings"):
        C.set_draft(*C.load_folder(C.Q.RR_DEFAULT))
        st.rerun()
    if b.button("Empty squad"):
        C.set_draft(pd.DataFrame(columns=C.COLS), C.template_cfg())
        st.rerun()
    runs = C.all_runs()
    if runs:
        lab = {str(d): C.run_label(d, s) for d, s in runs}
        pick = c.selectbox("Squad of an earlier run", list(lab), format_func=lab.get)
        if c.button("Load that squad"):
            C.set_draft(*C.load_folder(C.Path(pick) / "input"), files_from=C.Path(pick) / "input")
            st.rerun()

left, right = st.columns([2, 1], gap="large")
with left:
    st.subheader("Players")
    st.caption("Type or paste the names. Leave the player ID empty: the matcher finds it. Write 'none' as the ID of a player with no data.")
    edited = st.data_editor(table[C.COLS], key=f"players_{rev}", num_rows="dynamic", hide_index=True, width="stretch", height=min(760, 37 * (len(table) + 3)), column_config={
        "player_name": st.column_config.TextColumn("Player"), "player_id": st.column_config.TextColumn("Player ID"),
        "overseas": st.column_config.SelectboxColumn("Overseas", options=["No", "Yes"]),
        "role_as_given": st.column_config.SelectboxColumn("Role", options=sorted({"Batter", "Bowler", "All-rounder", "Wicketkeeper"} | {x for x in table.role_as_given if x})),
        "salary_cr": st.column_config.NumberColumn("Salary (₹ crore)", format="%.2f", min_value=0.0),
        "wicketkeeper": st.column_config.SelectboxColumn("Keeper", options=["No", "Yes"]), "notes": st.column_config.TextColumn("Notes")})
    cur = C.clean_table(edited)


def num(k, lab, whole, **kw):
    v = cfg.get(k)
    v = None if v is None or v == "" else (int(float(v)) if whole else float(v))
    return st.number_input(lab, value=v, step=1 if whole else 0.05, min_value=0 if whole else 0.0, key=f"{k}_{rev}", **({} if whole else {"format": "%.2f"}), **kw)


with right:
    st.subheader("Money, slots and room")
    new = dict(cfg)
    new["team_label"] = st.text_input("Squad name", cfg.get("team_label") or "", key=f"label_{rev}", help="Use a team code (CSK, MI and so on) only if this is that team's real squad.").strip() or None
    x, y = st.columns(2)
    with x:
        new["purse_left_cr"] = num("purse_left_cr", "Purse left (₹ crore)", False, help="Money left to spend, not the salary cap.")
        new["open_slots"] = num("open_slots", "Open slots", True, help="Empty: the squad maximum less the players held.")
        new["min_squad"] = num("min_squad", "Minimum squad", True)
        new["max_squad_overseas"] = num("max_squad_overseas", "Maximum overseas in squad", True)
    with y:
        new["salary_cap_cr"] = num("salary_cap_cr", "Salary cap, if given", False)
        new["overseas_slots_left"] = num("overseas_slots_left", "Overseas slots left", True, help="Empty: the overseas maximum less the overseas players held.")
        new["max_squad"] = num("max_squad", "Maximum squad", True)
        new["max_playing_overseas"] = num("max_playing_overseas", "Maximum overseas in XI", True)
    v0 = cfg.get("home_venue")
    v0 = v0.upper() if isinstance(v0, str) and v0.upper() in TEAMS else dict(zip(("flat", "pace", "slow", "high_scoring_spin"), PITCH)).get(v0, v0)
    ven = [None] + TEAMS + PITCH
    ven += [] if v0 in ven else [v0]
    new["home_venue"] = st.selectbox("Home venue or home pitch", ven, index=ven.index(v0), key=f"home_{rev}",
                                     format_func=lambda z: "Not stated: league-average fixture mix" if z is None else f"{z} home ground" if z in TEAMS else z)
    rooms = [ROOMS[0]] + [f"replace_team:{t}" for t in TEAMS] + [ROOMS[1]]
    r0 = cfg.get("rival_room") or ROOMS[0]
    new["rival_room"] = st.selectbox("Rival room", rooms, index=rooms.index(r0) if r0 in rooms else 0, key=f"room_{rev}",
                                     format_func=lambda z: {ROOMS[0]: "Nine real IPL 2027 rivals", ROOMS[1]: "Market prices only, no named rivals"}.get(z, f"This squad replaces {z.split(':')[-1]}"))
    l0 = cfg.get("auction_list") or OFFICIAL
    new["auction_list"] = st.selectbox("Auction list", list(LISTS), index=list(LISTS).index(l0) if l0 in LISTS else 0, key=f"list_{rev}", format_func=LISTS.get,
                                       help="The official list has 282 players with their reserve prices and the order of the sets. Use the Round 2 pool only to repeat Round 2 figures.")
    if isinstance(cfg.get("need_rule"), dict):
        if st.checkbox("Build the rule for weak departments from this squad", key=f"need_{rev}", help="This squad file has a fixed rule (Rajasthan Royals' Round 2 rule). Tick to build the rule from the squad's own gaps."):
            new["need_rule"] = "auto"
    with st.expander("If the brief gives player scores or its own auction pool"):
        for key, lab in (("organiser_scores_file", "Organisers' player scores"), ("auction_pool_file", "Organisers' auction pool")):
            f = st.file_uploader(lab + " (CSV or Excel)", type=["csv", "xlsx"], key=f"up_{key}_{rev}")
            if f is not None:
                C.DRAFT.mkdir(parents=True, exist_ok=True)
                (C.DRAFT / f.name).write_bytes(f.getvalue())
                new[key] = f.name
            elif cfg.get(key):
                q1, q2 = st.columns([3, 1])
                q1.caption(f"In use: {cfg[key]}")
                if q2.button("Remove", key=f"rm_{key}"):
                    C.set_draft(cur, {**new, key: None})
                    st.rerun()
        if new.get("organiser_scores_file"):
            new["organiser_weight"] = st.slider("Weight of their scores in our value", 0.0, 1.0, float(cfg.get("organiser_weight") or 0), 0.05, key=f"w_{rev}",
                                                help="At 0 the scores are only compared. Our own ratings are never replaced unless you raise this.")
        if new.get("auction_pool_file"):
            new["auction_pool_mode"] = st.radio("Their pool", ["replace", "add"], index=["replace", "add"].index(cfg.get("auction_pool_mode") or "replace"), key=f"pm_{rev}", horizontal=True,
                                                format_func={"replace": "is the whole auction pool", "add": "adds to the IPL 2027 list"}.get)
C.write_inputs(C.DRAFT, cur, new)

st.divider()
st.subheader("Check")
given = cur[cur.player_name.str.strip() != ""]
if not len(given):
    st.info("Add the players first.")
    st.stop()
s = C.build_squad(cur, new)
for c, (lab, val) in zip(st.columns(6), [("Players held", s.held), ("Overseas held", s.overseas_held), ("Purse", f"₹{s.purse:.2f} cr"), ("Open slots", s.slots), ("Overseas slots", s.os_slots), ("Compulsory buys", s.min_buys)]):
    c.metric(lab, val)
for p in s.problems:
    st.error(p, icon=":material/block:")
if not s.problems:
    st.success("The squad is ready to run.", icon=":material/check_circle:")
for w in [w for w in s.warnings if "open slots" in w or "keeper" in w]:
    st.warning(w)
for n in s.notes:
    st.caption(n)

doubt = s.players[s.players.status.isin(["unresolved", "check"])]
if len(doubt):
    st.subheader("Names to settle")
    st.caption("An unresolved name must be settled before a run. A name to check is used as shown unless you change it.")
    for r in doubt.itertuples():
        cands = list(r.candidates or [])
        if not pd.isna(r.pid) and int(r.pid) not in [c["player_id"] for c in cands]:
            cands.insert(0, C.index().describe(int(r.pid)))
        text = {c["player_id"]: f'{c["name"]} (ID {c["player_id"]}): {c["role"]}, age {c["age"] if c["age"] else "not known"}, {c["teams"] or "no team listed"}, {c["matches"]} matches'
                + (f'. Does not fit: {c["why_not"]}' if c.get("why_not") else "") for c in cands}
        keep = "Choose the player" if r.status == "unresolved" else f"Use as matched: {r.pack_name}"
        a, b = st.columns([1, 3])
        a.markdown(f"**{r.player_name}**  \n:{'red[Unresolved]' if r.status == 'unresolved' else 'orange[Check]'}")
        pick = b.selectbox(r.note, ["keep", *text, "none"], key=f"res_{rev}_{r.Index}",
                           format_func=lambda o, t=text, k=keep: k if o == "keep" else "He has no data: score him at replacement level (Assumption)" if o == "none" else t[o])
        if pick != "keep":
            cur.loc[given.index[r.Index], "player_id"] = str(pick)
            C.set_draft(cur, new)
            st.rerun()

st.subheader("Matched players")
v = s.players.assign(status=s.players.status.map({"matched": "Matched", "check": "Check", "unresolved": "Unresolved", "no_data": "No data (replacement level)"}))
C.show(v[["player_name", "status", "pack_name", "pid", "role", "overseas", "age", "teams", "note"]].rename(columns={
    "player_name": "Name given", "status": "Match", "pack_name": "Player in the data", "pid": "Player ID", "role": "Role", "overseas": "Overseas", "age": "Age", "teams": "Teams", "note": "How"}))
if not s.problems:
    st.page_link("views/run.py", label="Go to Run", icon=":material/arrow_forward:")
