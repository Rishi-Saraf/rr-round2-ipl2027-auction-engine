import json
import shutil

import streamlit as st

import common as C

st.title("Export")
run = C.need_run()
s = C.status_of(run)
book = next(iter((run / "6_report/out").glob("*.xlsx")), None)
deck = next(iter((run / "7_deck/out").glob("*.pptx")), None)
pdf = next(iter((run / "7_deck/out").glob("*.pdf")), None)
st.markdown("The workbook, the deck and the validation report of the open run. Every figure in them is read from the files of that run.")
if not book or not deck:
    st.info("This run has the plans but no workbook or deck yet.")
    sim = st.checkbox("Include the 2,000 simulated auctions", value=True, help="The chances of winning on the slides then come from the simulation. It adds about a quarter of a minute.")
    if st.button("Build the workbook, the deck and the report", type="primary", disabled=bool(st.session_state.get("watching"))):
        d = C.RUNS / "_export"
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(run / "input", d)
        C.start_run(d, "full" if sim else "export", (s.get("note") or ""))
        st.switch_page("views/run.py")
MIME = {".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation", ".pdf": "application/pdf", ".md": "text/markdown"}
items = [("Workbook (Excel)", book), ("Deck (PowerPoint)", deck), ("Deck (PDF)", pdf), ("Validation report", run / "6_report/out/VALIDATION.md"), ("One-page answer", run / "6_report/out/ANSWER.md")]
for c, (t, f) in zip(st.columns(len(items)), items):
    if f and f.exists():
        c.download_button(t, f.read_bytes(), file_name=f.name if f.suffix != ".md" else f"{s['label']} {f.stem.lower()}.md", mime=MIME[f.suffix], width="stretch", icon=":material/download:")
    else:
        c.button(t, disabled=True, width="stretch", help="Not built in this run")
st.caption(f"The files are also in {run}")
photos = C.ROOT / "deck" / "photos"
with st.expander("Player photos for the deck"):
    st.markdown(f"Put each photo in `{photos}` as the player's name, for example `Matheesha Pathirana.jpg`, and build the deck again. A player without a photo gets an empty frame.")
    ups = st.file_uploader("Or add photos here", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    for u in ups or []:
        (photos / u.name).write_bytes(u.getvalue())
    if deck and st.button("Build the deck again with the photos"):
        from build_deck import build
        with st.spinner("Building the deck ..."):
            r = build(run, log=lambda m: None)
        st.success(f"{r['slides']} slides written. " + "; ".join(x["check"] for x in r["checks"] if not x["ok"]))
        st.rerun()

st.divider()
t1, t2 = st.tabs(["One-page answer", "Validation report"])
t1.markdown((run / "6_report/out/ANSWER.md").read_text(encoding="utf8"))
v = C.csv(run, "6_report/out/validation.csv")
with t2:
    only = st.segmented_control("Show", ["All", "PASS", "WARN", "FAIL"], default="All") or "All"
    x = v if only == "All" else v[v.status == only]
    C.show(x.assign(standing_limit=x.standing_limit.map({True: "Standing limit of the method", False: "This run"})).rename(columns={"area": "Area", "check": "Check", "result": "Result", "status": "Status", "standing_limit": "Kind"}), height=560)
