"""Local app for squad mode: streamlit run app/app.py (or double-click start_app.bat). Works offline.

The app is only a front end. Every figure comes from the engine's own functions and the files of a run."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

st.set_page_config(page_title="Auction planner", page_icon=":material/sports_cricket:", layout="wide")
P = Path(__file__).resolve().parent / "views"  # not "pages": Streamlit would pick that folder up by itself and show the pages without the frame and the badge
nav = st.navigation([st.Page(P / f"{f}.py", title=t, icon=f":material/{i}:", default=f == "squad") for f, t, i in [
    ("squad", "Squad", "groups"), ("run", "Run", "play_circle"), ("diagnosis", "Squad diagnosis", "monitor_heart"), ("plans", "Plans", "fact_check"),
    ("explorer", "Player explorer", "person_search"), ("live", "Auction day", "gavel"), ("export", "Export", "download")]])
if nav.title != "Squad":
    st.session_state.reload_draft = True  # the Squad page starts again from the saved draft when the user comes back
C.top_bar()
nav.run()
