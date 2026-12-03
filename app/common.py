"""Shared by every page: engine access, the draft squad, the open run, the badge and the look of the app."""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
os.environ["RR_ROOT"] = str(ROOT)
for p in (ROOT, ROOT / "lib", ROOT / "s5_prices" / "code", ROOT / "deck"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import market as MK  # noqa: E402
import run_squad_mode as M  # noqa: E402
import squad_config as Q  # noqa: E402
import squad_pool as SP  # noqa: E402
from squad_bench import World  # noqa: E402
from squad_report import TITLE, cr, join, nth, short_role  # noqa: E402,F401

RUNS = Path(os.environ.get("SQUAD_RUNS") or ROOT / "runs")
DRAFT = RUNS / "_draft"
COLS = ["player_name", "player_id", "overseas", "role_as_given", "salary_cr", "wicketkeeper", "notes"]
NAVY, PINK, BLUE, GREY = "#0A1F44", "#E5157A", "#1E439B", "#8D97AB"
CSS = """<style>
.block-container{padding-top:3.2rem;max-width:1320px}
[data-testid=stElementContainer]:has(.bar),.element-container:has(.bar){position:sticky;top:0;background:#fff;z-index:90;padding-top:1rem}
h1{font-size:2rem!important;font-weight:400!important;color:#0A1F44!important}h3{font-size:1.3rem!important;font-weight:400!important;color:#0A1F44!important}
.bar{display:flex;align-items:center;gap:14px;border-bottom:1px solid #E3E6EC;padding:2px 0 10px;margin-bottom:14px}
.bar .t{font-family:Georgia,serif;font-size:1.15rem;color:#0A1F44}.bar .s{color:#6D737C;font-size:.88rem}
.badge{display:inline-block;padding:3px 12px;border-radius:4px;font-weight:700;font-size:.82rem;color:#fff;letter-spacing:.04em}
.PASS{background:#2E7D4F}.WARN{background:#B26A00}.FAIL{background:#B3261E}.NONE{background:#8D97AB}
[data-testid=stMetricValue]{font-family:Georgia,serif;color:#0A1F44;font-size:1.9rem}
[data-testid=stMetricLabel]{color:#6D737C}
</style>"""


# ---------------------------------------------------------------- engine
@st.cache_resource(show_spinner="Loading the player names ...")
def index():
    return M.NameIndex(ROOT)


@st.cache_resource(show_spinner="Loading ratings and prices ...", max_entries=3)
def world_for(run):
    w = World(ROOT)
    return SP.world_of_run(w, run) if run else w


# ---------------------------------------------------------------- the draft squad (kept on disk, so a refresh loses nothing)
def template_cfg():
    return json.load(open(ROOT / "inputs/custom_squad/squad_config_template.json", encoding="utf8"))


def clean_table(df):
    df = df.copy()
    for c in COLS:
        if c not in df.columns:
            df[c] = None
    df = df[COLS + [c for c in ("age", "teams") if c in df.columns]]
    txt = lambda v: pd.Series(v, index=df.index, dtype="str")  # an empty column must still be text, or the editor refuses it  # noqa: E731
    df["player_id"] = txt([("" if pd.isna(x) else re.sub(r"\.0$", "", str(x).strip())) for x in df.player_id])
    for c in ("player_name", "role_as_given", "notes"):
        df[c] = txt([("" if pd.isna(x) else str(x)) for x in df[c]])
    for c in ("overseas", "wicketkeeper"):
        df[c] = txt([None if pd.isna(x) else {True: "Yes", False: "No"}.get(Q.yes(x)) for x in df[c]])
    df["salary_cr"] = pd.to_numeric(df.salary_cr, errors="coerce")
    return df.reset_index(drop=True)


def load_folder(folder):
    folder = Path(folder)
    f = next((folder / n for n in ("squad.csv", "squad.xlsx") if (folder / n).exists()), None)
    df = Q.read_squad_file(f) if f else pd.DataFrame(columns=COLS)
    cfg = json.load(open(folder / "squad_config.json", encoding="utf-8-sig")) if (folder / "squad_config.json").exists() else template_cfg()
    return clean_table(df), cfg


def draft(fresh=False):
    """The squad being edited. The table and settings stay fixed while a page is open; edits are written to disk at once."""
    if fresh or "table" not in st.session_state or st.session_state.pop("reload_draft", False):
        st.session_state.table, st.session_state.cfg = load_folder(DRAFT) if (DRAFT / "squad_config.json").exists() else (clean_table(pd.DataFrame(columns=COLS)), template_cfg())
        st.session_state.rev = st.session_state.get("rev", 0) + 1
    return st.session_state.table, st.session_state.cfg


def set_draft(table, cfg, files_from=None):
    """Replace the draft; optional input files (scores, pool) come along from the folder they were in."""
    cfg = {k: v for k, v in copy.deepcopy(cfg).items() if k not in ("what_if", "lots", "run_note")}
    if files_from and Path(files_from) != DRAFT:
        DRAFT.mkdir(parents=True, exist_ok=True)
        for k in ("organiser_scores_file", "auction_pool_file"):
            if cfg.get(k) and (Path(files_from) / cfg[k]).exists():
                (DRAFT / cfg[k]).write_bytes((Path(files_from) / cfg[k]).read_bytes())
    write_inputs(DRAFT, clean_table(table), cfg)
    draft(fresh=True)


def write_inputs(folder, table, cfg):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    table[table.player_name.astype(str).str.strip() != ""].to_csv(folder / "squad.csv", index=False)
    json.dump(cfg, open(folder / "squad_config.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)


def build_squad(table, cfg, folder=DRAFT):
    return Q.build(table[table.player_name.astype(str).str.strip() != ""].reset_index(drop=True), cfg, index(), folder)


# ---------------------------------------------------------------- runs
def status_of(run):
    for _ in range(5):
        try:
            return json.load(open(Path(run) / "status.json", encoding="utf8"))
        except (json.JSONDecodeError, PermissionError):
            continue
        except FileNotFoundError:
            return None
    return None


def all_runs():
    out = []
    for d in sorted([x for x in RUNS.glob("20*") if x.is_dir()], reverse=True) if RUNS.exists() else []:
        s = status_of(d)
        if s:
            out.append((d, s))
    return out


def when(stamp):
    return dt.datetime.strptime(stamp, "%Y-%m-%d_%H%M%S").strftime("%d.%m.%Y, %H:%M:%S")


def by_need(x):
    """Was this run (status, plan summary or settings) made with the engine in which every team bids by its own need and purse?"""
    return bool(x) and (x.get("engine") or x.get("auction_engine")) == MK.BY_NEED


KIND = {"quick": "Quick plans", "full": "Full run", "export": "Plans, workbook and deck"}


def run_label(d, s):
    b = (s.get("badge") or {}).get("status") or s["state"]
    return f"{s['label']}: {when(s['started'])}, {KIND[s['mode']].lower()}, {b}" + (f" ({s['note']})" if s.get("note") else "")


def current():
    """The open run: the one chosen by the user, else the latest finished run."""
    r = st.session_state.get("open_run")
    if r and (Path(r) / "status.json").exists():
        return Path(r)
    for d, s in all_runs():
        if s["state"] == "done":
            st.session_state.open_run = str(d)
            return d
    return None


def start_run(folder, mode, note=""):
    """Start the engine in its own process. The Run page reads its status file."""
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    cfg = json.load(open(Path(folder) / "squad_config.json", encoding="utf8"))
    if note:
        cfg["run_note"] = note
        json.dump(cfg, open(Path(folder) / "squad_config.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
    name = re.sub(r"[^A-Za-z0-9]+", "-", str(cfg.get("team_label") or "squad")).strip("-")[:40]
    d = RUNS / f"{stamp}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    flag = {"quick": ["--quick"], "export": ["--export"], "full": []}[mode]
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    with open(d / "console.log", "w", encoding="utf8") as log:
        subprocess.Popen([sys.executable, "-X", "utf8", str(ROOT / "run_squad_mode.py"), str(folder), *flag, "--run-dir", str(d)],
                         cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, **kw)
    st.session_state.watching = str(d)
    return d


def csv(run, f):
    p = Path(run) / f
    return _csv(str(p), p.stat().st_mtime) if p.exists() else None


@st.cache_data(max_entries=200)
def _csv(p, _t):
    return pd.read_csv(p)


def js(run, f):
    p = Path(run) / f
    return json.load(open(p, encoding="utf8")) if p.exists() else None


def need_run(step="4_plans/out/plans_overview.csv"):
    """The open run, or a plain message if there is none yet."""
    r = current()
    if r is None or not (r / step).exists():
        st.info("No finished run is open. Enter a squad on the Squad page, then press Quick plans on the Run page.")
        st.stop()
    return r


# ---------------------------------------------------------------- look
def badge_html(b):
    if not b:
        return '<span class="badge NONE">NO RUN</span>'
    return f'<span class="badge {b["status"]}">{b["status"]}</span><span class="s">{b["pass"]} checks passed, {b["warn"]} to read, {b["fail"]} failed</span>'


def top_bar():
    st.markdown(CSS, unsafe_allow_html=True)
    r = current()
    s = status_of(r) if r else None
    sub = f"{when(s['started'])}, {KIND[s['mode']].lower()}" + (", each team bids by its own need" if by_need(s) else "") + (f". {s['note']}" if s.get("note") else "") if s else "no run is open"
    st.markdown(f'<div class="bar">{badge_html(s.get("badge") if s else None)}<span class="t">{s["label"] if s else "Auction planner"}</span><span class="s">{sub}</span></div>', unsafe_allow_html=True)
    runs = [(d, x) for d, x in all_runs() if x["state"] == "done"]
    if runs:
        lab = {str(d): run_label(d, x) for d, x in runs}
        opts = list(lab)
        cur = str(r) if r else opts[0]
        with st.sidebar:
            pick = st.selectbox("Open run", opts, index=opts.index(cur) if cur in opts else 0, format_func=lab.get, help="Every run is saved in its own dated folder.")
        if pick != cur:
            st.session_state.open_run = pick
            st.rerun()


def move(a, b):
    """'4th to 1st', or 'stays 1st'."""
    return f"{nth(a)} to {nth(b)}" if int(a) != int(b) else f"stays {nth(a)}"


def rank_grid(df, x, xsort, n, height):
    """Heatmap of ranks: blue is strong, pink is weak, with the rank written in every cell."""
    import altair as alt
    b = alt.Chart(df).encode(x=alt.X(f"{x}:N", sort=xsort, title=None, axis=alt.Axis(orient="top", labelAngle=0, labelOverlap=False, labelLimit=260)),
                             y=alt.Y("department:N", sort=df.drop_duplicates("department").department.tolist(), title=None, axis=alt.Axis(labelLimit=260)),
                             tooltip=[alt.Tooltip("department:N", title="Department"), alt.Tooltip(f"{x}:N", title="Squad or option"), alt.Tooltip("rank:Q", title="Rank")])
    col = alt.Color("rank:Q", scale=alt.Scale(domain=[1, (n + 1) / 2, n], range=[BLUE, "#F1F3F7", PINK], interpolate="rgb"), legend=None)
    ink = alt.condition(f"datum.rank <= 2 || datum.rank >= {n - 1}", alt.value("white"), alt.value("#1B2540"))
    return (b.mark_rect(stroke="white", strokeWidth=2).encode(color=col) + b.mark_text(fontWeight="bold").encode(text="rank:Q", color=ink)).properties(height=height)


def rupees(*cols):
    return {c: st.column_config.NumberColumn(c, format="₹%.2f") for c in cols}


def show(df, **k):
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].where(df[c].notna(), "")  # an empty cell, not the word None
    st.dataframe(df, hide_index=True, width="stretch", **k)
