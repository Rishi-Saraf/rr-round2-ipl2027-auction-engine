"""Read a given squad (squad.csv and squad_config.json), match its players and apply the squad and purse rules.

Nothing is guessed: a missing figure is worked out only where the rules fix it (for example purse = cap less salaries), and every
such step is listed in `Squad.notes`. A rule that fails is listed in `Squad.problems`; a run does not start while there is one."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import pandas as pd

import market as MK
from name_match import KEEPER_SHARE, NameIndex, given_role, yes

ROOT = Path(os.environ.get("RR_ROOT") or Path(__file__).resolve().parents[1])
RR_DEFAULT = ROOT / "inputs" / "custom_squad" / "rr_default"    # Round 2 settings: Round 2 pool and method
RR_OFFICIAL = ROOT / "inputs" / "custom_squad" / "rr_official"  # the same squad on the official list, with the joined engine
TEAMS = ["CSK", "MI", "RR", "PBKS", "RCB", "DC", "KKR", "SRH", "GT", "LSG"]
ROOMS = ("nine_real_ipl_2027_rivals", "price_model_only")
OFFICIAL, ROUND_2_POOL = "official_2027", "round_2_pool"
LISTS = {OFFICIAL: "Official IPL 2027 auction list (3 December 2026)", ROUND_2_POOL: "Provisional pool used in Round 2"}
LIST_FOLDER = {OFFICIAL: "s11_official_list/out"}
LIST_FILES = ("pool_2027.csv", "price_2027.csv", "price_2027_pmf.csv", "neighbours.csv")
NUM = ["purse_left_cr", "salary_cap_cr", "salaries_committed_cr", "open_slots", "overseas_slots_left", "min_squad", "max_squad",
       "max_squad_overseas", "max_playing_overseas"]
DEFAULTS = {"min_squad": MK.MIN_SQUAD, "max_squad": MK.MAX_SQUAD, "max_squad_overseas": MK.MAX_SQUAD_OVERSEAS, "max_playing_overseas": MK.MAX_PLAYING_OVERSEAS, "rival_room": ROOMS[0],
            "need_rule": "auto", "organiser_weight": 0.0, "auction_pool_mode": "replace", "auction_engine": MK.ROUND_2, "auction_list": OFFICIAL}


@dataclass
class Squad:
    label: str
    folder: Path
    cfg: dict
    players: pd.DataFrame
    purse: float = 0.0
    slots: int = 0
    os_slots: int = 0
    min_buys: int = 0
    max_play_os: int = MK.MAX_PLAYING_OVERSEAS
    problems: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def held(self):
        return len(self.players)

    @property
    def pids(self):
        """IDs of the players who have data (the others score at replacement level)."""
        return [int(p) for p in self.players.pid.dropna()]

    @property
    def overseas_held(self):
        return int(self.players.overseas.sum())

    @property
    def unresolved(self):
        return self.players[self.players.status == "unresolved"]

    @property
    def seat(self):
        """The IPL team whose seat this squad takes in the auction room and in the ranks."""
        if self.label in TEAMS:
            return self.label
        rr = str(self.cfg.get("rival_room") or "")
        return rr.split(":", 1)[1].strip().upper() if rr.startswith("replace_team:") else "RR"

    @property
    def replaces_in_ranks(self):
        return self.label in TEAMS or str(self.cfg.get("rival_room") or "").startswith("replace_team:")

    @property
    def room(self):
        return "price_model_only" if self.cfg.get("rival_room") == "price_model_only" else "rivals"

    @property
    def engine(self):
        """Which auction engine this run uses. Without named rivals only the Round 2 method can be used."""
        return MK.BY_NEED if self.cfg.get("auction_engine") == MK.BY_NEED and self.room == "rivals" else MK.ROUND_2

    def reserve(self, bought):
        """Money that must stay in the purse after `bought` buys: the minimum base price for every compulsory slot still empty."""
        return MK.reserve(self.min_buys, bought)

    def max_bid(self, spent, bought):
        """The most that can be bid for the next player and still fill the compulsory slots."""
        return round(self.purse - spent - self.reserve(bought + 1), 2)


def _num(cfg, k):
    v = cfg.get(k)
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    return float(v)


def match_players(df, index):
    """Adds pid, status, note, pack_name and candidates to the rows of a squad table."""
    rows = []
    for r in df.to_dict("records"):
        os_ = yes(r.get("overseas"))
        age = pd.to_numeric(pd.Series([r.get("age")]), errors="coerce").iloc[0]
        m = index.match(r.get("player_name"), r.get("player_id"), os_, r.get("role_as_given"), None if pd.isna(age) else float(age),
                        "" if pd.isna(r.get("teams")) else r.get("teams", ""))
        pid = m["pid"]
        note = m["note"]
        if os_ is None and pid is not None:
            nat = index.pl.indian[pid]
            os_ = None if pd.isna(nat) else not bool(nat)
            note += "; overseas flag read from his nationality"
        sal = pd.to_numeric(pd.Series([r.get("salary_cr")]), errors="coerce").iloc[0]
        rows.append({"player_name": str(r.get("player_name")).strip(), "pid": pid, "pack_name": index.pl.player_name[pid] if pid is not None else "",
                     "overseas": os_, "role_as_given": r.get("role_as_given") if pd.notna(r.get("role_as_given")) else "",
                     "role": given_role(r.get("role_as_given")) or (index.pl.role[pid] if pid is not None else ""),
                     "salary_cr": sal, "wicketkeeper": bool(yes(r.get("wicketkeeper"))) or given_role(r.get("role_as_given")) == "Wicketkeeper"
                     or (pid is not None and index.pl.wk[pid] >= KEEPER_SHARE),
                     "status": m["status"], "note": note, "candidates": m["candidates"],
                     "teams": index.pl.teams[pid] if pid is not None else "", "age": index.pl.age[pid] if pid is not None else None})
    out = pd.DataFrame(rows)
    if len(out):
        out["pid"] = out.pid.astype("Int64")
    return out


def read_squad_file(path):
    path = Path(path)
    df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path, dtype={"player_id": str})
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if "player_name" not in df.columns and "name" in df.columns:
        df = df.rename(columns={"name": "player_name"})
    if "player_name" not in df.columns:
        raise ValueError("The squad file needs a column called player_name.")
    df = df[df.player_name.notna() & (df.player_name.astype(str).str.strip() != "")].reset_index(drop=True)
    if "notes" in df.columns:
        df = df[~df.notes.astype(str).str.startswith("Example row only")].reset_index(drop=True)
    return df


def build(df, cfg, index=None, folder=None):
    """Squad object from a table and a config dictionary; used by the command line, the app and the tests."""
    index = index or NameIndex(ROOT)
    given = {k: v for k, v in cfg.items() if not k.startswith("_")}
    c = {**DEFAULTS, **{k: v for k, v in given.items() if v is not None and v != ""}}
    pl = match_players(df, index)
    s = Squad(label=str(c.get("team_label") or "Given squad").strip(), folder=Path(folder or "."), cfg=c, players=pl)
    P, W, N = s.problems.append, s.warnings.append, s.notes.append
    v = {k: _num(c, k) for k in NUM}
    if not len(pl):
        P("The squad has no players.")
        return s
    for r in pl[pl.status == "unresolved"].itertuples():
        P(f"{r.player_name}: {r.note}. Choose the player, or mark him as having no data.")
    for r in pl[pl.status == "no_data"].itertuples():
        W(f"{r.player_name}: {r.note}.")
    for r in pl[pl.status == "check"].itertuples():
        W(f"{r.player_name}: {r.note}.")
    for r in pl[pl.overseas.isna() & (pl.status != "unresolved")].itertuples():
        P(f"{r.player_name}: say whether he is an overseas player.")
    pl["overseas"] = pl.overseas.map(lambda x: bool(x) if x is not None and not pd.isna(x) else False)
    d = pl.pid.dropna()
    for p in d[d.duplicated()].unique():
        P(f"The same player appears twice: {', '.join(pl[pl.pid == p].player_name)} (ID {p}).")
    n, n_os = len(pl), int(pl.overseas.sum())
    maxs, mins = int(v["max_squad"]), int(v["min_squad"])
    if n > maxs:
        P(f"The squad has {n} players; the maximum is {maxs}.")
    if n_os > int(v["max_squad_overseas"]):
        P(f"The squad has {n_os} overseas players; the maximum is {int(v['max_squad_overseas'])}.")

    # money
    known = pl.salary_cr.notna().all()
    total = float(sum(Decimal(str(x)) for x in pl.salary_cr)) if known else None
    com = v["salaries_committed_cr"]
    if com is not None and total is not None and abs(com - total) > 0.005:
        P(f"Salaries committed are given as ₹{com:.2f} crore, but the players' salaries add up to ₹{total:.2f} crore.")
    if com is None and total is not None:
        com = total
        N(f"Salaries committed (₹{com:.2f} crore) are the sum of the players' salaries.")
    purse = v["purse_left_cr"]
    if purse is None and v["salary_cap_cr"] is not None and com is not None:
        purse = round(v["salary_cap_cr"] - com, 2)
        N(f"Purse (₹{purse:.2f} crore) is the cap less the salaries committed.")
    elif purse is not None and v["salary_cap_cr"] is not None and com is not None and abs(v["salary_cap_cr"] - com - purse) > 0.005:
        P(f"The purse given (₹{purse:.2f} crore) is not the cap less the salaries (₹{v['salary_cap_cr'] - com:.2f} crore). "
          "Check whether the brief states the purse or the cap.")
    if purse is None:
        P("Give the purse left, or the salary cap and the salaries.")
        purse = 0.0
    if purse < 0:
        P(f"The purse is negative (₹{purse:.2f} crore).")
    s.purse = round(float(purse), 2)
    c["salaries_committed_cr"] = com

    # slots
    room = maxs - n
    s.slots = int(v["open_slots"]) if v["open_slots"] is not None else max(0, room)
    if v["open_slots"] is None:
        N(f"Open slots ({s.slots}) are the squad maximum ({maxs}) less the {n} players held.")
    elif s.slots > room:
        P(f"{s.slots} open slots would take the squad to {n + s.slots}; the maximum is {maxs}.")
    elif s.slots < room:
        W(f"The brief gives {s.slots} open slots, although the squad maximum would allow {room}. The brief is followed.")
    os_room = int(v["max_squad_overseas"]) - n_os
    s.os_slots = int(v["overseas_slots_left"]) if v["overseas_slots_left"] is not None else max(0, os_room)
    if v["overseas_slots_left"] is None:
        N(f"Overseas slots ({s.os_slots}) are the overseas maximum ({int(v['max_squad_overseas'])}) less the {n_os} held.")
    elif s.os_slots > os_room:
        P(f"{s.os_slots} overseas slots would take the squad to {n_os + s.os_slots} overseas players; the maximum is {int(v['max_squad_overseas'])}.")
    s.os_slots = min(s.os_slots, s.slots)
    s.min_buys = max(0, mins - n)
    s.max_play_os = int(v["max_playing_overseas"])
    if s.min_buys:
        N(f"At least {s.min_buys} buys are compulsory: the minimum squad is {mins} and {n} players are held.")
    if s.min_buys > s.slots:
        P(f"The squad needs {s.min_buys} more players to reach {mins}, but has only {s.slots} open slots.")
    if s.purse + 1e-9 < s.reserve(0):
        P(f"₹{s.purse:.2f} crore cannot fill the {s.min_buys} compulsory slots at the minimum base price (₹{s.reserve(0):.2f} crore).")
    if s.slots == 0:
        P("There is no open slot, so there is nothing to plan.")

    rr = str(c.get("rival_room"))
    if rr not in ROOMS and not (rr.startswith("replace_team:") and rr.split(":", 1)[1].strip().upper() in TEAMS):
        P(f"Rival room '{rr}' is not known. Use one of {', '.join(ROOMS)} or replace_team:<team code>.")
    if c.get("auction_engine") not in MK.ENGINE_NAMES:
        P(f"Auction engine '{c.get('auction_engine')}' is not known. Use {' or '.join(MK.ENGINE_NAMES)}.")
    elif c["auction_engine"] == MK.BY_NEED and s.engine != MK.BY_NEED:
        W("The rival room is 'market prices only', so the Round 2 method is used: there are no named rivals to bid.")
    if c.get("auction_list") not in LISTS:
        P(f"Auction list '{c.get('auction_list')}' is not known. Use {' or '.join(LISTS)}.")
    elif c["auction_list"] == ROUND_2_POOL:
        N("This run uses the provisional pool of Round 2. Some of its players are not on the official auction list.")
    for k in ("organiser_scores_file", "auction_pool_file"):
        if c.get(k) and not (s.folder / str(c[k])).exists() and not Path(str(c[k])).exists():
            P(f"{k}: the file {c[k]} was not found.")
    if not pl.wicketkeeper.any():
        W("No wicket-keeper is named in the squad held.")
    return s


def load(folder=RR_DEFAULT, index=None):
    folder = Path(folder)
    f = next((folder / n for n in ("squad.csv", "squad.xlsx") if (folder / n).exists()), None)
    if f is None or not (folder / "squad_config.json").exists():
        raise FileNotFoundError(f"{folder} needs squad.csv and squad_config.json (copy the two templates and fill them in).")
    cfg = json.load(open(folder / "squad_config.json", encoding="utf-8-sig"))
    return build(read_squad_file(f), cfg, index, folder)


def data_file(s, key):
    """Path of an optional input file named in the config, or None."""
    v = s.cfg.get(key)
    if not v:
        return None
    return s.folder / str(v) if (s.folder / str(v)).exists() else Path(str(v))
