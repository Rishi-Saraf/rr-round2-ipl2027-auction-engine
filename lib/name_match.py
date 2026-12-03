"""Match the names in a given squad to data-pack player IDs. A doubtful name is listed for the user; it is never guessed.

Result for every row:
  matched      one player only: the ID was given, or the name belongs to exactly one player and nothing contradicts him
  check        one player fits the evidence given (overseas, role, age, teams) and every namesake fails it: used, but shown for review
  unresolved   two or more players could be meant, or the only namesake contradicts the evidence: the user must choose
  no_data      nobody in the data pack has this name: scored at replacement level (Assumption)
Names are compared with the pack's own names and with the names used in the auction lists, the retained squads and RR's brief."""
from __future__ import annotations

import difflib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("RR_ROOT") or Path(__file__).resolve().parents[1])
if str(ROOT / "s5_prices" / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "s5_prices" / "code"))
import s5_common as sc  # noqa: E402

AUCTION = pd.Timestamp("2026-12-16")
IPL_SHORT = {"Chennai Super Kings": "CSK", "Mumbai Indians": "MI", "Rajasthan Royals": "RR", "Punjab Kings": "PBKS",
             "Royal Challengers Bengaluru": "RCB", "Royal Challengers Bangalore": "RCB", "Delhi Capitals": "DC",
             "Kolkata Knight Riders": "KKR", "Sunrisers Hyderabad": "SRH", "Gujarat Titans": "GT", "Lucknow Super Giants": "LSG"}
NO_DATA_WORDS = {"none", "no data", "nodata", "not in pack", "0", "-1", "no"}
SUGGEST_CUTOFF = 0.82
KEEPER_SHARE = 0.3  # a man who kept wicket in this share of his innings is a keeper


def yes(v):
    s = str(v).strip().lower()
    if s in ("yes", "y", "true", "1", "1.0", "overseas"):
        return True
    if s in ("no", "n", "false", "0", "0.0", "indian", "india"):
        return False
    return None


def given_role(s):
    s = str(s).lower()
    if "keep" in s or s.strip() in ("wk", "wkb"):
        return "Wicketkeeper"
    if "all" in s:
        return "All-rounder"
    if "bowl" in s or "spin" in s or "pace" in s or "seam" in s:
        return "Bowler"
    if "bat" in s:
        return "Batter"
    return ""


class NameIndex:
    def __init__(self, root=ROOT):
        root = Path(root)
        dp = root / "inputs" / "data_pack"
        pl = pd.read_csv(dp / "players.csv")
        pl["nn"] = pl.player_name.map(sc.norm)
        dob = pd.to_datetime(pl.date_of_birth, errors="coerce")
        age = (AUCTION - dob).dt.days / 365.25
        pl["age"] = age.where(age.between(15, 50)).round(1)
        pl["indian"] = pl.nationality.map(lambda x: np.nan if pd.isna(x) else str(x).strip().lower() == "india")
        m = pd.read_csv(dp / "matches.csv", usecols=["match_id", "comp_id", "match_date"], parse_dates=["match_date"])
        x = pd.read_csv(dp / "playing_eleven.csv", usecols=["match_id", "team_id", "player_id", "is_played"])
        x = x[x.is_played.astype(str).str.lower() == "true"].merge(m, on="match_id")
        g = x.groupby("player_id").match_date
        pl["last_match"] = pl.player_id.map(g.max())
        pl["matches"] = pl.player_id.map(g.count()).fillna(0).astype(int)
        mp = pd.read_csv(dp / "player_team_competition_mapping.csv")
        mp["last"] = mp.comp_id.map(m.groupby("comp_id").match_date.max())
        mp["ipl"] = mp.comp_name.astype(str).str.startswith("IPL")
        mp["team_short"] = mp.team_name.map(lambda t: IPL_SHORT.get(t, t))
        mp = mp.sort_values(["ipl", "last"], ascending=False)
        pl["teams"] = pl.player_id.map(mp.groupby("player_id").team_short.agg(lambda s: ", ".join(list(dict.fromkeys(map(str, s)))[:5]))).fillna("")
        pl["ipl_matches"] = pl.player_id.map(x[x.comp_id.isin(mp[mp.ipl].comp_id.unique())].groupby("player_id").match_id.nunique()).fillna(0).astype(int)
        fb = pd.read_csv(root / "s1_features" / "out" / "features_bat_clean.csv", usecols=["pid", "balls_faced", "is_wk_pct"]).set_index("pid")
        fw = pd.read_csv(root / "s1_features" / "out" / "features_bowl_clean.csv", usecols=["pid", "legal_balls"]).set_index("pid")
        pl["bat"] = pl.player_id.map(fb.balls_faced).fillna(0)
        pl["bowl"] = pl.player_id.map(fw.legal_balls).fillna(0)
        pl["wk"] = pl.player_id.map(fb.is_wk_pct).fillna(0)
        pl["role"] = [self._role(b, w, k) for b, w, k in zip(pl.bat, pl.bowl, pl.wk)]
        self.pl = pl.set_index("player_id")
        self.names = {}
        for pid, nn in zip(pl.player_id, pl.nn):
            self.names.setdefault(nn, set()).add(int(pid))
        self.alias = {}
        for f, n, p in [("s0_setup/out/pool_2027.csv", "list_name", "pid"), ("s4_squad_audit/out/team_rosters_pid.csv", "name", "pid"),
                        ("inputs/squads/08_rr_current_squad.csv", "brief_name", "player_id"), ("s5_prices/out/auction_pid_map.csv", "name", "pid")]:
            d = pd.read_csv(root / f)
            if "method" in d.columns:
                d = d[d.method.astype(str).isin(["exact", "pool_name_exact", "token_sort_or_initials", "token_rule", "honorific_strip"])]
            for nm, pid in zip(d[n], d[p]):
                if pd.notna(pid) and int(pid) in self.pl.index:
                    self.alias.setdefault(sc.norm(nm), set()).add(int(pid))
        self.all_names = list(dict.fromkeys(list(self.names) + list(self.alias)))

    @staticmethod
    def _role(bat, bowl, wk):
        if bat + bowl == 0:
            return "No record"
        if wk >= KEEPER_SHARE:
            return "Wicketkeeper"
        if bat >= 120 and bowl >= 120:
            return "All-rounder"
        return "Bowler" if bowl > bat else "Batter"

    def pids(self, nn):
        return self.names.get(nn, set()) | self.alias.get(nn, set())

    def describe(self, pid):
        r = self.pl.loc[pid]
        return {"player_id": int(pid), "name": r.player_name, "role": r.role, "age": None if pd.isna(r.age) else float(r.age),
                "nationality": "" if pd.isna(r.nationality) else r.nationality, "teams": r.teams, "matches": int(r.matches),
                "ipl_matches": int(r.ipl_matches), "last_match": "" if pd.isna(r.last_match) else str(r.last_match.date())}

    def contradictions(self, pid, ev):
        """Evidence in the squad file that this player fails. Missing evidence on either side is never a failure."""
        r, out = self.pl.loc[pid], []
        if ev.get("overseas") is not None and pd.notna(r.indian) and bool(r.indian) == ev["overseas"]:
            out.append(f"nationality {r.nationality}")
        role, n = ev.get("role", ""), r.bat + r.bowl
        if n >= 60:
            if role == "Bowler" and r.bowl < 0.15 * n:
                out.append("he hardly bowls")
            if role == "Batter" and r.bat < 0.25 * n:
                out.append("he is a bowler")
            if role == "Wicketkeeper" and r.bowl > 0.5 * n:
                out.append("he is a bowler")
            if role == "All-rounder" and r.bowl < 0.02 * n:
                out.append("he does not bowl")
        if ev.get("age") is not None and pd.notna(r.age) and abs(float(r.age) - ev["age"]) > 2:
            out.append(f"age {r.age}")
        if ev.get("teams"):
            have = sc.norm(r.teams.replace(",", " "))
            if not any(sc.norm(IPL_SHORT.get(t.strip(), t)) in have for t in str(ev["teams"]).split(",") if t.strip()):
                out.append("has not played for the teams given")
        return out

    def near(self, nn, limit=6):
        nj = sc.join_initials(nn)
        rule = [k for k in self.all_names if k != nn and (sc.subset_match(nn, k) or sc.prefix_match(nn, k)
                or sc.initial_match(nj, sc.join_initials(k)) or sc.set_or_lead_match(nn, k)
                or (sc.strip_honorific(nn) == sc.strip_honorific(k) and len(sc.strip_honorific(nn)) > 3))]
        close = difflib.get_close_matches(nn, self.all_names, n=limit, cutoff=SUGGEST_CUTOFF)
        return rule, [c for c in close if c not in rule]

    def match(self, name, player_id=None, overseas=None, role="", age=None, teams=""):
        """Returns {status, pid, note, candidates}. candidates are described for the user, best evidence first."""
        ev = {"overseas": overseas, "role": given_role(role), "age": age, "teams": teams}
        pid_txt = "" if player_id is None or (isinstance(player_id, float) and np.isnan(player_id)) else str(player_id).strip()
        nn = sc.norm(name)
        if pid_txt.lower() in NO_DATA_WORDS:
            return dict(status="no_data", pid=None, note="marked as having no data: replacement level (Assumption)", candidates=[])
        if pid_txt:
            try:
                pid = int(float(pid_txt))
            except ValueError:
                pid = None
            if pid is None or pid not in self.pl.index:
                return dict(status="unresolved", pid=None, note=f"player ID {pid_txt} is not in the data pack", candidates=self._cands(nn, ev))
            known = {self.pl.nn[pid]} | {k for k, v in self.alias.items() if pid in v}
            close = max(difflib.SequenceMatcher(None, nn, k).ratio() for k in known)
            bad = self.contradictions(pid, ev)
            if close < 0.6:
                return dict(status="check", pid=pid, note=f"ID {pid} is {self.pl.player_name[pid]}; the name given is different", candidates=self._cands(nn, ev))
            return dict(status="check" if bad else "matched", pid=pid, note="ID given" + (f"; but {', '.join(bad)}" if bad else ""), candidates=[])
        hits = sorted(self.pids(nn) or self.pids(sc.join_initials(nn)) or self.pids(nn.replace(" ", "")))  # K.L. Rahul = KL Rahul
        if hits:
            good = [p for p in hits if not self.contradictions(p, ev)]
            if len(hits) == 1 and good:
                return dict(status="matched", pid=hits[0], note="only player with this name", candidates=[])
            c = self._cands(nn, ev, hits)
            bad1 = self.contradictions(hits[0], ev)
            if len(hits) == 1 and all(b.startswith("he ") for b in bad1):  # role labels differ between lists; nothing else is wrong
                return dict(status="check", pid=hits[0], note=f"only player with this name, but {', '.join(bad1)}", candidates=c)
            if len(good) == 1:
                why = "; ".join(f"{p} fails: {', '.join(self.contradictions(p, ev))}" for p in hits if p != good[0])
                return dict(status="check", pid=good[0], note=f"{len(hits)} players share the name; only {good[0]} fits ({why})", candidates=c)
            note = (f"{len(good)} players with this name fit the details given" if good
                    else "the only player with this name does not fit: " + ", ".join(self.contradictions(hits[0], ev)) if len(hits) == 1
                    else f"{len(hits)} players share the name and none fits the details given")
            return dict(status="unresolved", pid=None, note=note, candidates=c)
        rule, close = self.near(nn)
        rp = sorted({p for k in rule for p in self.pids(k)})
        good = [p for p in rp if not self.contradictions(p, ev)]
        if len(good) == 1 and ev["overseas"] is not None:
            return dict(status="check", pid=good[0], note=f"read as {self.pl.player_name[good[0]]} (short or long form of the name)", candidates=self._cands(nn, ev, rp))
        if rp or close:
            return dict(status="unresolved", pid=None, note="no player has exactly this name; similar names exist", candidates=self._cands(nn, ev))
        return dict(status="no_data", pid=None, note="no such name in the data pack: replacement level (Assumption)", candidates=[])

    def _cands(self, nn, ev, pids=None, limit=8):
        if pids is None:
            rule, close = self.near(nn)
            pids = []
            for k in [nn] + rule + close:
                pids += [p for p in sorted(self.pids(k)) if p not in pids]
        out = []
        for p in pids:
            bad = self.contradictions(p, ev)
            out.append({**self.describe(p), "fits": not bad, "why_not": ", ".join(bad)})
        return sorted(out, key=lambda d: (not d["fits"], -d["ipl_matches"], -d["matches"]))[:limit]

    def search(self, text, limit=15):
        """For the app's search box: players whose name contains the text, or is close to it."""
        t = sc.norm(text)
        hit = self.pl[self.pl.nn.str.contains(t, regex=False)] if t else self.pl.iloc[0:0]
        ids = hit.sort_values(["ipl_matches", "matches"], ascending=False).index[:limit].tolist()
        for k in difflib.get_close_matches(t, self.all_names, n=5, cutoff=0.75):
            ids += [p for p in self.pids(k) if p not in ids]
        return [self.describe(p) for p in ids[:limit]]
