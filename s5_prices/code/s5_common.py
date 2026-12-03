"""Shared helpers for S5 (name normalisation and the auction-row to pid matcher)."""
import re
import unicodedata
import difflib
from pathlib import Path

import numpy as np
import pandas as pd

AUCTION_DATES = {2023: "2022-12-23", 2024: "2023-12-19", 2026: "2025-12-16", 2027: "2026-12-16"}
COUNTRY_ALIAS = {"uae": "united arab emirates", "netherland": "netherlands", "rwanda ": "rwanda"}


def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tok_key(s):
    return " ".join(sorted(s.split()))


def init_key(s):
    t = s.split()
    if len(t) < 2:
        return s
    # surname = longest token among the last two (handles "Esakkimuthu A" and "A Esakkimuthu")
    toks = sorted(t, key=len, reverse=True)
    sur = toks[0]
    rest = [x for x in t if x != sur]
    return sur + "|" + (rest[0][0] if rest else "")


HONORIFIC = {"mohd", "md", "mohammad", "mohammed", "muhammad", "mohamed", "mohd."}


def strip_honorific(s):
    t = [x for x in s.split() if x not in HONORIFIC]
    return " ".join(t)


def subset_match(a, b):
    """shorter name's tokens all inside the longer one, same first and last token, >= 2 tokens."""
    ta, tb = a.split(), b.split()
    if len(ta) < 2 or len(tb) < 2 or ta == tb:
        return False
    if ta[0] != tb[0] or ta[-1] != tb[-1]:
        return False
    s, l = (ta, tb) if len(ta) < len(tb) else (tb, ta)
    return set(s) <= set(l)


def prefix_match(a, b):
    """same surname, one first name is a prefix (>= 3 letters) of the other: Pat/Patrick, Will/William."""
    ta, tb = a.split(), b.split()
    if len(ta) != 2 or len(tb) != 2 or ta[-1] != tb[-1] or ta[0] == tb[0]:
        return False
    f1, f2 = sorted([ta[0], tb[0]], key=len)
    return len(f1) >= 3 and f2.startswith(f1)


def join_initials(s):
    """merge runs of single-letter tokens: 'k s bharat' -> 'ks bharat'."""
    out, buf = [], ""
    for t in s.split():
        if len(t) == 1:
            buf += t
        else:
            if buf:
                out.append(buf)
                buf = ""
            out.append(t)
    if buf:
        out.append(buf)
    return " ".join(out)


def initial_match(a, b):
    """same token count; each position equal, or one side is an initial group (<= 2 letters) that
    starts the other; at least one full token (>= 3 letters) equal. 'n jagadeesan' ~ 'narayan jagadeesan'."""
    ta, tb = a.split(), b.split()
    if len(ta) != len(tb) or len(ta) < 2 or ta == tb:
        return False
    full_eq, has_init = 0, False
    for x, y in zip(ta, tb):
        if x == y:
            full_eq += len(x) >= 3
        elif len(x) <= 2 and y.startswith(x[0]) and len(y) >= 3:
            has_init = True
        elif len(y) <= 2 and x.startswith(y[0]) and len(x) >= 3:
            has_init = True
        else:
            return False
    return has_init and full_eq >= 1


def set_or_lead_match(a, b):
    """same token set ('ajitesh guruswamy' ~ 'guruswamy ajitesh ajitesh') or the shorter name is the
    leading part of the longer, >= 2 tokens ('gurkeerat singh' ~ 'gurkeerat singh mann')."""
    ta, tb = a.split(), b.split()
    if len(ta) < 2 or len(tb) < 2 or ta == tb:
        return False
    if set(ta) == set(tb):
        return True
    s, l = (ta, tb) if len(ta) < len(tb) else (tb, ta)
    return l[:len(s)] == s or l[-len(s):] == s


def ncountry(s):
    s = norm(s) if isinstance(s, str) else ""
    return COUNTRY_ALIAS.get(s, s)




class Matcher:
    """Rule-based matcher of (name, nationality, age at T) to a data-pack player_id."""

    def __init__(self, inp: Path):
        pl = pd.read_csv(inp / "data_pack" / "players.csv")
        pl["nn"] = pl.player_name.map(norm)
        pl["ik"] = pl.nn.map(init_key)
        pl["nat"] = pl.nationality.map(ncountry)
        dob = pd.to_datetime(pl.date_of_birth, errors="coerce")
        pl["dob"] = dob.where(dob.dt.year > 1950)
        pl["first"] = pl.nn.str.split().str[0]
        pl["last"] = pl.nn.str.split().str[-1]
        pl["mk"] = pl.nn.map(strip_honorific)
        pl["tk"] = pl.nn.map(lambda x: tok_key(join_initials(x)))
        self.pl = pl
        self.by_nn = pl.groupby("nn").indices
        self.by_tk = pl.groupby("tk").indices
        self.by_mk = pl.groupby("mk").indices
        self.all_nn = list(self.by_nn.keys())
        self.first_count = pl["first"].value_counts().to_dict()
        m = pd.read_csv(inp / "data_pack" / "matches.csv", usecols=["match_id", "match_date"])
        m["match_date"] = pd.to_datetime(m.match_date)
        xi = pd.read_csv(inp / "data_pack" / "playing_eleven.csv", usecols=["match_id", "player_id", "is_played"])
        self.xi = xi[xi.is_played.astype(str).str.lower() == "true"].merge(m, on="match_id")
        mc = pd.read_csv(inp / "data_pack" / "matches.csv", usecols=["match_id", "comp_id"])
        cp = pd.read_csv(inp / "data_pack" / "comps.csv")
        ipl_comps = set(cp[cp.comp_name.str.startswith("IPL")].comp_id)
        ipl_m = set(mc[mc.comp_id.isin(ipl_comps)].match_id)
        self.xi_ipl = self.xi[self.xi.match_id.isin(ipl_m)]

    def active_set(self, T):
        x = self.xi
        return set(x[(x.match_date < T) & (x.match_date >= T - pd.Timedelta(days=730))].player_id)

    def ipl_set(self, T):
        x = self.xi_ipl
        return set(x[x.match_date < T].player_id)

    def match(self, name, nationality, age, T, act, ipl_tiebreak=False):
        pl = self.pl
        nn = norm(name)
        nj = join_initials(nn)
        method = None
        idx = self.by_nn.get(nn)
        if idx is not None:
            method = "exact"
        elif self.by_tk.get(tok_key(nj)) is not None:
            idx, method = self.by_tk.get(tok_key(nj)), "token_sort_or_initials"
        elif strip_honorific(nn) != nn and self.by_mk.get(strip_honorific(nn)) is not None:
            idx, method = self.by_mk.get(strip_honorific(nn)), "honorific_strip"
        else:
            hits = [k for k in self.all_nn if subset_match(nn, k) or prefix_match(nn, k)
                    or initial_match(nj, join_initials(k)) or set_or_lead_match(nn, k)]
            close = difflib.get_close_matches(nn, self.all_nn, n=3, cutoff=0.92)
            allh = list(dict.fromkeys(hits + close))
            if allh:
                idx = np.concatenate([self.by_nn[c] for c in allh])
                method = "+".join(x for x, h in (("token_rule", hits), ("fuzzy>=0.92", close)) if h)
        if idx is None and pd.notna(age) and len(nn.split()) >= 2:
            f = nn.split()[0]
            if len(f) >= 4 and self.first_count.get(f, 0) <= 2:
                c = pl[(pl["first"] == f) & pl.dob.notna() & pl.player_id.isin(act)]
                agep = (T - c.dob).dt.days / 365.25
                c = c[(agep - age).abs() <= 1.0]
                natc = ncountry(nationality)
                c = c[(c.nat == "india")] if natc == "india" else c[(c.nat != "india")]
                if len(c) == 1:
                    idx, method = np.array([c.index[0]]), "rare_first_name_dob_weak"
        if idx is None:
            return None, "none", 0, "not in pack"
        cand = pl.iloc[np.atleast_1d(idx)].copy()
        nat = ncountry(nationality)
        if nat == "":
            pass  # nationality unknown: no filter
        elif nat == "india":
            cand = cand[(cand.nat == "india") | (cand.nat == "")]
        elif nat == "overseas":
            cand = cand[cand.nat != "india"]
        else:
            agep0 = (T - cand.dob).dt.days / 365.25
            dob_ok = (agep0 - (age if pd.notna(age) else np.nan)).abs() <= 1.5
            cand = cand[(cand.nat == nat) | (cand.nat == "") | ((cand.nat != "india") & dob_ok)]
        if pd.notna(age):
            agep = (T - cand.dob).dt.days / 365.25
            cand = cand[agep.isna() | ((agep - age).abs() <= 2.0)]
        note = ""
        if len(cand) == 0 and pd.isna(age) and method == "exact" and len(np.atleast_1d(idx)) == 1:
            # no age to check (mega/retention rows): a unique exact name is accepted despite a pack nationality error
            cand = pl.iloc[np.atleast_1d(idx)].copy()
            note = "unique exact name; pack nationality differs"
        if len(cand) > 1:
            c2 = cand[cand.player_id.isin(act)]
            c3 = cand[cand.player_id.isin(self.ipl_set(T))] if ipl_tiebreak else cand.iloc[0:0]
            if len(c2) == 1:
                cand, note = c2, "activity tie-break"
            elif ipl_tiebreak and len(c3) == 1:
                cand, note = c3, "IPL-experience tie-break (sold/retained IPL player)"
            else:
                return None, "ambiguous", len(cand), "candidates " + ",".join(map(str, cand.player_id.tolist()))
        if len(cand) == 0:
            return None, "none", 0, f"name hit ({method}) failed nationality/age filter"
        return int(cand.player_id.iloc[0]), method, 1, note
