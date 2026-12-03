"""Find the data-pack record of every player on the official list. The list gives each player's date of birth, so a namesake cannot slip in.

A player is matched by the first rule that holds:
  1  same name and same date of birth, one record
  2  same date of birth and a short or long form of the same name
  3  the case is in DECIDED below, with the evidence
  4  nobody fits: no data. He stays on the list as a lot without a rating (as in the Round 2 pool)
Second check: the state association on the list against the state teams in the record, and the player IDs of the earlier provisional pool.

Reads out/official_list.csv. Writes out/official_list_matched.csv and out/MATCH_CHECKS.md.

    .venv/Scripts/python -X utf8 s11_official_list/code/o2_match.py"""
import difflib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "lib")]
from name_match import NameIndex, sc  # noqa: E402

OUT = ROOT / "s11_official_list/out"
STATE = {"ACA": "Andhra", "BCA": "Baroda", "BICA": "Bihar", "CAB": "Bengal", "CAM": "Meghalaya", "CAP": "Puducherry|Pondicherry", "CAU": "Uttarakhand", "CSCSCA": "Chhattisgarh", "DDCA": "Delhi", "GCA": "Goa", "GUCA": "Gujarat",
         "HCA": "Haryana", "HPCA": "Himachal", "HYCA": "Hyderabad", "JKCA": "Jammu", "JSCA": "Jharkhand", "KCA": "Kerala", "KSCA": "Karnataka", "MACA": "Maharashtra", "MCA": "Mumbai", "MPCA": "Madhya", "OCA": "Odisha",
         "PCA": "Punjab", "RCA": "Rajasthan", "RSPB": "Railways", "SCA": "Saurashtra", "TNCA": "Tamil Nadu", "UPCA": "Uttar Pradesh", "UTCA": "Chandigarh", "VCA": "Vidarbha"}
# list number -> (player ID or None, evidence). Only cases that the dates of birth do not settle.
DECIDED = {
    28: (32862, "Allah Ghazanfar, off spinner of Afghanistan and Mumbai Indians: 11 IPL matches, as the list says. The pack has another date of birth and nationality"),
    46: (43924, "Sukhdeep Bajwa of Punjab; the dates of birth differ by one day"),
    47: (48571, "only record with this name; no date of birth and no match in the pack"),
    55: (63243, "Yashvardhan Dalal, wicketkeeper of Haryana; the pack has 1 January, a placeholder date. The other record (71213, Yash Dalal, Haryana) has no match"),
    61: (74074, "fast bowler of Jharkhand; no date of birth in the pack. The namesake (19976) was born in 1995"),
    67: (56559, "Punjab; day and month are exchanged in the pack"),
    98: (36328, "Madhya Pradesh; the years of birth differ by one"),
    101: (71305, "only record with this name; no date of birth in the pack"),
    116: (45980, "only record with this name; no date of birth in the pack"),
    120: (23408, "Jharkhand and Sunrisers Hyderabad, as on the list; the pack has another date of birth. The namesake (1622) was born in 1989"),
    125: (42635, "Rohan Ravi Bhutra, leg spinner in the Tamil Nadu league; the dates of birth differ by one day"),
    160: (71439, "only record with this name; no date of birth in the pack"),
    162: (26833, "Haryana; the months of birth differ"),
    169: (56066, "fast bowler in the Punjab league; the pack has 1 January, a placeholder date"),
    171: (75149, "only record with this name; no date of birth in the pack"),
    180: (28019, "Kolkata Knight Riders squad; the dates of birth differ by one day; no match in the pack"),
    202: (60718, "two records of one man with the same date of birth. The Himachal Pradesh record is used, as on the list; his 22 matches in the Punjab league are under 43987"),
    208: (58143, "only record with this name; no date of birth in the pack"),
    211: (70888, "only record with this name; no date of birth in the pack"),
    225: (None, "the only Rahul Raj of Uttarakhand (46055) was born in 1992, eight years earlier"),
    228: (27961, "Delhi; the dates of birth differ within the same year"),
    233: (1701, "14 IPL matches and Royal Challengers Bengaluru, as on the list; the dates of birth differ by one day"),
    243: (52681, "only record with this name; the pack has a placeholder date"),
    244: (58240, "Delhi; the dates of birth differ"),
    253: (74713, "only record with this name; no date of birth in the pack"),
    260: (69805, "only record with this name; the pack has a placeholder date"),
    269: (26634, "only record with this name; no date of birth in the pack"),
    273: (None, "the only Rohit Kumar in the pack (71781) plays for Himachal Pradesh and was born in 1999; the list has a Bengal player born in 2001"),
}


def main():
    D = pd.read_csv(OUT / "official_list.csv", keep_default_na=False)
    ix = NameIndex(ROOT)
    pl = ix.pl
    dob = pd.to_datetime(pl.date_of_birth, errors="coerce").dt.strftime("%Y-%m-%d")
    by = dob.dropna().reset_index().groupby("date_of_birth").player_id.apply(list).to_dict()
    rows = []
    for r in D.itertuples():
        nn = sc.norm(r.player_name)
        hits = sorted(ix.pids(nn) or ix.pids(sc.join_initials(nn)) or ix.pids(nn.replace(" ", "")))
        same = [p for p in hits if dob[p] == r.date_of_birth]
        if len(same) == 1 and r.list_no not in DECIDED:
            rows.append((same[0], 1, "name and date of birth agree"))
            continue
        if r.list_no in DECIDED:
            rows.append((DECIDED[r.list_no][0], 3 if DECIDED[r.list_no][0] else 4, DECIDED[r.list_no][1]))
            continue
        long = {w for w in nn.split() if len(w) >= 3}
        c = sorted(((difflib.SequenceMatcher(None, nn, pl.nn[p]).ratio(), p) for p in by.get(r.date_of_birth, [])), reverse=True)
        c = [(q, p) for q, p in c if q >= 0.8 or (q >= 0.5 and long & set(str(pl.nn[p]).split()))]
        rows.append((c[0][1], 2, f"same date of birth; in the pack as {pl.player_name[c[0][1]]}") if c else (None, 4, "no record with this name and date of birth"))
    D["pid"], D["rule"], D["evidence"] = [x[0] for x in rows], [x[1] for x in rows], [x[2] for x in rows]
    D["pid"] = D.pid.astype("Int64")
    g = lambda c: [pl.at[int(p), c] if pd.notna(p) else None for p in D.pid]  # noqa: E731
    D["pack_name"], D["pack_matches"], D["pack_last_match"] = g("player_name"), g("matches"), g("last_match")
    # ---- second check: the state on the list against the teams in the record
    mp = pd.read_csv(ROOT / "inputs/data_pack/player_team_competition_mapping.csv")
    teams = mp.groupby("player_id").team_name.agg(lambda s: " | ".join(sorted(set(map(str, s)))))
    ind = D[D.pid.notna() & ~D.overseas]
    has = {i: bool(pd.Series([teams.get(int(p), "")]).str.contains(STATE[a], case=False).iloc[0]) for i, p, a in zip(ind.index, ind.pid, ind.state_association)}
    D["state_team_in_record"] = [("yes" if has[i] else "no") if i in has else "" for i in D.index]
    # ---- and against the IDs of the provisional pool
    old = pd.read_csv(ROOT / "s0_setup/out/pool_2027.csv")
    old["nn"] = old.list_name.map(sc.norm)
    o = old[old.pid.notna()].drop_duplicates("nn").set_index("nn").pid.astype(int)
    both = [(n, int(p), int(o[sc.norm(n)])) for n, p in zip(D.player_name, D.pid) if pd.notna(p) and sc.norm(n) in o.index]
    other = [(n, a, b) for n, a, b in both if a != b]
    no_state = D[D.state_team_in_record == "no"]
    ipl = pl.ipl_matches
    nodata_ipl = D[D.pid.isna() & (D.team_2026 != "")]
    n = D.rule.value_counts()
    D["kind"] = D.rule.map({1: "name and date of birth", 2: "date of birth and short or long name", 3: "decided on the evidence", 4: "no data"})
    D.to_csv(OUT / "official_list_matched.csv", index=False)
    checks = [("Every player has a result", "PASS" if len(D) == 282 else "FAIL", f"{len(D)}: {n.get(1, 0)} by name and date of birth, {n.get(2, 0)} by date of birth and a short or long name, {n.get(3, 0)} decided on the evidence, {n.get(4, 0)} without data"),
              ("No data-pack record is used twice", "PASS" if D.pid.dropna().is_unique else "FAIL", f"{D.pid.notna().sum()} different records"),
              ("Indian players: the record has a team of the state on the list", "PASS" if len(no_state) <= 0.1 * len(ind) else "WARN", f"{len(ind) - len(no_state)} of {len(ind)}. Without one: " + "; ".join(f"{r.player_name} ({r.state_association}; {str(teams.get(int(r.pid), ''))[:70] or 'no team'})" for r in no_state.itertuples())),
              ("Same player ID as in the provisional pool", "PASS" if not other else "WARN", f"{len(both) - len(other)} of {len(both)} players who are in both" + ("; different: " + "; ".join(f"{a} ({b} here, {c} before)" for a, b, c in other) if other else "")),
              ("Nobody with an IPL 2026 team is left without data", "PASS" if not len(nodata_ipl) else "WARN", ", ".join(nodata_ipl.player_name) or "none")]
    L = ["# Matching the official list to the data pack (Data)", "", "| Check | Status | Result |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in checks]
    L += ["", "## Decided on the evidence", "", "| No. | On the list | In the data pack | Matches in the pack | Evidence |", "|---|---|---|---|---|"]
    L += [f"| {r.list_no} | {r.player_name} | {r.pack_name} ({r.pid}) | {int(r.pack_matches)} | {r.evidence} |" for r in D[D.rule == 3].itertuples()]
    L += ["", "## Short or long form of the name, same date of birth", "", ", ".join(f"{r.player_name} = {r.pack_name}" for r in D[D.rule == 2].itertuples()) + "."]
    L += ["", "## Without data", "", "They are on the list but nobody in the data pack fits. They have no rating, so no plan can hold them.", "", ", ".join(f"{r.player_name} ({r.country}, ₹{r.base_lakh} lakh)" for r in D[D.rule == 4].itertuples()) + "."]
    (OUT / "MATCH_CHECKS.md").write_text("\n".join(L) + "\n", encoding="utf8", newline="\n")
    print("\n".join(L))
    assert all(b != "FAIL" for _, b, _ in checks)


if __name__ == "__main__":
    main()
