"""Read the official IPL 2027 auction list (PDF) into a table. No figure is typed by hand.

The PDF is read twice with pdftotext, in the order of its content (-raw) and by the position of its columns (-table). The two readings must agree on every
field that the engine uses. Writes out/official_list.csv and out/LIST_CHECKS.md.

    .venv/Scripts/python -X utf8 s11_official_list/code/o1_read_list.py"""
import hashlib
import re
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / "inputs/auctions/official_2027/TATA_IPL_2027_Auction_List_3rd_December.pdf"
OUT = ROOT / "s11_official_list/out"
COUNTRIES = ["New Zealand", "South Africa", "Sri Lanka", "West Indies", "Afghanistan", "Australia", "Bangladesh", "England", "India", "Ireland", "Nepal", "Netherlands", "Scotland", "USA", "Zimbabwe"]
ROLE = {"BATTER": "Batter", "ALL-ROUNDER": "All-Rounder", "WICKETKEEPER": "Wicketkeeper", "BOWLER": "Bowler"}
TEAMS = "CSK|MI|RR|PBKS|RCB|DC|KKR|SRH|GT|LSG"
SLABS = {30, 40, 50, 75, 100, 125, 150, 200}
LINE = re.compile(r"^(?P<no>\d+)\s+(?P<set_no>\d+)\s+(?P<set>[A-Z]+\d+)\s+(?P<who>.+?)\s+(?P<dob>\d\d/\d\d/\d{4})\s+(?P<age>\d+)\s+(?P<role>BATTER|ALL-ROUNDER|WICKETKEEPER|BOWLER)\s+(?P<bats>RHB|LHB)\s*"
                  r"(?P<mid>.*?)\s*(?P<cua>Uncapped|Capped|Associate)\s+(?P<lakh>\d+)\s+(?P<sur>.+?)\s*$")


def text(mode):
    return subprocess.run(["pdftotext", mode, "-enc", "UTF-8", str(PDF), "-"], capture_output=True, check=True).stdout.decode("utf8")


def split_who(who, sur):
    """'First Surname Country Association' -> four fields. The surname is printed again at the end of each row."""
    m = re.match(rf"^(?P<first>.*?)\s*{re.escape(sur)}\s+(?P<country>{'|'.join(COUNTRIES)})\s*(?P<assoc>[A-Z]*)$", who)
    assert m, (who, sur)
    return m["first"].strip(), m["country"], m["assoc"]


def read(mode):
    rows = []
    for ln in text(mode).splitlines():
        m = LINE.match(re.sub(r"\s+", " ", ln.strip()))
        if not m:
            continue
        first, country, assoc = split_who(m["who"], m["sur"])
        mid = m["mid"]
        bowl = re.match(r"^(?:RIGHT|LEFT) ARM (?:Medium Fast|Fast Medium|Fast|Off Spin|Leg Spin|Slow Orthodox|Unorthodox)", mid)
        team = re.search(rf"\b({TEAMS})\b(?:\s+(\d+))?", mid)
        rows.append({"list_no": int(m["no"]), "set_no": int(m["set_no"]), "set": m["set"], "player_name": f"{first} {m['sur']}".strip(), "country": country, "state_association": assoc,
                     "date_of_birth": "-".join(reversed(m["dob"].split("/"))), "age_in_list": int(m["age"]), "role": ROLE[m["role"]], "bats": m["bats"], "bowls": bowl.group(0) if bowl else "",
                     "team_2026": team.group(1) if team else "", "status": m["cua"], "base_lakh": int(m["lakh"]), "base_cr": int(m["lakh"]) / 100})
    return pd.DataFrame(rows)


def main():
    A, B = read("-raw"), read("-table")
    D = A.copy()
    D["overseas"] = D.country != "India"
    D["capped"] = D.status == "Capped"
    n_rows = len(re.findall(r"(?m)^\s*\d+\s+\d+\s+[A-Z]{2,3}\d+\s", text("-raw")))
    last = D.groupby("set_no").set.nunique()
    up = D.set_no.diff().dropna()
    size = D.groupby("set_no").size()
    diff = [] if len(A) != len(B) else [f"{A.player_name[i]}: {c}" for c in A.columns for i in A.index if str(A.at[i, c]).replace(" ", "") != str(B.at[i, c]).replace(" ", "")]
    checks = [("Rows read against rows printed", len(D) == n_rows == int(D.list_no.max()), f"{len(D)} read; {n_rows} printed; last number {int(D.list_no.max())}"),
              ("List numbers run from 1 without a gap", D.list_no.tolist() == list(range(1, len(D) + 1)), f"1 to {int(D.list_no.max())}"),
              ("The two readings of the PDF agree on every field (spaces aside)", len(A) == len(B) and not diff, f"{len(A)} and {len(B)} rows; {len(diff)} differences" + (": " + "; ".join(diff[:8]) if diff else "")),
              ("Each set number has one set name, and sets run in order", bool((last == 1).all() and up.isin([0, 1]).all()), f"{D.set_no.nunique()} sets, {int(size.min())} to {int(size.max())} players in each"),
              ("Reserve prices are official slabs", set(D.base_lakh) <= SLABS, ", ".join(f"₹{k} lakh: {v}" for k, v in D.base_lakh.value_counts().sort_index(ascending=False).items())),
              ("Capped players at ₹75 lakh or more, others at ₹30 to 50 lakh", bool(((D.base_lakh >= 75) == D.capped).all()), f"{int(D.capped.sum())} capped, {int((D.status == 'Uncapped').sum())} uncapped, {int((D.status == 'Associate').sum())} from associate nations"),
              ("No player appears twice", not D.duplicated(["player_name", "date_of_birth"]).any(), f"{len(D)} different players"),
              ("Set names fit the role", bool(all(("BA" in s) == (r == "Batter") and ("AL" in s) == (r == "All-Rounder") and ("WK" in s) == (r == "Wicketkeeper") for s, r in zip(D.set, D.role))), "BA, AL, WK, FA and SP sets")]
    OUT.mkdir(exist_ok=True)
    D.to_csv(OUT / "official_list.csv", index=False)
    L = ["# Reading the official IPL 2027 auction list (Data)", "", f"File: `{PDF.relative_to(ROOT).as_posix()}`, dated 3.12.26 on its own header. SHA-256: `{hashlib.sha256(PDF.read_bytes()).hexdigest()}`.", "",
         f"{len(D)} players: {int((~D.overseas).sum())} Indian and {int(D.overseas.sum())} overseas.", "", "| Check | Result | Status |", "|---|---|---|"]
    L += [f"| {a} | {c} | {'PASS' if b else 'FAIL'} |" for a, b, c in checks]
    (OUT / "LIST_CHECKS.md").write_text("\n".join(L) + "\n", encoding="utf8", newline="\n")
    print("\n".join(L))
    assert all(b for _, b, _ in checks)


if __name__ == "__main__":
    main()
