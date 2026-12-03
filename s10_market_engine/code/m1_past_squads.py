"""M1: the ten squads as they stood before the IPL 2024 auction (19.12.2023) and the IPL 2026 auction (16.12.2025) (Data).

Squad sizes, overseas counts, purses and slots before each auction are on record (inputs/auctions/auction_teams.csv). The names are
rebuilt from other files, and the counts are the check:
  2026: the 2027 retained lists (traded players go back to their 2026 team) plus the players each team released after IPL 2026, less
        what the team bought at the auction, less anyone who was himself on the auction list, less mid-season signings (no IPL 2025
        contract and no IPL 2025 match for the team).
  2024: players who played for the team in IPL 2024 and already had an IPL contract or an IPL match in 2022 or 2023, less the buys and the
        auction list. Men who sat out IPL 2024 (injured, or on the bench all season) cannot be told from released men, so they are missing.
Who is in a squad is a fact known on auction day. Nothing about how a player performed afterwards is used.
The players missing are mostly squad men who never played; they carry no rating, so the strength scores hardly change.
Writes s10_market_engine/out/past_squads.csv and past_squads_check.csv."""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RR_ROOT") or Path(__file__).resolve().parents[2])
for p in (ROOT / "lib", ROOT / "s5_prices" / "code"):
    sys.path.insert(0, str(p))
import pandas as pd  # noqa: E402

import rr_common as rc  # noqa: E402

OUT = ROOT / "s10_market_engine" / "out"
OUT.mkdir(parents=True, exist_ok=True)
TEAM_ID = {1: "CSK", 2: "MI", 3: "RR", 4: "PBKS", 5: "RCB", 7: "DC", 8: "KKR", 242: "SRH", 3508: "GT", 3509: "LSG"}
IPL = {2022: 1358, 2023: 1715, 2024: 2193, 2025: 2725, 2026: 3298}
A, EXT = rc.INPUTS / "auctions", ROOT / "data" / "external"


def load():
    mp = pd.read_csv(ROOT / "s5_prices/out/auction_pid_map.csv")
    m = pd.read_csv(rc.DATA_PACK / "matches.csv", usecols=["match_id", "comp_id"])
    x = pd.read_csv(rc.DATA_PACK / "playing_eleven.csv", usecols=["match_id", "team_id", "player_id", "is_played"])
    x = x[x.is_played.astype(str).str.lower() == "true"].merge(m, on="match_id")
    played = {y: {} for y in IPL}
    for y, c in IPL.items():
        for p, t in x[x.comp_id == c].groupby(["player_id", "team_id"]).size().index:
            played[y].setdefault(int(p), set()).add(TEAM_ID[int(t)])

    def attach(df, src):
        s = mp[mp.source == src].set_index("row").pid
        return df.assign(pid=[s.get(i) for i in df.index])
    au = {y: attach(pd.read_csv(A / f"auction_players_{y}.csv"), f"auction_{y}") for y in (2023, 2024, 2026)}
    mega22 = attach(pd.read_csv(EXT / "ipl_2022_mega_auction.csv"), "mega_2022")
    mega25 = attach(pd.read_csv(EXT / "ipl_2025_mega_auction.csv"), "mega_2025")
    ret25 = attach(pd.read_csv(EXT / "ipl_2025_retentions.csv"), "retention_2025")
    rel = attach(pd.read_csv(EXT / "ipl_2027_released_traded.csv"), "contract_2026")
    return played, au, mega22, mega25, ret25, rel


def ids(s):
    return {int(p) for p in s.dropna()}


def squads_2026(played, au, mega25, ret25, rel):
    ro = pd.read_csv(ROOT / "s4_squad_audit/out/team_rosters_pid.csv").dropna(subset=["pid"])
    home = {int(p): t for p, t, s in zip(rel.pid, rel.team_2026, rel.status) if pd.notna(p)}  # team in 2026 of everyone released or traded
    a = au[2026]
    sold, listed = a[a.status == "sold"], ids(a.pid)
    contract = {}
    for d in (mega25, ret25):
        contract.update({int(p): t for p, t in zip(d.pid, d.team) if pd.notna(p)})
    out = {}
    for t in TEAM_ID.values():
        full = {int(p) for p, q in zip(ro.pid, ro.team) if home.get(int(p), q) == t} | {p for p, q in home.items() if q == t}
        pre = full - ids(sold[sold.team == t].pid) - listed
        out[t] = {p for p in pre if p in contract or t in played[2025].get(p, ())}  # the others joined during IPL 2026
    return out


def squads_2024(played, au, mega22):
    a = au[2024]
    listed = ids(a.pid)
    old = {}
    for d in (mega22, au[2023][au[2023].status == "sold"]):
        old.update({int(p): t for p, t in zip(d.pid, d.team) if pd.notna(p)})
    out = {}
    for t in TEAM_ID.values():
        here = {p for p, q in played[2024].items() if t in q} - ids(a[(a.status == "sold") & (a.team == t)].pid) - listed
        out[t] = {p for p in here if p in old or played[2023].get(p) or played[2022].get(p)}  # the others joined during IPL 2024
    return out


def main():
    played, au, mega22, mega25, ret25, rel = load()
    pl = pd.read_csv(rc.DATA_PACK / "players.csv").set_index("player_id")
    tm = pd.read_csv(A / "auction_teams.csv")
    rows, chk = [], []
    for y, S in ((2024, squads_2024(played, au, mega22)), (2026, squads_2026(played, au, mega25, ret25, rel))):
        t = tm[tm.year == y].set_index("team")
        for k, v in S.items():
            os_ = [p for p in v if pl.nationality.get(p) != "India"]
            chk.append({"auction": y, "team": k, "squad_on_record": int(t.squad_before[k]), "squad_rebuilt": len(v), "overseas_on_record": int(t.overseas_before[k]), "overseas_rebuilt": len(os_),
                        "purse_cr": float(t.purse_before_cr[k]), "slots": int(t.slots_before[k]), "overseas_slots": int(8 - t.overseas_before[k])})
            rows += [{"auction": y, "team": k, "pid": p, "player": pl.player_name.get(p), "overseas": pl.nationality.get(p) != "India"} for p in sorted(v)]
    R, C = pd.DataFrame(rows), pd.DataFrame(chk)
    R.to_csv(OUT / "past_squads.csv", index=False)
    C.to_csv(OUT / "past_squads_check.csv", index=False)
    print(C.to_string(index=False))
    print(C.groupby("auction")[["squad_on_record", "squad_rebuilt", "overseas_on_record", "overseas_rebuilt"]].sum())
    dup = R[R.duplicated(["auction", "pid"], keep=False)]
    print("players in two squads:", len(dup), dup.to_string(index=False) if len(dup) else "")


if __name__ == "__main__":
    main()
