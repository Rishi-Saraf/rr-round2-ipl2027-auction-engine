"""S4b: player availability = share of his IPL team's matches he played, IPL 2025-26, in seasons where he appeared at least once
for that team (Data). Shrunk to the league mean with k = 7 team matches (Assumption) so a short stint does not dominate.
Players with no IPL 2025-26 appearance get the league mean for their group (overseas / Indian) and are flagged."""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc

OUT = rc.V5 / "s4_squad_audit" / "out"
dp = rc.DATA_PACK
IPL = {2725: 2025, 3298: 2026}
m = pd.read_csv(dp / "matches.csv", usecols=["match_id", "comp_id", "home_team_id", "away_team_id"])
m = m[m.comp_id.isin(IPL)]
p11 = pd.read_csv(dp / "playing_eleven.csv")
p11 = p11[p11.match_id.isin(m.match_id) & (p11.is_played.astype(str).str.lower() == "true")].merge(m[["match_id", "comp_id"]], on="match_id")
team_m = pd.concat([m[["match_id", "comp_id", "home_team_id"]].rename(columns={"home_team_id": "team_id"}),
                    m[["match_id", "comp_id", "away_team_id"]].rename(columns={"away_team_id": "team_id"})]).groupby(["comp_id", "team_id"]).match_id.nunique()
pl = p11.groupby(["player_id", "comp_id", "team_id"]).match_id.nunique().rename("played").reset_index()
pl["team_matches"] = [team_m.loc[(c, t)] for c, t in zip(pl.comp_id, pl.team_id)]
agg = pl.groupby("player_id")[["played", "team_matches"]].sum()
K = 7.0
pool = pd.read_csv(rc.V5 / "s0_setup" / "out" / "pool_2027.csv")
rost = pd.read_csv(rc.V5 / "s4_squad_audit" / "out" / "team_rosters_pid.csv").dropna(subset=["pid"])
os_flag = {int(p): bool(o) for p, o in zip(rost.pid, rost.overseas)}
os_flag.update({int(p): bool(o) for p, o in zip(pool.pid.dropna(), pool[pool.pid.notna()].overseas)})
agg["overseas"] = [os_flag.get(int(p), np.nan) for p in agg.index]
# league means among regulars (>= 10 team matches)
reg = agg[agg.team_matches >= 10]
means = {True: reg[reg.overseas == True].played.sum() / reg[reg.overseas == True].team_matches.sum(),
         False: reg[reg.overseas == False].played.sum() / reg[reg.overseas == False].team_matches.sum()}
agg["raw_avail"] = agg.played / agg.team_matches
agg["avail"] = [(r.played + K * means.get(bool(r.overseas) if r.overseas == r.overseas else False, means[False])) / (r.team_matches + K) for _, r in agg.iterrows()]
ids = set(int(p) for p in rost.pid) | set(int(p) for p in pool.pid.dropna())
rows = []
for pid in sorted(ids):
    o = os_flag.get(pid, False)
    if pid in agg.index:
        r = agg.loc[pid]; rows.append({"pid": pid, "overseas": o, "played": int(r.played), "team_matches": int(r.team_matches),
                                       "raw_avail": round(r.raw_avail, 4), "avail": round(r.avail, 4), "source": "IPL 2025-26"})
    else:
        rows.append({"pid": pid, "overseas": o, "played": 0, "team_matches": 0, "raw_avail": np.nan, "avail": round(means[bool(o)], 4), "source": "no IPL 2025-26: league mean"})
av = pd.DataFrame(rows); av.to_csv(OUT / "availability.csv", index=False)
rr = av[av.pid.isin(rc.RR_IDS)].copy(); rr["player"] = rr.pid.map(rc.RR_IDS)
print(f"League means (regulars): overseas {means[True]:.3f}, Indian {means[False]:.3f}")
print(rr.sort_values("avail")[["player", "overseas", "played", "team_matches", "raw_avail", "avail", "source"]].to_string(index=False))
