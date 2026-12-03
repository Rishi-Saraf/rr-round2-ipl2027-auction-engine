"""S4c: per-match absence rate of first-choice players (played >= 50% of team matches in an IPL season), IPL 2024-26, by overseas flag."""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import pandas as pd, numpy as np, json
import rr_common as rc
dp = rc.DATA_PACK; IPL = {2193: 2024, 2725: 2025, 3298: 2026}
m = pd.read_csv(dp / "matches.csv", usecols=["match_id", "comp_id", "home_team_id", "away_team_id"]); m = m[m.comp_id.isin(IPL)]
p11 = pd.read_csv(dp / "playing_eleven.csv"); p11 = p11[p11.match_id.isin(m.match_id) & (p11.is_played.astype(str).str.lower() == "true")].merge(m[["match_id", "comp_id"]], on="match_id")
tm = pd.concat([m[["match_id", "comp_id", "home_team_id"]].rename(columns={"home_team_id": "team_id"}), m[["match_id", "comp_id", "away_team_id"]].rename(columns={"away_team_id": "team_id"})]).groupby(["comp_id", "team_id"]).match_id.nunique()
pl = p11.groupby(["player_id", "comp_id", "team_id"]).match_id.nunique().rename("played").reset_index()
pl["tm"] = [tm.loc[(c, t)] for c, t in zip(pl.comp_id, pl.team_id)]
players = pd.read_csv(dp / "players.csv")[["player_id", "nationality"]]
pl = pl.merge(players, on="player_id", how="left"); pl["overseas"] = pl.nationality.ne("India")
fc = pl[pl.played >= 0.5 * pl.tm]
res = {}
for o, g in fc.groupby("overseas"):
    res["overseas" if o else "indian"] = {"player_seasons": int(len(g)), "missed": int((g.tm - g.played).sum()), "team_matches": int(g.tm.sum()),
                                          "absence_rate": round(float((g.tm - g.played).sum() / g.tm.sum()), 4)}
# second method: mean of per-season ratios weighted by team matches (same thing) and unweighted mean for reference
for o, g in fc.groupby("overseas"):
    res["overseas" if o else "indian"]["unweighted_mean"] = round(float((1 - g.played / g.tm).mean()), 4)
json.dump(res, open(rc.V5 / "s4_squad_audit" / "out" / "absence_rates.json", "w"), indent=1)
print(json.dumps(res, indent=1))
