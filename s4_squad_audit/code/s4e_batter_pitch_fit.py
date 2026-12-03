"""S4e: each batter's pitch split (low-scoring C1+C2 vs high-scoring C0+C3), full sample, shrunk by reliability (Model).
Shrink factor = H / (H + k), H = harmonic mean of soft balls in the two groups; k = 430 balls, set so that the shrink factor at
H = 240 matches the split-half full-sample reliability of 0.36 at 120 balls per group per half (Assumption from s4d).
RR value of the split = (RR low-scoring share 0.432 - player's own low-scoring share) x shrunk split, in runs per ball."""
import sys
import numpy as np
import pandas as pd
V = (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))); T = sys.argv[1]
dp = f"{V}/inputs/data_pack"
vc = pd.read_csv(f"{T}/intermediate/venue_clusters.csv"); mt = pd.read_csv(f"{T}/intermediate/match_tier.csv")
mt["venue_tier_key"] = mt.tier.replace({"T20_WC_FM": "T20I_FM", "T20_WC_ASSOC": "T20I_ASSOC"})
mt = mt.merge(vc[["venue_id", "tier", "p_c0", "p_c1", "p_c2", "p_c3", "cluster_id"]].rename(columns={"tier": "venue_tier_key"}), on=["venue_id", "venue_tier_key"], how="left")
for j in range(4): mt[f"p_c{j}"] = mt[f"p_c{j}"].fillna(0.25)
mt["cluster_id"] = mt.cluster_id.fillna(1).astype(int)
b = pd.read_csv(f"{dp}/ball_by_ball (1).csv", usecols=["match_id", "innings", "overid", "striker_id", "runs", "extras_type"])
b = b[b.innings.isin([1, 2]) & b.extras_type.fillna("none").ne("wide")].merge(mt, on="match_id", how="left")
b["phase"] = pd.cut(b.overid, [0, 6, 15, 20], labels=["PP", "MID", "DEATH"]).astype(str)
b["par"] = b.groupby(["tier", "cluster_id", "phase"]).runs.transform("mean"); b["v"] = b.runs - b.par
b["w_low"] = b.p_c1 + b.p_c2; b["w_high"] = b.p_c0 + b.p_c3
g = b.assign(vl=b.v * b.w_low, vh=b.v * b.w_high).groupby("striker_id").agg(nl=("w_low", "sum"), nh=("w_high", "sum"), vl=("vl", "sum"), vh=("vh", "sum"), n=("v", "size"), vt=("v", "sum"))
g["low"] = g.vl / g.nl; g["high"] = g.vh / g.nh; g["split"] = g.low - g.high; g["level"] = g.vt / g.n
g["share_low"] = g.nl / (g.nl + g.nh); H = 2 / (1 / g.nl.clip(lower=1e-9) + 1 / g.nh.clip(lower=1e-9)); g["shrink"] = H / (H + 430.0)
g["split_shrunk"] = g.split * g.shrink
RR_LOW = 0.2236 + 0.2084  # RR 14-game fixture weights for C1 + C2
g["rr_pitch_adj_per_100b"] = 100 * (RR_LOW - g.share_low) * g.split_shrunk
pl = pd.read_csv(f"{dp}/players.csv").set_index("player_id").player_name
g["player"] = g.index.map(pl)
g.round(4).to_csv(f"{V}/s4_squad_audit/out/batter_pitch_split.csv")
names = {6819: "Yashasvi Jaiswal", 50284: "Vaibhav Sooryavanshi", 7260: "Dhruv Jurel", 6423: "Riyan Parag", 8182: "Donovan Ferreira", 152: "Ravindra Jadeja",
         58135: "Tejasvi Singh", 7059: "Nehal Wadhera", 49670: "Vansh Bedi", 19714: "Abishek Porel", 4246: "Nitish Rana", 3782: "Shahrukh Khan", 167: "Ajinkya Rahane", 2367: "Travis Head"}
out = g.loc[[p for p in names if p in g.index]].copy(); out["who"] = ["RR" if p in (6819, 50284, 7260, 6423, 8182, 152) else "Pool" for p in out.index]
cols = ["player", "who", "n", "nl", "nh", "share_low", "level", "low", "high", "split", "shrink", "split_shrunk", "rr_pitch_adj_per_100b"]
print("Runs per ball above par (C1+C2 = low-scoring; C0+C3 = high-scoring)"); print(out[cols].round(3).to_string(index=False))
q = g[g.n >= 300]
print(f"\nAll batters with 300+ balls (n={len(q)}): |RR pitch adjustment| per 100 balls - median {q.rr_pitch_adj_per_100b.abs().median():.2f}, 90th pct {q.rr_pitch_adj_per_100b.abs().quantile(.9):.2f}, max {q.rr_pitch_adj_per_100b.abs().max():.2f}; overall level SD per 100 balls {100*q.level.std():.2f}")
