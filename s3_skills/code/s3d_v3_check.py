"""S3d: check that the rebuilt V3 engine (s3_skills/out/v3_final) reproduces the Checkpoint 1 leaderboards
(inputs/checkpoint1/leaderboards) row for row. Writes s3_skills/out/v3_reproduction_check.csv.
Usage: python3 -I s3d_v3_check.py"""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc

ZIP = rc.INPUTS / "checkpoint1" / "leaderboards"
NEW = rc.V5 / "s3_skills" / "out" / "v3_final"
FILES = ["v3_leaderboard_overall", "v3_leaderboard_scouting", "v3_leaderboard_batting_overall", "v3_leaderboard_bowling_overall",
         "v3_leaderboard_bowl_death", "v3_leaderboard_allrounders"]
COLS = ["value_per_match", "low80", "rank", "rr_best_xii_delta", "consensus_score"]
rows = []
for f in FILES:
    a = pd.read_csv(ZIP / f"{f}.csv"); b = pd.read_csv(NEW / f"{f}.csv")
    m = a.merge(b, on="player_id", suffixes=("_z", "_r"))
    r = {"file": f, "rows zip": len(a), "rows rebuilt": len(b), "matched": len(m)}
    for c in COLS:
        r[f"max |diff| {c}"] = float(np.round((m[c + "_z"] - m[c + "_r"]).abs().max(), 6)) if (c in a.columns and c in b.columns) else np.nan
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(rc.V5 / "s3_skills" / "out" / "v3_reproduction_check.csv", index=False)
print(T.to_string(index=False))
