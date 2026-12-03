"""S3 step 1: engine components at three cutoffs + realized IPL-season slice targets.

Cutoffs (leak-free, as in config.AUCTION_CUTOFFS):
  fold_train : 2024-11-23 (before IPL 2025 auction)  -> target IPL 2025 season
  fold_test  : 2025-12-15 (before IPL 2026 auction)  -> target IPL 2026 season
  prod_2027  : 2026-12-31 (all data, as v4.2)         -> 2027 skills
Usage: python3 -I s3_01_components.py <out_dir>
"""
import sys, pickle, time
from pathlib import Path
OUT = Path(sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import s3_engine as E
import config
import rr_nonlinear_submod_v2 as nl

t0 = time.time()
bbb, matches, comps, players, p11 = nl.load_raw_tables()
pred = pd.read_csv(config.PRED_CSV)
pred_wk_ids = set(pd.to_numeric(pred.loc[pred["role"] == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int)) | set(config.RR_VERIFIED_BACKUP_WK_IDS)

CUTS = {"fold_train": ("2024-11-23", 2025), "fold_test": ("2025-12-15", 2026), "prod_2027": ("2026-12-31", 2027)}
res = {}
for tag, (cut, season) in CUTS.items():
    b_tr, m_tr, p_tr, max_d = nl.slice_by_cutoff(bbb, matches, p11, cut)
    assert max_d <= pd.Timestamp(cut), "leak"
    U, ks, meta, COMP = E.build_components(b_tr, p_tr, players, pred_wk_ids, target_season=season)
    res[tag] = dict(cutoff=cut, season=season, max_date=str(max_d.date()), U=U, ks=ks, COMP=COMP, n_deliv=len(b_tr))
    print(f"{tag}: cutoff {cut}, max date {max_d.date()}, deliveries {len(b_tr)}, U {U.shape} ({time.time()-t0:.0f}s)")

# Reproduction check against the v4.2 U rebuilt on 02.12.2026
st = pickle.load(open((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/inputs/engine/engine_state.pkl", "rb"))
U0 = st["U"]; U1 = res["prod_2027"]["U"]
same_idx = U0.index.equals(U1.index)
maxdiff = float((U0[E.SKILL_KEYS] - U1.loc[U0.index, E.SKILL_KEYS]).abs().max().max())
print(f"Reproduction: same index {same_idx}, max abs diff {maxdiff}")
res["_repro"] = dict(same_index=bool(same_idx), max_abs_diff=maxdiff)


def realized_targets(season, w_phase, lo, hi):
    """Realized per-ball value in each slice for one IPL season, par from that season (same definitions as the engine)."""
    s = bbb[(bbb["tier"] == "IPL") & (bbb["match_date"] > pd.Timestamp(lo)) & (bbb["match_date"] <= pd.Timestamp(hi))].copy()
    assert s["year"].nunique() == 1 and int(s["year"].iloc[0]) == season, s["year"].unique()
    s["w_val"] = s["phase"].map(w_phase)
    s["is_spin"] = s["pace_or_spin"].fillna("").str.contains("spin", case=False)
    s["is_pace"] = ~s["is_spin"]
    bf = s[s["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby("phase")["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby("phase")["is_bat_out"].transform("mean")
    bf["v"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])
    s["par_br"] = s.groupby("phase")["bwl_runs"].transform("sum") / np.maximum(s.groupby("phase")["is_legal"].transform("sum"), 1)
    s["par_bw"] = s.groupby("phase")["is_bwl_wkt"].transform("sum") / np.maximum(s.groupby("phase")["is_legal"].transform("sum"), 1)
    s["v"] = (np.where(s["is_legal"] == 1, s["par_br"], 0.0) - s["bwl_runs"]) + s["w_val"] * (s["is_bwl_wkt"] - np.where(s["is_legal"] == 1, s["par_bw"], 0.0))
    masks = {
        "bat_pp": (bf, bf["phase"] == "PP", "striker_id", "is_ball_faced"),
        "bat_mid_pace": (bf, (bf["phase"] == "MID") & bf["is_pace"], "striker_id", "is_ball_faced"),
        "bat_mid_spin": (bf, (bf["phase"] == "MID") & bf["is_spin"], "striker_id", "is_ball_faced"),
        "bat_death": (bf, bf["phase"] == "DEATH", "striker_id", "is_ball_faced"),
        "bowl_pp_pace": (s, (s["phase"] == "PP") & s["is_pace"], "bowler_id", "is_legal"),
        "bowl_mid_spin": (s, (s["phase"] == "MID") & s["is_spin"], "bowler_id", "is_legal"),
        "bowl_mid_pace": (s, (s["phase"] == "MID") & s["is_pace"], "bowler_id", "is_legal"),
        "bowl_death": (s, s["phase"] == "DEATH", "bowler_id", "is_legal"),
    }
    out = {}
    for sk, (d, m, idc, ballc) in masks.items():
        g = d[m].groupby(idc).agg(n=(ballc, "sum"), v=("v", "sum"), matches=("match_id", "nunique"))
        g["rate"] = g["v"] / np.maximum(g["n"], 1)
        g["per_match"] = g["v"] / np.maximum(g["matches"], 1)
        out[sk] = g
    return out, s["match_date"].min(), s["match_date"].max()

for tag, lo, hi in [("fold_train", "2024-11-23", "2025-07-31"), ("fold_test", "2025-12-15", "2026-07-31")]:
    tg, dmin, dmax = realized_targets(res[tag]["season"], res[tag]["COMP"]["_meta"]["w_phase"], lo, hi)
    assert dmin > pd.Timestamp(res[tag]["cutoff"]), "target overlaps training"
    res[tag]["targets"] = tg
    res[tag]["target_window"] = (str(dmin.date()), str(dmax.date()))
    print(f"{tag} targets IPL {res[tag]['season']}: {dmin.date()} to {dmax.date()}; players >=60 balls per slice: "
          + ", ".join(f"{k} {int((v['n']>=60).sum())}" for k, v in tg.items()))

ages = pd.to_datetime(players.set_index("player_id")["date_of_birth"], errors="coerce")
res["_dob"] = ages
res["_names"] = players.set_index("player_id")["player_name"]
pickle.dump(res, open(OUT / "cache" / "components.pkl", "wb"))
print(f"saved ({time.time()-t0:.0f}s)")
