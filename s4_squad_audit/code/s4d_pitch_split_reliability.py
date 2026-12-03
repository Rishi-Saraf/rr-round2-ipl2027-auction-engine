"""S4d: is a player's pitch-type split (bowler-friendly vs flat) a stable trait or noise? (Data + Model)
Pitch clusters: the user's own venue clustering (build_r2_vectors.py, rebuilt: venue_clusters_rebuilt.csv).
Groups: low-scoring = C1 (first-innings mean 159.5) + C2 (143.0); high-scoring = C0 (197.1) + C3 (178.5); soft GMM weights.
Batting value per ball = runs - par, par = mean batter runs per ball faced for the same tier, hard cluster and phase.
Bowling value per legal ball = par - bowler runs (same par construction). Split-half: odd vs even match_id; and 2022-24 vs 2025-26.
Reliability of the split (low minus high) vs reliability of the overall level, with Spearman-Brown correction."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
V = (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))); T = sys.argv[1]
dp = f"{V}/inputs/data_pack"
vc = pd.read_csv(f"{T}/intermediate/venue_clusters.csv"); mt = pd.read_csv(f"{T}/intermediate/match_tier.csv", parse_dates=["match_date"])
mt["venue_tier_key"] = mt.tier.replace({"T20_WC_FM": "T20I_FM", "T20_WC_ASSOC": "T20I_ASSOC"})
mt = mt.merge(vc[["venue_id", "tier", "p_c0", "p_c1", "p_c2", "p_c3", "cluster_id"]].rename(columns={"tier": "venue_tier_key"}), on=["venue_id", "venue_tier_key"], how="left")
for j in range(4):
    mt[f"p_c{j}"] = mt[f"p_c{j}"].fillna(0.25)
mt["cluster_id"] = mt.cluster_id.fillna(1).astype(int)
b = pd.read_csv(f"{dp}/ball_by_ball (1).csv", usecols=["match_id", "innings", "overid", "striker_id", "bowler_id", "runs", "extras1_runs", "extras_type"])
b = b[b.innings.isin([1, 2])].merge(mt, on="match_id", how="left")
et = b.extras_type.fillna("none"); wide = et.eq("wide"); nb = et.isin(["Overstep", "other"])
b["phase"] = pd.cut(b.overid, [0, 6, 15, 20], labels=["PP", "MID", "DEATH"]).astype(str)
b["w_low"] = b.p_c1 + b.p_c2; b["w_high"] = b.p_c0 + b.p_c3
b["half"] = (b.match_id % 2); b["era"] = np.where(b.match_date.dt.year <= 2024, 0, 1)
bat = b[~wide].copy()
bat["par"] = bat.groupby(["tier", "cluster_id", "phase"]).runs.transform("mean"); bat["v"] = bat.runs - bat.par
bw = b[~(wide | nb)].copy(); b["bowler_runs"] = b.runs + b.extras1_runs.where(wide | nb, 0)
bw = b.copy(); bw["par"] = bw.groupby(["tier", "cluster_id", "phase"]).bowler_runs.transform("mean"); bw["v"] = bw.par - bw.bowler_runs
bw = bw[~(wide | nb)]  # count legal balls; wides/no-ball runs sit in par and in the ball before (approximation, stated)


def per_player(d, key, split):
    g = []
    for s in (0, 1):
        x = d[d[split] == s]
        agg = x.assign(vl=x.v * x.w_low, vh=x.v * x.w_high).groupby(key).agg(nl=("w_low", "sum"), nh=("w_high", "sum"), vl=("vl", "sum"), vh=("vh", "sum"), n=("v", "size"), vt=("v", "sum"))
        agg["low"] = agg.vl / agg.nl; agg["high"] = agg.vh / agg.nh; agg["diff"] = agg.low - agg.high; agg["lvl"] = agg.vt / agg.n
        g.append(agg.add_suffix(f"_{s}"))
    return g[0].join(g[1], how="inner")


rows = []
for who, d, key in [("Batters", bat, "striker_id"), ("Bowlers", bw, "bowler_id")]:
    for split in ["half", "era"]:
        for mn in (60, 120):
            P = per_player(d, key, split)
            P = P[(P.nl_0 >= mn) & (P.nh_0 >= mn) & (P.nl_1 >= mn) & (P.nh_1 >= mn)]
            if len(P) < 20:
                continue
            r_d = pearsonr(P.diff_0, P.diff_1).statistic; r_l = pearsonr(P.lvl_0, P.lvl_1).statistic
            rows.append({"players": who, "split": "odd vs even matches" if split == "half" else "2022-24 vs 2025-26", "min_balls_each_group_each_half": mn, "n_players": len(P),
                         "r_split_low_minus_high": round(r_d, 3), "rho_split": round(spearmanr(P.diff_0, P.diff_1).statistic, 3),
                         "reliability_split_full_sample": round(2 * r_d / (1 + r_d), 3) if r_d > -1 else np.nan,
                         "r_overall_level": round(r_l, 3), "reliability_level_full_sample": round(2 * r_l / (1 + r_l), 3)})
R = pd.DataFrame(rows); R.to_csv(f"{V}/s4_squad_audit/out/pitch_split_reliability.csv", index=False); print(R.to_string(index=False))
