#!/usr/bin/env python3
"""S2.01  Phase-usage and delivery-style shares from the data pack.

The S2 feature vectors carry no phase-usage shares (v4.1 used share_pp / share_mid /
share_death, which are not in batters_vectors.csv or bowlers_vectors.csv). This script
counts them from ball_by_ball with the SAME ball definitions as the vector builder
(build_r2_vectors.py, read-only reference):
  - innings 1 and 2 only
  - ball faced  = not a wide                       (batters)
  - legal ball  = not a wide and not a no-ball     (bowlers; no-ball = extras_type in {Overstep, other})
  - phase       = PP overs 1-6, MID 7-15, DEATH 16-20

Counts are summed first, then divided (PLAN rule 6). A light empirical-Bayes shrink
towards the pooled share (k = 30 balls) is stored beside each raw share for use with
small samples; the raw counts are kept so every share can be re-derived.

Usage: python3 -I s2_01_usage_features.py <ball_by_ball.csv> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BBB = Path(sys.argv[1])
OUT = Path(sys.argv[2])
K_SHRINK = 30.0

cols = ["match_id", "innings", "overid", "striker_id", "bowler_id", "extras_type",
        "pace_or_spin", "delivery_style", "bowling_type"]
bbb = pd.read_csv(BBB, usecols=cols, low_memory=False)
n_raw = len(bbb)
bbb = bbb[bbb["innings"].isin([1, 2])].copy()
ext = bbb["extras_type"].fillna("")
bbb["is_wide"] = (ext == "wide")
bbb["is_noball"] = ext.isin(["Overstep", "other"])
bbb["phase"] = np.where(bbb["overid"] <= 6, "PP", np.where(bbb["overid"] <= 15, "MID", "DEATH"))


def shrink(num, den, prior, k=K_SHRINK):
    return (num + k * prior) / (den + k)


# ---------------- batters: balls faced by phase ----------------
bf = bbb[~bbb["is_wide"]]
bat = bf.pivot_table(index="striker_id", columns="phase", values="match_id", aggfunc="count", fill_value=0)
bat = bat.reindex(columns=["PP", "MID", "DEATH"], fill_value=0)
bat.columns = ["bf_pp", "bf_mid", "bf_death"]
bat["bf_total"] = bat.sum(axis=1)
pooled = bat[["bf_pp", "bf_mid", "bf_death"]].sum() / bat["bf_total"].sum()
for ph in ["pp", "mid", "death"]:
    bat[f"share_{ph}_raw"] = bat[f"bf_{ph}"] / bat["bf_total"]
    bat[f"share_{ph}"] = shrink(bat[f"bf_{ph}"], bat["bf_total"], pooled[f"bf_{ph}"])
bat.index.name = "pid"
bat.reset_index().to_csv(OUT / "usage_bat_from_pack.csv", index=False)

# ---------------- bowlers: legal balls by phase + delivery-style mix ----------------
lb = bbb[(~bbb["is_wide"]) & (~bbb["is_noball"])].copy()
bwl = lb.pivot_table(index="bowler_id", columns="phase", values="match_id", aggfunc="count", fill_value=0)
bwl = bwl.reindex(columns=["PP", "MID", "DEATH"], fill_value=0)
bwl.columns = ["lb_pp", "lb_mid", "lb_death"]
bwl["lb_total"] = bwl.sum(axis=1)
bwl["pace_or_spin_pack"] = lb.groupby("bowler_id")["pace_or_spin"].agg(lambda s: s.mode().iat[0] if s.notna().any() else np.nan)
bwl["bowling_type_pack"] = lb.groupby("bowler_id")["bowling_type"].agg(lambda s: s.mode().iat[0] if s.notna().any() else np.nan)

STYLE_SETS = {
    # pace
    "swing_style_pct": {"Inswing", "Out Swing", "Reverse Swing In", "Reverse Swing Out"},
    "seam_style_pct": {"Seamed In", "Seamed Out"},
    "slower_ball_pct": {"Off Cutter", "Leg Cut", "Back of Hand", "Slow Ball", "Knuckle", "Slow Bouncer"},
    "bouncer_style_pct": {"Bouncer"},
    # spin
    "wrist_style_pct": {"Leg Break", "Googly", "Flipper", "Chinaman", "Top Spin"},
    "wrong_un_pct": {"Googly", "Doosra", "Carrom"},
    "arm_ball_pct": {"Arm ball", "Slider", "Quicker Ball"},
}
ds = lb["delivery_style"]
lb["has_style"] = ds.notna()
g = lb.groupby("bowler_id")
bwl["styled_balls"] = g["has_style"].sum()
for name, s in STYLE_SETS.items():
    lb[name] = ds.isin(s)
    bwl[name + "_n"] = g[name].sum()

# Priors (sum counts then divide): phase shares shrink towards the pace / spin pool;
# delivery-style shares shrink towards the player's own bowling type (e.g. a 20-ball leg-spinner
# shrinks towards leg-spinners, not towards all spinners), falling back to pace / spin if the
# type is missing.
for grp in ["Pace", "Spin"]:
    m = bwl["pace_or_spin_pack"] == grp
    tot = bwl.loc[m, "lb_total"].sum()
    for ph in ["pp", "mid", "death"]:
        prior = bwl.loc[m, f"lb_{ph}"].sum() / tot
        bwl.loc[m, f"share_{ph}_raw"] = bwl.loc[m, f"lb_{ph}"] / bwl.loc[m, "lb_total"]
        bwl.loc[m, f"share_{ph}"] = shrink(bwl.loc[m, f"lb_{ph}"], bwl.loc[m, "lb_total"], prior)
    st_grp = bwl.loc[m, "styled_balls"].sum()
    for name in STYLE_SETS:
        grp_prior = bwl.loc[m, name + "_n"].sum() / st_grp
        bt = bwl.loc[m, "bowling_type_pack"]
        bt_n = bwl.loc[m].groupby("bowling_type_pack")[name + "_n"].sum()
        bt_d = bwl.loc[m].groupby("bowling_type_pack")["styled_balls"].sum()
        prior = bt.map(bt_n / bt_d).fillna(grp_prior)
        den = bwl.loc[m, "styled_balls"]
        bwl.loc[m, name + "_raw"] = np.where(den > 0, bwl.loc[m, name + "_n"] / den.where(den > 0, 1), np.nan)
        bwl.loc[m, name] = shrink(bwl.loc[m, name + "_n"], den, prior)
        bwl.loc[m, name + "_prior"] = prior
bwl.index.name = "pid"
bwl.reset_index().to_csv(OUT / "usage_bowl_from_pack.csv", index=False)

print(f"rows read {n_raw}; innings 1-2 rows {len(bbb)}; balls faced {len(bf)}; legal balls {len(lb)}")
print(f"batters {len(bat)}; bowlers {len(bwl)}")
print("pooled batter phase shares", pooled.round(4).to_dict())
