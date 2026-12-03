import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import config
#!/usr/bin/env python3
"""Milestone 1: Verify fixed data rules and reproduce all reference constants
(W(phase), Method-of-Moments k, domestic debut carry-over slopes, and split-half reliability)
strictly from the RR Round 2 data pack.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

DATA_DIR = config.DATA_DIR

BOWLER_WKT_TYPES = {"Caught", "Bowled", "LBW", "Stump", "Hit Wicket"}
NB_TYPES = {"Overstep", "other"}

def classify_tier(comp_name: str) -> str:
    n = str(comp_name).lower()
    if "ipl" in n:
        return "IPL"
    if "world cup" in n or "t20 wc" in n:
        return "T20_WC"
    if "t20i" in n or "international" in n or "tour of" in n or "tri-series" in n or "asia cup" in n:
        return "T20I"
    if any(k in n for k in ["big bash", "bbl", "cpl", "caribbean", "sa20", "psl", "pakistan super", "hundred", "vitality", "blast", "ilt20", "mlc", "major league", "bpl", "lpl", "super smash"]):
        return "MAJOR_T20"
    if "syed mushtaq" in n or "smat" in n:
        return "SMAT"
    return "STATE_OTHER"

def load_clean_bbb(cutoff_date: str | None = None):
    comps = pd.read_csv(DATA_DIR / "comps.csv")
    comps["tier"] = comps["comp_name"].apply(classify_tier)
    matches = pd.read_csv(DATA_DIR / "matches.csv")
    matches["match_date"] = pd.to_datetime(matches["match_date"], errors="coerce")
    matches["year"] = matches["match_date"].dt.year
    matches = matches.merge(comps[["comp_id", "comp_name", "tier"]], on="comp_id", how="left")
    if cutoff_date is not None:
        matches = matches[matches["match_date"] <= pd.Timestamp(cutoff_date)].copy()
    valid_mids = set(matches["match_id"].unique())

    bbb = pd.read_csv(DATA_DIR / "ball_by_ball (1).csv", low_memory=False)
    bbb = bbb[bbb["match_id"].isin(valid_mids) & bbb["innings"].isin([1, 2])].copy()
    bbb = bbb.merge(
        matches[["match_id", "comp_id", "comp_name", "tier", "match_date", "year", "venue_id", "win_team_id", "first_inn_revised_overs", "second_inn_revised_overs", "revised_target"]],
        on="match_id", how="left"
    )

    et = bbb["extras_type"].fillna("")
    bbb["is_wide"] = (et == "wide").astype(int)
    bbb["is_nb"] = et.isin(NB_TYPES).astype(int)
    bbb["is_ball_faced"] = (bbb["is_wide"] == 0).astype(int)
    bbb["is_legal"] = ((bbb["is_wide"] == 0) & (bbb["is_nb"] == 0)).astype(int)

    bbb["bat_runs"] = bbb["runs"].fillna(0).astype(float)
    bbb["bwl_runs"] = bbb["bat_runs"] + np.where(
        (bbb["is_wide"] == 1) | (bbb["is_nb"] == 1),
        bbb["extras1_runs"].fillna(0).astype(float),
        0.0
    )
    bbb["total_ball_runs"] = bbb["bat_runs"] + bbb["extras1_runs"].fillna(0).astype(float) + bbb["extras_2_runs"].fillna(0).astype(float)

    dt = bbb["dismissal_type"].fillna("")
    bbb["is_bwl_wkt"] = ((bbb["is_wicket"] == 1) & dt.isin(BOWLER_WKT_TYPES)).astype(int)
    bbb["is_bat_out"] = ((bbb["is_wicket"] == 1) & (dt != "Absent hurt")).astype(int)

    bbb["phase"] = np.where(bbb["overid"] <= 6, "PP", np.where(bbb["overid"] <= 15, "MID", "DEATH"))
    return bbb, matches, comps

def measure_wicket_values(bbb: pd.DataFrame) -> dict:
    """Measure IPL run expectancy W(phase) = E[runs_rem | before wkt] - E[runs_rem | after wkt]
    from IPL 1st innings (non-rain-shortened) empirical DP / state averages."""
    ipl1 = bbb[(bbb["tier"] == "IPL") & (bbb["innings"] == 1) & (bbb["first_inn_revised_overs"].isna())].copy()
    ipl1 = ipl1.sort_values(["match_id", "innings_ball_num"])
    # Compute cumulative legal balls and wickets before each ball, and remaining runs in innings
    ipl1["inn_total"] = ipl1.groupby("match_id")["total_ball_runs"].transform("sum")
    ipl1["cum_runs_after"] = ipl1.groupby("match_id")["total_ball_runs"].cumsum()
    ipl1["cum_runs_before"] = ipl1["cum_runs_after"] - ipl1["total_ball_runs"]
    ipl1["runs_rem_before"] = ipl1["inn_total"] - ipl1["cum_runs_before"]
    ipl1["runs_rem_after"] = ipl1["inn_total"] - ipl1["cum_runs_after"]

    ipl1["cum_legal_after"] = ipl1.groupby("match_id")["is_legal"].cumsum()
    ipl1["cum_legal_before"] = ipl1["cum_legal_after"] - ipl1["is_legal"]
    ipl1["balls_left_after"] = np.clip(120 - ipl1["cum_legal_after"], 0, 120)

    ipl1["wkts_after"] = ipl1.groupby("match_id")["is_bat_out"].cumsum()
    ipl1["wkts_before"] = ipl1["wkts_after"] - ipl1["is_bat_out"]
    ipl1["wkts_left_before"] = np.clip(10 - ipl1["wkts_before"], 0, 10)
    ipl1["wkts_left_after"] = np.clip(10 - ipl1["wkts_after"], 0, 10)

    # Fit smooth expected runs remaining by (over_bucket, wkts_left) using IPL 1st innings
    # Use exact overid (1..20) and wkts_left (1..10) empirical table, with monotone smoothing
    state = ipl1.groupby(["overid", "wkts_left_before"])["runs_rem_before"].agg(["mean", "count"]).reset_index()
    # For each wicket event in IPL innings 1, compare E[runs_rem | overid, wkts_left_before] - E[runs_rem | overid, wkts_left_before - 1]
    piv = state.pivot(index="overid", columns="wkts_left_before", values="mean")
    piv[0] = 0.0
    # Interpolate any sparse low-wicket cells along wkts_left
    piv = piv.reindex(columns=range(0, 11)).interpolate(axis=1, limit_direction="both")

    w_events = ipl1[ipl1["is_bat_out"] == 1].copy()
    diffs = []
    for _, r in w_events.iterrows():
        ov = int(r["overid"])
        wl = int(r["wkts_left_before"])
        if 1 <= wl <= 10 and ov in piv.index:
            d = piv.loc[ov, wl] - piv.loc[ov, wl - 1]
            diffs.append((r["phase"], max(d, 0.0)))
    wdf = pd.DataFrame(diffs, columns=["phase", "w_val"])
    res = wdf.groupby("phase")["w_val"].mean().to_dict()
    return res

def mom_k_rate(num: np.ndarray, den: np.ndarray, min_den: int = 30) -> float:
    """Method-of-Moments empirical Bayes prior sample size k = sigma_within^2 / tau_between^2."""
    mask = den >= min_den
    y = num[mask] / den[mask]
    n = den[mask].astype(float)
    if len(y) < 10:
        return np.nan
    mu = np.sum(num[mask]) / np.sum(n)
    # Within-player variance per ball: estimated from residual / Bernoulli or per-ball variance
    # Exact DerSimonian-Laird / MoM for rate y_i with Var(y_i | theta_i) = s2 / n_i
    return mu, y, n

def measure_mom_k(bbb: pd.DataFrame):
    """Measure Method-of-Moments k for batting runs, batting dismissals, bowling runs, bowling wickets on IPL."""
    ipl = bbb[bbb["tier"] == "IPL"].copy()
    # Par runs per ball faced / legal ball by (year, phase)
    bf = ipl[ipl["is_ball_faced"] == 1].copy()
    par_bat = bf.groupby(["year", "phase"])["bat_runs"].transform("mean")
    bf["rae"] = bf["bat_runs"] - par_bat

    lb = ipl[ipl["is_legal"] == 1].copy()
    par_bwl = ipl.groupby(["year", "phase"])["bwl_runs"].transform("sum") / np.maximum(ipl.groupby(["year", "phase"])["is_legal"].transform("sum"), 1)
    ipl["par_bwl"] = par_bwl
    # Per-ball variance of rae and bwl_runs_vs_par
    s2_bat_r = bf["rae"].var(ddof=1)
    # Aggregate by striker (all IPL)
    gb = bf.groupby("striker_id").agg(n=("is_ball_faced", "sum"), s=("rae", "sum"))
    gb = gb[gb["n"] >= 60]
    y = gb["s"] / gb["n"]
    w = gb["n"].values.astype(float)
    mu = np.sum(w * y) / np.sum(w)
    Q = np.sum(w * (y - mu) ** 2)
    df = len(y) - 1
    denom = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2_bat_r = max((Q - df * s2_bat_r) / denom, 1e-8)
    k_bat_r = s2_bat_r / tau2_bat_r

    # Batting dismissals per ball faced
    outs = ipl[ipl["is_bat_out"] == 1].groupby("dismissed_player_id").size()
    gb["outs"] = gb.index.map(outs).fillna(0)
    p_out = gb["outs"].sum() / gb["n"].sum()
    s2_bat_w = p_out * (1.0 - p_out)
    yw = gb["outs"] / gb["n"]
    Qw = np.sum(w * (yw - p_out) ** 2)
    tau2_bat_w = max((Qw - df * s2_bat_w) / denom, 1e-8)
    k_bat_w = s2_bat_w / tau2_bat_w

    # Bowling runs saved per legal ball (note: aggregate all balls for bowler runs, divide by legal balls)
    # Compute bowler runs vs par per legal ball
    ipl["bwl_r_above_par"] = ipl["bwl_runs"] - np.where(ipl["is_legal"] == 1, ipl["par_bwl"], 0.0)
    s2_bwl_r = ipl.loc[ipl["is_legal"] == 1, "bwl_r_above_par"].var(ddof=1)
    gw = ipl.groupby("bowler_id").agg(n=("is_legal", "sum"), s=("bwl_r_above_par", "sum"), wkts=("is_bwl_wkt", "sum"))
    gw = gw[gw["n"] >= 60]
    yb = gw["s"] / gw["n"]
    wb = gw["n"].values.astype(float)
    mub = np.sum(wb * yb) / np.sum(wb)
    Qb = np.sum(wb * (yb - mub) ** 2)
    dfb = len(yb) - 1
    denomb = np.sum(wb) - np.sum(wb ** 2) / np.sum(wb)
    tau2_bwl_r = max((Qb - dfb * s2_bwl_r) / denomb, 1e-8)
    k_bwl_r = s2_bwl_r / tau2_bwl_r

    # Bowling wickets per legal ball
    p_wkt = gw["wkts"].sum() / gw["n"].sum()
    s2_bwl_w = p_wkt * (1.0 - p_wkt)
    ywk = gw["wkts"] / gw["n"]
    Qwk = np.sum(wb * (ywk - p_wkt) ** 2)
    tau2_bwl_w = max((Qwk - dfb * s2_bwl_w) / denomb, 1e-8)
    k_bwl_w = s2_bwl_w / tau2_bwl_w

    return {
        "k_bat_runs": k_bat_r,
        "k_bat_outs": k_bat_w,
        "k_bwl_runs": k_bwl_r,
        "k_bwl_wkts": k_bwl_w,
    }

def measure_split_half(bbb: pd.DataFrame):
    """Within-season split-half Spearman correlation (odd vs even match_id) on IPL."""
    ipl = bbb[bbb["tier"] == "IPL"].copy()
    ipl["half"] = ipl["match_id"] % 2
    bf = ipl[ipl["is_ball_faced"] == 1].copy()
    bf["rae"] = bf["bat_runs"] - bf.groupby(["year", "phase"])["bat_runs"].transform("mean")
    ipl["par_bwl"] = ipl.groupby(["year", "phase"])["bwl_runs"].transform("sum") / np.maximum(ipl.groupby(["year", "phase"])["is_legal"].transform("sum"), 1)
    ipl["bwl_rap"] = ipl["bwl_runs"] - np.where(ipl["is_legal"] == 1, ipl["par_bwl"], 0.0)

    res = {}
    for yr in [2024, 2025, 2026]:
        # Batting
        b_yr = bf[bf["year"] == yr]
        h0 = b_yr[b_yr["half"] == 0].groupby("striker_id").agg(n=("is_ball_faced", "sum"), r=("rae", "sum"))
        h1 = b_yr[b_yr["half"] == 1].groupby("striker_id").agg(n=("is_ball_faced", "sum"), r=("rae", "sum"))
        m = h0.join(h1, lsuffix="_0", rsuffix="_1", how="inner")
        m = m[(m["n_0"] >= 30) & (m["n_1"] >= 30)]
        r_bat_r = spearmanr(m["r_0"] / m["n_0"], m["r_1"] / m["n_1"]).statistic if len(m) >= 15 else np.nan
        # Batting outs
        o_yr = ipl[(ipl["year"] == yr) & (ipl["is_bat_out"] == 1)]
        o0 = o_yr[o_yr["half"] == 0].groupby("dismissed_player_id").size()
        o1 = o_yr[o_yr["half"] == 1].groupby("dismissed_player_id").size()
        m["o_0"] = m.index.map(o0).fillna(0)
        m["o_1"] = m.index.map(o1).fillna(0)
        r_bat_w = spearmanr(m["o_0"] / m["n_0"], m["o_1"] / m["n_1"]).statistic if len(m) >= 15 else np.nan

        # Bowling
        w_yr = ipl[ipl["year"] == yr]
        w0 = w_yr[w_yr["half"] == 0].groupby("bowler_id").agg(n=("is_legal", "sum"), r=("bwl_rap", "sum"), wk=("is_bwl_wkt", "sum"))
        w1 = w_yr[w_yr["half"] == 1].groupby("bowler_id").agg(n=("is_legal", "sum"), r=("bwl_rap", "sum"), wk=("is_bwl_wkt", "sum"))
        mw = w0.join(w1, lsuffix="_0", rsuffix="_1", how="inner")
        mw = mw[(mw["n_0"] >= 30) & (mw["n_1"] >= 30)]
        r_bwl_r = spearmanr(mw["r_0"] / mw["n_0"], mw["r_1"] / mw["n_1"]).statistic if len(mw) >= 15 else np.nan
        r_bwl_w = spearmanr(mw["wk_0"] / mw["n_0"], mw["wk_1"] / mw["n_1"]).statistic if len(mw) >= 15 else np.nan
        res[yr] = {
            "bat_runs_sh": round(r_bat_r, 3),
            "bat_outs_sh": round(r_bat_w, 3),
            "bwl_runs_sh": round(r_bwl_r, 3),
            "bwl_wkts_sh": round(r_bwl_w, 3),
            "n_bat": len(m), "n_bwl": len(mw)
        }
    return res

if __name__ == "__main__":
    bbb, matches, comps = load_clean_bbb()
    print(f"Loaded {len(bbb):,} balls across {matches['match_id'].nunique():,} matches (tiers: {bbb['tier'].value_counts().to_dict()})")
    w_vals = measure_wicket_values(bbb)
    print("\n--- W(phase) IPL Run Expectancy (Ref: PP=14.1, MID=6.8, DEATH=1.9) ---")
    for ph in ["PP", "MID", "DEATH"]:
        print(f"  {ph}: {w_vals.get(ph, np.nan):.2f}")
    ks = measure_mom_k(bbb)
    print("\n--- Method-of-Moments k (Ref: bat_r=160, bat_w=831, bwl_r=272, bwl_w=3336) ---")
    for k, v in ks.items():
        print(f"  {k}: {v:.1f}")
    sh = measure_split_half(bbb)
    print("\n--- Within-Season Split-Half Correlations (Spearman, odd vs even matches) ---")
    for yr, vals in sh.items():
        print(f"  IPL {yr}: {vals}")
