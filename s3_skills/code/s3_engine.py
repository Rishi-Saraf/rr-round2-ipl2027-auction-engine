"""S3: instrumented copy of the v4.x skill engine (build_risk_adjusted_skill_matrix).
Body copied verbatim from upstream/engine_scripts/rr_nonlinear_submod_v2.py; the only change
is that each slice also stores its components (weighted balls, shrinkage k, parent, mu, se, replacement,
balls per match, gate) so that a feature prior can be blended at the rate level. Reproduction of U is checked."""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/upstream/engine_scripts")
import numpy as np
import pandas as pd
import config
from rr_nonlinear_submod_v2 import (TIER_SLICE_W, mom_k_slice, measure_ipl_age_slopes, measure_w_phase,
                                    measure_domestic_translation, assign_roles, SKILL_KEYS)


def build_components(
    b_tr: pd.DataFrame,
    p_tr: pd.DataFrame,
    players: pd.DataFrame,
    pred_wk_ids: set,
    z_risk: float = None,
    target_season: int = 2027,
):
    """Strictly inside training data <= cutoff, measure per-slice MoM k_slice,
    player-specific phase balls/match, and exact posterior SE + debut translation error."""
    if z_risk is None:
        z_risk = config.CONSTANTS_REGISTRY["Z_RISK_SLICE"][0]
    w_phase = measure_w_phase(b_tr)
    trans = measure_domestic_translation(b_tr, w_phase)
    bat_role, _, bwl_role, _, bwl_ps = assign_roles(b_tr, players)

    df = b_tr.copy()
    df["w_val"] = df["phase"].map(w_phase)
    df["is_spin"] = df["pace_or_spin"].fillna("").str.contains("spin", case=False)
    df["is_pace"] = ~df["is_spin"]
    rec_decay = config.CONSTANTS_REGISTRY["RECENCY_DECAY"][0]
    max_yr = int(df["year"].max())
    df["sw"] = df["tier"].map(TIER_SLICE_W).fillna(TIER_SLICE_W["STATE_OTHER"]) * (rec_decay ** np.maximum(max_yr - df["year"], 0))
    age_slopes = measure_ipl_age_slopes(b_tr, players, w_phase)
    peak_age = config.CONSTANTS_REGISTRY["AGE_PEAK_REF"][0]
    p_dob = pd.to_datetime(players.set_index("player_id")["date_of_birth"], errors="coerce")
    ref_dt = pd.Timestamp(f"{target_season}-04-01")
    p_age = ((ref_dt - p_dob).dt.days / 365.25).where(lambda s: (s >= 15) & (s <= 50), peak_age).fillna(peak_age)

    bf = df[df["is_ball_faced"] == 1].copy()
    bf["par_r"] = bf.groupby(["tier", "year", "phase"])["bat_runs"].transform("mean")
    bf["par_o"] = bf.groupby(["tier", "year", "phase"])["is_bat_out"].transform("mean")
    bf["bval_raw"] = (bf["bat_runs"] - bf["par_r"]) - bf["w_val"] * (bf["is_bat_out"] - bf["par_o"])
    bat_dom_sl = max(trans["bat_slope"], 0.25)
    bf["bval"] = np.where(bf["tier"] == "IPL", bf["bval_raw"], (bf["bval_raw"] + trans["bat_offset"]) * bat_dom_sl)

    df["par_br"] = df.groupby(["tier", "year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["par_bw"] = df.groupby(["tier", "year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        df.groupby(["tier", "year", "phase"])["is_legal"].transform("sum"), 1
    )
    df["wval_r"] = np.where(df["is_legal"] == 1, df["par_br"], 0.0) - df["bwl_runs"]
    df["wval_w"] = df["w_val"] * (df["is_bwl_wkt"] - np.where(df["is_legal"] == 1, df["par_bw"], 0.0))
    df["wval"] = np.where(
        df["tier"] == "IPL",
        df["wval_r"] + df["wval_w"],
        (df["wval_r"] * trans["bwl_slope_runs"] + df["wval_w"] * trans["bwl_slope_wkts"])
        + np.where(df["is_legal"] == 1, trans["bwl_offset"] * 0.5, 0.0),
    )

    all_ids = sorted(set(bf["striker_id"].unique()) | set(df["bowler_id"].unique()))
    idx = pd.Index(all_ids, name="player_id")

    ipl_bf = bf[bf["tier"] == "IPL"]
    dom_bf = bf[bf["tier"] != "IPL"]
    gb_i = ipl_bf.groupby("striker_id").agg(n=("is_ball_faced", "sum"), v=("bval", "sum"), m=("match_id", "nunique"))
    gb_d = dom_bf.groupby("striker_id").agg(n=("is_ball_faced", "sum"), v=("bval", "sum"))
    dom_b_rate = (gb_d["v"] / np.maximum(gb_d["n"], 1.0)) * (gb_d["n"] / (gb_d["n"] + 150.0))
    dom_b_prior = np.clip((dom_b_rate + trans["bat_offset"]) * trans["bat_slope"], -0.25, 0.25)
    bat_parent = (idx.map(gb_i["v"]).fillna(0.0) + 160.0 * idx.map(dom_b_prior).fillna(-0.05)) / (idx.map(gb_i["n"]).fillna(0.0) + 160.0)
    bat_parent = pd.Series(bat_parent, index=idx)
    bat_matches_tot = pd.Series(idx.map(bf.groupby("striker_id")["match_id"].nunique()).fillna(0.0), index=idx)
    bat_ipl_tot = pd.Series(idx.map(gb_i["n"]).fillna(0.0), index=idx)

    ipl_df = df[df["tier"] == "IPL"]
    dom_df = df[df["tier"] != "IPL"]
    gw_i = ipl_df.groupby("bowler_id").agg(n=("is_legal", "sum"), v=("wval", "sum"), m=("match_id", "nunique"))
    gw_d = dom_df.groupby("bowler_id").agg(n=("is_legal", "sum"), v=("wval", "sum"))
    dom_w_rate = (gw_d["v"] / np.maximum(gw_d["n"], 1.0)) * (gw_d["n"] / (gw_d["n"] + 150.0))
    dom_w_prior = np.clip(dom_w_rate * max(trans["bwl_slope_wkts"], 0.15), -0.20, 0.20)
    bwl_parent = (idx.map(gw_i["v"]).fillna(0.0) + 210.0 * idx.map(dom_w_prior).fillna(-0.05)) / (idx.map(gw_i["n"]).fillna(0.0) + 210.0)
    bwl_parent = pd.Series(bwl_parent, index=idx)
    bwl_matches_tot = pd.Series(idx.map(df[df["is_legal"] == 1].groupby("bowler_id")["match_id"].nunique()).fillna(0.0), index=idx)
    bwl_ipl_tot = pd.Series(idx.map(gw_i["n"]).fillna(0.0), index=idx)

    measured_ks = {}
    COMP = {}

    def score_bat_slice(sk_name, mask_s, role_allow):
        sub_ipl = bf[mask_s & (bf["tier"] == "IPL")]
        k_sl, s2_sl = mom_k_slice(sub_ipl["bval"], sub_ipl["striker_id"], min_n=25)
        measured_ks[sk_name] = round(k_sl, 1)

        sub = bf[mask_s]
        g = sub.groupby("striker_id")
        wn = g["sw"].sum()
        wv = g.apply(lambda x: np.sum(x["sw"] * x["bval"]), include_groups=False)
        ipl_n = sub_ipl.groupby("striker_id")["is_ball_faced"].sum()
        raw_b = g["is_ball_faced"].sum()
        s_raw_b = pd.Series(idx.map(raw_b).fillna(0.0), index=idx)
        s_role = pd.Series(idx.map(bat_role).fillna("7+"), index=idx)

        ipl_b_p = sub_ipl.groupby("striker_id")["is_ball_faced"].sum()
        ipl_m_p = ipl_bf.groupby("striker_id")["match_id"].nunique()
        tmp = pd.DataFrame({"b": ipl_b_p, "m": ipl_m_p}).dropna()
        tmp["r"] = tmp.index.map(bat_role).fillna("7+")
        role_bpm_map = (tmp.groupby("r")["b"].sum() / np.maximum(tmp.groupby("r")["m"].sum(), 1)).to_dict()
        role_bpm = s_role.map(role_bpm_map).fillna(3.0)
        player_bpm = (s_raw_b + 12.0 * role_bpm) / (bat_matches_tot + 12.0)

        s_wn = pd.Series(idx.map(wn).fillna(0.0), index=idx)
        s_wv = pd.Series(idx.map(wv).fillna(0.0), index=idx)
        s_ipl = pd.Series(idx.map(ipl_n).fillna(0.0), index=idx)

        s_age = pd.Series(idx.map(p_age).fillna(peak_age), index=idx)
        mu_rate = (s_wv + k_sl * bat_parent) / (s_wn + k_sl) + age_slopes["bat"] * np.maximum(s_age - peak_age, 0.0)
        non_ipl_sh = k_sl / (s_ipl + k_sl)
        se_rate = np.sqrt(s2_sl / (s_wn + k_sl) + (non_ipl_sh * trans["bat_resid_std"]) ** 2)
        cons_rate = mu_rate - z_risk * se_rate
        qual_ipl = cons_rate[s_ipl >= 40]
        repl_rate = float(qual_ipl.quantile(0.20)) if len(qual_ipl) >= 15 else -0.10
        runs_abv_repl = np.maximum((cons_rate - repl_rate) * player_bpm, 0.0)
        role_gate = np.where(s_role.isin(role_allow), 1.0, np.where(s_ipl >= 40, 0.5, 0.0))
        active = np.where((bat_ipl_tot >= 30) | (s_wn >= 30), 1.0, 0.0)
        COMP[sk_name] = dict(kind='bat', k=k_sl, s2=s2_sl, wn=s_wn, wv=s_wv, ipl=s_ipl, parent=bat_parent.copy(), age_term=age_slopes['bat'] * np.maximum(s_age - peak_age, 0.0), mu=mu_rate, se=se_rate, repl=repl_rate, bpm=player_bpm, gate=pd.Series(role_gate * active, index=idx), raw_balls=s_raw_b)
        return (runs_abv_repl * role_gate * active).round(3)

    def score_bwl_slice(sk_name, mask_s, ps_req):
        sub_ipl = df[mask_s & (df["tier"] == "IPL") & (df["is_legal"] == 1)]
        k_sl, s2_sl = mom_k_slice(sub_ipl["wval"], sub_ipl["bowler_id"], min_n=25)
        measured_ks[sk_name] = round(k_sl, 1)

        sub = df[mask_s]
        g = sub.groupby("bowler_id")
        wn = g.apply(lambda x: np.sum(x["sw"] * x["is_legal"]), include_groups=False)
        wv = g.apply(lambda x: np.sum(x["sw"] * x["wval"]), include_groups=False)
        ipl_n = sub_ipl.groupby("bowler_id")["is_legal"].sum()
        raw_b = g["is_legal"].sum()

        s_raw_b = pd.Series(idx.map(raw_b).fillna(0.0), index=idx)
        s_role = pd.Series(idx.map(bwl_role).fillna("MID_Pace"), index=idx)
        s_ps = pd.Series(idx.map(bwl_ps).fillna("Pace"), index=idx)

        ipl_b_p = sub_ipl.groupby("bowler_id")["is_legal"].sum()
        ipl_m_p = ipl_df[ipl_df["is_legal"] == 1].groupby("bowler_id")["match_id"].nunique()
        tmp = pd.DataFrame({"b": ipl_b_p, "m": ipl_m_p}).dropna()
        tmp["r"] = tmp.index.map(bwl_role).fillna("MID_Pace")
        role_bpm_map = (tmp.groupby("r")["b"].sum() / np.maximum(tmp.groupby("r")["m"].sum(), 1)).to_dict()
        role_bpm = s_role.map(role_bpm_map).fillna(4.0)
        player_bpm = (s_raw_b + 12.0 * role_bpm) / (bwl_matches_tot + 12.0)

        s_wn = pd.Series(idx.map(wn).fillna(0.0), index=idx)
        s_wv = pd.Series(idx.map(wv).fillna(0.0), index=idx)
        s_ipl = pd.Series(idx.map(ipl_n).fillna(0.0), index=idx)

        s_age = pd.Series(idx.map(p_age).fillna(peak_age), index=idx)
        b_slope = np.where(s_ps == "Spin", age_slopes["spin"], age_slopes["pace"])
        mu_rate = (s_wv + k_sl * bwl_parent) / (s_wn + k_sl) + b_slope * np.maximum(s_age - peak_age, 0.0)
        non_ipl_sh = k_sl / (s_ipl + k_sl)
        se_rate = np.sqrt(s2_sl / (s_wn + k_sl) + (non_ipl_sh * trans["bwl_resid_std"]) ** 2)
        cons_rate = mu_rate - z_risk * se_rate
        qual_ipl = cons_rate[s_ipl >= 40]
        repl_rate = float(qual_ipl.quantile(0.20)) if len(qual_ipl) >= 15 else -0.10
        runs_abv_repl = np.maximum((cons_rate - repl_rate) * player_bpm, 0.0)
        ps_gate = np.where(ps_req is None, 1.0, np.where(s_ps == ps_req, 1.0, 0.0))
        active = np.where((bwl_ipl_tot >= 30) | (s_wn >= 30), 1.0, 0.0)
        COMP[sk_name] = dict(kind='bowl', k=k_sl, s2=s2_sl, wn=s_wn, wv=s_wv, ipl=s_ipl, parent=bwl_parent.copy(), age_term=pd.Series(b_slope * np.maximum(s_age - peak_age, 0.0), index=idx), mu=mu_rate, se=se_rate, repl=repl_rate, bpm=player_bpm, gate=pd.Series(ps_gate * active, index=idx), raw_balls=s_raw_b)
        return (runs_abv_repl * ps_gate * active).round(3)

    U = pd.DataFrame(index=idx)
    U["bat_pp"]        = score_bat_slice("bat_pp", bf["phase"] == "PP", ["1-2", "3-4"])
    U["bat_mid_pace"]  = score_bat_slice("bat_mid_pace", (bf["phase"] == "MID") & bf["is_pace"], ["3-4", "5-6"])
    U["bat_mid_spin"]  = score_bat_slice("bat_mid_spin", (bf["phase"] == "MID") & bf["is_spin"], ["3-4", "5-6"])
    U["bat_death"]     = score_bat_slice("bat_death", bf["phase"] == "DEATH", ["5-6", "7+"])
    U["bowl_pp_pace"]  = score_bwl_slice("bowl_pp_pace", (df["phase"] == "PP") & df["is_pace"], "Pace")
    U["bowl_mid_spin"] = score_bwl_slice("bowl_mid_spin", (df["phase"] == "MID") & df["is_spin"], "Spin")
    U["bowl_mid_pace"] = score_bwl_slice("bowl_mid_pace", (df["phase"] == "MID") & df["is_pace"], "Pace")
    U["bowl_death"]    = score_bwl_slice("bowl_death", df["phase"] == "DEATH", None)

    wk_share = p_tr.groupby("player_id")["is_wk"].mean()
    # Identify IPL-verified keeping: discount players with >=10 IPL matches & 0 IPL keeping appearances
    ipl_mids = set(b_tr.loc[b_tr["tier"] == "IPL", "match_id"].unique())
    p_ipl_played = p_tr[(p_tr["match_id"].isin(ipl_mids)) & (p_tr["is_played"] == True)]
    ipl_m_cnt = p_ipl_played.groupby("player_id")["match_id"].nunique()
    ipl_wk_cnt = p_ipl_played.groupby("player_id")["is_wk"].sum()
    disc = config.CONSTANTS_REGISTRY["NON_IPL_WK_DISCOUNT"][0]

    def wk_factor(p):
        if not (wk_share.get(p, 0.0) >= 0.20 or p in pred_wk_ids):
            return 0.0
        if ipl_m_cnt.get(p, 0) >= 10 and ipl_wk_cnt.get(p, 0) == 0:
            return disc
        return 1.0

    is_wk = pd.Series(idx.map(wk_factor), index=idx)
    wk_se = np.sqrt(1.2 / (bat_ipl_tot + 120.0) + ((120.0 / (bat_ipl_tot + 120.0)) * trans["bat_resid_std"]) ** 2)
    wk_val = np.clip((bat_parent - z_risk * wk_se + 0.35) * 14.0, 0.3, 6.0)
    U["wk_depth"] = (is_wk * wk_val).round(3)

    # Pre-cutoff metadata for rule-based Best XII selection in backtests
    bwl_balls_tot = df[df["is_legal"] == 1].groupby("bowler_id")["is_legal"].sum()
    pre_meta = {
        "wk_ids": set(wk_share[wk_share >= 0.20].index.tolist()),
        "bwl_ids": set(bwl_balls_tot[bwl_balls_tot >= 60].index.tolist()),
        "age_slopes": age_slopes,
    }
    COMP['_meta'] = dict(w_phase=w_phase, trans=trans, z_risk=z_risk, bat_role=bat_role, bwl_role=bwl_role, bwl_ps=bwl_ps)
    return U, measured_ks, pre_meta, COMP


