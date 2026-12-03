#!/usr/bin/env python3
"""
Mandatory Dual-Method Verification & Reconciliation Audit for Checkpoint 1.1.

Checks:
1. Dual-method recomputation of every headline figure:
   - Deliveries in innings 1-2
   - Total matches & matches with ball-by-ball
   - W(phase) wicket costs (PP, MID, DEATH)
   - Method-of-Moments shrinkage k values
   - RR Best-XII baseline (+17.68)
   - RR concave baseline (65.29)
   - Portfolio spend and purse left (Median, P75, P90)
2. Raw-to-table reconciliation: batter runs, legal balls, bowler runs.
3. Exact purse check (Decimal & float): 19 salaries = ₹102.95 Cr, ₹130.00 - ₹102.95 = ₹27.05 Cr.
4. Feasibility check for every plan (Median, P75, P90).
5. Leakage assertions across every fold (2023, 2024, 2025, 2026, 2027).
"""
import csv
from decimal import Decimal
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from rr_v3_engine import load_raw_tables, measure_w_phase, measure_mom_k_fold


def main():
    print("=" * 74)
    print("CHECKPOINT 1.1 — MANDATORY DUAL-METHOD VERIFICATION AUDIT")
    print("=" * 74)

    bbb, matches, comps, players, p11 = load_raw_tables()
    raw_bbb_path = config.DATA_DIR / "ball_by_ball (1).csv"
    raw_matches_path = config.DATA_DIR / "matches.csv"

    # ------------------------------------------------------------------
    # 1. TWO-METHOD DELIVERIES (INNINGS 1-2) & MATCHES
    # ------------------------------------------------------------------
    m1_deliv = int(len(bbb))
    m2_deliv = 0
    m2_bat_runs = 0
    m2_legal_balls = 0
    m2_bwl_runs = 0
    m2_mids = set()
    with open(raw_bbb_path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            inn = int(float(row["innings"])) if row["innings"] else 0
            if inn not in (1, 2):
                continue
            m2_deliv += 1
            m2_mids.add(int(float(row["match_id"])))
            et = (row["extras_type"] or "").strip()
            r = int(float(row["runs"])) if row["runs"] else 0
            e1 = int(float(row["extras1_runs"])) if row["extras1_runs"] else 0
            is_w = (et == "wide")
            is_nb = (et in ("Overstep", "other"))
            m2_bat_runs += r
            if not is_w and not is_nb:
                m2_legal_balls += 1
            m2_bwl_runs += r + (e1 if (is_w or is_nb) else 0)

    m1_matches = int(len(matches))
    with open(raw_matches_path, "r", encoding="utf-8") as f:
        m2_matches = sum(1 for _ in f) - 1
    m1_bbb_matches = int(bbb["match_id"].nunique())
    m2_bbb_matches = len(m2_mids)

    assert m1_deliv == m2_deliv, f"Delivery mismatch: {m1_deliv} vs {m2_deliv}"
    assert m1_matches == m2_matches, f"Matches mismatch: {m1_matches} vs {m2_matches}"
    assert m1_bbb_matches == m2_bbb_matches, f"BBB matches mismatch: {m1_bbb_matches} vs {m2_bbb_matches}"

    # ------------------------------------------------------------------
    # 2. RAW-TO-BUILT TABLE RECONCILIATION (Batter runs, Legal balls, Bowler runs)
    # ------------------------------------------------------------------
    bat_v = pd.read_csv(config.INT_DIR / "batters_vectors.csv")
    bwl_v = pd.read_csv(config.INT_DIR / "bowlers_vectors.csv")
    m1_bat_runs = int(round(bbb["bat_runs"].sum()))
    m1_legal_balls = int(bbb["is_legal"].sum())
    m1_bwl_runs = int(round(bbb["bwl_runs"].sum()))
    tbl_bat_runs = int(round(bat_v["runs_clean"].sum()))
    tbl_legal_balls = int(bwl_v["legal_balls"].sum())
    tbl_bwl_runs = int(round(bwl_v["runs_conceded"].sum()))

    m1_runs_clean = int(round(np.maximum(bbb.loc[bbb["is_ball_faced"] == 1, "bat_runs"] - bbb.loc[bbb["is_ball_faced"] == 1, "over_throw_runs"].fillna(0), 0).sum()))
    assert m1_bat_runs == m2_bat_runs, f"Raw bat runs mismatch: {m1_bat_runs} vs {m2_bat_runs}"
    assert m1_runs_clean == tbl_bat_runs, f"Clean bat runs (excl overthrows) mismatch: {m1_runs_clean} vs {tbl_bat_runs}"
    assert m1_legal_balls == m2_legal_balls == tbl_legal_balls, f"Legal balls mismatch: {m1_legal_balls}, {m2_legal_balls}, {tbl_legal_balls}"
    assert m1_bwl_runs == m2_bwl_runs == tbl_bwl_runs, f"Bowler runs mismatch: {m1_bwl_runs}, {m2_bwl_runs}, {tbl_bwl_runs}"

    # ------------------------------------------------------------------
    # 3. TWO-METHOD W(phase) & k VALUES
    # ------------------------------------------------------------------
    w1 = measure_w_phase(bbb)
    # Method 2: explicit pandas pivot_table on IPL 1st innings unrevised
    ipl1 = bbb[(bbb["tier"] == "IPL") & (bbb["innings"] == 1) & (bbb["first_inn_revised_overs"].isna())].copy()
    ipl1["inn_tot"] = ipl1.groupby("match_id")["total_ball_runs"].transform("sum")
    ipl1["cum_r"] = ipl1.groupby("match_id")["total_ball_runs"].cumsum()
    ipl1["rem_r"] = ipl1["inn_tot"] - (ipl1["cum_r"] - ipl1["total_ball_runs"])
    ipl1["wkts"] = ipl1.groupby("match_id")["is_bat_out"].cumsum()
    ipl1["wl"] = np.clip(10 - (ipl1["wkts"] - ipl1["is_bat_out"]), 0, 10)
    piv = pd.pivot_table(ipl1, values="rem_r", index="overid", columns="wl", aggfunc="mean")
    piv[0] = 0.0
    piv = piv.reindex(columns=range(0, 11)).interpolate(axis=1, limit_direction="both")
    w2 = {}
    for ph, lo, hi in [("PP", 1, 6), ("MID", 7, 15), ("DEATH", 16, 20)]:
        sub = ipl1[(ipl1["is_bat_out"] == 1) & (ipl1["overid"] >= lo) & (ipl1["overid"] <= hi) & (ipl1["wl"] >= 1)]
        diffs = [max(float(piv.loc[o, wl] - piv.loc[o, wl - 1]), 0.0) for o, wl in zip(sub["overid"], sub["wl"])]
        w2[ph] = float(np.mean(diffs))
    for ph in ("PP", "MID", "DEATH"):
        assert abs(w1[ph] - w2[ph]) < 1e-6, f"W({ph}) mismatch: {w1[ph]} vs {w2[ph]}"

    k1 = measure_mom_k_fold(bbb)
    # Method 2: independent numpy DerSimonian-Laird calculation on IPL deliveries
    ipl_only = bbb[bbb["tier"] == "IPL"].copy()
    def dl_k(vals, ids, min_n=60):
        s2 = float(np.var(vals, ddof=1))
        df_tmp = pd.DataFrame({"id": ids, "v": vals})
        piv_g = df_tmp.pivot_table(index="id", values="v", aggfunc=["count", "sum"])
        piv_g.columns = ["n", "s"]
        piv_g = piv_g[piv_g["n"] >= min_n]
        y = (piv_g["s"] / piv_g["n"]).to_numpy()
        w = piv_g["n"].to_numpy(dtype=float)
        mu = np.sum(w * y) / np.sum(w)
        Q = np.sum(w * (y - mu) ** 2)
        den = np.sum(w) - np.sum(w ** 2) / np.sum(w)
        tau2 = max((Q - (len(y) - 1) * s2) / max(den, 1.0), 1e-8)
        return float(np.clip(s2 / tau2, 50.0, 6000.0))

    bf_i = ipl_only[ipl_only["is_ball_faced"] == 1].copy()
    bf_i["ra"] = bf_i["bat_runs"] - bf_i.groupby(["year", "phase"])["bat_runs"].transform("mean")
    bf_i["oa"] = bf_i["is_bat_out"] - bf_i.groupby(["year", "phase"])["is_bat_out"].transform("mean")

    ipl_only["par_bwl"] = ipl_only.groupby(["year", "phase"])["bwl_runs"].transform("sum") / np.maximum(
        ipl_only.groupby(["year", "phase"])["is_legal"].transform("sum"), 1
    )
    ipl_only["par_wkt"] = ipl_only.groupby(["year", "phase"])["is_bwl_wkt"].transform("sum") / np.maximum(
        ipl_only.groupby(["year", "phase"])["is_legal"].transform("sum"), 1
    )
    ipl_only["bra"] = ipl_only["bwl_runs"] - np.where(ipl_only["is_legal"] == 1, ipl_only["par_bwl"], 0.0)
    ipl_only["bwa"] = ipl_only["is_bwl_wkt"] - np.where(ipl_only["is_legal"] == 1, ipl_only["par_wkt"], 0.0)
    piv_bwl = ipl_only.pivot_table(index="bowler_id", values=["is_legal", "bra", "bwa"], aggfunc="sum")
    piv_bwl = piv_bwl[piv_bwl["is_legal"] >= 60]
    w_b = piv_bwl["is_legal"].to_numpy(dtype=float)
    den_b = np.sum(w_b) - np.sum(w_b ** 2) / np.sum(w_b)
    s2_br = float(ipl_only.loc[ipl_only["is_legal"] == 1, "bra"].var(ddof=1))
    s2_bw = float(ipl_only.loc[ipl_only["is_legal"] == 1, "bwa"].var(ddof=1))
    yr = (piv_bwl["bra"] / piv_bwl["is_legal"]).to_numpy()
    yw = (piv_bwl["bwa"] / piv_bwl["is_legal"]).to_numpy()
    tau2_r = max((np.sum(w_b * (yr - np.sum(w_b * yr) / np.sum(w_b)) ** 2) - (len(yr) - 1) * s2_br) / den_b, 1e-8)
    tau2_w = max((np.sum(w_b * (yw - np.sum(w_b * yw) / np.sum(w_b)) ** 2) - (len(yw) - 1) * s2_bw) / den_b, 1e-8)
    k2 = {
        "k_bat_runs": dl_k(bf_i["ra"].values, bf_i["striker_id"].values, 60),
        "k_bat_outs": dl_k(bf_i["oa"].values, bf_i["striker_id"].values, 60),
        "k_bwl_runs": float(np.clip(s2_br / tau2_r, 50.0, 6000.0)),
        "k_bwl_wkts": float(np.clip(s2_bw / tau2_w, 50.0, 6000.0)),
    }
    for kk in k1:
        assert abs(k1[kk] - k2[kk]) < 1e-3, f"{kk} mismatch: {k1[kk]} vs {k2[kk]}"

    # ------------------------------------------------------------------
    # 4. PURSE CHECK (Float & Exact Decimal)
    # ------------------------------------------------------------------
    sq = pd.read_csv(config.SQUAD_CSV)
    sal_float = round(float(sq["salary_crore"].sum()), 4)
    sal_dec = sum(Decimal(str(x)) for x in sq["salary_crore"])
    purse_dec = Decimal("130.00") - sal_dec
    assert len(sq) == 19, f"Expected 19 retained players, got {len(sq)}"
    assert sal_dec == Decimal("102.95"), f"Salary sum {sal_dec} != 102.95"
    assert purse_dec == Decimal("27.05"), f"Purse left {purse_dec} != 27.05"

    # ------------------------------------------------------------------
    # 5. BEST-XII BASELINE & RR CONCAVE BASELINE (Two-Method Check)
    # ------------------------------------------------------------------
    ov = pd.read_csv(config.OUT_DIR / "v3_leaderboard_overall.csv")
    sc = pd.read_csv(config.OUT_DIR / "v3_leaderboard_scouting.csv")
    meta_df = pd.concat([ov[["player_id", "value_per_match", "role"]], sc[["player_id", "value_per_match", "role"]]]).drop_duplicates("player_id").set_index("player_id")
    meta = meta_df["value_per_match"].to_dict()
    role_m = meta_df["role"].to_dict()
    # Method 1: from rr_v3_build_final exact branch-and-bound
    from rr_v3_build_final import solve_best_xii
    wk_sh = p11.groupby("player_id")["is_wk"].mean()
    bwl_b = bbb[bbb["is_legal"] == 1].groupby("bowler_id")["is_legal"].sum()
    rr_rows = []
    for _, r in sq.iterrows():
        pid = int(r["player_id"])
        rr_rows.append({
            "player_id": pid, "total_val": float(meta.get(pid, 0.0)),
            "is_overseas": int(bool(r["overseas_per_brief"])),
            "is_wk": int((wk_sh.get(pid, 0.0) >= 0.20) or (pid in config.RR_VERIFIED_BACKUP_WK_IDS)),
            "is_opener": int(str(role_m.get(pid, "")) == "BAT_1-2"),
            "is_bowler": int(bwl_b.get(pid, 0) >= 60),
        })
    xii_m1, _ = solve_best_xii(pd.DataFrame(rr_rows))
    # Method 2: brute-force itertools.combinations(19, 12) = 50,388 subsets
    from itertools import combinations
    xii_m2 = -1e9
    for comb in combinations(rr_rows, 12):
        if sum(x["is_overseas"] for x in comb) <= 4 and sum(x["is_wk"] for x in comb) >= 1 and sum(x["is_bowler"] for x in comb) >= 5 and sum(x["is_opener"] for x in comb) <= 2:
            v = sum(x["total_val"] for x in comb)
            if v > xii_m2:
                xii_m2 = v
    assert abs(xii_m1 - xii_m2) < 1e-6, f"Best-XII mismatch: {xii_m1} vs {xii_m2}"

    # RR Concave Baseline: Method 1 from query_profile CSV vs Method 2 direct recomputation
    qp = pd.read_csv(config.NONLINEAR_DIR / "rr_nonlinear_query_profile.csv")
    conc_m1 = float(np.sum(qp["win_wt_pct"] * qp["rr_sat_pct"] / 100.0))
    # Recompute exact from rr_portfolio_B_median.csv (cum_squad_score[0] - seq_marginal_gain[0])
    pmed = pd.read_csv(config.NONLINEAR_DIR / "rr_portfolio_B_median.csv")
    conc_m2 = float(pmed.loc[0, "cum_squad_score"] - pmed.loc[0, "seq_marginal_gain"])
    assert abs(conc_m1 - conc_m2) < 0.08, f"Concave baseline mismatch: {conc_m1:.3f} vs {conc_m2:.3f}"

    # ------------------------------------------------------------------
    # 6. PORTFOLIO SPEND, PURSE LEFT & FEASIBILITY (Median, P75, P90)
    # ------------------------------------------------------------------
    plan_checks = []
    for name, fn in [
        ("Median", "rr_portfolio_B_median.csv"),
        ("P75", "rr_portfolio_B_p75.csv"),
        ("P90", "rr_portfolio_B_p90.csv"),
    ]:
        df_p = pd.read_csv(config.NONLINEAR_DIR / fn)
        sp_m1 = round(float(df_p["scenario_price_cr"].sum()), 2)
        sp_m2 = float(sum(Decimal(str(x)) for x in df_p["scenario_price_cr"]))
        left_m1 = round(27.05 - sp_m1, 2)
        left_m2 = float(Decimal("27.05") - Decimal(str(sp_m2)))
        buys = len(df_p)
        os_b = int(df_p["overseas"].sum())
        os_sq = 5 + os_b
        reserve_req = round(0.30 * (6 - buys), 2)
        assert abs(sp_m1 - sp_m2) < 1e-6
        assert abs(left_m1 - left_m2) < 1e-6
        assert buys <= 6, f"{name}: buys {buys} > 6"
        assert os_b <= 3, f"{name}: os_b {os_b} > 3"
        assert os_sq <= 8, f"{name}: os_sq {os_sq} > 8"
        assert sp_m1 <= 27.05 + 1e-9, f"{name}: spend {sp_m1} > 27.05"
        assert left_m1 >= reserve_req - 1e-9, f"{name}: purse left {left_m1} < reserve {reserve_req}"
        plan_checks.append((name, buys, os_b, os_sq, sp_m1, sp_m2, left_m1, left_m2, reserve_req))

    # ------------------------------------------------------------------
    # 7. LEAKAGE ASSERTS ACROSS EVERY FOLD
    # ------------------------------------------------------------------
    with open(config.OUT_DIR / "_fold_meta.json") as f:
        fm = json.load(f)
    for fname, season in [("Fold_A_2025", 2025), ("Fold_B_2026", 2026), ("Fold_G1_24_25", 2024), ("Fold_G2_25_26", 2025)]:
        config.assert_no_leakage(fm[fname]["max_train_date"], season, context=f"verify_{fname}")

    bt_ts = pd.read_csv(config.NONLINEAR_DIR / "team_standings_backtest_2023_2026.csv")
    for _, r in bt_ts.iterrows():
        if str(r["fold"]).startswith("IPL "):
            yr = int(str(r["fold"]).split()[1])
            config.assert_no_leakage(r["max_train"], yr, context=f"verify_standings_{yr}")

    with open(config.INT_DIR / "downstream_skill_weights_by_fold.json") as f:
        fw = json.load(f)
    for yr_s, info in fw.items():
        config.assert_no_leakage(info["max_train_date"], int(yr_s), context=f"verify_weights_{yr_s}")

    # Print clean dual-method report
    print(f"1. Deliveries (inn 1-2):   Method 1 (pandas) = {m1_deliv:,} | Method 2 (csv.DictReader) = {m2_deliv:,} [PASS]")
    print(f"2. Matches (all / bbb):    Method 1 = {m1_matches:,} / {m1_bbb_matches:,} | Method 2 = {m2_matches:,} / {m2_bbb_matches:,} [PASS]")
    print(f"3. Raw-to-Table Reconcile: Raw Bat Runs {m1_bat_runs:,} == {m2_bat_runs:,} | Clean Bat Runs (excl overthrows) {m1_runs_clean:,} == {tbl_bat_runs:,} [PASS]")
    print(f"                           Legal Balls {m1_legal_balls:,} == {m2_legal_balls:,} == {tbl_legal_balls:,} [PASS]")
    print(f"                           Bowler Runs {m1_bwl_runs:,} == {m2_bwl_runs:,} == {tbl_bwl_runs:,} [PASS]")
    print(f"4. W(phase) costs:         Method 1 = PP {w1['PP']:.2f}, MID {w1['MID']:.2f}, DEATH {w1['DEATH']:.2f} | Method 2 = PP {w2['PP']:.2f}, MID {w2['MID']:.2f}, DEATH {w2['DEATH']:.2f} [PASS]")
    print(f"5. Shrinkage k values:     Method 1 = { {k: round(v,1) for k,v in k1.items()} }")
    print(f"                           Method 2 = { {k: round(v,1) for k,v in k2.items()} } [PASS]")
    print(f"6. RR Best-XII baseline:   Method 1 (BnB) = +{xii_m1:.2f} | Method 2 (50,388 comb) = +{xii_m2:.2f} [PASS]")
    print(f"7. RR Concave baseline:    Method 1 (query profile) = {conc_m1:.2f} | Method 2 (portfolio delta) = {conc_m2:.2f} [PASS]")
    print(f"8. Purse Reconciliation:   19 salaries = ₹{sal_float:.2f} Cr (float) == ₹{sal_dec} Cr (Decimal) | Left = ₹{purse_dec} Cr [PASS]")
    print("9. Plan Feasibility & Dual-Method Spend/Purse:")
    for name, buys, os_b, os_sq, sp1, sp2, l1, l2, res in plan_checks:
        print(f"   {name:6s}: Buys={buys}/6 | OS={os_b}/3 (Squad {os_sq}/8) | Spend ₹{sp1:.2f}==₹{sp2:.2f} Cr | Left ₹{l1:.2f}==₹{l2:.2f} Cr (Reserve >= ₹{res:.2f} Cr) [PASS]")
    print("10. Leakage Asserts:       ALL 2023-2027 folds strictly max_train_date < auction_date [PASS]")
    print("=" * 74)
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
