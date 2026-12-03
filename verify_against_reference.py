"""Compare the headline figures of a rerun with the submitted figures in reference/key_figures.json.

Usage:
    python3 verify_against_reference.py                  compare and print a PASS / FAIL table
    python3 verify_against_reference.py --write-reference   overwrite the reference with the current outputs (owner only)
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference" / "key_figures.json"
PLANS = {"FINAL8": "Plan A", "FINAL7": "Fallback", "FINAL7B": "Plan B"}


def extract():
    o7 = ROOT / "s7_optimiser" / "out"; o6 = ROOT / "s6_auction_sim" / "out"; o5 = ROOT / "s5_prices" / "out"; o8 = ROOT / "s8_backtest" / "out"
    K = {}
    for tag, nm in PLANS.items():
        s = json.load(open(o7 / f"{tag}_final_summary.json"))
        for k in ["final_plan", "final_value", "final_cost_mean_prices", "b12_gain_v5", "b12_gain_v42", "p_within_purse", "value_vs_best", "best_value"]:
            K[f"{nm}: {k}"] = s[k]
        p = pd.read_csv(o7 / f"{tag}_final_plan.csv")
        for r in p.itertuples():
            K[f"{nm}: {r.player} expected price"] = float(r.expected_price_cr)
            K[f"{nm}: {r.player} walk-away"] = float(r.walk_away_cr)
    for t in ["X1_main", "X4_main"]:
        s = json.load(open(o7 / f"{t}_summary.json"))
        for k in ["a", "b", "slope_se", "n"]:
            K[f"{t}: calibration {k}"] = s["calibration"][k]
        K[f"{t}: market points per crore"] = s["market_pts_per_cr"]
    ba = pd.read_csv(o7 / "FINAL8_rr_vs_all10_before_after.csv")
    for r in ba.itertuples():
        K[f"Rank {r.engine} {r.rr_state}: availability-weighted score"] = int(r.rr_rank_expected)
        K[f"Rank {r.engine} {r.rr_state}: death bowling"] = int(r.rank_bowl_death)
    sh = pd.read_csv(o7 / "pick_best12_shares.csv")
    for r in sh[sh.plan == "FINAL8"].itertuples():
        K[f"Plan A share: {r.player}"] = round(float(r.adds_to_best12), 6)
    pb = pd.read_csv(o6 / "FINAL8_sim_p_buy.csv", index_col=0)
    for nm, v in pb.iloc[:, 0].items():
        K[f"Simulation P(buy): {nm}"] = float(v)
    pr = pd.read_csv(o5 / "price_2027.csv"); pr = pr[pr.pid.notna()]
    plan_names = set(pd.read_csv(o7 / "FINAL8_final_plan.csv").player)
    for r in pr[pr.list_name.isin(plan_names)].itertuples():
        K[f"Price: {r.list_name} expected"] = float(r.expected_price); K[f"Price: {r.list_name} q50"] = float(r.q50)
        K[f"Price: {r.list_name} p_sold"] = round(float(r.p_sold), 6)
    q = pd.read_csv(o8 / "backtest_2026_quality_variants.csv")
    for r in q[(q.target == "realised_gain") & (q.subset == "all")].itertuples():
        K[f"Backtest Spearman: {r.variant} / {r.predictor}"] = float(r.spearman)
    K["S0 pool rows"] = int(len(pd.read_csv(ROOT / "s0_setup" / "out" / "pool_2027.csv")))
    ds = json.load(open(o7 / "dream6_summary.json"))
    K["Dream 6: players"] = ds["players"]
    for k in ["b12_gain_v5", "b12_gain_v42", "b12_gain_mean", "cost_expected_cr", "planA_share_of_dream_gain"]:
        K[f"Dream 6: {k}"] = ds[k]
    return K


def main():
    cur = extract()
    if "--write-reference" in sys.argv:
        REF.parent.mkdir(exist_ok=True)
        json.dump(cur, open(REF, "w"), indent=1); print(f"wrote {len(cur)} figures to {REF}"); return
    ref = json.load(open(REF))
    rows, bad = [], 0
    for k, v in ref.items():
        c = cur.get(k)
        if isinstance(v, (int, float)) and isinstance(c, (int, float)):
            ok = abs(float(v) - float(c)) <= 1e-6 * max(1.0, abs(float(v)))
        else:
            ok = v == c
        bad += not ok
        rows.append((k, v, c, "PASS" if ok else "FAIL"))
    for k in cur:
        if k not in ref:
            rows.append((k, None, cur[k], "NEW")); bad += 1
    w = max(len(r[0]) for r in rows)
    for r in rows:
        print(f"{r[3]:4s}  {r[0]:{w}s}  reference={r[1]}  rerun={r[2]}")
    print(f"\n{len(rows) - bad} of {len(rows)} figures match the submitted reference.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
