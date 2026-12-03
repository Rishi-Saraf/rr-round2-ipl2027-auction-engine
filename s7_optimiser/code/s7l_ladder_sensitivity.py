"""S7l: ladder risk for Plan A (FINAL8), the fallback (FINAL7) and Plan B (FINAL7B). Each expected price is the model mean
snapped up to the 2026 bid grid (model) and, with every price point re-snapped, to the 2025 grid (₹25 lakh steps above ₹5 crore); each walk-away is snapped
down to the 2025 grid. Writes s7_optimiser/out/plan_cost_ladder_sensitivity.csv.
Usage: python3 -I s7l_ladder_sensitivity.py"""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import pandas as pd
import rr_common as rc
import ipl_rules as IR

O = rc.V5 / "s7_optimiser" / "out"
pr = pd.read_csv(rc.V5 / "s5_prices" / "out" / "price_2027.csv"); pr = pr[pr.pid.notna()].drop_duplicates("pid"); pr["pid"] = pr.pid.astype(int)
L25 = IR.LADDERS[2025]
pm = pd.read_csv(rc.V5 / "s5_prices" / "out" / "price_2027_pmf.csv").dropna(subset=["pid"]); pm["pid"] = pm.pid.astype(int)
base = pr.set_index("pid").base_cr


def mean_on_2025_grid(pid):
    """Mean price if sold when every point of the model's price distribution is re-snapped up to the 2025 grid."""
    d = pm[pm.pid == pid]; b = float(base[pid])
    return float(sum(w * IR.snap_up(x, b, L25) for x, w in zip(d.price_cr, d.prob_if_sold)) / d.prob_if_sold.sum())
rows = []
for tag, nm in [("FINAL8", "Plan A"), ("FINAL7", "Fallback"), ("FINAL7B", "Plan B")]:
    p = pd.read_csv(O / f"{tag}_final_plan.csv")
    for _, r in p.iterrows():
        b = float(r.base_cr)
        rows.append({"plan": nm, "player": r.player, "base_cr": b, "expected_2026_grid": float(r.expected_price_cr),
                     "expected_2025_grid": float(IR.snap_up(mean_on_2025_grid(int(r.pid)), b, L25)), "walk_away_2026_grid": float(r.walk_away_cr),
                     "walk_away_if_25_lakh_above_5_crore": float(IR.snap_down(float(r.walk_away_cr), b, L25))})
T = pd.DataFrame(rows)
T.to_csv(O / "plan_cost_ladder_sensitivity.csv", index=False)
print(T.to_string(index=False))
