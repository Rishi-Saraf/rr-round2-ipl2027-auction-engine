"""S8g: does the Checkpoint 1 V3 ranking work better as the quality lens than main-discipline Cautious RAR? (Model, leak-free)
V3 values are rebuilt with the user's own Checkpoint 1 code (rr_v3_build_final.py) on data up to 15.12.2025
(s3_skills/out/v3_cut2026). Same 2026 lots, targets and three-lens blend as S8e/S8f. Variants:
  primary      : Cautious RAR in the main discipline (current v5 quality lens)
  v3_value     : V3 value per match (role-clean: specialists carry only their main discipline; all-rounders both)
  v3_low80     : V3 80% lower bound (the V3 scouting ranking)
  v3_order     : the V3 leaderboard order (proven players first by value, then scouting by low-80)"""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import rr_common as rc
OUT = rc.V5 / "s8_backtest" / "out"
L = pd.read_csv(OUT / "backtest_2026_quality_variant_rows.csv")
C = pd.read_csv(rc.V5 / "s3_skills" / "out" / "v3_cut2026" / "v3_values_comb_cut2026.csv").set_index("player_id")
L["v3_value"] = L.pid.map(C.value_per_match); L["v3_low80"] = L.pid.map(C.low80)
prov = L.pid.map(C.pool).eq("Proven")
L["v3_order"] = np.where(prov, 1000 + L.v3_value, L.v3_low80)  # proven above scouting, as in the leaderboards
L["v3_covered"] = L.v3_value.notna()
r = lambda s: s.rank(pct=True)
rng = np.random.default_rng(11); rows = []
for v, col in [("primary", "q_primary"), ("v3_value", "v3_value"), ("v3_low80", "v3_low80"), ("v3_order", "v3_order")]:
    q = L[col].fillna(L[col].median())
    L[f"blend_{v}"] = (r(L.gap_weighted_skill_cut) + r(L.market) + r(q)) / 3
    for tcol in ["realised_gain", "soft_fill_real"]:
        for sub, d0 in [("all", L), ("120+ balls after", L[L.balls_after >= 120])]:
            for pc, lab in [(col, "quality alone"), (f"blend_{v}", "three-lens blend")]:
                d = d0[[pc, tcol]].dropna(); s = spearmanr(d[pc], d[tcol]).statistic
                bs = [spearmanr(*d.sample(len(d), replace=True, random_state=int(rng.integers(1e9))).to_numpy().T).statistic for _ in range(300)]
                rows.append({"variant": v, "predictor": lab, "target": tcol, "subset": sub, "n": len(d), "spearman": round(s, 3),
                             "ci90": f"{np.nanpercentile(bs,5):.3f} to {np.nanpercentile(bs,95):.3f}",
                             "top15_mean_realised": round(d0.sort_values(pc, ascending=False).head(15)[tcol].mean(), 3)})
R = pd.DataFrame(rows); R.to_csv(OUT / "backtest_2026_quality_v3.csv", index=False)
L.to_csv(OUT / "backtest_2026_quality_v3_rows.csv", index=False)
print("lots", len(L), "covered by V3 at the cutoff", int(L.v3_covered.sum()))
print(R[R.predictor == "three-lens blend"].pivot_table(index="variant", columns=["target", "subset"], values="spearman").round(3).to_string())
print(R[R.predictor == "three-lens blend"].pivot_table(index="variant", columns=["target", "subset"], values="top15_mean_realised").round(3).to_string())
print(R[R.predictor == "quality alone"].pivot_table(index="variant", columns=["target", "subset"], values="spearman").round(3).to_string())
