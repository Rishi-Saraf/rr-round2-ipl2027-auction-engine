"""S8e: pre-specified blends of model fit and market signal (equal-weight rank average; no tuning on the outcome)."""
import sys; sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import rr_common as rc
OUT = rc.V5 / "s8_backtest" / "out"
L = pd.read_csv(OUT / "backtest_2026_predictor_race_rows.csv")
L["market"] = L.last_price.fillna(L.base_cr)  # last contract price where it exists, else base price
r = lambda s: s.rank(pct=True)
L["blend_fit_market"] = (r(L.gap_weighted_skill_cut) + r(L.market)) / 2
L["blend_fit_rar_market"] = (r(L.gap_weighted_skill_cut) + r(L.market) + r(L.rar_cut.fillna(L.rar_cut.median()))) / 3
rng = np.random.default_rng(11); rows = []
for tcol in ["realised_gain", "soft_fill_real"]:
    for sub, d0 in [("all", L), ("120+ balls after", L[L.balls_after >= 120])]:
        for pc in ["gap_weighted_skill_cut", "market", "blend_fit_market", "blend_fit_rar_market", "believed_gain"]:
            d = d0[[pc, tcol]].dropna(); s = spearmanr(d[pc], d[tcol]).statistic
            bs = [spearmanr(*d.sample(len(d), replace=True, random_state=int(rng.integers(1e9))).to_numpy().T).statistic for _ in range(400)]
            top = d0.sort_values(pc, ascending=False).head(15)[tcol].mean()
            rows.append({"target": tcol, "subset": sub, "predictor": pc, "n": len(d), "spearman": round(s, 3), "ci90": f"{np.nanpercentile(bs,5):.3f} to {np.nanpercentile(bs,95):.3f}", "top15_mean_realised": round(top, 3), "all_mean": round(d0[tcol].mean(), 3)})
R = pd.DataFrame(rows); R.to_csv(OUT / "backtest_2026_blend_test.csv", index=False); print(R.to_string(index=False))
