"""S8f: which quality-lens definition works best inside the three-lens blend on the 2026 backtest? (Model, leak-free)
Variants at the 15.12.2025 cutoff: sum = bat + bowl Cautious RAR/match (current); sum_prior = same with the S3b
contact-quality prior blended where a discipline has < 300 balls (k = 3200); primary = only the player's main discipline
(more balls); primary_prior = main discipline with the prior if < 300 balls. Same targets and blend as S8e."""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
import rr_common as rc
src = open((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/s3_skills/code/s3b_quality_prior.py").read()
exec(src.split("def realised(")[0])  # constants, feature lists, spin map
OUT = rc.V5 / "s8_backtest" / "out"
L = pd.read_csv(OUT / "backtest_2026_predictor_race_rows.csv")
L["market"] = L.last_price.fillna(L.base_cr)
fb = pd.read_csv(rc.INPUTS / "leak_free_cutoffs/features_bat_2025.csv"); fw = pd.read_csv(rc.INPUTS / "leak_free_cutoffs/features_bowl_2025.csv")
cols = {}
for disc, F, mech, nc in [("bat", fb, BAT_MECH, "Balls Faced"), ("bowl", fw, BOWL_MECH, "Legal Balls")]:
    X = F[list(mech)].copy()
    if disc == "bowl":
        X["is_spin"] = F.player_id.map(spin_of).fillna(False).astype(float)
        X["speed_imputed"] = (F["Med Speed kph"].isin([132.3, 91.8])).astype(float)
        X["spin_x_speed"] = X.is_spin * F["Med Speed kph"]
    X = X.fillna(X.median()); n = F[nc].astype(float); rar = F["Cautious RAR/Match"].astype(float); tr = n >= 300
    sc = StandardScaler().fit(X[tr]); m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(sc.transform(X[tr]), rar[tr])
    prior = m.predict(sc.transform(X)); bl = np.where(n < 300, (n * rar + 3200 * prior) / (n + 3200), rar)
    cols[disc] = pd.DataFrame({"n": n.values, "rar": rar.values, "rar_p": bl}, index=F.player_id.values)
B, W = cols["bat"], cols["bowl"]
def get(df, p, c):
    return df.at[p, c] if p in df.index else np.nan
for v in ["sum", "sum_prior", "primary", "primary_prior"]:
    out = []
    for p in L.pid:
        nb, nw = get(B, p, "n"), get(W, p, "n"); nb = 0 if pd.isna(nb) else nb; nw = 0 if pd.isna(nw) else nw
        c = "rar_p" if v.endswith("prior") else "rar"
        if v.startswith("sum"):
            out.append(np.nansum([get(B, p, c), get(W, p, c)]) if (nb + nw) > 0 else np.nan)
        else:
            out.append(get(B, p, c) if nb >= nw else get(W, p, c))
    L[f"q_{v}"] = out
r = lambda s: s.rank(pct=True)
rng = np.random.default_rng(11); rows = []
for v in ["sum", "sum_prior", "primary", "primary_prior"]:
    q = L[f"q_{v}"].fillna(L[f"q_{v}"].median())
    L[f"blend_{v}"] = (r(L.gap_weighted_skill_cut) + r(L.market) + r(q)) / 3
    for tcol in ["realised_gain", "soft_fill_real"]:
        for sub, d0 in [("all", L), ("120+ balls after", L[L.balls_after >= 120])]:
            for pc in [f"q_{v}", f"blend_{v}"]:
                d = d0[[pc, tcol]].dropna(); s = spearmanr(d[pc], d[tcol]).statistic
                bs = [spearmanr(*d.sample(len(d), replace=True, random_state=int(rng.integers(1e9))).to_numpy().T).statistic for _ in range(300)]
                rows.append({"variant": v, "predictor": "quality alone" if pc.startswith("q_") else "three-lens blend", "target": tcol, "subset": sub,
                             "n": len(d), "spearman": round(s, 3), "ci90": f"{np.nanpercentile(bs,5):.3f} to {np.nanpercentile(bs,95):.3f}",
                             "top15_mean_realised": round(d0.sort_values(pc, ascending=False).head(15)[tcol].mean(), 3)})
R = pd.DataFrame(rows); R.to_csv(OUT / "backtest_2026_quality_variants.csv", index=False)
L.to_csv(OUT / "backtest_2026_quality_variant_rows.csv", index=False)
print(R[R.predictor == "three-lens blend"].to_string(index=False)); print(R[R.predictor == "quality alone"][["variant","target","subset","spearman","top15_mean_realised"]].to_string(index=False))
