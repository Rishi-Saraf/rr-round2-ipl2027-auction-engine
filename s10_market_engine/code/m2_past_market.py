"""M2: what the model would have known on the morning of two past auctions (Model, leak-free).

For the IPL 2024 auction (19.12.2023) and the IPL 2026 auction (16.12.2025), using only data from before each one:
  ratings  the nine department ratings (the checkpoint engine, the same code as s3_skills/code/s3_01_components.py);
           2026 reuses the saved cutoff of 15.12.2025, 2024 is built here at 18.12.2023
  prices   the price model's distribution of each lot (s5_prices/code/s5_03_model.py, unchanged): trained on the 2023 auction for 2024,
           and on 2023, 2024 and the 2025 mega auction for 2026 (the same fit as the 2026 backtest)
  sold     the model's chance that the lot is sold, set so that the expected number sold is past fill rate x open slots
Known look-ahead (small, the same as in the Round 2 backtest): the score's job weights and scales, and the pitch mix of the ten home
grounds, come from the full data.
Writes s10_market_engine/out/: past_lots.csv, past_price_dist.csv, past_ratings_2024.csv, past_ratings_2026.csv."""
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RR_ROOT") or Path(__file__).resolve().parents[2])
os.environ["RR_ROOT"] = str(ROOT)
for p in (ROOT / "lib", ROOT / "s5_prices" / "code", ROOT / "s3_skills" / "code", ROOT / "upstream" / "engine_scripts"):
    sys.path.insert(0, str(p))
sys.argv = [sys.argv[0], str(ROOT)]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s5_03_model as P  # noqa: E402

OUT = ROOT / "s10_market_engine" / "out"
CUT_2024 = "2023-12-18"


def ratings():
    comp = pickle.load(open(ROOT / "s3_skills/out/cache/components.pkl", "rb"))
    f26 = comp["fold_test"]
    assert pd.Timestamp(f26["max_date"]) <= pd.Timestamp("2025-12-15")
    import config
    import rr_nonlinear_submod_v2 as nl
    import s3_engine as E
    bbb, matches, _, players, p11 = nl.load_raw_tables()
    pred = pd.read_csv(config.PRED_CSV)
    wk = set(pd.to_numeric(pred.loc[pred["role"] == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int)) | set(config.RR_VERIFIED_BACKUP_WK_IDS)
    b, _, p, mx = nl.slice_by_cutoff(bbb, matches, p11, CUT_2024)
    assert mx <= pd.Timestamp(CUT_2024), "leak"
    U24, _, _, _ = E.build_components(b, p, players, wk, target_season=2024)
    print(f"2024 ratings: {len(b)} deliveries to {mx.date()}, {U24.shape[0]} players; 2026 ratings: to {f26['max_date']}, {f26['U'].shape[0]} players")
    return {2024: U24, 2026: f26["U"]}


def prices():
    X = P.prep(pd.read_csv(P.OUT / "features_all.csv"))
    dem = pd.read_csv(P.OUT / "demand_by_year.csv", index_col=0)

    def kappa(srcs):
        return float(np.mean([X[(X.src == s) & (X.sold == 1)].price_cr.mean() / X[X.src == s].pps.iloc[0] for s in srcs]))
    lots, dist = [], []
    for year, minis, mega in ((2024, ["auction_2023"], False), (2026, ["auction_2023", "auction_2024"], True)):
        X.loc[X.src == "mega_2025", "pps"] = X[X.src == "mega_2025"].price_cr.mean() / kappa(minis)
        ref = X[X.src.isin(minis) & (X.sold == 1)].pps.mean()
        tr = X[X.src.isin(minis + (["mega_2025"] if mega else [])) & (X.sold == 1)]
        te = X[X.src == f"auction_{year}"].copy()
        mdl = P.TwoPart("avg", False).fit(tr, np.maximum(P.adj_price(tr, ref).values, tr.base_cr.values))
        d = P.discrete_dist(mdl, te, te.pps.values, ref, cap=P.price_cap(year))
        S = X[X.src.isin(minis)]
        dec = P.LogitSold(P.FEATS).fit(S, S.sold.values).decision(te)
        fill = float((S.groupby("src").sold.sum() / dem.loc[[int(s[-4:]) for s in minis], "slots"].values).mean())
        te["p_sold"] = 1 / (1 + np.exp(-(dec + P.calibrate_shift(dec, fill * dem.loc[year, "slots"]))))
        te["mean_if_sold"] = d["mean"]
        te["median_if_sold"] = d["Q"][:, 2]
        te = te.reset_index(drop=True)
        a = pd.read_csv(ROOT / f"inputs/auctions/auction_players_{year}.csv")
        assert (a.name.values == te.name.values).all()
        te["team"], te["lot"], te["auction"] = a.team.values, range(len(te)), year
        te["overseas"] = a.overseas.astype(bool).values
        lots.append(te[["auction", "lot", "name", "pid", "overseas", "capped", "role", "base_cr", "sold", "price_cr", "team", "p_sold", "mean_if_sold", "median_if_sold"]])
        for i in range(len(te)):
            v, c = np.unique(d["C"][i], return_counts=True)
            dist += [(year, i, float(d["base"][i]), float(1 - d["pA"][i]), 1)] + [(year, i, float(x), float(d["pA"][i] * n / d["C"].shape[1]), 0) for x, n in zip(v, c)]
        s = te[te.sold == 1]
        print(f"{year}: {len(te)} lots, {int(te.sold.sum())} sold, expected sold {te.p_sold.sum():.1f}; trained on {len(tr)} sold lots; mean absolute error of the median {np.abs(s.median_if_sold - s.price_cr).mean():.3f}")
        if year == 2026:  # the same fit as the Round 2 backtest file
            bt = pd.read_csv(P.OUT / "price_backtest_2026.csv")
            print("   agrees with the Round 2 backtest file:", float(np.abs(bt.mean_ladder.values - te.mean_if_sold.values).max()) < 1e-3, float(np.abs(bt.p_sold.values - te.p_sold.values).max()) < 1e-3)
    pd.concat(lots).to_csv(OUT / "past_lots.csv", index=False)
    pd.DataFrame(dist, columns=["auction", "lot", "price_cr", "prob_if_sold", "at_base"]).to_csv(OUT / "past_price_dist.csv", index=False)


if __name__ == "__main__":
    for y, U in ratings().items():
        U.round(3).to_csv(OUT / f"past_ratings_{y}.csv")
    prices()
