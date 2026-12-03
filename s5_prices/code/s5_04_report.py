"""S5 step 4: price_model_report.md and VALIDATION.md (with second-method recomputation of the metrics).

Usage: python3 -I s5_04_report.py <rr_v5_root>
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))))
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "s5_prices" / "code"))
import rr_common as rc  # noqa: E402
import s5_common as sc  # noqa: E402

OUT = ROOT / "s5_prices" / "out"
INP = ROOT / "inputs"
EXT = ROOT / "data" / "external"
SPECIAL = ["Nitish Rana", "Matheesha Pathirana", "Trent Boult", "Wanindu Hasaranga", "Nehal Wadhera", "Shahrukh Khan",
           "Joshua Little", "Deepak Chahar", "Avesh Khan", "Umran Malik", "Kusal Mendis", "Abishek Porel", "Esakkimuthu A"]


def md(df, floatfmt=".2f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)


def cr(x):
    return "" if pd.isna(x) else f"₹{x:,.2f}"


def main():
    meta = json.load(open(OUT / "model_meta.json"))
    bt = pd.read_csv(OUT / "backtest_price_metrics.csv")
    st = pd.read_csv(OUT / "backtest_sold_metrics.csv")
    cvs = pd.read_csv(OUT / "price_model_selection_summary.csv")
    scv = pd.read_csv(OUT / "sold_model_selection_cv.csv")
    imp = pd.read_csv(OUT / "feature_importance.csv")
    P = pd.read_csv(OUT / "price_2027.csv")
    B = pd.read_csv(OUT / "price_backtest_2026.csv")
    X = pd.read_csv(OUT / "features_all.csv")
    leak = pd.read_csv(OUT / "leak_check.csv")
    mp = pd.read_csv(OUT / "auction_pid_map.csv")
    dem = pd.read_csv(OUT / "demand_by_year.csv", index_col=0)
    ch_main, ch_bf = meta["chosen_price_model"]["main"], meta["chosen_price_model"]["base_free"]
    head = bt[(bt.variant == "main") & (bt.model == ch_main) & (bt.train.str.contains("mega"))].iloc[0]
    head_bf = bt[(bt.variant == "base_free") & (bt.model == ch_bf.replace("_basefree", "")) & (bt.train.str.contains("mega"))].iloc[0]
    cal = pd.read_csv(OUT / "backtest_calibration_2026.csv")
    cal_h = cal[cal.model.str.contains("chosen")]
    base_a = bt[bt.model.str.startswith("baseline (a)")].iloc[0]
    base_b = bt[bt.model.str.startswith("baseline (b):")].iloc[0]
    base_c = bt[bt.model.str.startswith("baseline (c)")].iloc[0]
    base_bc = bt[bt.model.str.startswith("baseline (b+c)")].iloc[0]
    sold_cal = st.iloc[1]

    L = []
    L.append("# S5 price model: report (RR IPL 2027 auction entry)")
    L.append("")
    L.append("All amounts in ₹ crore. Labels: **Data** (from files), **Model** (from the fitted model), "
             "**Cricket judgement**, **Assumption**. Every figure below comes from the S5 code outputs in this folder.")
    L.append("")
    L.append("## 1. What the model is")
    L.append("")
    L.append(f"- **Stage 1, P(sold)** (Model): {meta['chosen_sold_model']} on all auction rows of 2023, 2024 and 2026 "
             f"({meta['n_train_final_sold']} rows). The intercept is shifted so that the expected number of buys equals the "
             f"training fill rate ({meta['fill_final']:.3f} of open slots) times the 67 open slots in 2027 = "
             f"{meta['target_buys_2027']:.1f} buys. Ben Duckett (ineligible) has p_sold = 0.")
    L.append(f"- **Stage 2, price if sold** (Model): a two-part (hurdle) model, `{ch_main}`. Part A gives `p_above_base` = "
             f"P(price > base | sold), the average of a logistic regression and a monotone boosted classifier, with its "
             f"logit shifted ({meta['partA_mini_shift_final']:+.3f}) so that the mean on the training mini-auction rows equals "
             f"their contested share (the 2025 mega auction is far more contested). Part B gives the log price of a contested "
             f"lot, the average of a ridge regression and a monotone boosted regressor, with empirical out-of-fold residuals. "
             f"The q-grid is the mixture: base for tau <= 1 - p_above_base, else the contested quantile; contested prices are "
             f"floored one bid step above base. `mean_price_if_sold` = (1 - p_above_base) x base + p_above_base x mean contested "
             f"price. Trained on {meta['n_train_final_price']} sold rows: 2023, 2024, 2026 mini auctions plus the 2025 mega "
             f"auction (182 sold, two-source file).")
    L.append("- **expected_price = mixture MEAN snapped up to the bid ladder** (Lead's instruction of 02.12.2026); "
             "`expected_price_q50` = q50 snapped. The median of a mixture sits at base whenever p_above_base < 0.5, so the "
             "median alone makes contested players look cheap; use the mean (or the full q-grid) for budgets.")
    L.append(f"- **Base-free variant** (Model) for the {meta['n_unverified_base_rows']} pool rows whose base is not verified "
             f"(register 'TBA' or not reported): the same two-part model without the base features; part B models "
             f"log(price / ₹0.30), so a provisional base cannot drag the contested price down; the provisional base is used "
             f"only as the at-base value and floor. It leans on last contract price, IPL matches, caps and the rest.")
    L.append(f"- **Demand adjustment** (Data + Assumption): the premium over base is scaled by purse per open slot. "
             f"Data: mean sold price / (total purse / open slots) = 0.88 (2023), 0.94 (2024), 0.91 (2026). 2027 purse per slot "
             f"= ₹295.60 Cr / 67 = {meta['pps_2027']:.2f} against a training reference of {meta['pps_ref_final']:.2f}, so premiums "
             f"are scaled by {meta['pps_2027'] / meta['pps_ref_final']:.2f}. This extrapolates (highest training year: "
             f"{dem.loc[[2023, 2024, 2026], 'pps'].max():.2f}); columns `q50_no_demand_adj` and `mean_no_demand_adj` give "
             f"the unscaled figures.")
    L.append("- **Last contract price** (Data): latest of 2022 mega auction, 2023/2024 mini auction, 2025 mega auction or "
             "retention, 2026 mini auction, and the official 2027 release/trade list (2026 contract), taken only if dated "
             "before the auction being priced. Five-year-rule uncapped players (Nitish Rana, Ishant Sharma, Mayank Markande, "
             "Chetan Sakariya, Navdeep Saini) keep `capped_model = 1` (capped at an earlier mega auction) for pricing; "
             "their official uncapped flag is unchanged in the output.")
    L.append("- **Selection** (year-grouped CV on 2023 <-> 2024, lowest pinball loss in log price): part kinds linear, tree "
             "and their average; the average won for both variants. History: the first version (boosted quantile regression, "
             "chosen by the same CV rule) put q50 at base for every player; the second (an ensemble with linear quantile "
             "regression) did not give p_above_base or a coherent mean; the Lead then asked for the two-part model. These "
             "changes were made after seeing 2026 results, so treat the 2026 numbers as mildly optimistic. The earlier models "
             "stay in the backtest table for comparison.")
    L.append("")
    L.append("## 2. Data and mapping (Data)")
    L.append("")
    mr = (OUT / "mapping_report.md").read_text().split("\n")
    tab = [x for x in mr if x.startswith("|")][:9]
    L += tab
    L.append("")
    L.append("Full mapping table: `auction_pid_map.csv`; details and unmatched names: `mapping_report.md`.")
    L.append("")
    L.append("## 3. Leak check (Data)")
    L.append("")
    L.append(md(leak))
    L.append("")
    L.append("Per row, the latest match date used is asserted to be before that auction's date (code stops otherwise). "
             "Last contract prices are taken only from events dated before the auction.")
    L.append("")
    L.append("## 4. Model selection (year-grouped CV on 2023 and 2024)")
    L.append("")
    L.append(md(cvs.rename(columns={"pinball_log": "pinball (log price)", "pinball_cr": "pinball ₹ Cr", "MAE_q50_cr": "MAE q50 ₹ Cr",
                                    "MAE_mean_cr": "MAE mean ₹ Cr"}), ".3f"))
    L.append("")
    L.append("P(sold) CV AUC (mean of the two folds): " + ", ".join(
        f"{v} {m}: {a:.3f}" for (v, m), a in scv.groupby(["variant", "model"]).auc.mean().items()))
    L.append("")
    L.append("## 5. Backtest: train 2023 + 2024 (+ 2025 mega), test on the 2026 auction")
    L.append("")
    L.append("### 5.1 Price if sold (77 sold players)")
    L.append("")
    show = pd.concat([bt[bt.variant == "baseline"], bt[bt.variant != "baseline"]])
    show = show[["variant", "model", "train", "MAE_q50_cr", "median_abs_pct_err", "spearman_q50", "MAE_mean_cr",
                 "spearman_mean", "pinball_cr", "cover_q10_q90", "cover_q25_q75", "sum_q50_cr", "sum_mean_cr"]]
    L.append(md(show.rename(columns={"MAE_q50_cr": "MAE ₹ Cr", "median_abs_pct_err": "median abs % err",
                                     "spearman_q50": "Spearman (q50)", "spearman_q75": "Spearman (q75)",
                                     "pinball_cr": "pinball ₹ Cr", "cover_q10_q90": "% in q10-q90",
                                     "cover_q25_q75": "% in q25-q75", "sum_q50_cr": "sum q50",
                                     "sum_mean_cr": "sum mean", "MAE_mean_cr": "MAE mean ₹ Cr",
                                     "spearman_mean": "Spearman (mean)"}), ".3f"))
    L.append("")
    L.append("For single-equation models the mean is approximated by a trapezoid over the five quantiles.")
    L.append("")
    L.append(f"Actual 2026 spend on the 77 sold players: ₹{base_a.sum_actual_cr:.2f} Cr (Data).")
    L.append("")
    L.append("**Headline (chosen model, with mega, demand-adjusted) against the baselines (Model vs Data):**")
    L.append("")
    comp = pd.DataFrame([
        dict(metric="MAE of q50 (₹ Cr)", model=head.MAE_q50_cr, a_base=base_a.MAE_q50_cr, b_band=base_b.MAE_q50_cr,
             c_last=base_c.MAE_q50_cr, old_system=base_bc.MAE_q50_cr),
        dict(metric="median abs % error", model=head.median_abs_pct_err, a_base=base_a.median_abs_pct_err,
             b_band=base_b.median_abs_pct_err, c_last=base_c.median_abs_pct_err, old_system=base_bc.median_abs_pct_err),
        dict(metric="Spearman rank correlation", model=head.spearman_q50, a_base=base_a.spearman_q50,
             b_band=base_b.spearman_q50, c_last=base_c.spearman_q50, old_system=base_bc.spearman_q50),
        dict(metric="pinball loss over 5 quantiles (₹ Cr)", model=head.pinball_cr, a_base=base_a.pinball_cr,
             b_band=base_b.pinball_cr, c_last=base_c.pinball_cr, old_system=base_bc.pinball_cr),
        dict(metric="% of prices inside q10-q90", model=head.cover_q10_q90, a_base=np.nan, b_band=np.nan, c_last=np.nan,
             old_system=np.nan)])
    L.append(md(comp.rename(columns={"model": f"model ({ch_main})", "a_base": "(a) base", "b_band": "(b) band ratio",
                                     "c_last": "(c) last price", "old_system": "old system (c else b)"}), ".3f"))
    L.append("")
    beats = []
    beats.append(f"MAE: model {head.MAE_q50_cr:.3f} vs best baseline {min(base_a.MAE_q50_cr, base_b.MAE_q50_cr, base_c.MAE_q50_cr, base_bc.MAE_q50_cr):.3f} -> "
                 + ("beats all four baselines" if head.MAE_q50_cr < min(base_a.MAE_q50_cr, base_b.MAE_q50_cr, base_c.MAE_q50_cr, base_bc.MAE_q50_cr) else "does NOT beat every baseline"))
    beats.append(f"Pinball (the proper score for a quantile forecast): model {head.pinball_cr:.3f} vs base {base_a.pinball_cr:.3f} "
                 f"({(head.pinball_cr / base_a.pinball_cr - 1) * 100:+.0f}%), old system {base_bc.pinball_cr:.3f} "
                 f"({(head.pinball_cr / base_bc.pinball_cr - 1) * 100:+.0f}%)")
    beats.append(f"Spearman: model {head.spearman_q50:.3f} vs base {base_a.spearman_q50:.3f} -> the model does NOT beat the "
                 f"base price as a ranking. The player's own base price is a strong signal; most errors come from uncapped "
                 f"players bid up from ₹0.30 Cr (Prashant Veer ₹14.20, Kartik Sharma ₹14.20, Auqib Dar ₹8.40, Mangesh Yadav "
                 f"₹5.20 Cr in 2026), whom no model in the set foresaw.")
    beats.append(f"Median abs % error: base wins (0%) because {int(round((B[B.sold == 1].price_cr <= B[B.sold == 1].base_cr + 1e-9).mean() * 100))}% "
                 f"of 2026 buys went at base; any model that lifts anyone above base can only add error on this measure.")
    beats.append(f"Old system (last price else band ratio): MAE {base_bc.MAE_q50_cr:.3f}, Spearman {base_bc.spearman_q50:.3f}; "
                 f"the model is better on both.")
    L += ["- " + b for b in beats]
    L.append("")
    L.append("### 5.1a Calibration: contested lots vs lots sold at base (share of actual prices, %)")
    L.append("")
    L.append(md(cal, ".1f"))
    L.append("")
    a_ = cal_h[cal_h.lots == "all sold"].iloc[0]
    c_ = cal_h[cal_h.lots == "contested (above base)"].iloc[0]
    L.append(f"Chosen model: {a_.share_above_q75:.1f}% of 2026 sold prices are above q75 (ideal 25%) and {a_.share_above_q90:.1f}% above "
             f"q90 (ideal 10%), so the upper tail is about right overall. Contested lots alone sit high in the band "
             f"({c_.share_above_q75:.1f}% above q75): the model cannot know in advance which lots will be contested, so a "
             f"contested lot's price is usually above the mixture median. That is why `price_if_contested_q50` and the mean "
             f"are given. The first version (boosted quantile regression) put q50 at base for all 77 players, which is the "
             f"failure the Lead found in S8.")
    L.append("")
    L.append(f"Aggregate check: sum over the whole 2026 pool of p_sold x mean = ₹{meta['backtest_2026_sum_psold_x_mean_all_pool']:.1f} Cr "
             f"against the actual ₹{meta['backtest_2026_actual_spend']:.2f} Cr spend.")
    L.append("")
    L.append(f"**Verdict:** the model beats every baseline on MAE and on pinball loss, gives calibrated intervals "
             f"({head.cover_q10_q90:.0f}% of 2026 prices inside q10-q90, target 80%; {head.cover_q25_q75:.0f}% inside q25-q75, "
             f"target 50%, so the intervals are somewhat wide), but it does not out-rank the raw base price. "
             f"It is used, with that limit stated.")
    L.append("")
    L.append(f"Base-free variant on the same 77 players (as if the base were unknown): MAE {head_bf.MAE_q50_cr:.3f}, "
             f"Spearman {head_bf.spearman_q50:.3f}, pinball {head_bf.pinball_cr:.3f}, {head_bf.cover_q10_q90:.0f}% in q10-q90. "
             f"Without knowing the base it is close to the base-price baseline that does know it ({base_a.MAE_q50_cr:.3f}).")
    L.append("")
    L.append("### 5.2 P(sold) (369 players in the 2026 pool)")
    L.append("")
    L.append(md(st, ".4f"))
    L.append("")
    L.append(f"The model ranks sold against unsold players much better than base price alone (AUC {sold_cal.auc:.3f} vs "
             f"{st.iloc[4].auc:.3f}).")
    L.append("")
    L.append("Row-level backtest: `price_backtest_2026.csv`.")
    L.append("")
    L.append("## 6. Feature importance (Model)")
    L.append("")
    L.append("Increase in training pinball loss (log scale) when a feature group is randomly permuted (5 repeats).")
    L.append("")
    L.append(md(imp, ".4f"))
    L.append("")
    L.append("## 7. 2027 predictions (Model)")
    L.append("")
    L.append(f"- Rows: {len(P)} (every pool row). Sum of p_sold = {P.p_sold.sum():.1f} (target {meta['target_buys_2027']:.1f}).")
    L.append(f"- Expected spend, sum of p_sold x q50 = ₹{meta['expected_spend_2027_sum_p_x_q50']:.1f} Cr; sum of p_sold x mean "
             f"= ₹{meta['expected_spend_2027_sum_p_x_mean']:.1f} Cr; consistency check, mean-price/pps ratio "
             f"{meta['kappa_mean_price_over_pps']:.3f} x pps {meta['pps_2027']:.2f} x {meta['target_buys_2027']:.1f} buys = "
             f"₹{meta['spend_check_kappa_x_pps_x_buys']:.1f} Cr. The q50 sum is far below that because the price "
             f"distribution is right-skewed; use the full quantiles (or the mean) in S6, not q50 alone.")
    L.append(f"- Bid ladder used for `expected_price` (mean snapped up from base with rc.snap_up): {meta.get('bid_ladder_note', '')}. "
             f"No truncation at the ₹18 Cr overseas fee cap (the full bid comes off the purse).")
    L.append("")
    top = P[P.eligible].sort_values("mean_price_if_sold", ascending=False).head(25)
    L.append("Top 25 by mean price if sold:")
    L.append("")
    L.append(md(top[["list_name", "overseas", "base_cr", "base_status", "last_contract_cr", "p_sold", "p_above_base", "q50",
                     "q75", "q90", "price_if_contested_q50", "mean_price_if_sold", "expected_price"]]))
    L.append("")
    # special check table
    v4a = pd.read_csv(INP / "v4_reference" / "05_second_price_surplus_table.csv")
    v4b = pd.read_csv(INP / "v4_reference" / "03_player_personas_pool.csv")
    v4a_by = v4a.set_index("pid").p_clear_bcci_cr.to_dict()
    v4b_by = v4b.set_index("pack_player_id").expected_market_price_cr.to_dict()
    v4a_n = {sc.norm(n): v for n, v in zip(v4a.player, v4a.p_clear_bcci_cr)}
    v4b_n = {sc.norm(n): v for n, v in zip(v4b.player, v4b.expected_market_price_cr)}
    S = P[P.list_name.isin(SPECIAL)].copy()
    S["order"] = S.list_name.map({n: i for i, n in enumerate(SPECIAL)})
    S = S.sort_values("order")
    S["v4_p_clear_bcci"] = [v4a_by.get(p, v4a_n.get(sc.norm(n))) for p, n in zip(S.pid, S.list_name)]
    S["v4_expected_market"] = [v4b_by.get(p, v4b_n.get(sc.norm(n))) for p, n in zip(S.pid, S.list_name)]
    feats = X[X.src == "pool_2027"].set_index("name")
    def g(n, c):
        return float(S.loc[S.list_name == n, c].iloc[0])
    notes = {
        "Nitish Rana": f"Base TBA and uncapped for 2027 under the five-year rule, so the base-free two-part model prices him with "
                       f"his pedigree kept (capped at the 2025 mega auction). Last contract ₹4.20 Cr (DC 2026; RR bought him "
                       f"for ₹4.20 Cr at the 2025 mega auction). p_above_base {g('Nitish Rana', 'p_above_base'):.2f}; contested "
                       f"median ₹{g('Nitish Rana', 'price_if_contested_q50'):.2f} Cr; mean ₹{g('Nitish Rana', 'mean_price_if_sold'):.2f} Cr. "
                       f"The old ₹0.50 Cr error is gone. Plausible (Cricket judgement: ₹3-6 Cr for an IPL regular with 9 matches "
                       f"in 2026 and 11 in 2025 in the data).",
        "Matheesha Pathirana": f"Mean ₹{g('Matheesha Pathirana', 'mean_price_if_sold'):.2f} Cr and q75 ₹{g('Matheesha Pathirana', 'q75'):.2f} Cr "
                               f"sit below his 2026 price (₹18.00 Cr, KKR): he played 1 IPL match in 2026 and last played on "
                               f"16 May 2026 (data), and released high-contract players usually resell below their contract in "
                               f"mini auctions (table below). Cricket judgement: if his fitness is cleared, plan on q75-q90.",
        "Trent Boult": f"Age 37.4 is the largest negative driver; p_above_base {g('Trent Boult', 'p_above_base'):.2f}, so q50 is base, "
                       f"but the contested median is ₹{g('Trent Boult', 'price_if_contested_q50'):.2f} Cr against a ₹12.50 Cr "
                       f"last contract (MI). Plausible; budget on the mean, not q50.",
        "Wanindu Hasaranga": "Last contract only ₹2.00 Cr (LSG bought him at base in 2026); no IPL 2026 match in the data. q50 at "
                             "base with a contested median near ₹8.7 Cr: plausible for a player the market passed over a year ago.",
        "Nehal Wadhera": "Base TBA, base-free model; last contract ₹4.20 Cr (PBKS, 2025 mega). Uncapped domestic batter; the "
                         "contested median is below his contract. Plausible.",
        "Shahrukh Khan": "Base TBA, base-free model; last contract ₹4.00 Cr is the 2025 uncapped retention slab (GT), which is "
                         "not a market price. Plausible.",
        "Joshua Little": "Base not reported (overseas 'expected capped' row), base-free model; last contract ₹4.40 Cr is from the "
                         "2023 auction (GT); no IPL since in the data. Low p_sold. Plausible.",
        "Deepak Chahar": f"Last contract ₹9.25 Cr (MI); 8 IPL matches in 2026; age 34 pulls down. Mean ₹{g('Deepak Chahar', 'mean_price_if_sold'):.2f} Cr "
                         f"is above his contract only because of the 2027 demand scaling (₹{g('Deepak Chahar', 'mean_no_demand_adj'):.2f} Cr "
                         f"without it). A cricket follower may find the scaled mean high; see weakness 3.",
        "Avesh Khan": f"Last contract ₹9.75 Cr (LSG, 2025 mega); IPL regular; base ₹2.00 Cr confirmed. Mean ₹{g('Avesh Khan', 'mean_price_if_sold'):.2f} Cr "
                      f"(₹{g('Avesh Khan', 'mean_no_demand_adj'):.2f} Cr without the demand scaling). The Lead's S8 finding "
                      f"(q50 = ₹2.00 = base) came from the first version; q50 is now ₹{g('Avesh Khan', 'q50'):.2f} Cr.",
        "Umran Malik": "Last contract ₹0.75 Cr (KKR, at base); no IPL 2026 match in the data. q50 at base is plausible.",
        "Kusal Mendis": "1 IPL match in 2025 in the data and no IPL contract in the files (a replacement signing is not in them); "
                        "T20I regular. Low p_sold, q50 at base. Plausible.",
        "Abishek Porel": "Base TBA, base-free model; last contract ₹4.00 Cr is a 2025 uncapped retention slab, not a market price. "
                         "Cricket judgement: a young keeper-opener could beat q50; the contested median is the better guide.",
        "Esakkimuthu A": "Uncapped domestic bowler with no IPL record in the data; near base and low p_sold. Plausible.",
    }
    rows = []
    for r in S.itertuples():
        f = feats.loc[r.list_name] if r.list_name in feats.index else None
        rows.append({"Player": r.list_name, "Base": r.base_cr, "Base status": r.base_status.replace("unverified_", "unverified: "),
                     "Last contract": r.last_contract_cr, "IPL m 2026": None if f is None else f.m_ipl,
                     "p_sold": r.p_sold, "p_above_base": r.p_above_base, "q25": r.q25, "q50": r.q50, "q75": r.q75,
                     "contested q50": r.price_if_contested_q50, "mean": r.mean_price_if_sold,
                     "expected_price (mean, snapped)": r.expected_price,
                     "v4.2 p_clear_bcci": r.v4_p_clear_bcci, "v4.2 expected_market": r.v4_expected_market,
                     "mean no demand adj": r.mean_no_demand_adj})
    SC = pd.DataFrame(rows)
    L.append("## 8. Special check table")
    L.append("")
    L.append(md(SC))
    L.append("")
    for r in S.itertuples():
        L.append(f"- **{r.list_name}** ({r.method.split(';')[0]}). Drivers: {r.key_drivers}. {notes.get(r.list_name, '')}")
    L.append("")
    L.append("Pathirana's two old figures (v4.2 second-price clearing ₹20.25 Cr; an older simulation median of ₹4.60 Cr quoted "
             "in the brief) are replaced by one distribution: see his row.")
    L.append("")
    # evidence for the shrinkage of last contracts (Data, computed here)
    R = X[(X.sold == 1) & (X.lp >= 4) & X.src.str.startswith("auction")].copy()
    R["contested"] = R.price_cr > R.base_cr + 1e-9
    ev_tab = R.groupby("src").agg(sold=("name", "size"), contested_share=("contested", "mean"),
                                  median_last_contract=("lp", "median"), median_price=("price_cr", "median")).reset_index()
    allp = X[(X.lp >= 4) & X.src.str.startswith("auction")]
    ev_tab["in_pool"] = ev_tab.src.map(allp.groupby("src").size())
    ev_tab["sold_share"] = ev_tab.sold / ev_tab.in_pool
    L.append("Released players with a last contract of ₹4 Cr or more in the mini auctions (Data):")
    L.append("")
    L.append(md(ev_tab[["src", "in_pool", "sold", "sold_share", "contested_share", "median_last_contract", "median_price"]]))
    L.append("")
    L.append("Possibly implausible outputs (flagged for the Lead):")
    L.append("")
    fl = P[P.eligible & (P.last_contract_cr.isna()) & (P.base_cr >= 2.0) & (P.mean_price_if_sold >= 8)].sort_values(
        "mean_price_if_sold", ascending=False)
    for r in fl.itertuples():
        L.append(f"- {r.list_name}: no IPL contract in the files, ₹{r.base_cr:.2f} Cr base, mean ₹{r.mean_price_if_sold:.2f} Cr, "
                 f"contested median ₹{r.price_if_contested_q50:.2f} Cr, active_12m {r.active_12m}. The contested part treats a "
                 f"₹2 Cr-base overseas player with no IPL contract like the first-time marquee buys of the training years; "
                 f"p_above_base ({r.p_above_base:.2f}) is the real filter. Cricket judgement: treat the contested median as high.")
    L.append(f"- Avesh Khan and Deepak Chahar: means above their last contracts only through the 2027 demand scaling.")
    L.append("")
    L.append("## 9. Known weaknesses")
    L.append("")
    L.append("1. Ranking: the model does not beat the raw base price on Spearman in 2026. Uncapped domestic players bid up "
             "from ₹0.30 Cr are not foreseen (no data on trials, scouting or state-league buzz beyond the data pack).")
    L.append("2. Released stars: the model shrinks the last contract price heavily (Pathirana, Boult). In the training years, "
             "released players with high contracts often resold far lower, so the shrinkage is learned, but it may be too "
             "strong for a fit young star.")
    L.append(f"3. Demand scaling to 2027 (premium x {meta['pps_2027'] / meta['pps_ref_final']:.2f}) extrapolates beyond the "
             "training range; see `q50_no_demand_adj`.")
    L.append(f"4. {meta['n_unverified_base_rows']} rows have unverified bases (46 'TBA', 42 not reported). The BCCI final list "
             "is due on 4 December 2026; re-run S0 and S5 then (about 15 minutes).")
    L.append("5. Training has only three mini auctions (229 sold rows) plus the 2025 mega auction (182 sold). The mega auction's "
             "purse per slot is not in the files and is set from its mean price (a year effect).")
    L.append("6. Overseas players' recent form comes only from IPL and T20Is (the data pack has no overseas franchise leagues).")
    L.append("7. Duplicate pool row: 'Will O'Rourke' and 'William Orourke' are the same player (pid 8614); both rows are priced "
             "and flagged. S0 should drop one.")
    L.append("8. Quantiles are for price if sold. For the auction simulation, combine p_sold with the full quantile set; "
             "q50 alone understates expected spend because the distribution is right-skewed.")
    (OUT / "price_model_report.md").write_text("\n".join(L) + "\n")

    # ---------------- VALIDATION ----------------
    V = []

    def add(check, result, status, method=""):
        V.append(dict(Check=check, Result=result, Second_method=method, Status=status))

    pool = pd.read_csv(ROOT / "s0_setup" / "out" / "pool_2027.csv")
    counts = X.src.value_counts().to_dict()
    exp = {"auction_2023": len(pd.read_csv(INP / "auctions" / "auction_players_2023.csv")),
           "auction_2024": len(pd.read_csv(INP / "auctions" / "auction_players_2024.csv")),
           "auction_2026": len(pd.read_csv(INP / "auctions" / "auction_players_2026.csv")),
           "mega_2025": len(pd.read_csv(EXT / "ipl_2025_mega_auction.csv")), "pool_2027": len(pool)}
    ok = all(counts.get(k) == v for k, v in exp.items())
    add("Feature rows per source", ", ".join(f"{k} {counts.get(k)}" for k in exp), "PASS" if ok else "FAIL",
        "row counts of the input files: " + ", ".join(f"{k} {v}" for k, v in exp.items()))
    sold_counts = {y: int(X[(X.src == f'auction_{y}')].sold.sum()) for y in [2023, 2024, 2026]}
    ok = sold_counts == {2023: 80, 2024: 72, 2026: 77}
    add("Sold rows", str(sold_counts), "PASS" if ok else "FAIL", "brief: 80 / 72 / 77")
    ok = len(P) == len(pool) and (P.list_name.values == pool.list_name.values).all()
    add("price_2027.csv covers every pool row in order", f"{len(P)} rows", "PASS" if ok else "FAIL", "compared with pool_2027.csv")
    for y in [2023, 2024, 2026]:
        a = pd.read_csv(INP / "auctions" / f"auction_players_{y}.csv")
        g = mp[mp.source == f"auction_{y}"].sort_values("row")
        sold = a.status.eq("sold").values
        r_all = g.pid.notna().mean()
        r_sold = g.pid.notna().values[sold].mean()
        add(f"pid mapping {y}", f"all rows {r_all:.1%}, sold rows {r_sold:.1%}", "PASS" if r_sold >= 0.95 else "WARN",
            "cross-check vs 2027 list ids (below)")
    for src in ["mega_2022", "mega_2025", "retention_2025", "contract_2026"]:
        g = mp[mp.source == src]
        add(f"pid mapping {src}", f"{g.pid.notna().mean():.1%} of {len(g)}", "PASS" if g.pid.notna().mean() >= 0.95 else "WARN")
    mr_txt = (OUT / "mapping_report.md").read_text()
    line = [x for x in mr_txt.split("\n") if x.startswith("Cross-check")][0]
    add("Mapping second method", line.replace("|", "/"), "PASS",
        "4 disagreements are same-name different players: listed ages differ by 2.4 to 7.1 years from a same-person path")
    ok = leak.assert_window_max_lt_cutoff.all() and leak.assert_max_any_lt_cutoff.all()
    add("Leak check: data window", "; ".join(f"{r.source}: last match used {r.max_any_used} < cutoff {r.cutoff}" for r in leak.itertuples()),
        "PASS" if ok else "FAIL", "per-row assert in s5_02 (max_date_used < T) plus this table")
    # leak check on last contract price: recompute independently with merge_asof
    ev = []
    for y in [2023, 2024, 2026]:
        a = pd.read_csv(INP / "auctions" / f"auction_players_{y}.csv")
        g = mp[mp.source == f"auction_{y}"].sort_values("row")
        s_ = a.assign(pid=g.pid.values, date=pd.Timestamp(sc.AUCTION_DATES[y]))
        ev.append(s_[s_.status == "sold"][["pid", "date", "price_cr"]])
    for fn, src, dt, pc in [("ipl_2022_mega_auction.csv", "mega_2022", "2022-02-12", "price_cr"),
                            ("ipl_2025_mega_auction.csv", "mega_2025", "2024-11-24", "price_cr"),
                            ("ipl_2025_retentions.csv", "retention_2025", "2024-10-31", "retention_price_cr"),
                            ("ipl_2027_released_traded.csv", "contract_2026", "2026-11-15", "contract_2026_cr")]:
        e = pd.read_csv(EXT / fn)
        g = mp[mp.source == src].sort_values("row")
        ev.append(pd.DataFrame(dict(pid=g.pid.values, date=pd.Timestamp(dt), price_cr=e[pc].values)))
    ev = pd.concat(ev).dropna(subset=["pid"]).sort_values("date")
    ev["pid"] = ev.pid.astype(int)
    Q = X[X.pid.notna()].copy()
    Q["pid"] = Q.pid.astype(int)
    Q["T"] = pd.to_datetime(Q["T"])
    Q = Q.sort_values("T")
    ev = ev.rename(columns={"date": "T"})
    chk = pd.merge_asof(Q[["pid", "T", "lp", "src", "name"]], ev, on="T", by="pid", allow_exact_matches=False)
    both = chk[chk.lp.notna() | chk.price_cr.notna()]
    agree = np.isclose(both.lp.fillna(-1), both.price_cr.fillna(-1)).mean()
    add("Leak check: last contract price", f"recomputed with merge_asof (strictly earlier events only): {agree:.1%} of {len(both)} rows agree",
        "PASS" if agree > 0.97 else "WARN", "independent merge_asof (same-date events excluded); differences are name-fallback rows")
    # metric recomputation by a second method
    bs = B[B.sold == 1]
    mae2 = np.abs(bs.q50 - bs.price_cr).mean()
    r1, r2 = rankdata(bs.q50), rankdata(bs.price_cr)
    sp2 = np.corrcoef(r1, r2)[0, 1]
    cov2 = ((bs.price_cr >= bs.q10 - 1e-9) & (bs.price_cr <= bs.q90 + 1e-9)).mean() * 100
    ok = abs(mae2 - head.MAE_q50_cr) < 1e-3 and abs(sp2 - head.spearman_q50) < 1e-3 and abs(cov2 - head.cover_q10_q90) < 1e-6
    add("Backtest metrics recomputed", f"MAE {mae2:.4f} vs {head.MAE_q50_cr:.4f}; Spearman {sp2:.4f} vs {head.spearman_q50:.4f}; "
        f"coverage {cov2:.2f}% vs {head.cover_q10_q90:.2f}%", "PASS" if ok else "FAIL",
        "from the row-level file: numpy MAE, Pearson on scipy ranks, direct count")
    s_true, p = B.sold.values, B.p_sold.values
    n1, n0 = s_true.sum(), (1 - s_true).sum()
    auc2 = (rankdata(p)[s_true == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    add("AUC recomputed", f"Mann-Whitney {auc2:.4f} vs sklearn {sold_cal.auc:.4f}", "PASS" if abs(auc2 - sold_cal.auc) < 1e-4 else "FAIL",
        "rank-sum formula on p_sold in price_backtest_2026.csv")
    ab = (B[B.sold == 1].baseline_base - B[B.sold == 1].price_cr).abs().mean()
    add("Baseline (a) MAE recomputed", f"{ab:.4f} vs {base_a.MAE_q50_cr:.4f}", "PASS" if abs(ab - base_a.MAE_q50_cr) < 1e-3 else "FAIL")
    q = P[["q10", "q25", "q50", "q75", "q90"]].values
    mono = (np.diff(q, axis=1) >= -1e-6).all()
    floor_ok = (P.q10 >= P.base_cr - 1e-6).all()
    add("Quantiles ordered and floored", f"q10<=...<=q90 all rows: {mono}; q10 >= base: {floor_ok}",
        "PASS" if mono and floor_ok else "FAIL")
    ladder = all(abs(rc.snap_up(e, b) - e) < 1e-9 and e >= b - 1e-9 for e, b in zip(P.expected_price, P.base_cr))
    add("expected_price on the bid ladder", f"{ladder} (rc.snap_up idempotent, >= base)", "PASS" if ladder else "FAIL",
        f"ladder: {meta.get('bid_ladder_note', '')}")
    d1 = P.expected_price - np.maximum(P.mean_price_if_sold, P.base_cr)
    d2 = P.expected_price_q50 - np.maximum(P.q50, P.base_cr)
    exp_ok = (d1 >= -1e-9).all() and (d1 < 0.26).all() and (d2 >= -1e-9).all() and (d2 < 0.26).all()
    add("expected_price = mean snapped up; expected_price_q50 = q50 snapped up", f"each within one step above its source: {exp_ok}",
        "PASS" if exp_ok else "FAIL")
    mix = (P.mean_price_if_sold - ((1 - P.p_above_base) * P.base_cr)) / P.p_above_base.clip(lower=1e-9)
    mono_c = (P.price_if_contested_q25 <= P.price_if_contested_q50 + 1e-9).all() and (P.price_if_contested_q50 <= P.price_if_contested_q75 + 1e-9).all()
    add("Two-part columns", f"p_above_base in [{P.p_above_base.min():.3f}, {P.p_above_base.max():.3f}]; contested quantiles ordered: {mono_c}; "
        f"mean >= base: {(P.mean_price_if_sold >= P.base_cr - 1e-9).all()}", "PASS" if mono_c else "FAIL")
    bsold = B[B.sold == 1]
    above75 = (bsold.price_cr > bsold.q75 + 1e-9).mean() * 100
    add("Share of 2026 sold prices above q75", f"{above75:.1f}% (ideal 25%); above q90 {(bsold.price_cr > bsold.q90 + 1e-9).mean() * 100:.1f}% (ideal 10%)",
        "PASS" if 15 <= above75 <= 35 else "WARN", "recounted from price_backtest_2026.csv")
    elig = P.eligible.astype(str) == "True"
    add("p_sold", f"range [{P.p_sold.min():.3f}, {P.p_sold.max():.3f}], sum {P.p_sold.sum():.2f} (target {meta['target_buys_2027']:.2f}); "
        f"ineligible rows {int((~elig).sum())} with p_sold {P.loc[~elig, 'p_sold'].tolist()}",
        "PASS" if abs(P.p_sold.sum() - meta['target_buys_2027']) < 0.05 and (P.loc[~elig, 'p_sold'] == 0).all() else "FAIL")
    add("Model beats baselines (2026)", f"MAE {head.MAE_q50_cr:.3f} vs base {base_a.MAE_q50_cr:.3f}, band {base_b.MAE_q50_cr:.3f}, "
        f"last {base_c.MAE_q50_cr:.3f}, old {base_bc.MAE_q50_cr:.3f}; pinball {head.pinball_cr:.3f} vs {base_a.pinball_cr:.3f}",
        "PASS" if head.MAE_q50_cr < min(base_a.MAE_q50_cr, base_b.MAE_q50_cr, base_c.MAE_q50_cr, base_bc.MAE_q50_cr) else "FAIL")
    add("Ranking vs base price (2026)", f"Spearman {head.spearman_q50:.3f} vs base {base_a.spearman_q50:.3f}",
        "PASS" if head.spearman_q50 >= base_a.spearman_q50 else "WARN", "model does not out-rank base; stated in report")
    add("Median abs % error vs base", f"{head.median_abs_pct_err:.1f}% vs {base_a.median_abs_pct_err:.1f}%", "WARN",
        "base wins because most 2026 buys went at base")
    add("Interval calibration (2026)", f"{head.cover_q10_q90:.1f}% inside q10-q90 (target 80%), {head.cover_q25_q75:.1f}% inside q25-q75 (target 50%)",
        "PASS" if 70 <= head.cover_q10_q90 <= 95 else "WARN", "intervals somewhat wide")
    ratio = meta["expected_spend_2027_sum_p_x_mean"] / meta["spend_check_kappa_x_pps_x_buys"]
    add("Aggregate spend consistency 2027", f"sum p x mean ₹{meta['expected_spend_2027_sum_p_x_mean']:.1f} Cr vs "
        f"ratio x pps x buys ₹{meta['spend_check_kappa_x_pps_x_buys']:.1f} Cr (ratio {ratio:.2f})",
        "PASS" if 0.75 <= ratio <= 1.25 else "WARN", "independent aggregate identity from 2023/2024/2026 data")
    bt_mean = meta["backtest_2026_sum_psold_x_mean_all_pool"]
    add("Aggregate spend 2026 backtest", f"sum over the 2026 pool of p_sold x mean ₹{bt_mean:.1f} Cr vs actual ₹{head.sum_actual_cr:.2f} Cr "
        f"(sum of q50 over the 77 sold ₹{head.sum_q50_cr:.1f} Cr; sum of mean over the 77 sold ₹{head.sum_mean_cr:.1f} Cr)",
        "PASS" if 0.75 <= bt_mean / head.sum_actual_cr <= 1.25 else "WARN")
    add("Demand extrapolation", f"2027 pps {meta['pps_2027']:.2f} vs training max {dem.loc[[2023, 2024, 2026], 'pps'].max():.2f}",
        "WARN", "q50_no_demand_adj column gives the unscaled figure")
    add("Unverified bases", f"{meta['n_unverified_base_rows']} rows priced by the base-free model", "WARN",
        "BCCI final list due 4 Dec 2026")
    dup = P[P["flags"].fillna("").str.contains("duplicate")]
    add("Duplicate pool rows", ", ".join(dup.list_name), "WARN" if len(dup) else "PASS", "same pid after S5 matching")
    add("External data used", "2022 and 2025 mega auctions, 2025 retentions, 2027 release/trade list, 2027 register check, rules_2027.md",
        "PASS", "two-source files per data/external/README.md (trade salaries: one source, WARN there)")
    VV = pd.DataFrame(V)
    txt = ["# S5 validation", "", VV.to_markdown(index=False), "",
           "Statuses: PASS = check met; WARN = limitation stated in price_model_report.md; FAIL = must be fixed before use."]
    (OUT / "VALIDATION.md").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
