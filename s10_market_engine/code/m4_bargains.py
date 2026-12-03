"""Do the players our plans go for cost more than the simulator says? (Model, tested on the IPL 2024 and IPL 2026 auctions)

A plan search picks the players who look strong for their price. If the price model is wrong about a player, it is more likely to be wrong in our
favour for exactly those players. So the simulated prices are tested here on the players a search would have picked, not on all lots.

For each past auction, with ratings and prices from before that auction (no leakage):
  the 30 strongest   the lots that add most, on average, to the ten teams' own squad strength
  the 30 best buys   the lots that add most for each rupee the simulator expects them to cost
"Price to beat" is what one more bidder would have had to pay: the price paid if he was sold, his base price if he was not.

Writes out/bargains.csv (one row per lot and group), out/bargains_summary.csv and out/BARGAINS.md. Nothing is fitted here; `price_factor` in the
summary (real price to beat over simulated price to beat) is shown to the reader and used only for the hot room (see m3_calibrate.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3_calibrate import OUT, Past  # noqa: E402
import market as MK  # noqa: E402

N = 30


def one(year, J, runs=4000):
    p = Past(year, runs, seed=77)
    s = J["set_on_2024"]
    r = p.play(s["w"], s["k"], s["sigma"], s["own_money"])
    base = MK.to_crore(p.base)
    X = np.where(r[0] >= 0, MK.to_crore(r[1]), base)          # simulated price to beat
    act = np.where(p.actual > 0, p.actual, base)              # real price to beat
    val = p.G0.mean(0)
    L = p.lots.assign(gain=val, simulated_mean=X.mean(0), simulated_median=np.median(X, 0), p75=np.quantile(X, .75, axis=0), p90=np.quantile(X, .9, axis=0), chance_sold=(r[0] >= 0).mean(0), real=act)
    # where the real price falls in the simulated ones (ties count half): about 0.5 on average if the simulator is right
    L["position"] = (X < act - 1e-9).mean(0) + 0.5 * (np.abs(X - act) < 1e-9).mean(0)
    groups = {"All lots": L, f"The {N} strongest players": L.sort_values("gain", ascending=False).head(N), f"The {N} best buys": L.assign(q=L.gain / L.simulated_mean).sort_values("q", ascending=False).head(N)}
    rows = []
    for g, d in groups.items():
        rows.append({"auction": year, "group": g, "lots": len(d), "sold_expected": d.chance_sold.sum(), "sold_actual": int(d.sold.sum()), "price_to_beat_simulated_cr": d.simulated_mean.sum(),
                     "price_to_beat_actual_cr": d.real.sum(), "price_factor": d.real.sum() / d.simulated_mean.sum(), "above_simulated_p75": float((d.real > d.p75 + 1e-9).mean()),
                     "above_simulated_p90": float((d.real > d.p90 + 1e-9).mean()), "mean_position": float(d.position.mean())})
    keep = pd.concat([d.assign(group=g) for g, d in groups.items() if g != "All lots"])
    return pd.DataFrame(rows), keep[["auction", "group", "name", "gain", "base_cr", "sold", "team", "real", "simulated_mean", "simulated_median", "p75", "p90", "chance_sold", "position"]]


def main():
    J = json.load(open(OUT / "calibration.json", encoding="utf8"))
    a = [one(y, J) for y in (2024, 2026)]
    S, D = pd.concat([x[0] for x in a], ignore_index=True), pd.concat([x[1] for x in a], ignore_index=True)
    S.round(4).to_csv(OUT / "bargains_summary.csv", index=False)
    D.round(3).to_csv(OUT / "bargains.csv", index=False)
    H = ["Auction", "Players", "Sold: expected", "Sold: actual", "Cost of all of them, simulated (₹ crore)", "Cost of all of them, actual (₹ crore)", "Actual over simulated", "Above the simulated 75th percentile (25% if right)", "Above the 90th (10% if right)"]
    T = ["# Are our targets dearer than the simulator says? (Model)", "", "| " + " | ".join(H) + " |", "|" + "---|" * len(H)]
    for r in S.itertuples():
        T.append(f"| {r.auction} | {r.group} | {r.sold_expected:.1f} | {r.sold_actual} | {r.price_to_beat_simulated_cr:.1f} | {r.price_to_beat_actual_cr:.1f} | {r.price_factor:.2f} | {r.above_simulated_p75:.0%} | {r.above_simulated_p90:.0%} |")
    q = S[S.group.str.contains("strongest")].set_index("auction")
    T += ["", "## What this says", "",
          f"- For the {N} strongest players the simulator expected {q.sold_expected[2024]:.0f} and {q.sold_expected[2026]:.0f} sales; there were {q.sold_actual[2024]} and {q.sold_actual[2026]}. So the chance that a strong player goes unsold is about right.",
          f"- Those players really cost {q.price_factor[2024]:.2f} times the simulated price in 2024 and {q.price_factor[2026]:.2f} times in 2026. The real price passed the simulated 90th percentile in {q.above_simulated_p90[2024]:.0%} and {q.above_simulated_p90[2026]:.0%} of cases (10% if the simulator is right).",
          f"- So the simulated prices of our targets can be too low, by up to about half. That is why every plan is also played in a hot room, with every contested bid {J['hot_room_factor']:.2f} times as high.",
          "- The sums for the 30 best buys rest on one or two dear players among many cheap ones, so those ratios move a lot."]
    T += ["", "An unsold player is counted at his base price. The setting is the one chosen on 2024. Ratings and prices are from before each auction.", ""]
    (OUT / "BARGAINS.md").write_text("\n".join(T), encoding="utf8")
    print("\n".join(T))


if __name__ == "__main__":
    main()
