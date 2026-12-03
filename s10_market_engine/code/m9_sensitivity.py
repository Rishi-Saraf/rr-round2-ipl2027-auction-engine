"""Does RR's plan depend on how much of a rival's bid is need? (Model)

The past auctions do not settle the share of need: 2024 fits best with 5% to 10%, 2026 with more, and over both together the fit is nearly flat
(CALIBRATION.md, "How much need"). So the whole engine is run again for Rajasthan Royals with other settings of the rivals:
  no need at all; the setting used; the setting that fits price and sale best on 2024; the one that fits best on 2026; the one that fits best on both.
For each, the plan is chosen afresh, and the plan of the setting used is also played with its own walk-away prices.

Writes out/sensitivity.csv and SENSITIVITY.md.

    .venv/Scripts/python -X utf8 s10_market_engine/code/m9_sensitivity.py"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("RR_ROOT", str(ROOT))
for p in (ROOT / "lib", ROOT):
    sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

import market_engine as ME  # noqa: E402
import squad_config as Q  # noqa: E402
from squad_bench import Context, World  # noqa: E402
from squad_search import Search, need_rule  # noqa: E402
from squad_value import three_lens  # noqa: E402

OUT = ROOT / "s10_market_engine" / "out"


def settings():
    g = pd.read_csv(OUT / "calibration_grid.csv")
    g["both"] = g.price_and_sale_error_2024 + g.price_and_sale_error_2026
    used = json.load(open(OUT / "calibration.json", encoding="utf8"))["for_2027"]
    pick = lambda r: dict(w=float(r.w), k=float(r.k), sigma=float(r.sigma), own_money=bool(r.own_money), press=1.0)  # noqa: E731
    best = lambda c, d: pick(d.sort_values(c).iloc[0])  # noqa: E731
    out = [("The setting used", used), ("No need at all", best("both", g[g.w == 0])), ("Best price and sale error on 2024", best("price_and_sale_error_2024", g)),
           ("Best price and sale error on 2026", best("price_and_sale_error_2026", g)), ("Best price and sale error on both", best("both", g)), ("The setting used, without the money in the room (before 04.12.2026)", dict(used, press=0.0))]
    err = {n: g[(g.w == s["w"]) & (g.k == s["k"]) & (g.sigma == s["sigma"]) & (g.own_money == s["own_money"])].iloc[0] for n, s in out}
    return out, err


def main():
    t0 = time.time()
    s, w = Q.load(Q.RR_OFFICIAL), World()
    w.use_list(s.cfg["auction_list"])
    ctx = Context(w, s)
    A = three_lens(ctx)
    S = Search(ctx, A, three_lens(ctx, "sum"), need_rule(ctx, A))
    B, _, _ = S.best_value()
    old, _ = S.plan_a(starts=[B])
    first = [old, B] + S.top_plans(starts=[old, B])
    cand, err = settings()
    rows, base = [], None
    for n, c in cand:
        E = ME.Engine(S, setting=c)
        pids, pl, sc, info = E.loop(first)
        if base is None:
            base = pl
        x = E.score(base)  # the plan of the setting used, with its own limits, in this room
        t = sc["players"][sc["players"].kind == "Target"].set_index("pid")
        star = max(base.pids, key=lambda p: base.share[p])
        y = x["players"][x["players"].kind == "Target"].set_index("pid")
        rows.append({"rivals": n, "need_share": c["w"], "rupees_per_point_multiple": c["k"], "noise": c["sigma"], "error_2024": float(err[n].price_and_sale_error_2024), "error_2026": float(err[n].price_and_sale_error_2026),
                     "plan_chosen": ", ".join(S.name[p] for p in sorted(pids, key=lambda p: -pl.share[p])), "same_players_as_used": len(set(pids) & set(base.pids)), "gain": sc["gain_mean"], "gain_error": sc["gain_se"], "spend_cr": sc["spend_mean"], "rounds": info["repeats"],
                     "walk_aways_cr": ", ".join(f"{pl.share[p]:.2f}" for p in sorted(pids, key=lambda p: -pl.share[p])), "used_plan_gain_here": x["gain_mean"], "used_plan_spend_here_cr": x["spend_mean"], "gap_of_the_used_plan": x["gain_mean"] - sc["gain_mean"],
                     "star": S.name[star], "star_chance_here": float(y.chance_simulated[star]), "star_price_here_cr": float(y.price_paid_mean_cr[star]), "star_beaten_most_by": y.beaten_most_by[star]})
        print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(OUT / "sensitivity.csv", index=False)
    L = ["# Does RR's plan depend on how the rivals bid? (Model)", "", "Rajasthan Royals on the official auction list. The past auctions do not settle the share of need, so the engine is run again with other settings of the rivals. 'Error' is the price and sale error of that setting on the past auction (₹ crore per lot; lower is better).", "",
         "| Rivals | Need share | Error 2024, 2026 | Plan chosen (highest walk-away first) | Walk-away prices (₹ crore) | Average gain | Average spend | The plan we use, played here | Star target here: chance, price, beaten most by |", "|---|---|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        L.append(f"| {r.rivals} | {r.need_share:.0%} | {r.error_2024:.3f}, {r.error_2026:.3f} | {r.plan_chosen} | {r.walk_aways_cr} | {r.gain:.2f} ({r.gain_error:.2f}) | ₹{r.spend_cr:.2f} crore | {r.used_plan_gain_here:.2f} ({r.gap_of_the_used_plan:+.2f}) | {r.star}: {r.star_chance_here:.0%}, ₹{r.star_price_here_cr:.2f} crore, {r.star_beaten_most_by} |")
    lo, hi = R.used_plan_gain_here.min(), R.used_plan_gain_here.max()
    L += ["", f"- In every setting the plan chosen shares at least {R.same_players_as_used.min()} of its players with the plan we use.", f"- The plan we use gains between {lo:.2f} and {hi:.2f} points. Against the best plan for each setting it gives up at most {-R.gap_of_the_used_plan.min():.2f} points.", "", f"Time: {time.time() - t0:.0f} s.", ""]
    (OUT / "SENSITIVITY.md").write_text("\n".join(L), encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
