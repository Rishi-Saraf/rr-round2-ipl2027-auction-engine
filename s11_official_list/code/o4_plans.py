"""What the official list does to the plans made before it (Rajasthan Royals). The Round 2 files are only read.

  1  every player named in an earlier plan, as a target or as a replacement: is he on the list?
  2  the submitted plan on the official list: as it stands, and with the two missing players replaced by the engine
  3  the new plan, and the same plan if Punjab Kings get Marco Jansen's money back

Every plan is played in the same simulated auctions. Writes out/plans_on_the_list.csv, out/named_players.csv and out/PLANS_ON_THE_LIST.md. Run after o3.

    .venv/Scripts/python -X utf8 s11_official_list/code/o4_plans.py"""
import json
import os
import re
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("RR_ROOT", str(ROOT))
sys.path[:0] = [str(ROOT / "lib"), str(ROOT), str(ROOT / "s5_prices" / "code"), str(ROOT / "s11_official_list" / "code")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import market as MK  # noqa: E402
import market_engine as ME  # noqa: E402
import o1_read_list as O1  # noqa: E402
import squad_config as Q  # noqa: E402
from fastscore import load_fast  # noqa: E402
from name_match import NameIndex  # noqa: E402
from squad_bench import ENGINES, World  # noqa: E402
from squad_live import LiveState  # noqa: E402

OUT = ROOT / "s11_official_list/out"
PBKS_WITH_REFUND = 25.60  # teams_2027.csv, purse_pbks_refund_cr


def plan_files():
    """Earlier plan -> [(player, ID, 'target' or 'replacement')]."""
    pool = pd.read_csv(ROOT / "s0_setup/out/pool_2027.csv")
    ids = pool[pool.pid.notna()].drop_duplicates("list_name").set_index("list_name").pid.astype(int)
    out = {}
    for title, f in (("Plan A (submitted)", "FINAL8_final_plan.csv"), ("Fallback", "FINAL7_final_plan.csv"), ("Plan B (Round 2)", "FINAL7B_final_plan.csv"), ("Dream 6 (Round 2)", "dream6_plan.csv")):
        d = pd.read_csv(ROOT / "s7_optimiser/out" / f)
        rows = [(r.player, int(r.pid), "target") for r in d.itertuples()]
        if "alt_1" in d.columns:
            names = dict.fromkeys(re.sub(r" \(₹.*", "", a) for c in ("alt_1", "alt_2") for a in d[c].dropna())
            rows += [(n, int(ids[n]), "replacement") for n in names]
        out[title] = rows
    return out


def solve(L, n_runs):
    S = L.search()
    B, vb, _ = S.best_value()
    C, _ = S.plan_c(vb, S.best_value("val_sum")[1])
    A, _ = S.plan_a(starts=[x for x in (B, C) if x])
    E = ME.Engine(S, n_runs=n_runs)
    return S, E, E.solve({"A": A, "B": B, "C": C}, S.top_plans(starts=[x for x in (A, B, C) if x]))


def main(n_runs=MK.N_RUNS):
    t0 = time.time()
    P = pd.read_csv(OUT / "official_list_matched.csv")
    on = P[P.pid.notna()].assign(pid=lambda d: d.pid.astype(int)).set_index("pid")
    raw = O1.text("-raw")
    files, named = plan_files(), []
    for title, rows in files.items():
        for n, p, kind in rows:
            h = on.loc[p] if p in on.index else None
            named.append({"plan": title, "player": n, "pid": p, "kind": kind, "on_the_list": h is not None, "set": f"Set {h.set_no} ({h.set})" if h is not None else "", "reserve_price_cr": h.base_cr if h is not None else None})
    W = pd.DataFrame(named)
    W.to_csv(OUT / "named_players.csv", index=False)
    gone = W[(W.kind == "target") & ~W.on_the_list].drop_duplicates("pid")
    raw_hit = {n: bool(re.search(rf"\b{re.escape(n.split()[-1])}\b", raw)) and bool(re.search(rf"\b{re.escape(n.split()[0])}\s+{re.escape(n.split()[-1])}\b", raw)) for n in gone.player}

    cfg = json.load(open(Q.RR_OFFICIAL / "squad_config.json", encoding="utf8"))
    tab, ix, w = Q.read_squad_file(Q.RR_OFFICIAL / "squad.csv"), NameIndex(ROOT), World()
    w.use_list(Q.OFFICIAL)
    L = LiveState(w, tab, cfg, ix, folder=Q.RR_OFFICIAL)
    S, E, sol = solve(L, n_runs)
    new, _ = sol["plans"]["A"]

    r2 = pd.read_csv(ROOT / "s7_optimiser/out/FINAL8_final_plan.csv")
    left = [int(p) for p in r2.pid if int(p) in S.price]
    alts = {int(r.pid): [int(q) for n, q, k in files["Plan A (submitted)"] if k == "replacement" and int(q) in S.price and any(str(a).startswith(n + " (") for a in (r.alt_1, r.alt_2))] for r in r2.itertuples() if int(r.pid) in left}
    walk = {int(r.pid): MK.snap_down(float(r.walk_away_cr), S.prices.base(int(r.pid))) for r in r2.itertuples() if int(r.pid) in left}
    as_is = ME.Plan(left, walk, alts, {q: MK.snap_down(round(S.price[q] * 1.25, 2), S.prices.base(q)) for v in alts.values() for q in v})
    L2 = LiveState(w, tab, cfg, ix, folder=Q.RR_OFFICIAL, what_if={"lock_in": left})
    _, _, sol2 = solve(L2, n_runs)
    kept = sol2["plans"]["A"][0]
    assert set(left) <= set(kept.pids)
    kept = E.set_walk_aways(E.make_plan(kept.pids))

    rows, full = [], {}
    for title, pl in (("Submitted Plan A without the two players, its own walk-away prices", as_is), ("Submitted Plan A, the two players replaced by the engine, walk-away prices set again", kept), ("New plan on the official list", new)):
        sc = E.score(pl)
        full[title] = sc
        rows.append({"plan": title, "players": ", ".join(S.name[p] for p in pl.pids), "buys": len(pl.pids), "cost_at_expected_prices_cr": float(sum(Decimal(str(S.price[p])) for p in pl.pids)), "gain_if_all_won": S.gain(pl.pids),
                     "gain": sc["gain_mean"], "gain_error": sc["gain_se"], "gain_worst_tenth": sc["gain_p10"], "spend_cr": sc["spend_mean"], "hot_room_gain": E.hot_room(pl, sol["hot_factor"])["gain_mean"], "first_after_auction": E.after_auction(sc)["first"],
                     "walk_aways": "; ".join(f"{S.name[p]} {pl.walk_away(p):.2f}" for p in sorted(pl.pids, key=lambda p: -pl.walk_away(p))) + f" (together {sum(pl.walk_away(p) for p in pl.pids):.2f})"})
    R = pd.DataFrame(rows)
    L3 = LiveState(w, tab, cfg, ix, folder=Q.RR_OFFICIAL)
    L3.ctx.room.loc["PBKS", "purse_cr"] = PBKS_WITH_REFUND
    L3.ctx.refresh_room()
    E3 = ME.Engine(L3.search(), n_runs=n_runs)
    s3 = E3.score(new)
    R.round(4).to_csv(OUT / "plans_on_the_list.csv", index=False)

    # second route: the scorer of Round 2 on the squads if every target is won, and the gain from other random numbers
    eo = {**w._base_os, **{int(r.pid): bool(r.overseas) for r in L.squad.players.itertuples() if not pd.isna(r.pid)}}
    fo = [load_fast(w.root / f, extra_os=eo, fixture_mix=L.ctx.mix)[0] for f in ENGINES.values()]
    g2 = [float(np.mean([f.expected(L.ctx.roster + list(p))[0] - f.expected(L.ctx.roster)[0] for f in fo])) for p in (as_is.pids, kept.pids, new.pids)]
    h = [full[t]["gains"] for t in R.plan]
    half = max(abs(x[: len(x) // 2].mean() - x[len(x) // 2:].mean()) for x in h)
    ch = [("The missing players are not in the text of the PDF", not any(raw_hit.values()), f"{len(raw_hit)} names searched again in the raw text: {', '.join(raw_hit)}"),
          ("Every target of the new plan, and every replacement, is on the list", all(p in on.index for p in [*new.pids, *(q for v in new.repl.values() for q in v)]), f"{len(new.pids)} targets"),
          ("Gain if every target is won, by a second scorer", bool(np.abs(np.array(g2) - R.gain_if_all_won).max() < 1e-6), ", ".join(f"{a:.3f} and {b:.3f}" for a, b in zip(R.gain_if_all_won, g2))),
          ("First and second half of the auctions", bool(half < 0.25), f"largest difference in mean gain {half:.2f}"),
          ("The plans fit the slots and the overseas limit", all(len(p.pids) <= 6 and sum(S.os[q] for q in p.pids) <= 3 for p in (as_is, kept, new)), "at most 6 buys and 3 overseas"),
          ("The plan search and the simulator agree", bool(sol["coherence"].passed.all()), f"{len(sol['coherence'])} tests")]
    c = lambda x: f"₹{x:.2f}"  # noqa: E731
    M = ["# The earlier plans on the official list (Rajasthan Royals)", "", "Money is in ₹ crore. The submitted Round 2 entry is not changed; its files are only read here.", "", "## Who is missing (Data)", "", "| Plan | Targets not on the list | Replacements not on the list |", "|---|---|---|"]
    for title in files:
        x = W[W.plan == title]
        f = lambda k: ", ".join(x[(x.kind == k) & ~x.on_the_list].player) or "none"  # noqa: E731
        M.append(f"| {title} | {f('target')} ({int((~x[x.kind == 'target'].on_the_list).sum())} of {int((x.kind == 'target').sum())}) | {f('replacement') if (x.kind == 'replacement').any() else 'not named'} |")
    M += ["", f"## The submitted plan and the new plan, played in the same {n_runs:,} auctions on the official list (Model)", "", "| Plan | Players | Average gain (error) | Worst tenth | Average spend | Gain in a hot room | 1st after the auction |", "|---|---|---|---|---|---|---|"]
    M += [f"| {r.plan} | {r.players} | {r.gain:.2f} ({r.gain_error:.2f}) | {r.gain_worst_tenth:.2f} | {c(r.spend_cr)} | {r.hot_room_gain:.2f} | {r.first_after_auction:.0%} |" for r in R.itertuples()]
    M += ["", f"Hot room: market prices {sol['hot_factor']:.2f} times as high.", "", f"If Punjab Kings get Marco Jansen's money back (₹{PBKS_WITH_REFUND:.2f} crore and not ₹18.60 crore), the new plan gains {s3['gain_mean']:.2f} points on average and spends {c(s3['spend_mean'])}. Nothing in the plan needs to change.", "",
          "## Walk-away prices", ""] + [f"- {r.plan}: {r.walk_aways}" for r in R.itertuples()]
    M += ["", "## Checks", "", "| Check | Result | Status |", "|---|---|---|"] + [f"| {a} | {d} | {'PASS' if b else 'FAIL'} |" for a, b, d in ch] + ["", f"Time: {time.time() - t0:.0f} s.", ""]
    (OUT / "PLANS_ON_THE_LIST.md").write_text("\n".join(M), encoding="utf8", newline="\n")
    print("\n".join(M))
    assert all(b for _, b, _ in ch)


if __name__ == "__main__":
    main()
