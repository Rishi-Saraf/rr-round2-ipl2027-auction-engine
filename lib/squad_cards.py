"""Facts for the player explorer and the deck. Both only show what is written here."""
from __future__ import annotations

import numpy as np
import pandas as pd

from squad_bench import DEPTS, DEPT_NAME, PITCH

BINS = [2, 5, 10, 15, 20]


def pool_players(S):
    """One row per available player: record, department ratings and their rank in the pool, role, prices, rivals and look-alikes."""
    ctx, w = S.ctx, S.ctx.w
    j = ctx.sc["v5"]
    ids = S.ids
    info = S.info
    fb = pd.read_csv(w.root / "s1_features/out/features_bat_clean.csv").set_index("pid")
    fw = pd.read_csv(w.root / "s1_features/out/features_bowl_clean.csv").set_index("pid")
    X = pd.DataFrame(j.M[[j.row[p] for p in ids]], index=ids, columns=j.skills)
    R = X.rank(ascending=False, method="min").astype(int)
    tg = S.team_gains().drop(columns="Given squad")
    nb = w.neigh[w.neigh.nb_pid.isin(ids)].sort_values(["target_pid", "rank"])
    near = nb.groupby("target_pid").nb_pid.apply(list).to_dict()
    single = S.singles()
    rows = []
    for p in ids:
        r = info.loc[p]
        b, o = (fb.loc[p] if p in fb.index else None), (fw.loc[p] if p in fw.index else None)
        g = lambda s, c: None if s is None or pd.isna(s[c]) else float(s[c])  # noqa: E731
        rv = tg.loc[p].sort_values(ascending=False)
        rv = rv[rv > 0.1].head(3)
        bowls = g(o, "legal_balls") or 0
        rows.append({"pid": p, "player": r.list_name, "country": r.nationality if isinstance(r.nationality, str) else "", "overseas": bool(r.overseas),
                     "age": None if pd.isna(r.age_at_auction) else int(float(r.age_at_auction)), "batting_hand": r.batting_type if isinstance(r.batting_type, str) else "",
                     "bowling_style": r.bowling_type if isinstance(r.bowling_type, str) else "", "role": r.role_name, "main_job": "bowling" if bowls > (g(b, "balls_faced") or 0) else "batting",
                     "ipl_matches": int(w.ipl_matches.get(p, 0)), "t20_matches": int(r.matches_played) if pd.notna(r.matches_played) else 0,
                     "bat_innings": g(b, "innings_played"), "runs": g(b, "runs_clean"), "strike_rate": g(b, "raw_sr"), "runs_above_expected_per_100": g(b, "rae_per_100b"), "balls_faced": g(b, "balls_faced"),
                     "keeps_share": g(b, "is_wk_pct"), "bowl_innings": g(o, "innings_bowled"), "wickets": g(o, "wickets"), "economy": g(o, "raw_econ"), "balls_bowled": g(o, "legal_balls"),
                     "wickets_per_four_overs": None if not bowls else 24 * float(o.wickets) / bowls, "dot_ball_share": g(o, "dot_pct"),
                     **{f"rating_{d}": round(float(X.loc[p, d]), 3) for d in DEPTS}, **{f"rank_{d}": int(R.loc[p, d]) for d in DEPTS},
                     "base_cr": float(r.base_cr), "expected_price_cr": S.price[p], "q25_cr": r.q25, "q50_cr": r.q50, "q75_cr": r.q75, "q90_cr": r.q90, "chance_of_a_sale": r.p_sold,
                     "last_contract_cr": r.last_contract_cr, "fit": float(r.lens_fit), "quality": float(r.lens_quality), "market": float(r.lens_market), "value": float(r.blend), "value_points": S.val[p],
                     "expected_gain_points": float(r.exp_gain), "gain_alone": float(single[p]), "rivals": "; ".join(f"{t} (+{v:.2f})" for t, v in rv.items()), "rivals_wanting_him": int((tg.loc[p] > 0.1).sum()),
                     "look_alikes": "; ".join(f"{S.name[x]} (₹{S.price[x]:.2f} crore)" for x in near.get(p, [])[:5]), "registration_confirmed": "registration_unconfirmed" not in str(r.pool_source)})
    return pd.DataFrame(rows)


def best_jobs(row, n=2):
    """The departments in which a player ranks highest in the pool (only where he has a rating)."""
    d = [(int(row[f"rank_{x}"]), -float(row[f"rating_{x}"]), x) for x in DEPTS if float(row[f"rating_{x}"]) > 0]
    return [{"department": DEPT_NAME[x], "code": x, "rank": r, "rating": -v} for r, v, x in sorted(d)[:n]]


def score_example(S, plan):
    """How the score works, on the department that the plan's most valuable pick lifts most on the squad's most common pitch."""
    ctx = S.ctx
    j = ctx.sc["v5"]
    full = S.gain(plan)
    star = max(plan, key=lambda p: full - S.gain(tuple(x for x in plan if x != p)))
    q = int(np.argmax(ctx.mix))
    names = {**{int(r.pid): r.player_name for r in ctx.s.players.itertuples() if not pd.isna(r.pid)}, **S.name}

    def side(roster):
        s, ids = j.best_k(roster, q)
        return s, ids, j.M[[j.row[p] for p in ids]]
    s0, i0, M0 = side(ctx.roster)
    s1, i1, M1 = side(ctx.roster + [star])
    best = None
    for k, d in enumerate(j.skills):
        w = j.topk[k]

        def holders(ids, M):
            o = np.argsort(-M[:, k], kind="stable")[:len(w)]
            return [{"player": names.get(ids[a], str(ids[a])), "counts": float(c), "rating": float(M[a, k])} for a, c in zip(o, w)]
        h0, h1 = holders(i0, M0), holders(i1, M1)
        c0, c1 = sum(x["counts"] * x["rating"] for x in h0), sum(x["counts"] * x["rating"] for x in h1)
        v0, v1 = 1 - np.exp(-c0 / j.taus[k]), 1 - np.exp(-c1 / j.taus[k])
        pts = 100 * j.pitch_w[k, q] * (v1 - v0)
        if best is None or pts > best["points"]:
            best = {"department": DEPT_NAME[d], "player": S.name[star], "pitch": PITCH[q], "now": h0, "with_him": h1, "total_now": c0, "total_with_him": c1,
                    "cover_now": float(v0), "cover_with_him": float(v1), "points": float(pts)}
    best["score_change_on_this_pitch"] = float(s1 - s0)
    return best


def price_example(S, p):
    """Chance of each price band if the player is sold."""
    v, w = S.dist(p)
    base = float(S.info.base_cr[p])
    out = [{"band": f"₹{base:g} crore (base)" if base >= 1 else f"₹{round(base * 100):d} lakh (base)", "share": float(w[v <= base + 1e-9].sum())}]
    lo = base
    for hi in [b for b in BINS if b > base] + [np.inf]:
        sh = float(w[(v > lo + 1e-9) & (v <= hi + 1e-9)].sum())
        out.append({"band": f"Over ₹{lo:g} crore" if hi == np.inf else (f"Up to ₹{hi:g} crore" if lo == base else f"₹{lo:g} to ₹{hi:g} crore"), "share": sh})
        lo = hi
    while len(out) > 2 and out[-1]["share"] < 0.005:
        out.pop()
    return {"player": S.name[p], "bands": out}


def method_facts(S, run_pool):
    """Counts and test results quoted on the method slides, read from the pack and the 2026 test."""
    w = S.ctx.w
    dp = w.root / "inputs/data_pack"
    bb = pd.read_csv(dp / "ball_by_ball (1).csv", usecols=["match_id"])
    m = pd.read_csv(dp / "matches.csv", usecols=["match_id", "match_date"], parse_dates=["match_date"])
    import json
    meta = json.load(open(w.root / "s5_prices/out/model_meta.json", encoding="utf8"))
    q = pd.read_csv(w.root / "s8_backtest/out/backtest_2026_quality_variants.csv")
    q = q[(q.variant == "primary") & (q.target == "realised_gain") & (q.subset == "all")].set_index("predictor")
    r = pd.read_csv(w.root / "s8_backtest/out/backtest_2026_predictor_race.csv")
    r = r[(r.target == "realised Best-12 marginal gain") & (r.subset == "all lots with post-auction data")].set_index("predictor")
    pick = lambda key: r[r.index.str.contains(key, regex=False)].iloc[0]  # noqa: E731
    test = [("Three-lens blend (used)", float(q.spearman["three-lens blend"]), int(q.n["three-lens blend"])), ("Fit alone", float(pick("gap-weighted skill").spearman), int(pick("gap-weighted skill").n)),
            ("Market alone (last contract)", float(pick("last contract price").spearman), int(pick("last contract price").n)), ("Quality alone", float(q.spearman["quality alone"]), int(q.n["quality alone"])),
            ("Squad strength gain alone", float(pick("Best-12 marginal gain").spearman), int(pick("Best-12 marginal gain").n))]
    from fastscore_jit import absence_rates
    qo, qi = absence_rates(w.root)
    return {"deliveries": int(len(bb)), "matches_with_ball_data": int(bb.match_id.nunique()), "matches_listed": int(len(m)), "first_match": str(m.match_date.min().date()), "last_match": str(m.match_date.max().date()),
            "pool_screened": int(run_pool["rows"]), "pool_available": len(S.ids), "roles": int(w.roles.role_id.nunique()), "price_scale_for_2027_money": round(meta["pps_2027"] / meta["pps_ref_final"], 2),
            "hammer_cap_cr": S.ctx.hammer_cap(), "absence_overseas": qo, "absence_indian": qi, "test": [{"measure": a, "rank_correlation": b, "n": n} for a, b, n in test],
            "test_interval": q.ci90["three-lens blend"], "test_top15": float(q.top15_mean_realised["three-lens blend"]), "test_lots": int(q.n["three-lens blend"])}
