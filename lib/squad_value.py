"""Three-lens value of every pool player for a given squad (Model). Same recipe as s7_optimiser/code/s7_three_lens.py:
Fit (fills this squad's gaps), Quality (runs above a replacement player) and Market (last contract, else base price), each a
percentile within the active pool, equal weights, turned into expected points by the line fitted on the 2026 auction test.
`quality='primary'` measures quality in the main discipline (the main measure); `quality='sum'` adds batting and bowling."""
from __future__ import annotations

import numpy as np
import pandas as pd

import rr_common as rc

RANK = lambda s: s.rank(pct=True)  # noqa: E731


def base_pool(ctx, exclude=()):
    """Active, eligible players who are not in the given squad and are not sold, with prices and roles."""
    w = ctx.w
    out = set(ctx.roster) | {int(x) for x in exclude}
    pool = w.pool
    act = pool[(pool.active_12m == True) & pool.pid.notna()].copy()  # noqa: E712
    act["pid"] = act.pid.astype(int)
    pr = w.price[w.price.pid.notna()].copy()
    pr["pid"] = pr.pid.astype(int)
    cols = ["pid", "expected_price", "q10", "q25", "q50", "q75", "q90", "p_sold", "last_contract_cr"]
    act = act.merge(pr[cols].drop_duplicates("pid"), on="pid", how="left").rename(columns={"expected_price": "price"})
    act["price"] = [rc.snap_up(max(p, b), b) if pd.notna(p) else b for p, b in zip(act.price, act.base_cr)]
    act = act[act.pid.isin(ctx.sc["v5"].row) & ~act.pid.isin(out)].copy()
    cap = ctx.hammer_cap()  # in this room nobody can pay more than the second-highest maximum bid plus one step
    act["price"] = np.minimum(act.price, np.maximum(cap, act.base_cr))
    return act


def calibration(root, quality):
    """gain = a + b x max(0, blend - 0.6), least squares on the 2026 auction test."""
    B = pd.read_csv(root / "s8_backtest/out/backtest_2026_predictor_race_rows.csv")
    if quality == "primary":
        B["rar_cut"] = pd.read_csv(root / "s8_backtest/out/backtest_2026_quality_variant_rows.csv").q_primary.to_numpy()
    B["market"] = B.last_price.fillna(B.base_cr)
    B["blend"] = (RANK(B.gap_weighted_skill_cut) + RANK(B.market) + RANK(B.rar_cut.fillna(B.rar_cut.median()))) / 3
    D = B.dropna(subset=["realised_gain"])
    X = np.c_[np.ones(len(D)), np.maximum(0, D.blend - 0.6)]
    coef, *_ = np.linalg.lstsq(X, D.realised_gain.to_numpy(), rcond=None)
    res = D.realised_gain.to_numpy() - X @ coef
    se = float(np.sqrt(res.var(ddof=2) / ((X[:, 1] - X[:, 1].mean()) ** 2).sum()))
    return float(coef[0]), float(coef[1]), se, int(len(D))


def traits(w, pids):
    """Playing role, batter flag and late-pace flag of any players (from the roles found in the data)."""
    R = w.roles.sort_values(["pid", "balls"], ascending=[True, False], kind="stable")
    role = R.drop_duplicates("pid").set_index("pid").role_id
    pace = R[R.group == "PACE"].drop_duplicates("pid").set_index("pid")

    def late(p):  # pace option for overs 7 to 20 (Cricket judgment, Round 2): enforcer, change or death role, or a new-ball bowler with a quarter of his balls at the death
        if p not in pace.index:
            return False
        r = pace.loc[p]
        return bool(r.role_id in ("PACE-B", "PACE-C", "PACE-D") or (r.role_id == "PACE-A" and (r.share_death or 0) >= 0.25))
    ids = [int(p) for p in pids]
    rl = [str(role.get(p, "none")) for p in ids]
    return pd.DataFrame({"role": rl, "batter": [x.startswith("BAT") for x in rl], "late_pace": [late(p) for p in ids]}, index=ids)


def three_lens(ctx, quality="primary", exclude=(), organiser=None, weight=0.0):
    """Pool table with lenses, value and price. organiser: Series (player ID -> organisers' score), blended by `weight`."""
    root = ctx.w.root
    act = base_pool(ctx, exclude)
    j = ctx.sc["v5"]
    cap = []
    for k, sk in enumerate(j.skills):
        v = np.sort(j.M[[j.row[p] for p in ctx.roster if p in j.row], k])[::-1]
        n = min(len(v), len(j.topk[k]))
        cap.append(float(v[:n] @ j.topk[k][:n]))
    gapw = (j.pitch_w @ ctx.mix) * np.exp(-np.array(cap) / j.taus) / j.taus
    act["fit"] = j.M[[j.row[p] for p in act.pid]] @ gapw
    for d, f in (("rar_bat", "legacy_v3_bat.csv"), ("rar_bowl", "legacy_v3_bowl.csv")):
        x = pd.read_csv(root / "s1_features/out" / f)[["pid", "cautious_rar_per_match"]].rename(columns={"cautious_rar_per_match": d})
        act = act.merge(x, on="pid", how="left")
    act["rar"] = act.rar_bat.fillna(0) + act.rar_bowl.fillna(0)
    act.loc[act.rar_bat.isna() & act.rar_bowl.isna(), "rar"] = np.nan
    if quality == "primary":
        Q = pd.read_csv(root / "s3_skills/out/quality_2027.csv").set_index("pid")[["n_bat", "n_bowl"]].fillna(0)
        nb, nw = act.pid.map(Q.n_bat).fillna(0).to_numpy(), act.pid.map(Q.n_bowl).fillna(0).to_numpy()
        act["rar"] = np.where(nb >= nw, act.rar_bat, act.rar_bowl)
    act["market"] = act.last_contract_cr.fillna(act.base_cr)
    act["lens_fit"], act["lens_quality"], act["lens_market"] = RANK(act.fit), RANK(act.rar.fillna(act.rar.median())), RANK(act.market)
    act["blend_ours"] = (act.lens_fit + act.lens_quality + act.lens_market) / 3
    act["organiser_score"] = act.pid.map(organiser) if organiser is not None else np.nan
    act["lens_organiser"] = RANK(act.organiser_score)
    act["blend"] = act.blend_ours
    if organiser is not None and weight > 0:
        has = act.lens_organiser.notna()  # a player the organisers did not score keeps our value
        act.loc[has, "blend"] = (1 - weight) * act.blend_ours[has] + weight * act.lens_organiser[has]
    a, b, se, n = calibration(root, quality)
    act["exp_gain"] = a + b * np.maximum(0, act.blend - 0.6)
    act["value_above_floor"] = act.exp_gain - a
    tr = traits(ctx.w, act.pid)
    act["role"], act["late_pace"], act["batter"] = tr.role.to_numpy(), tr.late_pace.to_numpy(), tr.batter.to_numpy()
    act["role_name"] = act.role.map(ctx.w.role_name).fillna("No settled role")
    act = act.sort_values(["blend", "pid"], ascending=[False, True]).reset_index(drop=True)  # ties by ID, so every computer gives one order
    act.attrs.update(calibration=dict(a=a, b=b, slope_se=se, n=n), gap_weights=dict(zip(j.skills, gapw / gapw.sum())), department_level=dict(zip(j.skills, cap)))
    pos = act[(act.value_above_floor > 0) & (act.price > 0)]
    act.attrs["rate"] = float((pos.value_above_floor / pos.price).median())
    return act
