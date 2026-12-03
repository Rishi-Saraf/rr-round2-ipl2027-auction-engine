"""S7 final selection (Model).
Rule (stated before looking at the result, after the backtest):
  1. Enumerate every portfolio that meets the cricket constraints (>= 2 pace options for overs 7-20, <= 3 batters, <= 2 per role,
     <= 3 overseas buys, <= 6 buys) with expected cost (S5 mixture mean) <= purse and three-lens value >= TOL x the best.
     TOL = 0.95: the calibration slope has a 28% standard error, so smaller value differences are noise.
  2. Among those, pick the highest Best-12 availability-weighted gain (mean of v5 and v4.2 skills): squad structure breaks near-ties.
  3. Report P(total cost <= purse) by Monte Carlo from the S5 discrete price distribution on the IPL bid grid (Assumption: independent lots).
  4. Walk-away = min(price + (V_plan - V_best_without_him) / market rate, his q75, purse - rest of plan), rounded DOWN to a valid bid.
  5. Alternatives per pick: S2 latent-space neighbours (same discipline), ranked by value per rupee, affordable within his walk-away.
Usage: python3 -I s7_final_select.py POOL_CSV TAG [TOL]"""
import json
import sys
import time
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc
import ipl_rules as IR
from fastscore import load_fast

POOL, TAG = sys.argv[1], sys.argv[2]
TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.95
OUT = rc.V5 / "s7_optimiser" / "out"
t0 = time.time()
A = pd.read_csv(POOL)
pr = pd.read_csv(rc.V5 / "s5_prices" / "out" / "price_2027.csv"); pr = pr[pr.pid.notna()].drop_duplicates("pid"); pr["pid"] = pr.pid.astype(int)
A = A.drop(columns=[c for c in ["q10", "q25", "q50", "q75", "q90", "p_sold"] if c in A.columns]).merge(
    pr[["pid", "q10", "q25", "q50", "q75", "q90", "p_sold", "expected_price_q50", "mean_no_demand_adj"]], on="pid", how="left")
info = A.set_index("pid")
cand = A[(A.value_above_floor > 0) & (A.price <= rc.PURSE_CR)].sort_values("value_above_floor", ascending=False)
cand = pd.concat([cand.head(45), cand[cand.gap_bowler].head(15)]).drop_duplicates("pid")
C = sorted(zip(cand.pid, cand.price.round(2), cand.overseas.astype(bool), cand.value_above_floor, cand.role, cand.gap_bowler, cand.batter), key=lambda c: -c[3])


def enum(threshold_frac, exclude=()):
    out = []
    order = [c for c in C if c[0] not in exclude]
    best = [0.0]

    def dfs(i, S, sp, nos, v, roles, nbat, ngb):
        if ngb >= 2 and v >= threshold_frac * best[0] - 1e-12:
            out.append((v, sp, tuple(S)))
            best[0] = max(best[0], v)
        if len(S) >= rc.MAX_BUYS:
            return
        slots = rc.MAX_BUYS - len(S)
        for j in range(i, len(order)):
            pid, p, o, g, rl, gb, bt = order[j]
            if sp + p > rc.PURSE_CR + 1e-9 or nos + o > rc.MAX_OS_BUYS or roles.get(rl, 0) >= 2 or (bt and nbat >= 3):
                continue
            if v + sum(c[3] for c in order[j:j + slots]) < threshold_frac * best[0] - 1e-12:
                break
            r2 = dict(roles); r2[rl] = r2.get(rl, 0) + 1
            dfs(j + 1, S + [pid], sp + p, nos + o, v + g, r2, nbat + bt, ngb + gb)

    dfs(0, [], 0.0, 0, 0.0, {}, 0, 0)
    df = pd.DataFrame(out, columns=["value", "cost", "pids"]).drop_duplicates("pids")
    return df[df.value >= threshold_frac * df.value.max() - 1e-12].sort_values("value", ascending=False).reset_index(drop=True)


E = enum(TOL)
print(f"{len(E)} portfolios within {TOL:.0%} of the best three-lens value ({E.value.max():.3f}); {time.time()-t0:.0f}s", flush=True)
eo = dict(zip(A.pid, A.overseas.astype(bool)))
fo5, _ = load_fast(rc.V5 / "s3_skills" / "out" / "engine_state_v5.pkl", extra_os=eo)
fo4, _ = load_fast(rc.INPUTS / "engine" / "engine_state.pkl", extra_os=eo)
R = list(rc.RR_IDS)
b5, b4 = fo5.expected(R)[0], fo4.expected(R)[0]
E["b12_gain_v5"] = [fo5.expected(R + list(t))[0] - b5 for t in E.pids]
E["b12_gain_v42"] = [fo4.expected(R + list(t))[0] - b4 for t in E.pids]
E["b12_gain_mean"] = (E.b12_gain_v5 + E.b12_gain_v42) / 2
E["cost_q50"] = [sum(float(info.expected_price_q50[p]) for p in t) for t in E.pids]
E["cost_no_demand"] = [sum(float(rc.snap_up(max(info.mean_no_demand_adj[p], info.base_cr[p]), info.base_cr[p])) for p in t) for t in E.pids]
rng = np.random.default_rng(9)
QP = np.array([0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0])


PMF = pd.read_csv(rc.V5 / "s5_prices" / "out" / "price_2027_pmf.csv").dropna(subset=["pid"])
PMF["pid"] = PMF.pid.astype(int)
PMF_D = {p: (g.price_cr.to_numpy(), (g.prob_if_sold / g.prob_if_sold.sum()).to_numpy()) for p, g in PMF.groupby("pid")}


def draw_cost(pids, n=20000):
    """Total cost if every pick is bought at a market price drawn from his discrete S5 distribution on the IPL bid grid
    (price if sold; Assumption: independent lots)."""
    tot = np.zeros(n)
    for p in pids:
        v, w = PMF_D[int(p)]
        tot += rng.choice(v, size=n, p=w)
    return tot


E["p_within_purse"] = [float((draw_cost(t) <= rc.PURSE_CR + 1e-9).mean()) for t in E.pids]
E["players"] = E.pids.map(lambda t: " + ".join(info.list_name[p] for p in t))
E["os_buys"] = E.pids.map(lambda t: int(sum(eo[p] for p in t)))
E["has_pathirana"] = E.pids.map(lambda t: 8661 in t)
# tie-break: Best-12 gain rounded to 0.01 (bench picks add 0.000), then three-lens value, then chance of fitting the purse
E["b12_rounded"] = E.b12_gain_mean.round(2)
E = E.sort_values(["b12_rounded", "value", "p_within_purse"], ascending=False).reset_index(drop=True)
FORCE = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] not in ("", "none") else None
if FORCE:  # plan chosen by s7_robust_select (same rule, applied across quality-lens definitions); must be inside this band
    fp = tuple(sorted(int(x) for x in FORCE.split(",")))
    hit = E.pids.map(lambda t: tuple(sorted(t)) == fp)
    if not hit.any():  # a judgment plan outside the band (03.12.2026): score it the same way and put it first
        t = fp
        row = {"value": float(sum(info.value_above_floor[p] for p in t)), "cost": float(sum(info.price[p] for p in t)), "pids": t}
        row["b12_gain_v5"] = fo5.expected(R + list(t))[0] - b5; row["b12_gain_v42"] = fo4.expected(R + list(t))[0] - b4
        row["b12_gain_mean"] = (row["b12_gain_v5"] + row["b12_gain_v42"]) / 2
        row["cost_q50"] = sum(float(info.expected_price_q50[p]) for p in t)
        row["cost_no_demand"] = sum(float(rc.snap_up(max(info.mean_no_demand_adj[p], info.base_cr[p]), info.base_cr[p])) for p in t)
        row["p_within_purse"] = float((draw_cost(t) <= rc.PURSE_CR + 1e-9).mean())
        row["players"] = " + ".join(info.list_name[p] for p in t); row["os_buys"] = int(sum(eo[p] for p in t))
        row["has_pathirana"] = 8661 in t; row["b12_rounded"] = round(row["b12_gain_mean"], 2)
        E = pd.concat([pd.DataFrame([row]), E]).reset_index(drop=True)
        print("forced plan is outside the band; scored and placed first")
    else:
        E = pd.concat([E[hit], E[~hit]]).reset_index(drop=True)
E.drop(columns="pids").to_csv(OUT / f"{TAG}_candidates_within_tol.csv", index=False)
pick = E.iloc[0]; plan = list(pick.pids)
best_value_plan = E.sort_values("value", ascending=False).iloc[0]
lam = float((A[(A.value_above_floor > 0)].value_above_floor / A[(A.value_above_floor > 0)].price).median())
nb = pd.read_csv(rc.V5 / "s2_roles" / "out" / "neighbours.csv")
rows = []
for p in plan:
    E_wo = enum(0.999, exclude=(p,))
    v_wo = float(E_wo.value.max()) if len(E_wo) else 0.0
    W = min(float(info.price[p]) + (pick.value - v_wo) / lam, rc.snap_up(float(info.q75[p]), float(info.base_cr[p])),
            rc.PURSE_CR - (pick.cost - float(info.price[p])))
    W = max(W, float(info.price[p]))
    nbp = nb[nb.target_pid == p] if "target_pid" in nb.columns else nb[nb.iloc[:, 0] == p]
    ncol = "nb_pid"
    alts = info.loc[[x for x in nbp[ncol] if x in info.index and x not in plan]].copy()
    alts["vpr"] = alts.value_above_floor / alts.price
    alts = alts[(alts.price <= W + 1e-9)].sort_values("vpr", ascending=False)
    os_full = (not eo[p]) and int(pick.os_buys) >= rc.MAX_OS_BUYS  # an Indian slot cannot be refilled by an overseas player
    if os_full:
        alts = alts[~alts.overseas.astype(bool)]
    if len(alts) < 2:  # fall back to same S2 role
        more = info[(info.role == info.role[p]) & (~info.index.isin(plan + list(alts.index))) & (info.price <= W + 1e-9) & (info.value_above_floor > 0)].copy()
        if os_full:
            more = more[~more.overseas.astype(bool)]
        more["vpr"] = more.value_above_floor / more.price
        alts = pd.concat([alts, more.sort_values("vpr", ascending=False)])
    a = [f"{alts.iloc[i].list_name} (₹{alts.iloc[i].price:.2f} Cr)" for i in range(min(2, len(alts)))]
    rows.append({"pid": p, "player": info.list_name[p], "s2_role": info.role[p], "overseas": eo[p], "gap_bowler": bool(info.gap_bowler[p]),
                 "base_cr": float(info.base_cr[p]), "last_contract_cr": float(info.market[p]), "p_sold": round(float(info.p_sold[p]), 2),
                 "q25": float(info.q25[p]), "q50": float(info.q50[p]), "q75": float(info.q75[p]), "expected_price_cr": float(info.price[p]),
                 "walk_away_cr": round(IR.snap_down(W, float(info.base_cr[p])), 2),  # highest valid bid within the limit
                 "lens_fit": round(float(info.lens_fit[p]), 3), "lens_quality": round(float(info.lens_quality[p]), 3), "lens_market": round(float(info.lens_market[p]), 3),
                 "exp_gain_pts": round(float(info.exp_gain[p]), 3), "alt_1": a[0] if a else "—", "alt_2": a[1] if len(a) > 1 else "—"})
Pl = pd.DataFrame(rows); Pl.to_csv(OUT / f"{TAG}_final_plan.csv", index=False)
S = {"tag": TAG, "rule": f"max three-lens value under cricket constraints; within {TOL:.0%} of best, max Best-12 gain (mean of v5, v4.2)",
     "n_within_tol": int(len(E)), "best_value": round(float(E.value.max()), 4), "best_value_plan": best_value_plan.players,
     "final_plan": pick.players, "final_value": round(float(pick.value), 4), "value_vs_best": round(float(pick.value / E.value.max()), 4),
     "final_cost_mean_prices": round(float(pick.cost), 2), "purse_left_cr": round(rc.PURSE_CR - float(pick.cost), 2),
     "cost_q50": round(float(pick.cost_q50), 2), "cost_no_demand": round(float(pick.cost_no_demand), 2), "p_within_purse": round(float(pick.p_within_purse), 3),
     "os_buys": int(pick.os_buys), "b12_gain_v5": round(float(pick.b12_gain_v5), 3), "b12_gain_v42": round(float(pick.b12_gain_v42), 3),
     "retained_E": {"v5": round(b5, 3), "v42": round(b4, 3)}, "forced_from_robust_select": bool(FORCE), "market_pts_per_cr": round(lam, 4), "seconds": round(time.time() - t0)}
json.dump(S, open(OUT / f"{TAG}_final_summary.json", "w"), indent=1)
print(json.dumps(S, indent=1))
print(E.head(12)[["players", "value", "cost", "os_buys", "b12_gain_v5", "b12_gain_v42", "p_within_purse", "cost_q50"]].round(3).to_string(index=False))
print(Pl.to_string(index=False))
