"""S7 (v5 final): three-lens value and exact portfolio search (Model).

Lenses (each a percentile within the active 2027 pool; equal weights, pre-specified, as in the S8 backtest):
  Fit     = gap-weighted skill sum: sum_j U_pj * w_j * exp(-cap_j / tau_j) / tau_j, where cap_j is RR's top-k capacity in skill j
            (the slope of the v4 saturation curve at RR's current level; no Best-12 threshold). Skills: v5 (S3 gated blend).
  Quality = Cautious RAR per match (user's feature vectors; batting + bowling).
  Market  = last contract price (S5: 2022/2025 mega, 2023/24/26 mini, 2026 contract) else base price.
Expected gain (points) = a + b * max(0, blend - 0.6), fitted by OLS on the 2026 backtest (S8).
Search: exact depth-first enumeration with an additive bound; <= 6 buys, <= 3 overseas buys, <= 2 buys per S2 role,
expected spend (S5 price) <= purse. Checks: Best-12 availability-weighted score under both skill versions.
Usage: python3 -I s7_three_lens.py PRICE_CSV TAG [PRICE_COL]"""
import json
import sys
import time
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc
from fastscore import load_fast

PRICE_CSV, TAG = sys.argv[1], sys.argv[2]
PCOL = sys.argv[3] if len(sys.argv) > 3 else "expected_price"
OUT = rc.V5 / "s7_optimiser" / "out"
t0 = time.time()
pool = pd.read_csv(rc.V5 / "s0_setup" / "out" / "pool_2027.csv")
act = pool[(pool.active_12m == True) & pool.pid.notna()].copy(); act["pid"] = act.pid.astype(int)
pr = pd.read_csv(PRICE_CSV); pr = pr[pr.pid.notna()].copy(); pr["pid"] = pr.pid.astype(int)
pcols = [c for c in ["pid", PCOL, "q10", "q25", "q50", "q75", "q90", "p_sold", "lp", "lp_src", "last_contract_cr"] if c in pr.columns]
act = act.merge(pr[pcols].drop_duplicates("pid"), on="pid", how="left").rename(columns={PCOL: "price"})
act["price"] = [rc.snap_up(max(p, b), b) if pd.notna(p) else b for p, b in zip(act.price, act.base_cr)]
fo5, st5 = load_fast(rc.V5 / "s3_skills" / "out" / "engine_state_v5.pkl", extra_os=dict(zip(act.pid, act.overseas.astype(bool))))
fo4, _ = load_fast(rc.INPUTS / "engine" / "engine_state.pkl", extra_os=dict(zip(act.pid, act.overseas.astype(bool))))
U = st5["U"]; skills, fw, base_w, pitch_w, taus, topk = st5["params"]
avg_w = pitch_w @ fw
R = list(rc.RR_IDS)
cap = []
for j, sk in enumerate(skills):
    v = np.sort(U.loc[R, sk].to_numpy())[::-1]; k = min(len(v), len(topk[j]))
    cap.append(float(v[:k] @ np.asarray(topk[j])[:k]))
gapw = avg_w * np.exp(-np.array(cap) / taus) / taus
act = act[act.pid.isin(U.index)].copy()
act["fit"] = U.loc[act.pid, skills].to_numpy() @ gapw
lb = pd.read_csv(rc.V5 / "s1_features" / "out" / "legacy_v3_bat.csv")[["pid", "cautious_rar_per_match"]].rename(columns={"cautious_rar_per_match": "rar_bat"})
lw = pd.read_csv(rc.V5 / "s1_features" / "out" / "legacy_v3_bowl.csv")[["pid", "cautious_rar_per_match"]].rename(columns={"cautious_rar_per_match": "rar_bowl"})
act = act.merge(lb, on="pid", how="left").merge(lw, on="pid", how="left")
QCSV = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] not in ("", "none") else None
if QCSV:  # S3b contact-quality prior: use the blended RAR only for disciplines where the pre-registered test passed
    Q = pd.read_csv(QCSV)
    for d in ("bat", "bowl"):
        col_ok = f"adopted_{d}" if f"adopted_{d}" in Q.columns else "adopted"
        bcol = f"rar_{d}_blend_lowonly" if f"rar_{d}_blend_lowonly" in Q.columns else f"rar_{d}_blend"  # thin samples only (< 300 balls), as tested
        okd = Q[Q[col_ok].astype(str) == "True"].set_index("pid")[bcol]
        act[f"rar_{d}"] = [okd.get(p_, v_) for p_, v_ in zip(act.pid, act[f"rar_{d}"])]
act["rar"] = act.rar_bat.fillna(0) + act.rar_bowl.fillna(0)
act.loc[act.rar_bat.isna() & act.rar_bowl.isna(), "rar"] = np.nan
QMODE = sys.argv[7] if len(sys.argv) > 7 else "sum"
if QMODE == "primary":  # S8f: quality = Cautious RAR in the player's main discipline (more balls); best on the 2026 backtest
    Qn = pd.read_csv(rc.V5 / "s3_skills" / "out" / "quality_2027.csv").set_index("pid")[["n_bat", "n_bowl"]].fillna(0)
    nb = act.pid.map(Qn.n_bat).fillna(0).to_numpy(); nw = act.pid.map(Qn.n_bowl).fillna(0).to_numpy()
    act["rar"] = np.where(nb >= nw, act.rar_bat, act.rar_bowl)
mk = act.last_contract_cr if "last_contract_cr" in act.columns else (act.lp if "lp" in act.columns else pd.Series(np.nan, index=act.index))
act["market"] = mk.fillna(act.base_cr)
r = lambda s: s.rank(pct=True)
act["lens_fit"], act["lens_quality"], act["lens_market"] = r(act.fit), r(act.rar.fillna(act.rar.median())), r(act.market)
act["blend"] = (act.lens_fit + act.lens_quality + act.lens_market) / 3
# calibration from the 2026 backtest (same recipe)
B = pd.read_csv(rc.V5 / "s8_backtest" / "out" / "backtest_2026_predictor_race_rows.csv")
if QMODE == "primary":
    B["rar_cut"] = pd.read_csv(rc.V5 / "s8_backtest" / "out" / "backtest_2026_quality_variant_rows.csv").q_primary.to_numpy()
B["market"] = B.last_price.fillna(B.base_cr)
B["blend"] = (r(B.gap_weighted_skill_cut) + r(B.market) + r(B.rar_cut.fillna(B.rar_cut.median()))) / 3
Bd = B.dropna(subset=["realised_gain"])
X = np.c_[np.ones(len(Bd)), np.maximum(0, Bd.blend - 0.6)]
coef, *_ = np.linalg.lstsq(X, Bd.realised_gain.to_numpy(), rcond=None)
res = Bd.realised_gain.to_numpy() - X @ coef
se_b = float(np.sqrt(res.var(ddof=2) / ((X[:, 1] - X[:, 1].mean()) ** 2).sum()))
act["exp_gain"] = coef[0] + coef[1] * np.maximum(0, act.blend - 0.6)
act["value_above_floor"] = act.exp_gain - coef[0]  # what a pick adds beyond a replacement-level lot
roles = pd.read_csv(rc.V5 / "s2_roles" / "out" / "roles.csv")
# primary discipline = the one with more balls (batting balls faced vs bowling legal balls)
role_of = {}
for pid_, g in roles.groupby("pid"):
    role_of[int(pid_)] = g.sort_values("balls", ascending=False).iloc[0].role_id
act["role"] = act.pid.map(lambda p: role_of.get(int(p), "none"))
pace_rows = roles[roles.group == "PACE"].set_index("pid")
def gap_bowler(p):
    """Pace option for overs 7-20 (S4 gaps: middle-overs pace 10th of 10, death bowling 8th): enforcer, change or death role,
    or a powerplay pacer who bowls at least a quarter of his balls at the death (Cricket judgement, stated)."""
    if p not in pace_rows.index:
        return False
    r_ = pace_rows.loc[[p]].sort_values("balls", ascending=False).iloc[0]
    return r_.role_id in ("PACE-B", "PACE-C", "PACE-D") or (r_.role_id == "PACE-A" and (r_.share_death or 0) >= 0.25)
act["gap_bowler"] = [gap_bowler(int(p)) for p in act.pid]
act["batter"] = act.role.astype(str).str.startswith("BAT")
CONSTRAIN = (sys.argv[4] if len(sys.argv) > 4 else "on") == "on"
FORCED = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 and sys.argv[5] not in ("", "none") else []
act = act.sort_values("blend", ascending=False)
act.to_csv(OUT / f"{TAG}_three_lens_pool.csv", index=False)
print(f"calibration: gain = {coef[0]:.3f} + {coef[1]:.3f} x max(0, blend - 0.6); slope SE {se_b:.3f}; n {len(Bd)}")

cand = act[(act.value_above_floor > 0) & (act.price <= rc.PURSE_CR)].copy()
cand = cand.sort_values("value_above_floor", ascending=False).head(45)
# keep the best gap bowlers in the candidate list even if their value per rupee is lower
extra = act[(act.value_above_floor > 0) & act.gap_bowler & (act.price <= rc.PURSE_CR)].sort_values("value_above_floor", ascending=False).head(15)
cand = pd.concat([cand, extra]).drop_duplicates("pid")
C = list(zip(cand.pid, cand.price.round(2), cand.overseas.astype(bool), cand.value_above_floor, cand.role))
GB = set(act[act.gap_bowler].pid); BT = set(act[act.batter].pid)
name = dict(zip(act.pid, act.list_name)); price = dict(zip(act.pid, act.price.round(2))); val = dict(zip(act.pid, act.value_above_floor))
osd = dict(zip(act.pid, act.overseas.astype(bool))); rol = dict(zip(act.pid, act.role))


def search(purse, exclude=(), keep=50):
    best = []  # list of (value, cost, set)
    order = sorted([c for c in C if c[0] not in exclude and c[0] not in FORCED], key=lambda c: -c[3])

    def ok_final(S):
        return (not CONSTRAIN) or (sum(p in GB for p in S) >= 2 and sum(p in BT for p in S) <= 3)

    def dfs(i, S, sp, nos, v, rc_):
        if ok_final(S):
            best.append((v, sp, tuple(S)))
        if len(S) >= rc.MAX_BUYS:
            return
        slots = rc.MAX_BUYS - len(S)
        for j in range(i, len(order)):
            pid, p, o, g, rl = order[j]
            if sp + p > purse + 1e-9 or nos + o > rc.MAX_OS_BUYS or rc_.get(rl, 0) >= 2:
                continue
            if CONSTRAIN and pid in BT and sum(x in BT for x in S) >= 3:
                continue
            bound = v + sum(c[3] for c in order[j:j + slots])
            if len(best) > keep and bound < sorted(best, key=lambda b: -b[0])[keep][0]:
                break  # valid: additive values sorted descending
            rc2 = dict(rc_); rc2[rl] = rc2.get(rl, 0) + 1
            dfs(j + 1, S + [pid], sp + p, nos + o, v + g, rc2)

    f_roles = {}
    for f in FORCED:
        f_roles[rol[f]] = f_roles.get(rol[f], 0) + 1
    dfs(0, list(FORCED), sum(price[f] for f in FORCED), sum(osd[f] for f in FORCED), sum(val[f] for f in FORCED), f_roles)
    df = pd.DataFrame(best, columns=["value", "cost", "pids"]).drop_duplicates("pids").sort_values(["value", "cost"], ascending=[False, True])
    return df.head(keep).reset_index(drop=True)


top = search(rc.PURSE_CR)
top["players"] = top.pids.map(lambda t: " + ".join(name[p] for p in t))
top["os_buys"] = top.pids.map(lambda t: sum(osd[p] for p in t))
for k, fo in [("v5", fo5), ("v42", fo4)]:
    e0 = fo.expected(R)[0]
    top[f"best12_E_gain_{k}"] = [fo.expected(R + list(t))[0] - e0 for t in top.pids]
top.drop(columns="pids").to_csv(OUT / f"{TAG}_top_portfolios.csv", index=False)
plan = list(top.iloc[0].pids); Vp = top.iloc[0].value; spend = top.iloc[0].cost
# market exchange rate: median value-above-floor per Rs 1 Cr of expected price among positive-value active players (Model)
pos = act[(act.value_above_floor > 0) & (act.price > 0)]
lam = float((pos.value_above_floor / pos.price).median())
q75 = dict(zip(act.pid, act.q75 if "q75" in act.columns else act.price))
rows = []
for p in plan:
    if p in FORCED:
        rows.append({"pid": p, "player": name[p], "role": rol[p], "overseas": osd[p], "expected_price_cr": price[p], "walk_away_cr": np.nan,
                     "lens_fit": np.nan, "lens_quality": np.nan, "lens_market": np.nan, "exp_gain_pts": round(float(val[p] + coef[0]), 3),
                     "plan_if_lost": "forced anchor (see unforced plan)", "alt_1": "—", "alt_2": "—"})
        continue
    alt = search(rc.PURSE_CR, exclude=(p,), keep=5).iloc[0]
    W_value = price[p] + (Vp - alt.value) / lam  # overpay that still beats the best plan without him, at the market rate
    W_mkt = max(price[p], rc.snap_up(float(q75.get(p, price[p])), float(act.set_index("pid").base_cr[p])))  # never chase past market q75
    W = min(W_value, W_mkt, rc.PURSE_CR - (spend - price[p]))
    same = act[(act.role == rol[p]) & (~act.pid.isin(plan)) & (act.price <= W + 1e-9)].sort_values("value_above_floor", ascending=False).head(2)
    rows.append({"pid": p, "player": name[p], "role": rol[p], "overseas": osd[p], "expected_price_cr": price[p], "walk_away_cr": round(W, 2),
                 "lens_fit": round(float(act.set_index('pid').lens_fit[p]), 3), "lens_quality": round(float(act.set_index('pid').lens_quality[p]), 3),
                 "lens_market": round(float(act.set_index('pid').lens_market[p]), 3), "exp_gain_pts": round(float(act.set_index('pid').exp_gain[p]), 3),
                 "plan_if_lost": " + ".join(name[x] for x in alt.pids), "alt_1": f"{same.iloc[0].list_name} (₹{same.iloc[0].price:.2f})" if len(same) > 0 else "—",
                 "alt_2": f"{same.iloc[1].list_name} (₹{same.iloc[1].price:.2f})" if len(same) > 1 else "—"})
P = pd.DataFrame(rows); P.to_csv(OUT / f"{TAG}_plan.csv", index=False)
summ = {"tag": TAG, "price_file": PRICE_CSV, "price_col": PCOL, "calibration": {"a": round(coef[0], 4), "b": round(coef[1], 4), "slope_se": round(se_b, 4), "n": int(len(Bd))},
        "gap_weights": dict(zip(skills, np.round(gapw / gapw.sum(), 4).tolist())), "plan": [name[p] for p in plan], "value_pts": round(Vp, 3),
        "spend_cr": round(spend, 2), "purse_left_cr": round(rc.PURSE_CR - spend, 2), "os_buys": int(sum(osd[p] for p in plan)),
        "best12_E_gain_v5": round(top.iloc[0].best12_E_gain_v5, 3), "best12_E_gain_v42": round(top.iloc[0].best12_E_gain_v42, 3),
        "market_pts_per_cr": round(lam, 4), "constraints": "on: >=2 pace options for overs 7-20, <=3 batters" if CONSTRAIN else "off", "forced": [name[f] for f in FORCED], "quality_file": QCSV, "seconds": round(time.time() - t0)}
json.dump(summ, open(OUT / f"{TAG}_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
print(act.head(25)[["list_name", "overseas", "role", "price", "market", "lens_fit", "lens_quality", "lens_market", "blend", "exp_gain"]].round(3).to_string(index=False))
print(top.head(10)[["players", "value", "cost", "os_buys", "best12_E_gain_v5", "best12_E_gain_v42"]].round(3).to_string(index=False))
print(P.to_string(index=False))
