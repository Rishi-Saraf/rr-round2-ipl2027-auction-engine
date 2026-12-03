"""S7m: Dream 6, the six buys that add most to RR's best 12 if money were no object (Model).

Objective  gain(S) = mean over the v5 and v4.2 skills of [E(RR + S) - E(RR)], where E is the availability-weighted Best-12
           score (lib/fastscore.py; the same measure as Plan A's Best-12 gain).
Rules      at most 6 buys and at most 3 overseas buys (squad maximum 8 overseas); the scorer keeps at most 4 overseas in
           each Best 12. No purse, price or role limit. Pool: active, eligible 2027 players (the S7 X4 pool).
Method A   beam search (width 25) over the 45 players with the highest single-player gain, then one-for-one swaps against
           the whole pool until no swap improves the gain (so no single change of player can do better).
Method B   (check) greedy forward selection over the whole pool, then swaps against the 120 best single players.
           Check: method B must not beat method A. (All 6-player sets cannot be listed: there are trillions.)
Rival demand per pick: each rival's own Best-12 gain from the player (S6a team gain matrix), the number of teams that
gain more than 0.1 points, the top rival's maximum bid (purse less ₹30 lakh per slot still needed to reach 18), and the
S5 price distribution (chance sold, median, upper quartile, 90th percentile, hammer cap).
Writes s7_optimiser/out/dream6_plan.csv, dream6_summary.json and dream6_search_check.csv.
Usage: python3 -I s7m_dream_six.py"""
import json
import sys
import time
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc
import ipl_rules as IR
from fastscore import load_fast

t0 = time.time()
O = rc.V5 / "s7_optimiser" / "out"
A = pd.read_csv(O / "X4_main_three_lens_pool.csv")
A = A[A.pid.notna()].copy(); A["pid"] = A.pid.astype(int)
info = A.set_index("pid")
eo = dict(zip(A.pid, A.overseas.astype(bool)))
fo5, _ = load_fast(rc.V5 / "s3_skills" / "out" / "engine_state_v5.pkl", extra_os=eo)
fo4, _ = load_fast(rc.INPUTS / "engine" / "engine_state.pkl", extra_os=eo)
R = list(rc.RR_IDS)
b5, b4 = fo5.expected(R)[0], fo4.expected(R)[0]
MAX_BUYS, MAX_OS = 6, 3


def gains(S):
    g5 = fo5.expected(R + list(S))[0] - b5; g4 = fo4.expected(R + list(S))[0] - b4
    return g5, g4, (g5 + g4) / 2


def obj(S):
    return gains(S)[2]


def ok(S):
    return len(S) <= MAX_BUYS and sum(eo[p] for p in S) <= MAX_OS


ids = A.pid.tolist()
single = pd.Series({p: obj([p]) for p in ids}).sort_values(ascending=False)
print(f"single-player gains for {len(ids)} players ({time.time() - t0:.0f}s)", flush=True)


def swaps(S, pool):
    S = list(S); best = obj(S); improved = True
    while improved:
        improved = False; cand = None
        for i in range(len(S)):
            for p in pool:
                if p in S:
                    continue
                T = S[:i] + [p] + S[i + 1:]
                if ok(T):
                    v = obj(T)
                    if v > best + 1e-9:
                        best, cand = v, T
        if cand:
            S = cand; improved = True
    return sorted(S), best


# Method A: beam search over the top 45, then swaps against the top 120
C = single.index[:45].tolist()
beam = [()]
for depth in range(MAX_BUYS):
    nxt = {}
    for S in beam:
        for p in C:
            if p in S:
                continue
            T = tuple(sorted(S + (p,)))
            if T not in nxt and ok(T):
                nxt[T] = obj(T)
    beam = [k for k, _ in sorted(nxt.items(), key=lambda kv: -kv[1])[:25]]
    print(f"beam depth {depth + 1}: best {nxt[beam[0]]:.3f} ({time.time() - t0:.0f}s)", flush=True)
SA, vA = swaps(beam[0], ids)

# Method B: greedy over the whole pool, then the same swaps
S = []
for _ in range(MAX_BUYS):
    best_p, best_v = None, -1e9
    for p in ids:
        if p in S or not ok(S + [p]):
            continue
        v = obj(S + [p])
        if v > best_v:
            best_p, best_v = p, v
    S.append(best_p)
SB, vB = swaps(S, single.index[:120].tolist())
agree = vA >= vB - 1e-9
print(f"method A {vA:.4f}, method B {vB:.4f}, A not beaten: {agree}; same six: {SA == SB} ({time.time() - t0:.0f}s)", flush=True)
D = SA if vA >= vB else SB

# rival demand and prices
tg = pd.read_csv(rc.V5 / "s6_auction_sim" / "out" / "team_gain_summary.csv").set_index("pid")
tm = pd.read_csv(rc.V5 / "s6_auction_sim" / "out" / "team_gain_matrix.csv").set_index("pid")
t27 = pd.read_csv(rc.V5 / "s0_setup" / "out" / "teams_2027.csv")
maxbid = {r.team: IR.team_max_bid(float(r.purse_cr), 25 - int(r.open_slots)) for r in t27.itertuples()}
cap = IR.hammer_cap(list(maxbid.values()))
pr = pd.read_csv(rc.V5 / "s5_prices" / "out" / "price_2027.csv"); pr = pr[pr.pid.notna()].drop_duplicates("pid"); pr["pid"] = pr.pid.astype(int); pr = pr.set_index("pid")
planA = pd.read_csv(O / "FINAL8_final_plan.csv").pid.astype(int).tolist()
g5D, g4D, gD = gains(D)
rows = []
for p in D:
    rest = [x for x in D if x != p]
    l5, l4, lm = gains(rest)
    rivals = tm.loc[p].drop("RR").sort_values(ascending=False) if p in tm.index else pd.Series(dtype=float)
    top = rivals.index[0] if len(rivals) else ""
    rows.append({"pid": p, "player": info.list_name[p], "role": info.role[p], "overseas": "Yes" if eo[p] else "No",
                 "adds_to_best12_v5": round(g5D - l5, 3), "adds_to_best12_v42": round(g4D - l4, 3), "adds_to_best12_mean": round(gD - lm, 3),
                 "gain_alone_mean": round(float(single[p]), 3), "in_plan_A": "Yes" if p in planA else "No",
                 "base_cr": float(pr.base_cr[p]), "p_sold": round(float(pr.p_sold[p]), 3), "expected_price_cr": float(pr.expected_price[p]),
                 "q50_cr": float(pr.q50[p]), "q75_cr": float(pr.q75[p]), "q90_cr": float(pr.q90[p]),
                 "last_contract_cr": float(info.last_contract_cr[p]) if pd.notna(info.last_contract_cr[p]) else np.nan,
                 "rr_gain_v42": round(float(tm.RR[p]), 3) if p in tm.index else np.nan,
                 "top_rival": top, "top_rival_gain_v42": round(float(rivals.iloc[0]), 3) if len(rivals) else np.nan,
                 "rivals_gaining_over_0_1": int((rivals > 0.1).sum()) if len(rivals) else 0,
                 "top_rival_max_bid_cr": round(maxbid.get(top, np.nan), 2) if top else np.nan,
                 "registration_confirmed": bool(info.registration_confirmed[p]) if "registration_confirmed" in info.columns else None})
T = pd.DataFrame(rows).sort_values("adds_to_best12_mean", ascending=False).reset_index(drop=True)
T.insert(0, "rank", range(1, len(T) + 1))
T.to_csv(O / "dream6_plan.csv", index=False)
pd.DataFrame([{"method": "A: beam over top 45 + swaps against the whole pool", "players": " + ".join(info.list_name[p] for p in SA), "gain_mean": round(vA, 4)},
              {"method": "B (check): greedy over the whole pool + swaps against the top 120", "players": " + ".join(info.list_name[p] for p in SB), "gain_mean": round(vB, 4)}]
             ).to_csv(O / "dream6_search_check.csv", index=False)
F8 = json.load(open(O / "FINAL8_final_summary.json"))
gA = (F8["b12_gain_v5"] + F8["b12_gain_v42"]) / 2
summ = {"rule": "max mean(v5, v4.2) availability-weighted Best-12 gain; <= 6 buys, <= 3 overseas buys; no purse, price or role limit",
        "players": T.player.tolist(), "b12_gain_v5": round(g5D, 3), "b12_gain_v42": round(g4D, 3), "b12_gain_mean": round(gD, 3),
        "retained_E": {"v5": round(b5, 3), "v42": round(b4, 3)}, "overseas_buys": int(sum(eo[p] for p in D)),
        "cost_expected_cr": round(float(T.expected_price_cr.sum()), 2), "cost_q50_cr": round(float(T.q50_cr.sum()), 2),
        "cost_q75_cr": round(float(T.q75_cr.sum()), 2), "purse_cr": rc.PURSE_CR,
        "over_purse_at_expected_cr": round(float(T.expected_price_cr.sum()) - rc.PURSE_CR, 2),
        "planA_b12_gain_mean": round(gA, 3), "planA_share_of_dream_gain": round(gA / gD, 4),
        "planA_cost_cr": F8["final_cost_mean_prices"], "in_both": [x for x in T.player if info.set_index("list_name").index.isin([x]).any() and int(info.reset_index().set_index("list_name").pid[x]) in planA],
        "hammer_cap_cr": cap, "n_pool": len(ids), "n_sets_trillion": round(__import__("math").comb(len(ids), MAX_BUYS) / 1e12, 2), "check_method_B_not_better": bool(agree), "methods_found_same_six": bool(SA == SB), "gain_method_A": round(vA, 4), "gain_method_B": round(vB, 4), "seconds": round(time.time() - t0)}
json.dump(summ, open(O / "dream6_summary.json", "w"), indent=1)
print(T.to_string(index=False)); print(json.dumps(summ, indent=1))
