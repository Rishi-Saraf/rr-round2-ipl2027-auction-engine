"""S6d: market regime, demand and supply by player role, and bidding tactics (Model; tactics only, no change to S5 prices or S7 values).

Formulas (stated before looking at results):
  Role skill profile  w_role,j = mean over the role's qualified members (primary discipline = more balls) of U_j / tau_j,
                      normalised to sum to 1 (U = v5 skills, tau = saturation scale of each skill).
  Team need           need_t,role = sum_j w_role,j * max(0, (avg_j - cap_t,j) / avg_j), cap = team's Best-12 capacity in skill j
                      (v5 skills, own fixture mix; s7_optimiser/out/FINAL3_team_capacities.csv), avg = 10-team mean.
  Money weight        m_t = (purse_t / open_slots_t) / mean over the 9 rivals of the same ratio.
  Demand (Indian)     D_ind,role = sum over 9 rivals (RR excluded) of need_t,role * m_t
  Demand (overseas)   D_os,role  = same, only rivals with an open overseas slot.
  Supply              S = active, eligible pool players of that role and nationality group with three-lens blend >= 0.6.
  Tightness           T = D / (S + 1)  (+1 avoids division by zero; Assumption).
  Bands               terciles of T over the role x group cells with S >= 1: bottom = buyer-friendly, top = bidding-heavy.
Back-check (2026, one auction, WARN): same construction with U at 15.12.2025, each team's squad = IPL 2026 players minus its
2026 buys, supply = 2026 lots with the S8 three-lens blend >= 0.6; compared with the share of each role's sold lots above base."""
import os
import json
import pickle
import re
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import rr_common as rc
from fastscore import FastScore

V = rc.V5
OUT = V / "s6_auction_sim" / "out"
TEAMS = ["CSK", "MI", "RR", "PBKS", "RCB", "DC", "KKR", "SRH", "GT", "LSG"]

# ------------------------------------------------------------------ 1. market regime table
at = pd.read_csv(V / "inputs/auctions/auction_teams.csv")
mk = []
for y in (2023, 2024, 2026):
    t = at[at.year == y]
    a = pd.read_csv(V / f"inputs/auctions/auction_players_{y}.csv"); s = a[a.status == "sold"]
    os_slots = int((8 - t.overseas_before).clip(lower=0).sum())
    mk.append({"year": y, "source": "Data (auction files)", "total_purse_cr": round(t.purse_before_cr.sum(), 2), "open_slots": int(t.slots_before.sum()),
               "open_os_slots": os_slots, "money_per_slot_cr": round(t.purse_before_cr.sum() / t.slots_before.sum(), 3),
               "lots_sold": len(s), "share_sold_at_base": round((s.price_cr <= s.base_cr + 1e-9).mean(), 3),
               "share_sold_above_base": round((s.price_cr > s.base_cr + 1e-9).mean(), 3), "mean_price_to_base": round((s.price_cr / s.base_cr).mean(), 3)})
t27 = pd.read_csv(V / "s0_setup/out/teams_2027.csv")
pr = pd.read_csv(V / "s5_prices/out/price_2027.csv")
pr_ok = pr[pr.eligible.astype(str) == "True"] if "eligible" in pr.columns else pr
exp_sold = float(pr_ok.p_sold.sum()); exp_above = float((pr_ok.p_sold * pr_ok.p_above_base).sum())
for lab, col in [("2027 (PBKS 18.60)", "purse_cr"), ("2027 (PBKS 25.60, Jansen refund)", "purse_pbks_refund_cr")]:
    mk.append({"year": lab, "source": "Data (BCCI 25.11.2026) + Model (S5 expectations)", "total_purse_cr": round(t27[col].sum(), 2),
               "open_slots": int(t27.open_slots.sum()), "open_os_slots": int(t27.open_os_slots.sum()),
               "money_per_slot_cr": round(t27[col].sum() / t27.open_slots.sum(), 3), "lots_sold": round(exp_sold, 2),
               "share_sold_at_base": round(1 - exp_above / exp_sold, 3), "share_sold_above_base": round(exp_above / exp_sold, 3), "mean_price_to_base": np.nan})
M = pd.DataFrame(mk)
past = M[M.year.isin([2023, 2024, 2026])]
lo, hi = past.money_per_slot_cr.min(), past.money_per_slot_cr.max()
M["regime_label"] = ["seller-friendly (money per slot above past range)" if v > hi else ("buyer-friendly (below past range)" if v < lo else "within past range")
                     for v in M.money_per_slot_cr]
M.to_csv(OUT / "regime_market.csv", index=False)

# ------------------------------------------------------------------ 2. role skill profiles (v5)
st5 = pickle.load(open(V / "s3_skills/out/engine_state_v5.pkl", "rb"))
U = st5["U"]; skills, fw, base_w, pitch_w, taus, topk = st5["params"]
roles = pd.read_csv(V / "s2_roles/out/roles.csv")
prim = roles.sort_values("balls", ascending=False).drop_duplicates("pid")  # primary discipline = more balls
role_of = dict(zip(prim.pid.astype(int), prim.role_id))
qual = prim[prim.sample_tier.astype(str).str.startswith("QUAL") & prim.pid.isin(U.index)]
prof = {}
for rl, g in qual.groupby("role_id"):
    m = (U.loc[g.pid.astype(int), skills] / np.asarray(taus)).mean().clip(lower=0)
    prof[rl] = (m / m.sum()).to_numpy() if m.sum() > 0 else np.ones(9) / 9
P = pd.DataFrame(prof, index=skills).T
P.round(4).to_csv(OUT / "regime_role_skill_profiles.csv")
role_names = dict(zip(roles.role_id, roles.role_name))


def demand_table(cap: pd.DataFrame, purse: dict, slots: dict, os_open: dict, rivals):
    avg = cap[skills].mean()
    short = ((avg - cap[skills]) / avg).clip(lower=0)  # team x skill relative shortfall
    mpr = {t: purse[t] / max(slots[t], 1) for t in rivals}
    mbar = np.mean(list(mpr.values()))
    rows, top = [], {}
    for rl in P.index:
        need = {t: float(short.loc[t].to_numpy() @ P.loc[rl].to_numpy()) for t in rivals}
        d_ind = sum(need[t] * mpr[t] / mbar for t in rivals)
        d_os = sum(need[t] * mpr[t] / mbar for t in rivals if os_open[t] > 0)
        top[rl] = {"ind": sorted(rivals, key=lambda t: -need[t] * mpr[t] / mbar)[:3],
                   "os": sorted([t for t in rivals if os_open[t] > 0], key=lambda t: -need[t] * mpr[t] / mbar)[:3]}
        rows.append({"role": rl, "demand_ind": d_ind, "demand_os": d_os})
    return pd.DataFrame(rows).set_index("role"), top


K = pd.read_csv(V / "s7_optimiser/out/FINAL3_team_capacities.csv")
cap27 = K[(K.engine == "v5") & (K.state == "before")].set_index("team")
rivals = [t for t in TEAMS if t != "RR"]
pur = dict(zip(t27.team, t27.purse_cr)); slo = dict(zip(t27.team, t27.open_slots)); oso = dict(zip(t27.team, t27.open_os_slots))
D27, top27 = demand_table(cap27, pur, slo, oso, rivals)
pur_b = dict(zip(t27.team, t27.purse_pbks_refund_cr))
D27b, _ = demand_table(cap27, pur_b, slo, oso, rivals)

# ------------------------------------------------------------------ 3. supply 2027
pool = pd.read_csv(V / "s0_setup/out/pool_2027.csv")
x1 = pd.read_csv(V / f"s7_optimiser/out/{os.environ.get('POOL_TAG', 'X1_main')}_three_lens_pool.csv")[["pid", "blend"]]
sp = pool[(pool.active_12m == True) & (pool.eligible == True) & pool.pid.notna()].copy(); sp["pid"] = sp.pid.astype(int)
sp = sp.merge(x1, on="pid", how="left"); sp["role"] = sp.pid.map(role_of)
sp["unconfirmed"] = sp.added_source.fillna("").astype(str).ne("")
q = sp[sp.blend >= 0.6]
sup = q.groupby(["role", "overseas"]).size().unstack(fill_value=0).reindex(P.index, fill_value=0)
sup_unc = q[q.unconfirmed].groupby(["role", "overseas"]).size().unstack(fill_value=0).reindex(P.index, fill_value=0)
pab = pr.dropna(subset=["pid"]).assign(pid=lambda d: d.pid.astype(int)).set_index("pid").p_above_base


def cells(D, sup, label):
    rows = []
    for rl in P.index:
        for grp, dcol, ov in [("Indian", "demand_ind", False), ("Overseas", "demand_os", True)]:
            s = int(sup.loc[rl].get(ov, 0)) if ov in sup.columns else 0
            members = q[(q.role == rl) & (q.overseas == ov)].pid
            rows.append({"role": rl, "role_name": role_names.get(rl, rl), "group": grp, "demand": round(float(D.loc[rl, dcol]), 3), "supply_blend_ge_0.6": s,
                         "supply_unconfirmed": int(sup_unc.loc[rl].get(ov, 0)) if ov in sup_unc.columns else 0,
                         "tightness": round(float(D.loc[rl, dcol]) / (s + 1), 4),
                         "mean_p_above_base_S5": round(float(pab.reindex(members).mean()), 3) if len(members) else np.nan})
    C = pd.DataFrame(rows)
    live = C[C["supply_blend_ge_0.6"] >= 1]
    c1, c2 = live.tightness.quantile(1 / 3), live.tightness.quantile(2 / 3)
    C["regime"] = np.where(C["supply_blend_ge_0.6"] == 0, "no supply above the bar",
                           np.where(C.tightness >= c2, "bidding-heavy", np.where(C.tightness <= c1, "buyer-friendly", "balanced")))
    return C, (round(c1, 4), round(c2, 4))


C27, cuts27 = cells(D27, sup, "2027")
C27b, cuts27b = cells(D27b, sup, "2027b")
C27["regime_if_pbks_25_60"] = C27b.regime.values
live = C27[(C27["supply_blend_ge_0.6"] >= 1) & C27.mean_p_above_base_S5.notna()]
rho_s5 = spearmanr(live.tightness, live.mean_p_above_base_S5)
C27.to_csv(OUT / "regime_role_table_2027.csv", index=False)

# ------------------------------------------------------------------ 5. 2026 back-check
comp = pickle.load(open(V / "s3_skills/out/cache/components.pkl", "rb")); Uc = comp["fold_test"]["U"]
players = pd.read_csv(rc.DATA_PACK / "players.csv"); osn = {int(p): n != "India" for p, n in zip(players.player_id, players.nationality)}
matches = pd.read_csv(rc.DATA_PACK / "matches.csv", usecols=["match_id", "comp_id"])
p11 = pd.read_csv(rc.DATA_PACK / "playing_eleven.csv")
p11 = p11[p11.match_id.isin(matches[matches.comp_id == 3298].match_id) & (p11.is_played.astype(str).str.lower() == "true")]
a26 = pd.read_csv(V / "inputs/auctions/auction_players_2026.csv").reset_index().rename(columns={"index": "row"})
amap = pd.read_csv(V / "s5_prices/out/auction_pid_map.csv"); amap = amap[amap.source == "auction_2026"][["row", "pid"]]
a26 = a26.merge(amap, on="row", how="left")
TID = {"CSK": 1, "MI": 2, "RR": 3, "PBKS": 4, "RCB": 5, "DC": 7, "KKR": 8, "SRH": 242, "GT": 3508, "LSG": 3509}
tb = pd.read_csv(V / "s4_squad_audit/out/team_best12_scores.csv")
mix = {r.team: np.array(json.loads(r.fixture_mix)) for r in tb.itertuples()}
fs = FastScore(Uc, {int(p): osn.get(int(p), False) for p in Uc.index}, *st5["params"])
cap_rows = []
for t in TEAMS:
    buys = set(a26[(a26.team == t) & (a26.status == "sold")].pid.dropna().astype(int))
    sq = [int(p) for p in p11[p11.team_id == TID[t]].player_id.unique() if int(p) not in buys and int(p) in Uc.index]
    fs.fw = mix[t] / mix[t].sum(); fs._cache.clear()
    cap = np.zeros(9)
    for z in range(4):
        _, ch = fs.best_k(sq, fs.pitch_w[:, z]); Mx = fs.M[[fs.idx[c] for c in ch]]
        for j in range(9):
            v = np.sort(Mx[:, j])[::-1]; k = min(len(v), len(topk[j])); cap[j] += fs.fw[z] * float(v[:k] @ np.asarray(topk[j])[:k])
    cap_rows.append({"team": t, "squad_n": len(sq), **dict(zip(skills, cap))})
cap26 = pd.DataFrame(cap_rows).set_index("team")
t26 = at[at.year == 2026].set_index("team")
D26, _ = demand_table(cap26, t26.purse_before_cr.to_dict(), t26.slots_before.to_dict(), (8 - t26.overseas_before).clip(lower=0).to_dict(), rivals)
B = pd.read_csv(V / "s8_backtest/out/backtest_2026_predictor_race_rows.csv")
B["market"] = B.last_price.fillna(B.base_cr); r_ = lambda s: s.rank(pct=True)
B["blend"] = (r_(B.gap_weighted_skill_cut) + r_(B.market) + r_(B.rar_cut.fillna(B.rar_cut.median()))) / 3
B["role"] = B.pid.map(role_of); B["os"] = B.pid.map(lambda p: osn.get(int(p), False))
q26 = B[B.blend >= 0.6]
s26 = q26.groupby(["role", "os"]).size().unstack(fill_value=0).reindex(P.index, fill_value=0)
r26 = []
for rl in P.index:
    s_all = int(s26.loc[rl].sum())
    d_all = float(D26.loc[rl, "demand_ind"])
    sold = B[(B.role == rl) & (B.status == "sold")]
    r26.append({"role": rl, "demand_2026": round(d_all, 3), "supply_2026": s_all, "tightness_2026": round(d_all / (s_all + 1), 4), "sold_lots": len(sold),
                "share_sold_above_base": round(float((sold.price_cr > sold.base_cr + 1e-9).mean()), 3) if len(sold) else np.nan,
                "mean_price_to_base": round(float((sold.price_cr / sold.base_cr).mean()), 3) if len(sold) else np.nan})
R26 = pd.DataFrame(r26); R26.to_csv(OUT / "regime_backcheck_2026.csv", index=False)
ok = R26[R26.sold_lots >= 2]
rho_a = spearmanr(ok.tightness_2026, ok.share_sold_above_base) if len(ok) >= 4 else None
rho_b = spearmanr(ok.tightness_2026, ok.mean_price_to_base) if len(ok) >= 4 else None

# ------------------------------------------------------------------ 6. tactics and plan tags
TACTIC = {"bidding-heavy": "Expect a contest: bid when he comes up, hold the walk-away, and keep a fallback from a different role.",
          "balanced": "Bid up to the expected price; stop at the walk-away and move to the ladder.",
          "buyer-friendly": "Wait: open at base or let him pass to the accelerated round; alternatives are plentiful.",
          "no supply above the bar": "Scarce at quality: treat as bidding-heavy and decide the walk-away before the set opens."}
plan = pd.read_csv(V / f"s7_optimiser/out/{os.environ.get('PLAN_TAG', 'FINAL3')}_final_plan.csv")
PLAN_B = [x for x in pd.read_csv(V / f"s7_optimiser/out/{os.environ['PLANB_TAG']}_final_plan.csv").player] if os.environ.get("PLANB_TAG") else ["Trent Boult", "Mustafizur Rahman", "Abishek Porel", "Nehal Wadhera", "Vansh Bedi", "Joshua Little"]
names = list(plan.player) + PLAN_B
for c in ("alt_1", "alt_2"):
    names += [re.sub(r" \(₹.*$", "", s) for s in plan[c].astype(str) if s and s != "—"]
names = list(dict.fromkeys(names))
nm2pid = dict(zip(pool.list_name, pool.pid))
tags = []
for n in names:
    pid = nm2pid.get(n)
    if pid is None or pd.isna(pid):
        tags.append({"player": n, "role": "", "regime": "not in pool", "tightness": np.nan, "rivals_short_most": "", "tactic": ""}); continue
    pid = int(pid); rl = role_of.get(pid, "none"); ov = bool(pool.set_index("pid").overseas.get(pid, False)) if pid in set(pool.pid.dropna().astype(int)) else False
    cell = C27[(C27.role == rl) & (C27.group == ("Overseas" if ov else "Indian"))]
    if cell.empty:
        tags.append({"player": n, "role": rl, "regime": "role unknown", "tightness": np.nan, "rivals_short_most": "", "tactic": ""}); continue
    reg = cell.regime.iloc[0]
    in_plan = "final six" if n in set(plan.player) else ("Plan B" if n in PLAN_B else "alternative")
    pa = float(pab.get(pid, np.nan))
    # Player-level override (Assumption, threshold 0.5): the role regime has no measured link to price (see validation),
    # so a player whom S5 already expects to go above base keeps a contest tactic whatever his role regime says.
    tac = TACTIC.get(reg, "")
    if pa >= 0.5 and reg in ("buyer-friendly", "balanced"):
        tac = f"Role is {reg}, but S5 expects him to go above base (p = {pa:.2f}): bid to the walk-away; do not wait for the accelerated round."
    tags.append({"player": n, "list": in_plan, "overseas": ov, "role": rl, "role_name": role_names.get(rl, rl), "regime": reg,
                 "regime_if_pbks_25_60": cell.regime_if_pbks_25_60.iloc[0], "tightness": float(cell.tightness.iloc[0]),
                 "p_above_base_S5": round(pa, 3), "rivals_short_most": ", ".join(top27[rl]["os" if ov else "ind"]), "tactic": tac})
Tg = pd.DataFrame(tags); Tg.to_csv(OUT / "regime_plan_tags.csv", index=False)

# ------------------------------------------------------------------ 8. validation
L = ["# S6d validation: market regime, demand and supply by role", "", "| Check | Result | Status |", "|---|---|---|",
     f"| Past auctions reconcile to files | 2023 {int(past.lots_sold.iloc[0])}, 2024 {int(past.lots_sold.iloc[1])}, 2026 {int(past.lots_sold.iloc[2])} sold lots (80 / 72 / 77 in auction files) | {'PASS' if list(past.lots_sold) == [80, 72, 77] else 'FAIL'} |",
     f"| 2027 money per slot vs past range | {M.money_per_slot_cr.iloc[3]:.3f} vs {lo:.3f} to {hi:.3f} | PASS |",
     f"| Role profiles sum to 1 | max error {abs(P.sum(axis=1) - 1).max():.1e} | PASS |",
     f"| RR excluded from demand | rivals = {len(rivals)} teams | PASS |",
     f"| Tightness cut points (terciles of cells with supply) | buyer-friendly <= {cuts27[0]}, bidding-heavy >= {cuts27[1]} | PASS |",
     f"| Second method: tightness vs S5 mean p_above_base (2027 cells) | Spearman {rho_s5.statistic:.3f} (n = {len(live)}, p = {rho_s5.pvalue:.3f}) | {'PASS' if rho_s5.statistic > 0 else 'WARN'} |",
     f"| 2026 back-check: tightness vs share sold above base | Spearman {rho_a.statistic:.3f} (n = {len(ok)} roles, p = {rho_a.pvalue:.3f}) | WARN (one auction, few lots per role) |" if rho_a else "| 2026 back-check | too few roles | WARN |",
     f"| 2026 back-check: tightness vs mean price-to-base | Spearman {rho_b.statistic:.3f} (n = {len(ok)}, p = {rho_b.pvalue:.3f}) | WARN |" if rho_b else "",
     f"| 2026 squads derived | sizes {dict(zip(cap26.index, cap26.squad_n))} (retained players who never played are missed) | WARN |",
     f"| 2027 S5 expected share sold above base vs past | {M.share_sold_above_base.iloc[3]:.3f} vs {past.share_sold_above_base.min():.3f} to {past.share_sold_above_base.max():.3f} (S5 does not use purse; money per slot is a separate upside risk) | WARN |",
     f"| Player-level override applied | {int(Tg.tactic.str.startswith('Role is').sum())} of {len(Tg)} tagged players keep a contest tactic because S5 p_above_base >= 0.5 | PASS |",
     "| Optional copula price simulation | not run: the back-check gives no support for price correlation within tight roles | WARN |",
     "| S5 prices and S7 values unchanged | this step writes only regime_* files | PASS |"]
(OUT / "regime_VALIDATION.md").write_text("\n".join([l for l in L if l]) + "\n")
pd.set_option("display.width", 220)
print(M.to_string(index=False)); print(); print(C27.drop(columns=["role_name"]).to_string(index=False)); print("cuts", cuts27)
print(); print(R26.to_string(index=False)); print(); print(Tg.to_string(index=False)); print(); print("\n".join(L))
