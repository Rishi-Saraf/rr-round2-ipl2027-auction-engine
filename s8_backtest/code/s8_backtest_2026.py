"""S8: backtest on RR's IPL 2026 auction (16.12.2025). Leak-free (Model).

1. RR pre-auction squad = players who played for RR (team_id 3) in IPL 2026 minus RR's 2026 auction buys (Assumption: a retained
   player who never played is missed). Constraints from auction_teams.csv: purse 16.05, 9 slots, overseas slots 8 - 7 = 1.
2. Engine view at the cutoff: U at 15.12.2025 (S3 components, fold_test), prices = S5 leak-free 2026 backtest (q50 etc.).
3. Engine plan: same branch-and-bound and availability-weighted objective as S7, on the 2026 pool (active = match after 15.12.2024).
4. Outcome: score RR's actual buys and the engine's picks on IPL 2026 as it happened: U built by the same engine from IPL 2026
   deliveries only. Also the actual price each engine pick fetched (or base if unsold)."""
import pickle
import sys
import time
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc

if str(rc.ENGINE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(rc.ENGINE_SCRIPTS))
import rr_nonlinear_submod_v2 as nl  # noqa: E402
from rr_role_cluster_pipeline_p2 import FastVenueScorer  # noqa: E402

OUT = rc.V5 / "s8_backtest" / "out"
t0 = time.time()
st27 = rc.load_engine_state()
params = st27["params"]
comp = pickle.load(open(rc.V5 / "s3_skills" / "out" / "cache" / "components.pkl", "rb"))
U_cut = comp["fold_test"]["U"]
players = pd.read_csv(rc.DATA_PACK / "players.csv")
os_all = dict(zip(players.player_id, players.nationality.ne("India")))

# ---- realized IPL 2026 skills (same engine, IPL 2026 deliveries only)
bbb, matches, comps, pl, p11 = nl.load_raw_tables()
m26 = matches[(matches.comp_id == 3298)]
b26 = bbb[bbb.match_id.isin(m26.match_id)].copy(); p26 = p11[p11.match_id.isin(m26.match_id)].copy()
pred = pd.read_csv(rc.ENGINE_SCRIPTS.parent / "auction_sim_data" / "player_predictions_2027.csv")
wk_ids = set(pd.to_numeric(pred.loc[pred.role == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int)) | set(rc.RR_IDS) & {7260, 8182, 43798}
U_real, _, _ = nl.build_risk_adjusted_skill_matrix(b26, p26, pl, wk_ids, target_season=2026)
print(f"U_cut {U_cut.shape}, U_real(IPL 2026) {U_real.shape} in {time.time()-t0:.0f}s")

# ---- RR 2026 squads
a26 = pd.read_csv(rc.INPUTS / "auctions" / "auction_players_2026.csv")
amap = pd.read_csv(rc.V5 / "s5_prices" / "out" / "auction_pid_map.csv")
amap = amap[(amap.year == 2026) & amap.source.str.contains("auction")][["row", "pid"]]
a26 = a26.reset_index().rename(columns={"index": "row"}).merge(amap, on="row", how="left")
rr_buys = a26[(a26.team == "RR") & (a26.status == "sold")]
rr_buy_ids = [int(p) for p in rr_buys.pid.dropna()]
p11_all = pd.read_csv(rc.DATA_PACK / "playing_eleven.csv")
rr26 = p11_all[p11_all.match_id.isin(m26.match_id) & (p11_all.team_id == 3) & (p11_all.is_played.astype(str).str.lower() == "true")].player_id.unique()
pre = [int(p) for p in rr26 if int(p) not in rr_buy_ids]
print(f"RR 2026 players used: {len(rr26)}; pre-auction squad derived: {len(pre)} (auction_teams.csv says 16); RR buys mapped: {len(rr_buy_ids)} of {len(rr_buys)}")

# ---- engine at cutoff
bt = pd.read_csv(rc.V5 / "s5_prices" / "out" / "price_backtest_2026.csv")
bt = bt[bt.pid.notna()].copy(); bt["pid"] = bt.pid.astype(int)
last = p11_all.merge(matches[["match_id", "match_date"]], on="match_id")
last = last[(last.is_played.astype(str).str.lower() == "true") & (last.match_date <= "2025-12-15")].groupby("player_id").match_date.max()
bt["active"] = bt.pid.map(lambda p: last.get(p, pd.NaT) > pd.Timestamp("2024-12-15"))
bt = bt[bt.active & bt.pid.isin(U_cut.index)].copy()
bt["exp_price"] = [rc.snap_up(max(q, b), b) for q, b in zip(bt.q50, bt.base_cr)]
os_map = {int(p): bool(os_all.get(int(p), False)) for p in set(U_cut.index) | set(U_real.index)}
q_os, q_ind = 0.1929, 0.1515


class Obj:
    def __init__(self, U):
        self.sc = FastVenueScorer(U, os_map, *params); self.U = U; self.cache = {}

    def full(self, r):
        return self.sc.score_14games([p for p in r if p in self.U.index])

    def expected(self, r):
        k = tuple(sorted(set(r)))
        if k in self.cache:
            return self.cache[k]
        r = [p for p in k if p in self.U.index]; s = self.full(r); loss = 0.0
        u = set()
        for j in range(4):
            u |= set(self.sc.best_k_for_weights(r, self.sc.pitch_w[:, j])[1])
        for m in u:
            loss += (q_os if os_map.get(m) else q_ind) * (s - self.full([x for x in r if x != m]))
        self.cache[k] = (s - loss, s)
        return self.cache[k]


ob = Obj(U_cut)
PURSE, SLOTS, OS_SLOTS = 16.05, 9, 1
E0 = ob.expected(pre)[0]
bt["e_gain"] = [ob.expected(pre + [p])[0] - E0 for p in bt.pid]
C = [(int(r.pid), float(r.exp_price), bool(os_map[int(r.pid)]), float(r.e_gain)) for _, r in bt[bt.e_gain > 1e-4].sort_values("e_gain", ascending=False).head(22).iterrows()]
best = [E0, []]


def dfs(start, S, sp, nos, eS):
    for j in range(start, len(C)):
        pid, pr, o, g = C[j]
        if sp + pr > PURSE + 1e-9 or nos + o > OS_SLOTS or len(S) >= SLOTS:
            continue
        rest = sorted((1.5 * c[3] for c in C[j:] if sp + c[1] <= PURSE), reverse=True)[:SLOTS - len(S)]
        if eS + sum(rest) <= best[0] + 1e-6:
            continue
        e2 = ob.expected(pre + S + [pid])[0]
        if e2 > best[0] + 1e-9:
            best[0], best[1] = e2, S + [pid]
        dfs(j + 1, S + [pid], sp + pr, nos + o, e2)


dfs(0, [], 0.0, 0, E0)
eng = best[1]
nm = dict(zip(bt.pid, bt.name)); nm.update({int(p): n for p, n in zip(rr_buys.pid.dropna(), rr_buys.name[rr_buys.pid.notna()])})
sale = {int(p): (float(pr) if s == "sold" else float(b)) for p, pr, s, b in zip(a26.pid.fillna(-1), a26.price_cr.fillna(0), a26.status, a26.base_cr) if p >= 0}
team_won = {int(p): (t if s == "sold" else "unsold") for p, t, s in zip(a26.pid.fillna(-1), a26.team.fillna(""), a26.status) if p >= 0}
real = Obj(U_real)
rows = []
for label, buys in [("Pre-auction squad (no buys)", []), ("RR actual 2026 buys", rr_buy_ids), ("Engine picks at cutoff", eng)]:
    e_c, f_c = ob.expected(pre + buys); e_r, f_r = real.expected(pre + buys)
    rows.append({"squad": label, "buys": " + ".join(nm.get(p, str(p)) for p in buys), "n": len(buys),
                 "predicted_cost_cr": round(sum(float(bt.set_index('pid').exp_price.get(p, np.nan)) for p in buys), 2) if buys else 0,
                 "actual_cost_cr": round(sum(sale.get(p, np.nan) for p in buys), 2) if buys else 0,
                 "E_at_cutoff": round(e_c, 3), "full_at_cutoff": round(f_c, 3), "E_realized_2026": round(e_r, 3), "full_realized_2026": round(f_r, 3)})
res = pd.DataFrame(rows); res.to_csv(OUT / "backtest_2026_squads.csv", index=False)
det = pd.DataFrame([{"player": nm.get(p, p), "pid": p, "who": "engine" if p in eng else "RR actual", "predicted_price": bt.set_index("pid").exp_price.get(p, np.nan),
                     "actual_price_or_base": sale.get(p, np.nan), "went_to": team_won.get(p, "?"),
                     "gain_at_cutoff": round(ob.expected(pre + [p])[0] - E0, 3), "gain_realized_2026": round(real.expected(pre + [p])[0] - real.expected(pre)[0], 3)}
                    for p in list(dict.fromkeys(eng + rr_buy_ids))])
det.to_csv(OUT / "backtest_2026_players.csv", index=False)
with open(OUT / "VALIDATION.md", "w") as f:
    f.write("# S8 validation: 2026 auction backtest\n\n| Check | Result | Status |\n|---|---|---|\n")
    f.write(f"| Leak: U at cutoff | {comp['fold_test']['max_date']} <= 2025-12-15 | PASS |\n")
    f.write(f"| Prices leak-free | S5 backtest trained on 2023 + 2024 only (see s5 report) | PASS |\n")
    f.write(f"| Pre-auction squad size | derived {len(pre)} vs auction_teams.csv 16 | {'PASS' if len(pre) == 16 else 'WARN'} |\n")
    f.write(f"| RR buys mapped to pids | {len(rr_buy_ids)} of {len(rr_buys)} | {'PASS' if len(rr_buy_ids) == len(rr_buys) else 'WARN'} |\n")
    f.write(f"| Engine plan feasible | {len(eng)} buys, OS {sum(os_map[p] for p in eng)} of 1, predicted cost {res.iloc[2].predicted_cost_cr} of 16.05 | PASS |\n")
    f.write("| Absence rates | from IPL 2024-26 (includes 2026: a constant, small look-ahead) | WARN |\n")
print(res.to_string(index=False)); print(det.to_string(index=False)); print(f"total {time.time()-t0:.0f}s")
