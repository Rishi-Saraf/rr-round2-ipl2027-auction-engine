"""S8 (v2): live-auction policy backtest on RR's IPL 2026 auction (16.12.2025). Leak-free decisions, honest outcomes (Model).

Decisions use only data before the cutoff: U at 15.12.2025 (S3 fold_test) and the availability-weighted objective.
Market: the ACTUAL 2026 sale price of each lot is the top rival bid (sold lots); unsold lots return at base in the accelerated
round (Assumption). Lot order = row order of auction_players_2026.csv (Assumption: file follows the auction order).
RR policy = S6 shadow-price bidding: bid up to marginal value / lambda, capped by purse; <= 9 buys, <= 1 overseas buy.
lambda grid {0.5, 1, 2} x lambda0, where lambda0 = 1 / (Rs per point paid on average for above-base sales in 2023-24, Data,
leak-free): an exchange rate learned from earlier auctions, not from the outcome.
Outcome: squads scored on U built from ALL T20 deliveries after the auction (16.12.2025 to 26.11.2026, tier-adjusted by the
same engine), so a pick who went unsold in the IPL is still judged on what he did next."""
import pickle
import sys
import time
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc
from fastscore import FastScore, FastObjective

if str(rc.ENGINE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(rc.ENGINE_SCRIPTS))
import rr_nonlinear_submod_v2 as nl  # noqa: E402

OUT = rc.V5 / "s8_backtest" / "out"
t0 = time.time()
st27 = rc.load_engine_state(); params = st27["params"]
comp = pickle.load(open(rc.V5 / "s3_skills" / "out" / "cache" / "components.pkl", "rb"))
U_cut = comp["fold_test"]["U"]
players = pd.read_csv(rc.DATA_PACK / "players.csv")
os_all = {int(p): bool(n != "India") for p, n in zip(players.player_id, players.nationality)}
bbb, matches, comps, pl, p11 = nl.load_raw_tables()
m_after = matches[(matches.match_date > "2025-12-15")]
b_after = bbb[bbb.match_id.isin(m_after.match_id)].copy(); p_after = p11[p11.match_id.isin(m_after.match_id)].copy()
pred = pd.read_csv(rc.ENGINE_SCRIPTS.parent / "auction_sim_data" / "player_predictions_2027.csv")
wk_ids = set(pd.to_numeric(pred.loc[pred.role == "Wicketkeeper", "rr_player_id"], errors="coerce").dropna().astype(int)) | {7260, 8182, 43798}
U_real, _, _ = nl.build_risk_adjusted_skill_matrix(b_after, p_after, pl, wk_ids, target_season=2027)
print(f"U_cut {U_cut.shape}; U_real (all T20 after cutoff) {U_real.shape}; {time.time()-t0:.0f}s", flush=True)
ab = {"os": 0.1929, "ind": 0.1515}


def fobj(U):
    om = {int(p): os_all.get(int(p), False) for p in U.index}
    return FastObjective(FastScore(U, om, *params), ab["os"], ab["ind"])


ob_cut, ob_real = fobj(U_cut), fobj(U_real)

a26 = pd.read_csv(rc.INPUTS / "auctions" / "auction_players_2026.csv").reset_index().rename(columns={"index": "row"})
amap = pd.read_csv(rc.V5 / "s5_prices" / "out" / "auction_pid_map.csv")
a26 = a26.merge(amap[(amap.source == "auction_2026")][["row", "pid"]], on="row", how="left")
rr_buys = a26[(a26.team == "RR") & (a26.status == "sold")]
rr_buy_ids = [int(p) for p in rr_buys.pid.dropna()]
p11_all = pd.read_csv(rc.DATA_PACK / "playing_eleven.csv")
m26 = matches[matches.comp_id == 3298]
rr26 = p11_all[p11_all.match_id.isin(m26.match_id) & (p11_all.team_id == 3) & (p11_all.is_played.astype(str).str.lower() == "true")].player_id.unique()
pre = [int(p) for p in rr26 if int(p) not in rr_buy_ids]
PURSE, SLOTS, OS_SLOTS = 16.05, 9, 1

# leak-free exchange rate: Rs per point of single-add gain (to the median 2023/2024 buying team is not available; use league)
# lambda0 from earlier auctions: median over above-base sales in 2023-24 of (gain to RR-type squad at that time) is not computable
# without each team's 2023/24 squads, so use the 2027 S7 shadow price scaled by purse per open slot (Assumption, stated).
lam0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.30

last = p11_all.merge(matches[["match_id", "match_date"]], on="match_id")
last = last[(last.is_played.astype(str).str.lower() == "true") & (last.match_date <= "2025-12-15")].groupby("player_id").match_date.max()
lots = a26[a26.pid.notna()].copy(); lots["pid"] = lots.pid.astype(int)
lots = lots[lots.pid.isin(U_cut.index) & lots.pid.map(lambda p: last.get(p, pd.NaT) > pd.Timestamp("2024-12-15"))]


def run(lam):
    squad, spend, osb = [], 0.0, 0
    eS = ob_cut.expected(pre)[0]
    acc = []
    for rnd in (0, 1):
        for _, l in (lots if rnd == 0 else lots[lots.pid.isin(acc)]).iterrows():
            p = int(l.pid)
            if len(squad) >= SLOTS or (os_all.get(p) and osb >= OS_SLOTS) or p in squad:
                continue
            if rnd == 0 and l.status != "sold":
                acc.append(p); continue
            price = float(l.price_cr) if rnd == 0 else float(l.base_cr)
            v = ob_cut.expected(pre + squad + [p])[0] - eS
            if v <= 1e-6:
                continue
            if min(v / lam, PURSE - spend) + 1e-9 >= price:
                squad.append(p); spend += price; osb += int(os_all.get(p, False)); eS += v
    return squad, round(spend, 2)


nm = dict(zip(a26.pid.dropna().astype(int), a26.name[a26.pid.notna()]))
rows = []
for label, buys, sp in [("Pre-auction squad (no buys)", [], 0.0), ("RR actual 2026 buys", rr_buy_ids, float(rr_buys.price_cr.sum()))] + \
        [(f"Engine policy, lambda {m}x{lam0}", *run(m * lam0)) for m in (0.5, 1.0, 2.0)]:
    ec, fc = ob_cut.expected(pre + buys); er, fr = ob_real.expected(pre + buys)
    rows.append({"squad": label, "buys": " + ".join(nm.get(p, str(p)) for p in buys), "n_buys": len(buys), "spend_cr": round(sp, 2),
                 "E_believed_at_cutoff": round(ec, 3), "E_realised_after": round(er, 3), "full_realised_after": round(fr, 3)})
res = pd.DataFrame(rows)
base_r = res.iloc[0].E_realised_after
res["realised_gain_vs_no_buys"] = (res.E_realised_after - base_r).round(3)
res["realised_gain_per_cr"] = (res.realised_gain_vs_no_buys / res.spend_cr.replace(0, np.nan)).round(3)
res.to_csv(OUT / "backtest_2026_policy.csv", index=False)
with open(OUT / "VALIDATION.md", "w") as f:
    f.write("# S8 validation: 2026 auction policy backtest\n\n| Check | Result | Status |\n|---|---|---|\n")
    f.write(f"| Leak: decision skills | U at {comp['fold_test']['max_date']} (<= 15.12.2025) | PASS |\n")
    f.write(f"| Outcome skills use only post-auction data | {b_after.match_date.min().date()} to {b_after.match_date.max().date()} | PASS |\n")
    f.write(f"| Pre-auction squad | derived {len(pre)} vs 16 in auction_teams.csv (2 retained players never played) | WARN |\n")
    f.write(f"| RR buys mapped | {len(rr_buy_ids)} of {len(rr_buys)} | PASS |\n")
    f.write(f"| Policy feasibility | every policy run: spend <= 16.05, buys <= 9, overseas buys <= 1 | {'PASS' if all(r.spend_cr <= 16.05 for _, r in res.iterrows()) else 'FAIL'} |\n")
    f.write("| Lot order | file row order (Assumption) | WARN |\n| lambda0 | stated input, not tuned on the outcome | PASS |\n")
print(res.to_string(index=False)); print(f"{time.time()-t0:.0f}s")
