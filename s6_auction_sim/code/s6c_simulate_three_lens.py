"""S6c: Monte Carlo of RR's live auction under the v5 three-lens values (Model).

Market (03.12.2026, IPL rules): the top rival's last bid per lot is drawn from the S5 discrete price distribution on the IPL
bid grid (price_2027_pmf.csv: sold at base, or a contested bid on the ladder); unsold with probability 1 - p_sold, then
available at base in the accelerated round (Assumption). Bidding alternates: if the rival's last bid is h, RR either holds
h when the rival stops (pays h) or must bid the next valid increment above h (pays next_bid(h)); each with chance 0.5
(Assumption: who bids first is random).
Lot order: base-price sets descending, random within a set (Assumption until the official sets on 04.12.2026).
Policies:
  A. Target list: bid only on the S7 plan players up to their walk-away; if one is lost, move to his ladder alternatives
     (alt_1, alt_2 from the S7 plan file) up to their expected price x 1.25.
  B. Value bidding: bid on any lot up to value_above_floor / lambda, lambda in {0.75, 1, 1.5} x market rate.
All: <= 6 buys, <= 3 overseas buys, <= 2 per role, spend <= purse. Outputs: value, Best-12 check, spend, P(buy) per player.
Usage: python3 -I s6c_simulate_three_lens.py POOL_CSV PLAN_CSV SUMMARY_JSON TAG N_RUNS"""
import json
import re
import sys
import time
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc
import ipl_rules as IR

POOL, PLAN, SUMM, TAG, N = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
OUT = rc.V5 / "s6_auction_sim" / "out"
rng = np.random.default_rng(2027)
A = pd.read_csv(POOL); P = pd.read_csv(PLAN); S = json.load(open(SUMM))
lam_m = float(S["market_pts_per_cr"])
A = A[A.value_above_floor > 0].copy()
for c in ["q25", "q50", "q75"]:
    if c not in A.columns:
        A[c] = A.price
    A[c] = A[c].fillna(A.price)
A["p_sold"] = A.p_sold.fillna(0.9) if "p_sold" in A.columns else 0.9
A["mu"] = np.log(A.q50.clip(lower=0.2)); A["sig"] = ((np.log(A.q75.clip(lower=0.2)) - np.log(A.q25.clip(lower=0.2))) / 1.349).clip(lower=0.05)
info = A.set_index("pid")
name_to_pid = dict(zip(A.list_name, A.pid))


def alt_pid(s):
    m = re.match(r"(.+) \(₹", str(s));  return name_to_pid.get(m.group(1)) if m else None


targets = {int(r.pid): float(r.walk_away_cr) for _, r in P.iterrows()}
ladder = {int(r.pid): [x for x in (alt_pid(r.alt_1), alt_pid(r.alt_2)) if x is not None] for _, r in P.iterrows()}


PMF = pd.read_csv(rc.V5 / "s5_prices" / "out" / "price_2027_pmf.csv").dropna(subset=["pid"])
PMF["pid"] = PMF.pid.astype(int)
PMF_D = {p: (g.price_cr.to_numpy(), (g.prob_if_sold / g.prob_if_sold.sum()).to_numpy()) for p, g in PMF.groupby("pid")}


def draw():
    h, first = {}, {}
    for pid, l in info.iterrows():
        if rng.random() > l.p_sold:
            h[pid] = None
        elif int(pid) in PMF_D:
            v, w = PMF_D[int(pid)]
            h[pid] = float(rng.choice(v, p=w))
        else:
            h[pid] = rc.snap_up(max(float(np.exp(l.mu + l.sig * rng.standard_normal())), l.base_cr), l.base_cr)
        first[pid] = rng.random() < 0.5  # True: RR holds the rival's last bid h when the rival stops
    sets = A.groupby("base_cr").pid.apply(list).sort_index(ascending=False)
    seq = [p for _, ps in sets.items() for p in rng.permutation(ps)]
    return h, seq, first


PAID = []


def pay(W, h, holds):
    """Price RR pays under alternate bidding on the IPL ladder, or None if RR's limit W is not enough."""
    if holds and W + 1e-9 >= h:
        PAID.append(h); return h
    nb = IR.next_bid(h)
    if W + 1e-9 >= nb:
        PAID.append(nb); return nb
    return None


def can(p, sq, osb, roles):
    return len(sq) < rc.MAX_BUYS and not (info.overseas[p] and osb >= rc.MAX_OS_BUYS) and roles.get(info.role[p], 0) < 2


GB = set(A[A.gap_bowler == True].pid) if "gap_bowler" in A.columns else set()
BT = set(A[A.batter == True].pid) if "batter" in A.columns else set()
q75 = {int(k): float(v) for k, v in zip(A.pid, A.q75)}


def run(policy, h, seq, first, lam=None):
    sq, sp, osb, roles, unsold = [], 0.0, 0, {}, []
    active_targets = dict(targets)
    dropped = set()
    for rnd in (0, 1):
        for p in (seq if rnd == 0 else unsold):
            if p in sq or not can(p, sq, osb, roles):
                continue
            pr = h[p] if rnd == 0 else float(info.base_cr[p])
            if rnd == 0 and pr is None:
                unsold.append(p); continue
            holds = first[p] if rnd == 0 else True  # accelerated round: no rival, RR buys at base
            if policy in ("target", "upgrade"):
                if p not in active_targets:
                    if policy != "upgrade":
                        continue
                    # upgrade: replace the weakest still-unbought target if p is worth more, keeps cricket constraints, and money stays reserved
                    rem = [t for t in active_targets if t not in sq and t not in dropped]
                    if not rem or len(sq) + len(rem) < rc.MAX_BUYS:
                        if not rem:
                            continue
                    weakest = min(rem, key=lambda t: float(info.value_above_floor[t]))
                    if float(info.value_above_floor[p]) <= float(info.value_above_floor[weakest]) + 0.05:
                        continue
                    final_gb = sum(x in GB for x in sq) + sum(x in GB for x in rem if x != weakest) + (p in GB)
                    final_bt = sum(x in BT for x in sq) + sum(x in BT for x in rem if x != weakest) + (p in BT)
                    if final_gb < 2 or final_bt > 3:
                        continue
                    reserve = sum(q75.get(t, 0.3) for t in rem if t != weakest)
                    W = min(float(info.value_above_floor[p]) / lam_m, rc.PURSE_CR - sp - reserve)
                    paid = pay(W, pr, holds)
                    if paid is not None and can(p, sq, osb, roles):
                        sq.append(p); sp += paid; osb += int(info.overseas[p]); roles[info.role[p]] = roles.get(info.role[p], 0) + 1
                        dropped.add(weakest)
                    continue
                W = active_targets[p]
            else:
                W = float(info.value_above_floor[p]) / lam
            W = min(W, rc.PURSE_CR - sp)
            paid = pay(W, pr, holds)
            if paid is not None:
                sq.append(p); sp += paid; osb += int(info.overseas[p]); roles[info.role[p]] = roles.get(info.role[p], 0) + 1
            elif policy in ("target", "upgrade") and p in targets:  # lost a target: open his ladder at expected price x 1.25
                for q in ladder.get(p, []):
                    if q not in active_targets and q in info.index:
                        active_targets[q] = round(float(info.price[q]) * 1.25, 2)
                        break
    return sq, round(sp, 2), float(sum(info.value_above_floor[p] for p in sq))


pols = [("Target list + ladder (S7 plan, walk-aways)", "target", None), ("Target list + ladder + upgrades", "upgrade", None)] + [(f"Value bidding, lambda {m}x market", "value", m * lam_m) for m in (0.75, 1.0, 1.5)]
rows = []; t0 = time.time()
for i in range(N):
    h, seq, first = draw()
    for lab, pol, lam in pols:
        sq, sp, v = run(pol, h, seq, first, lam)
        rows.append({"run": i, "policy": lab, "n_buys": len(sq), "spend": sp, "value": v, "squad": " + ".join(info.list_name[p] for p in sq),
                     "gap_bowlers": sum(p in GB for p in sq), "batters": sum(p in BT for p in sq), "os_buys": sum(bool(info.overseas[p]) for p in sq),
                     **{f"b_{p}": int(p in sq) for p in list(targets) + [q for l in ladder.values() for q in l]}})
D = pd.DataFrame(rows); D.to_csv(OUT / f"{TAG}_runs.csv", index=False)
summ = D.groupby("policy").agg(value_mean=("value", "mean"), value_p10=("value", lambda s: s.quantile(.1)), value_p90=("value", lambda s: s.quantile(.9)),
                               spend_mean=("spend", "mean"), spend_p90=("spend", lambda s: s.quantile(.9)), buys_mean=("n_buys", "mean"),
                               breaches=("spend", lambda s: int((s > rc.PURSE_CR + 1e-9).sum())),
                               share_2plus_gap_bowlers=("gap_bowlers", lambda s: (s >= 2).mean()), share_le3_batters=("batters", lambda s: (s <= 3).mean()),
                               max_os_buys=("os_buys", "max")).round(3)
pb = D.groupby("policy")[[c for c in D.columns if c.startswith("b_")]].mean().T
pb.index = [info.list_name[int(c[2:])] for c in pb.index]
summ.to_csv(OUT / f"{TAG}_policy_summary.csv"); pb.round(3).to_csv(OUT / f"{TAG}_p_buy.csv")
top = D.groupby(["policy", "squad"]).size().rename("runs").reset_index().sort_values(["policy", "runs"], ascending=[True, False]).groupby("policy").head(4)
top.to_csv(OUT / f"{TAG}_top_squads.csv", index=False)
grid_ok = float(np.mean([any(abs(x - g) < 1e-6 for g in IR.grid()) or any(abs(x - b) < 1e-6 for b in IR.BASE_SLABS) for x in PAID])) if PAID else float("nan")
json.dump({"prices_paid": len(PAID), "share_on_ladder_or_base": grid_ok}, open(OUT / f"{TAG}_ladder_check.json", "w"))
print("prices paid on the ladder or a base slab:", grid_ok, len(PAID))
print(f"{N} runs in {time.time()-t0:.0f}s"); print(summ.to_string()); print(pb.round(3).to_string()); print(top.to_string(index=False))
