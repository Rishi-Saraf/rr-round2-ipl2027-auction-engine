"""S4: RR squad audit and the all-10-team benchmark.
(1) Map every 2027 retained roster to data-pack pids (exact name + IPL team history; RR must match its 19 known ids).
(2) Each team's Best-12 score and 9-skill capacities, on its own fixture mix (50% home mix, 50% mean of the other 9 home mixes).
(3) RR Best 12 by pitch type; (4) RR phase-over usage (IPL 2024-26); (5) RR batting order and hand."""
import re
import sys
import unicodedata
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc

OUT = rc.V5 / "s4_squad_audit" / "out"
dp = rc.DATA_PACK
TEAM_ID = {"CSK": 1, "MI": 2, "RR": 3, "PBKS": 4, "RCB": 5, "DC": 7, "KKR": 8, "SRH": 242, "GT": 3508, "LSG": 3509}
IPL_COMPS = {1358: 2022, 1715: 2023, 2193: 2024, 2725: 2025, 3298: 2026}
ALIASES = {"mohammad shami": "mohammed shami", "vaibhav suryavanshi": "vaibhav sooryavanshi", "m siddharth": "manimaran siddharth",
           "yash raj punja": "yash punja", "lhuan dre pretorius": "lhuan dre pretorius", "lhuan pretorius": "lhuan dre pretorius"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", " ", s.replace("-", " "))
    return re.sub(r"\s+", " ", s).strip()


players = pd.read_csv(dp / "players.csv")
players["n"] = players.player_name.map(norm)
matches = pd.read_csv(dp / "matches.csv", usecols=["match_id", "comp_id", "match_date"], parse_dates=["match_date"])
p11 = pd.read_csv(dp / "playing_eleven.csv")
p11 = p11[p11.is_played.astype(str).str.lower() == "true"].merge(matches, on="match_id")
ipl11 = p11[p11.comp_id.isin(IPL_COMPS)].copy()
ipl11["season"] = ipl11.comp_id.map(IPL_COMPS)

# ---------- (1) roster mapping
ret = pd.read_csv(rc.INPUTS / "auctions" / "retained_squads_2027.csv")
MANUAL = {"kl rahul": 953, "auqib dar": 8141, "sai sudharshan": 23450, "ravisrinivasan sai kishore": 5577, "gurnoor singh brar": 27970,
          "digvesh singh": 58134, "tilak varma": 7897, "rasikh dar": 7327, "smaran ravichandran": 33067}  # pack names: Lokesh Rahul, Auqib Nabi, Sai Sudharsan, Sai Kishore, Gurnoor Brar, Digvesh Rathi, Namboori Tilak Varma, Rasikh Salam, Ravichandran Smaran
rows = []
for _, r in ret.iterrows():
    if norm(r["name"]) in MANUAL:
        mp = MANUAL[norm(r["name"])]
        played = bool(((ipl11.player_id == mp) & (ipl11.team_id == TEAM_ID[r.team])).any())
        rows.append({"team": r.team, "name": r["name"], "overseas": bool(r.overseas), "role": r.role, "pid": mp, "n_candidates": 1,
                     "how": f"manual alias; played IPL for {r.team}: {played}"})
        continue
    n = ALIASES.get(norm(r["name"]), norm(r["name"]))
    cands = players[players.n == n].player_id.tolist()
    how = "exact name"
    if len(cands) == 0:  # surname + first-initial among players who played IPL for that team 2024-26
        parts = n.split()
        team_p = ipl11[(ipl11.team_id == TEAM_ID[r.team]) & (ipl11.season >= 2024)].player_id.unique()
        tp = players[players.player_id.isin(team_p)]
        cands = tp[tp.n.str.split().str[-1].eq(parts[-1]) & tp.n.str[0].eq(parts[0][0])].player_id.tolist()
        how = "surname + initial, team history"
    if len(cands) > 1:
        hist = ipl11[ipl11.player_id.isin(cands)]
        own = hist[hist.team_id == TEAM_ID[r.team]].groupby("player_id").match_date.max()
        if len(own) >= 1:
            cands = [own.idxmax()]; how += " + played for team"
        elif len(hist):
            cands = [hist.groupby("player_id").match_date.max().idxmax()]; how += " + latest IPL"
    rows.append({"team": r.team, "name": r["name"], "overseas": bool(r.overseas), "role": r.role,
                 "pid": int(cands[0]) if len(cands) == 1 else np.nan, "n_candidates": len(cands), "how": how})
rost = pd.DataFrame(rows)
if "PBKS" in set(rost.team):  # Marco Jansen retirement (handoff: post-Jansen working figures)
    rost = rost[~((rost.team == "PBKS") & rost.name.str.contains("Jansen"))]
rost.to_csv(OUT / "team_rosters_pid.csv", index=False)
rr_map = set(rost[rost.team == "RR"].pid.dropna().astype(int))

# ---------- (2) team scores and skill capacities
scorer, st = rc.make_scorer()
U = st["U"]
for _, r in rost.dropna(subset=["pid"]).iterrows():
    scorer.os_map.setdefault(int(r.pid), bool(r.overseas))
ven = pd.read_csv(rc.INPUTS / "v4_reference" / "05_venues_fixture_and_skill_weights.csv").set_index("item")
home = {t: ven.loc[f"Home-ground mix: {t}"].to_numpy(float) for t in TEAM_ID}
home = {t: v / v.sum() for t, v in home.items()}
fw_team = {t: 0.5 * home[t] + 0.5 * np.mean([home[o] for o in TEAM_ID if o != t], axis=0) for t in TEAM_ID}
skills = st["params"][0]
topk = st["params"][5]


def capacities(ids, w):
    _, chosen = scorer.best_k_for_weights(ids, w)
    M = U.loc[chosen, skills].to_numpy(float)
    caps = []
    for j in range(9):
        v = np.sort(M[:, j])[::-1]
        k = min(len(v), len(topk[j]))
        caps.append(float(v[:k] @ topk[j][:k]))
    return np.array(caps), chosen


team_rows, cap_rows = [], []
fw_rr_orig = scorer.fw_arr.copy()
for t in TEAM_ID:
    ids = [int(p) for p in rost[(rost.team == t)].pid.dropna() if int(p) in U.index]
    scorer.fw_arr = fw_team[t]; scorer._cache.clear()
    sc_own = scorer.score_14games(ids)
    scorer.fw_arr = fw_rr_orig; scorer._cache.clear()
    sc_rrmix = scorer.score_14games(ids)
    cap = sum(fw_team[t][p] * capacities(ids, scorer.pitch_w[:, p])[0] for p in range(4))
    team_rows.append({"team": t, "roster": int((rost.team == t).sum()), "mapped_in_U": len(ids), "best12_score_own_mix": round(sc_own, 3),
                      "best12_score_rr_mix": round(sc_rrmix, 3), "fixture_mix": np.round(fw_team[t], 4).tolist()})
    cap_rows.append({"team": t, **{s: round(float(c), 3) for s, c in zip(skills, cap)}})
teams = pd.DataFrame(team_rows); caps = pd.DataFrame(cap_rows).set_index("team")
teams.to_csv(OUT / "team_best12_scores.csv", index=False); caps.to_csv(OUT / "team_skill_capacities.csv")
bench = pd.DataFrame({"skill": skills, "rr": caps.loc["RR"].values, "league_avg_10": caps.mean().round(3).values,
                      "league_best": caps.max().values, "best_team": caps.idxmax().values,
                      "rr_rank_of_10": caps.rank(ascending=False, method="min").loc["RR"].astype(int).values})
bench["rr_minus_avg"] = (bench.rr - bench.league_avg_10).round(3)
taus = st["params"][4]
bench["tau"] = np.round(taus, 3)
bench.to_csv(OUT / "rr_vs_all10.csv", index=False)

# ---------- (3) RR Best 12 by pitch
rr_ids = list(rc.RR_IDS)
b12 = []
for p, lab in enumerate(["C0 Flat pace roads", "C1 Pace-leaning balanced", "C2 Slow, gripping spin", "C3 High-scoring spin-heavy"]):
    s, chosen = scorer.best_k_for_weights(rr_ids, scorer.pitch_w[:, p])
    for pid in rr_ids:
        b12.append({"pitch": lab, "fixture_weight": round(float(fw_rr_orig[p]), 4), "pid": pid, "player": rc.RR_IDS[pid],
                    "overseas": pid in rc.RR_OS, "in_best12": pid in chosen, **{s_: round(float(U.loc[pid, s_]), 3) for s_ in skills}})
b12 = pd.DataFrame(b12); b12.to_csv(OUT / "rr_best12_by_pitch.csv", index=False)

# ---------- (4) RR phase-over usage, IPL 2024-26 (and all T20 from 2024 where IPL is thin)
bb = pd.read_csv(dp / "ball_by_ball (1).csv", usecols=["match_id", "innings", "overid", "bowler_id", "extras_type"])
bb = bb[bb.innings.isin([1, 2]) & bb.bowler_id.isin(rr_ids)].merge(matches, on="match_id")
bb = bb[bb.match_date >= "2024-01-01"]
bb["legal"] = ~bb.extras_type.fillna("none").isin(["wide", "Overstep", "other"])
bb["phase"] = pd.cut(bb.overid, [0, 6, 15, 20], labels=["PP", "MID", "DEATH"])
bb["ipl"] = bb.comp_id.isin(IPL_COMPS)
use = []
for pid in rr_ids:
    for scope, sub in [("IPL 2024-26", bb[(bb.bowler_id == pid) & bb.ipl]), ("All T20 2024-26", bb[bb.bowler_id == pid])]:
        n_m = sub.match_id.nunique()
        if n_m == 0:
            continue
        ov = sub[sub.legal].groupby("phase", observed=False).size() / 6.0
        use.append({"pid": pid, "player": rc.RR_IDS[pid], "scope": scope, "matches_bowled": n_m,
                    **{f"overs_per_match_{ph}": round(ov.get(ph, 0) / n_m, 2) for ph in ["PP", "MID", "DEATH"]},
                    "legal_balls": int(sub.legal.sum())})
use = pd.DataFrame(use); use.to_csv(OUT / "rr_phase_overs_usage.csv", index=False)
# demand vs supply on the main pitch (C3) Best 12, using IPL usage where >= 5 IPL matches else all-T20 usage, total capped at 4 overs
c3 = b12[(b12.pitch.str.startswith("C3")) & b12.in_best12].pid.tolist()
sup = {"PP": 0.0, "MID": 0.0, "DEATH": 0.0}; sup_rows = []
for pid in c3:
    u = use[(use.pid == pid) & (use.scope == "IPL 2024-26") & (use.matches_bowled >= 5)]
    if u.empty:
        u = use[(use.pid == pid) & (use.scope == "All T20 2024-26") & (use.matches_bowled >= 5)]
    if u.empty:
        continue
    v = u.iloc[0]; tot = v.overs_per_match_PP + v.overs_per_match_MID + v.overs_per_match_DEATH
    scale = min(1.0, 4.0 / tot) if tot > 0 else 0
    row = {"player": v.player, "scope": v.scope}
    for ph in sup:
        x = v[f"overs_per_match_{ph}"] * scale; sup[ph] += x; row[ph] = round(x, 2)
    sup_rows.append(row)
dem = {"PP": 6, "MID": 9, "DEATH": 5}
gap = pd.DataFrame([{"phase": ph, "demand_overs": dem[ph], "typical_supply_overs": round(sup[ph], 2), "gap_overs": round(dem[ph] - sup[ph], 2)} for ph in dem])
gap.loc[len(gap)] = {"phase": "Total", "demand_overs": 20, "typical_supply_overs": round(sum(sup.values()), 2), "gap_overs": round(20 - sum(sup.values()), 2)}
pd.DataFrame(sup_rows).to_csv(OUT / "rr_c3_bowler_supply.csv", index=False); gap.to_csv(OUT / "rr_phase_over_gap.csv", index=False)

# ---------- (5) batting order and hand
fb = pd.read_csv(rc.V5 / "s1_features" / "out" / "features_bat_clean.csv", usecols=["pid", "player_name", "batting_type", "median_bat_order", "median_entry_over", "balls_faced", "is_wk_pct"])
bo = fb[fb.pid.isin(rr_ids)].sort_values("median_bat_order"); bo.to_csv(OUT / "rr_batting_order.csv", index=False)

# ---------- validation
L = ["# S4 validation: squad audit and 10-team benchmark", "", "| Check | Result | Status |", "|---|---|---|"]
def ok(n, c, d, warn=False): L.append(f"| {n} | {d} | {'PASS' if c else ('WARN' if warn else 'FAIL')} |")
ok("RR roster maps to the 19 known pack ids", rr_map == set(rr_ids), f"{len(rr_map & set(rr_ids))} of 19 match")
unm = rost[rost.pid.isna()]
ok("All 10 rosters mapped", len(unm) == 0, f"{rost.pid.notna().sum()} of {len(rost)} mapped; unmapped: {', '.join(unm.team + ':' + unm.name) if len(unm) else 'none'}", warn=True)
ok("RR score reproduces the locked 67.053", abs(teams.set_index('team').loc['RR', 'best12_score_rr_mix'] - 67.053) < 0.001, f"{teams.set_index('team').loc['RR', 'best12_score_rr_mix']}")
ok("Fixture mixes sum to 1", all(abs(v.sum() - 1) < 1e-9 for v in fw_team.values()), "10 teams (home mixes renormalised from 4-dp table)")
man = rost[rost.how.str.startswith("manual")]
ok("Manual aliases played IPL for their team", man.how.str.endswith("True").all(), "; ".join(man.team + ":" + man.name + " -> " + man.how.str[-5:]) + " (Gurnoor Brar: unique name in pack, no GT appearance yet)", warn=True)
ok("RR fixture mix equals v4 RR weights", np.allclose(fw_team['RR'], fw_rr_orig, atol=1e-4), f"{np.round(fw_team['RR'], 4).tolist()}")
ok("Phase demand reconciles to 20 overs", gap.demand_overs.iloc[:3].sum() == 20, "6 + 9 + 5")
(OUT / "VALIDATION.md").write_text("\n".join(L) + "\n")
print("\n".join(L)); print(); print(teams.drop(columns="fixture_mix").to_string(index=False)); print(); print(bench.to_string(index=False)); print(); print(gap.to_string(index=False)); print(pd.DataFrame(sup_rows).to_string(index=False))
print(b12[b12.in_best12].groupby("pitch").player.apply(lambda s: ", ".join(s)).to_string())
print(bo.to_string(index=False))
