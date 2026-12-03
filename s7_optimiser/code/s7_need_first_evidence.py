"""S7n: evidence tables for the need-first Plan A (03.12.2026).
1. Each pick's share of the plan's Best-12 gain (leave-one-out, mean of v5 and v4.2 skills) and squad role.
2. The Tejasvi / Bedi / Porel comparison: the user's features, ranks, V3, market, price, pitch.
3. The swap variants inside the Pathirana plan."""
import json, sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np, pandas as pd
import rr_common as rc
from fastscore import load_fast
O = rc.V5 / "s7_optimiser" / "out"
X1 = pd.read_csv(O / "X1_main_three_lens_pool.csv").set_index("pid"); X4 = pd.read_csv(O / "X4_main_three_lens_pool.csv").set_index("pid")
b1 = json.load(open(O / "FINAL3_final_summary.json"))["best_value"]; b4 = json.load(open(O / "FINAL6_final_summary.json"))["best_value"]
eo = dict(zip(X4.index, X4.overseas.astype(bool)))
f5, _ = load_fast(rc.V5 / "s3_skills" / "out" / "engine_state_v5.pkl", extra_os=eo); f4, _ = load_fast(rc.INPUTS / "engine" / "engine_state.pkl", extra_os=eo)
R = list(rc.RR_IDS); e5 = f5.expected(R)[0]; e4 = f4.expected(R)[0]
g = lambda S: ((f5.expected(R + list(S))[0] - e5) + (f4.expected(R + list(S))[0] - e4)) / 2
rows = []
for tag in ["FINAL8", "FINAL7", "FINAL7B"]:
    P = pd.read_csv(O / f"{tag}_final_plan.csv"); S = P.pid.astype(int).tolist(); G = g(S)
    for p in S:
        sh = G - g([q for q in S if q != p])
        rows.append({"plan": tag, "pid": p, "player": X4.loc[p, "list_name"], "adds_to_best12": round(sh, 3), "alone": round(g([p]), 3),
                     "squad_role": "starter (moves RR's best 12)" if sh >= 0.05 else "cover (bench depth)"})
pd.DataFrame(rows).to_csv(O / "pick_best12_shares.csv", index=False)
ids = {58135: "Tejasvi Dahiya", 49670: "Vansh Bedi", 19714: "Abishek Porel"}
B = pd.read_csv(rc.INPUTS / "feature_vectors" / "batters_vectors.csv").set_index("player_id")
chk = pd.read_csv(rc.V5 / "s9_outputs" / "out" / "feature_sheet_batters_check.csv").set_index("player_id")
pr = pd.read_csv(rc.V5 / "s5_prices" / "out" / "price_2027.csv").drop_duplicates("pid").set_index("pid")
pf = pd.read_csv(rc.V5 / "s4_squad_audit" / "out" / "pitch_flags.csv").set_index("pid")
a26 = pd.read_csv(rc.INPUTS / "auctions" / "auction_players_2026.csv")
v3o = pd.read_csv(rc.V5 / "inputs/checkpoint1/leaderboards/v3_leaderboard_overall.csv").set_index("player_id")
v3s = pd.read_csv(rc.V5 / "inputs/checkpoint1/leaderboards/v3_leaderboard_scouting.csv").set_index("player_id")
def v3txt(p):
    if p in v3o.index: return f"Proven {int(v3o.loc[p, 'rank'])} of {len(v3o)} ({v3o.loc[p, 'value_per_match']:+.2f})"
    if p in v3s.index: return f"Scouting {int(v3s.loc[p, 'rank'])} of {len(v3s):,} ({v3s.loc[p, 'value_per_match']:+.2f})"
    return "not ranked"
def a26txt(n):
    m = a26[a26.name.str.contains(n, case=False, na=False)]
    if m.empty: return "not in the 2026 auction"
    r = m.iloc[0]; return f"sold to {r.team} for ₹{r.price_cr:.2f} crore" if str(r.status) == "sold" else "unsold"
E = []
for p, n in ids.items():
    E.append({"Player": n, "Role (S2)": chk.loc[p, "s2_role_name"], "Balls faced": int(B.loc[p, "balls_faced"]), "IPL/T20I balls": int(B.loc[p, "top_tier_balls"]),
              "Cautious RAR per match": round(B.loc[p, "cautious_rar_per_match"], 2), "Rank among qualified pool batters": int(chk.loc[p, "chk_rank_pool"]),
              "RAE per 100 balls vs pace": round(B.loc[p, "rae_vs_pace"], 1), "RAE per 100 balls vs spin": round(B.loc[p, "rae_vs_spin"], 1),
              "Keeps wicket (share of innings)": round(B.loc[p, "is_wk_pct"], 3), "Clean contact": round(B.loc[p, "clean_contact_pct"], 3),
              "Form trend 2025-26": round(B.loc[p, "form_trend_25_26"], 1), "Strike rate": round(B.loc[p, "raw_sr"], 1),
              "V3 (Checkpoint 1)": v3txt(p), "Adds to RR's best 12 alone": round(g([p]), 3), "2026 auction": a26txt(n.split()[0] if n != "Abishek Porel" else "Abishek Porel"),
              "Expected price (₹ crore)": float(pr.loc[p, "expected_price"]), "Pitch flag": pf.loc[p, "pitch_flag"]})
pd.DataFrame(E).to_csv(O / "tejasvi_bedi_porel_evidence.csv", index=False)
PATH, POR, WAD, BED, LIT, UNA, TEJ, EAS = 8661, 19714, 7059, 49670, 4807, 1071, 58135, 31695
V = {"Pathirana plan with Porel and Bedi": [PATH, POR, WAD, BED, LIT, UNA], "Tejasvi for Porel (Plan A)": [PATH, TEJ, WAD, BED, LIT, UNA],
     "Tejasvi for Bedi": [PATH, POR, WAD, TEJ, LIT, UNA], "Tejasvi for Bedi, Easwaran for Unadkat": [PATH, POR, WAD, TEJ, LIT, EAS],
     "Tejasvi for Unadkat": [PATH, POR, WAD, BED, LIT, TEJ]}
vr = []
for k, S in V.items():
    c = float(X4.loc[S, "price"].sum()); nb = int(X4.loc[S, "batter"].sum()); gb = int(X4.loc[S, "gap_bowler"].sum())
    ok = c <= rc.PURSE_CR + 1e-9 and nb <= 3 and gb >= 2
    why = [] if ok else (["over the purse"] if c > rc.PURSE_CR + 1e-9 else []) + (["4 batters (limit 3)"] if nb > 3 else []) + (["fewer than 2 pace options"] if gb < 2 else [])
    vr.append({"Variant": k, "Expected cost (₹ crore)": round(c, 2), "Feasible": "Yes" if ok else "No: " + ", ".join(why), "Best-12 gain": round(g(S), 3),
               "Value share, batting + bowling": round(X1.loc[S, "value_above_floor"].sum() / b1, 3), "Value share, main job": round(X4.loc[S, "value_above_floor"].sum() / b4, 3)})
pd.DataFrame(vr).to_csv(O / "pathirana_plan_variants.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(E).T.to_string()); print(pd.DataFrame(vr).to_string(index=False))
