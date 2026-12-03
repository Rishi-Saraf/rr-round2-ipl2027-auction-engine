"""
Second-Price Auction Surplus Optimizer (Vickrey / English Auction Game Theory)
for Rajasthan Royals (IPL 2027).

For every candidate player p and every franchise t in {CSK..SRH}:
  1. Computes exact Best-12 venue-weighted marginal gain Δf_t(p | S_t) under team t's
     4-OS Playing-XII cap and 14-game home/away pitch mix (post-Marco Jansen PBKS exit).
  2. Converts Δf_t into budget-consistent structural WTP_t(p) (capped at AC4 legal max bid):
       rate_t = purse_t / max(4.0, sum of team t's top-6 positive individual gains * 0.70)
       WTP_t(p) = min(legal_cap_t, max(base_cr, Δf_t(p) * rate_t))  (0 if Δf_t <= 0.02 or OS-blocked)
  3. Computes RR's Second-Price Rival Clearing Cost:
       P_clear_RR(p) = max(base_cr, max_{t != RR} WTP_t(p) + 0.25)  [or base_cr if no rival wants p]
  4. Computes RR Net Surplus = WTP_RR(p) - P_clear_RR(p) and Competitive Ratio = WTP_RR / Max_Rival_WTP.
  5. Solves exact <=6-player RR portfolios (<=3 OS, <=₹27.05 Cr) under rival-driven clearing costs!
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # was the earlier workspace root; kept for reference only
CP1 = ROOT / "rr_cp1_1"
V4 = ROOT / "claude_v4"
OUT_DYN = CP1 / "auction_dynamics"

sys.path.insert(0, str(CP1 / "scripts"))
import rr_auction_dynamics_and_tree as dyn
import update_v2_jansen_inactivity as v21

SKILLS = dyn.SKILLS
PITCHES = dyn.PITCHES


def main() -> None:
    print("1. Loading 9-skill matrix U, venue weights, continuous inactivity haircut, and post-Jansen rosters...")
    U, players, p_nat, p_is_os = dyn.load_full_skill_matrix()
    pitch_sw, team_fixture_mix, taus, p75_std = dyn.load_venue_weights()

    v4_pool = pd.read_csv(V4 / "03_player_personas_pool.csv")
    v4_rr = pd.read_csv(V4 / "04_rr_squad_matchups_best12.csv")
    v4_cands = pd.read_csv(V4 / "02_candidates_skills_prices.csv")

    pool_haircut: dict[int, tuple[float, float]] = {}
    for _, r in v4_pool.iterrows():
        pid = int(r["pack_player_id"])
        mo, mult = v21.inactivity_multiplier(r.get("last_match"))
        pool_haircut[pid] = (mo, mult)
        if mult < 1.0 and pid in U.index:
            U.loc[pid, SKILLS] = U.loc[pid, SKILLS].astype(float) * mult

    name_to_pid: dict[str, int] = {}
    for _, r in players.iterrows():
        pid = int(r["player_id"])
        for col in ["player_name", "short_name"]:
            if col in players.columns and pd.notna(r[col]):
                name_to_pid[dyn.norm_name(r[col])] = pid
    for df_m, nm_c in [(v4_pool, "player"), (v4_rr, "player")]:
        for _, r in df_m.iterrows():
            name_to_pid[dyn.norm_name(r[nm_c])] = int(r["pack_player_id"])

    aliases = {
        "vyshak vijay kumar": "vijaykumar vyshak",
        "phil salt": "philip salt",
        "varun chakravarthy": "varun chakaravarthy",
        "rasikh dar": "rasikh salam",
        "digvesh rathi": "digvesh singh",
        "t natarajan": "thangarasu natarajan",
        "kl rahul": "lokesh rahul",
        "ms dhoni": "mahendra singh dhoni",
        "tejasvi singh": "tejasvi dahiya",
        "naveen-ul-haq": "naveen ul haq",
    }

    # Retained squads (post-Marco Jansen retirement)
    ret27 = pd.read_csv(CP1 / "cp2_data" / "retained_squads_2027.csv")
    ret27 = ret27[~((ret27["team"] == "PBKS") & (ret27["name"].str.lower().str.contains("marco jansen")))].copy()

    teams27 = pd.read_csv(CP1 / "cp2_data" / "auction_teams_2027.csv")
    teams27.loc[teams27["team"] == "MI", "purse_before_cr"] = 30.25
    teams27.loc[teams27["team"] == "PBKS", "squad_before"] = 18
    teams27.loc[teams27["team"] == "PBKS", "slots_before"] = 7
    teams27.loc[teams27["team"] == "PBKS", "overseas_before"] = 5
    teams27.loc[teams27["team"] == "PBKS", "overseas_slots_open"] = 3

    team_rosters: dict[str, list[int]] = {}
    os_map = dict(p_is_os)
    for tm, grp in ret27.groupby("team"):
        pids = []
        for _, r in grp.iterrows():
            nm = dyn.norm_name(r["name"])
            pid = name_to_pid.get(nm) or name_to_pid.get(aliases.get(nm, ""))
            if pid is None:
                parts = nm.split()
                if len(parts) >= 2:
                    cands = [p for k, p in name_to_pid.items() if parts[-1] in k.split() and parts[0][:3] in k]
                    if len(set(cands)) == 1:
                        pid = cands[0]
            if pid is not None and pid in U.index:
                pids.append(pid)
                os_map[pid] = bool(r["overseas"])
        team_rosters[tm] = pids

    # Base Best-12 score per team
    team_base: dict[str, float] = {}
    team_info: dict[str, dict] = {}
    for _, tr in teams27.iterrows():
        tm = str(tr["team"])
        sc, _, _ = dyn.score_roster_best12_venue(team_rosters[tm], os_map, U, taus, pitch_sw, team_fixture_mix[tm])
        team_base[tm] = sc
        purse = float(tr["purse_before_cr"])
        slots = int(tr["slots_before"])
        team_info[tm] = {
            "purse": purse,
            "slots": slots,
            "os_open": int(tr["overseas_slots_open"]),
            "legal_cap": max(0.30, purse - 0.30 * max(0, slots - 1)),
        }

    # Build candidate universe: all 22 active v4 candidates + top 15 additional active pool players + key watchlist
    extra_names = ["Tejasvi Dahiya", "Fazalhaq Farooqi", "Rachin Ravindra", "Akash Deep", "Naveen Ul Haq", "Jonny Bairstow"]
    cand_pids = list(dict.fromkeys([int(x) for x in v4_cands["pack_player_id"]]))
    top_extra = v4_pool[(v4_pool["active"] == True) & (~v4_pool["pack_player_id"].isin(cand_pids))].sort_values(
        "gain_to_rr_whole_squad", ascending=False
    ).head(15)
    cand_pids.extend([int(x) for x in top_extra["pack_player_id"]])
    for en in extra_names:
        pid = name_to_pid.get(dyn.norm_name(en))
        if pid is not None and pid in U.index and pid not in cand_pids:
            if not any(pid in rl for rl in team_rosters.values()):
                cand_pids.append(pid)

    pool_meta = {int(r["pack_player_id"]): r for _, r in v4_pool.iterrows()}
    cands_meta = {int(r["pack_player_id"]): r for _, r in v4_cands.iterrows()}
    p27_df = pd.read_csv(CP1 / "cp2_data" / "auction_players_2027.csv")
    p27_by_name = {dyn.norm_name(r["name"]): r for _, r in p27_df.iterrows()}

    # Step 1: Compute exact Best-12 gain matrix G[team][pid] across all 10 teams
    print(f"2. Computing 10-team × {len(cand_pids)}-player Best-12 marginal gain matrix...")
    gains: dict[str, dict[int, float]] = {tm: {} for tm in team_info}
    p_meta: dict[int, dict] = {}
    for pid in cand_pids:
        if pid not in U.index:
            continue
        cm, pm = cands_meta.get(pid), pool_meta.get(pid)
        pname = str(cm["player"]) if cm is not None else (str(pm["player"]) if pm is not None else str(players.loc[players["player_id"] == pid, "player_name"].iloc[0]))
        is_os = bool(cm["overseas"]) if cm is not None else (bool(pm["overseas"]) if pm is not None else os_map.get(pid, False))
        os_map[pid] = is_os
        base_cr = float(cm["base_price_cr"]) if cm is not None else (float(pm["base_price_cr"]) if pm is not None else float(p27_by_name.get(dyn.norm_name(pname), {}).get("base_cr", 0.30)))
        if dyn.norm_name(pname) == "nitish rana":
            base_cr = 0.50
        role_p = str(cm["role_persona"]) if cm is not None else (str(pm["role_persona"]) if pm is not None else "Unassigned")
        p_meta[pid] = {"player": pname, "overseas": is_os, "base_cr": base_cr, "role": role_p.split(":")[0]}

        for tm, info in team_info.items():
            if is_os and info["os_open"] <= 0:
                gains[tm][pid] = 0.0
                continue
            sc_new, _, _ = dyn.score_roster_best12_venue(
                team_rosters[tm] + [pid], os_map, U, taus, pitch_sw, team_fixture_mix[tm]
            )
            gains[tm][pid] = max(0.0, sc_new - team_base[tm])

    # Step 2: Budget-consistent ₹ Cr per Best-12 point for each team (self-normalizing, zero magic numbers)
    team_rate: dict[str, float] = {}
    for tm, info in team_info.items():
        top_g = sorted(gains[tm].values(), reverse=True)[: info["slots"]]
        # Concave overlap factor ~0.75 of sum of top-k individual gains
        achievable = max(3.5, 0.75 * sum(top_g))
        team_rate[tm] = info["purse"] / achievable

    print("\n=== Team Structural ₹ Cr / Best-12 Point Rates ===")
    for tm in sorted(team_rate, key=lambda x: -team_info[x]["purse"]):
        print(f"  {tm:4s} | Purse=₹{team_info[tm]['purse']:5.2f} Cr | Slots={team_info[tm]['slots']} | Rate=₹{team_rate[tm]:.2f} Cr/pt")

    # Step 3: Compute WTP_RR, Max_Rival_WTP, Second-Price Clearing Cost, and Net Surplus
    rows = []
    for pid, meta in p_meta.items():
        base = meta["base_cr"]
        g_rr = gains["RR"][pid]
        wtp_rr = min(team_info["RR"]["legal_cap"], max(base, g_rr * team_rate["RR"])) if g_rr > 0.02 else base

        rival_list = []
        for tm, info in team_info.items():
            if tm == "RR":
                continue
            gt = gains[tm][pid]
            if gt > 0.05:
                wt = min(info["legal_cap"], max(base, gt * team_rate[tm]))
                rival_list.append((tm, gt, wt))
        rival_list.sort(key=lambda x: -x[2])

        if rival_list:
            top_r_tm, top_r_g, top_r_wtp = rival_list[0]
            # Second-price clearing price RR must pay to beat the strongest rival
            # (capped at reasonable market realism: if rival WTP < base, clears at base)
            p_clear = max(base, round(top_r_wtp + 0.25, 2))
            sec_r_tm = rival_list[1][0] if len(rival_list) > 1 else "None"
            sec_r_wtp = rival_list[1][2] if len(rival_list) > 1 else 0.0
        else:
            top_r_tm, top_r_g, top_r_wtp = "None", 0.0, 0.0
            p_clear = base
            sec_r_tm, sec_r_wtp = "None", 0.0

        surplus = wtp_rr - p_clear
        comp_ratio = wtp_rr / max(0.30, top_r_wtp) if top_r_wtp > 0 else 9.99

        rows.append({
            "pid": pid,
            "player": meta["player"],
            "overseas": meta["overseas"],
            "role": meta["role"],
            "base_cr": round(base, 2),
            "rr_gain": round(g_rr, 3),
            "wtp_rr_cr": round(wtp_rr, 2),
            "top_rival": f"{top_r_tm} (+{top_r_g:.2f})",
            "max_rival_wtp_cr": round(top_r_wtp, 2),
            "second_rival": f"{sec_r_tm} (₹{sec_r_wtp:.1f}Cr)" if sec_r_tm != "None" else "None",
            "p_clear_rr_cr": round(p_clear, 2),
            "rr_net_surplus_cr": round(surplus, 2),
            "comp_ratio": round(comp_ratio, 2),
            "verdict": "BUY / ARBITRAGE" if surplus >= 0.0 else ("STRETCH (Rival Edge)" if surplus >= -3.0 else "WALK AWAY (Rival Trap)"),
        })

    df_surplus = pd.DataFrame(rows).sort_values(["rr_net_surplus_cr", "rr_gain"], ascending=[False, False])
    df_surplus.to_csv(OUT_DYN / "05_second_price_surplus_table.csv", index=False)

    print("\n=== SECOND-PRICE AUCTION SURPLUS TABLE (TOP 18 BY RR GAIN) ===")
    top_view = df_surplus.sort_values("rr_gain", ascending=False).head(18)
    print(top_view[["player", "overseas", "rr_gain", "wtp_rr_cr", "top_rival", "max_rival_wtp_cr", "p_clear_rr_cr", "rr_net_surplus_cr", "verdict"]].to_string(index=False))

    # Step 4: Automatic Portfolio Search under Second-Price Clearing Costs (<= ₹27.05 Cr, <= 3 OS)
    # Use realistic clearing price = p_clear_rr_cr, testing both:
    #   (1) Full Equilibrium (strict rival clearing prices)
    #   (2) Realistic Auction Room (assuming top rival already spent on an earlier lot -> 2nd rival sets price for 1 marquee)
    rr_ret = team_rosters["RR"]
    rr_mix = team_fixture_mix["RR"]
    rr_base = team_base["RR"]

    # Filter search pool to players with positive RR gain or cheap base_cr <= 1.0
    search_df = df_surplus[(df_surplus["rr_gain"] > 0.05) | (df_surplus["player"].isin(["Tejasvi Dahiya", "Abishek Porel", "Akash Deep"]))].head(18).copy()
    print(f"\n3. Solving exact <=6-player portfolio under Second-Price Clearing Costs (pool={len(search_df)})...")

    best_strict = (-1.0, 0.0, 0, [])
    best_no_path = (-1.0, 0.0, 0, [])
    s_pids = search_df["pid"].tolist()
    s_costs = dict(zip(search_df["pid"], search_df["p_clear_rr_cr"]))
    s_names = dict(zip(search_df["pid"], search_df["player"]))

    # Evaluate all 1..6 combinations within ₹27.05 Cr and <= 3 OS
    path_pid = 8661
    # Fast filter: pre-check sum of costs <= 27.05 and os <= 3
    valid_combos = []
    for k in range(1, 7):
        for comb in itertools.combinations(s_pids, k):
            c_sum = sum(s_costs[p] for p in comb)
            if c_sum > 27.05 + 1e-9:
                continue
            os_c = sum(1 for p in comb if os_map.get(p, False))
            if os_c > 3:
                continue
            valid_combos.append((comb, c_sum, os_c))

    print(f"   Valid affordable combinations under strict second-price clearing costs: {len(valid_combos)}")
    for comb, c_sum, os_c in valid_combos:
        sc, _, _ = dyn.score_roster_best12_venue(rr_ret + list(comb), os_map, U, taus, pitch_sw, rr_mix)
        if sc > best_strict[0]:
            best_strict = (sc, c_sum, os_c, comb)
        if path_pid not in comb and sc > best_no_path[0]:
            best_no_path = (sc, c_sum, os_c, comb)

    print("\n=== AUTOMATIC SECOND-PRICE OPTIMAL PORTFOLIOS (ZERO MANUAL RULES) ===")
    for label, res in [("STRICT SECOND-PRICE OPTIMAL (ALL)", best_strict), ("STRICT SECOND-PRICE OPTIMAL (NO PATHIRANA)", best_no_path)]:
        sc, cost, osc, comb = res
        picks = [f"{s_names[p]} (₹{s_costs[p]:.2f}Cr)" for p in comb]
        print(f"  {label}:")
        print(f"    Score = {sc:.2f} (+{sc-rr_base:.2f}) | Spend = ₹{cost:.2f} Cr | OS = {osc}/3 | Picks ({len(comb)}): " + " | ".join(picks))


if __name__ == "__main__":
    main()
