"""
Exhaustive C(24, 6) = 134,596 Portfolio Search for Rajasthan Royals (IPL 2027).
Evaluates all 119,392 OS-valid (<= 3 OS) and 100,435 budget-valid (<= ₹27.05 Cr)
6-player portfolios across 4 regimes:
  1. Price-Free (No Budget Cap)
  2. Within ₹27.05 Cr (All 24 Candidates)
  3. Within ₹27.05 Cr (Excluding Hasaranga — SRH Second-Price Rival Trap)
  4. Within ₹27.05 Cr (Excluding Pathirana — Plan B Contingency)
Saves top 10 exact 4-pitch Best-12 portfolios per regime to:
  rr_cp1_1/auction_dynamics/08_exhaustive_24c6_top_portfolios.csv
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # was the earlier workspace root; kept for reference only
CP1 = ROOT / "rr_cp1_1"
OUT = CP1 / "auction_dynamics"

sys.path.insert(0, str(CP1 / "scripts"))
import config
import rr_auction_dynamics_and_tree as dyn
import update_v2_jansen_inactivity as v21


def main() -> None:
    U, players, p_nat, p_is_os = dyn.load_full_skill_matrix()
    pitch_sw, team_fixture_mix, taus, _ = dyn.load_venue_weights()

    v4_pool = pd.read_csv(ROOT / "claude_v4/03_player_personas_pool.csv")
    v4_rr = pd.read_csv(ROOT / "claude_v4/04_rr_squad_matchups_best12.csv")

    for _, r in v4_pool.iterrows():
        pid = int(r["pack_player_id"])
        _, mult = v21.inactivity_multiplier(r.get("last_match"))
        if mult < 1.0 and pid in U.index:
            U.loc[pid, dyn.SKILLS] = U.loc[pid, dyn.SKILLS].astype(float) * mult

    name_to_pid = {}
    for _, r in players.iterrows():
        pid = int(r["player_id"])
        for col in ["player_name", "short_name"]:
            if col in players.columns and pd.notna(r[col]):
                name_to_pid[dyn.norm_name(r[col])] = pid
    for df_m, nm_c in [(v4_pool, "player"), (v4_rr, "player")]:
        for _, r in df_m.iterrows():
            name_to_pid[dyn.norm_name(r[nm_c])] = int(r["pack_player_id"])
    aliases = {"tejasvi singh": "tejasvi dahiya", "naveen-ul-haq": "naveen ul haq"}

    def pid_of(name: str) -> int:
        return name_to_pid.get(dyn.norm_name(name)) or name_to_pid[aliases[dyn.norm_name(name)]]

    ret27 = pd.read_csv(CP1 / "cp2_data/retained_squads_2027.csv")
    os_map = dict(p_is_os)
    rr_ret = []
    for _, r in ret27[ret27["team"] == "RR"].iterrows():
        pid = name_to_pid.get(dyn.norm_name(r["name"]))
        if pid is not None and pid in U.index:
            rr_ret.append(pid)
            os_map[pid] = bool(r["overseas"])
    os_map.update({int(r["pack_player_id"]): bool(r["overseas"]) for _, r in v4_pool.iterrows()})

    realistic_prices = {
        "Matheesha Pathirana": 16.00, "Avesh Khan": 7.50, "Wanindu Hasaranga": 6.00,
        "Trent Boult": 3.60, "Fazalhaq Farooqi": 4.00, "Joshua Little": 1.80,
        "Akash Deep": 2.40, "Nitish Rana": 4.60, "Tejasvi Dahiya": 3.00,
        "Nehal Wadhera": 4.00, "Vignesh Puthur": 0.75, "Esakkimuthu A": 0.50,
        "Sakibul Gani": 0.50, "Deepak Chahar": 5.50, "Devon Conway": 3.60,
        "Shahrukh Khan": 4.00, "Michael Bracewell": 1.50, "Jagadeesha Suchith": 0.50,
        "Deepraj Gaonkar": 0.40, "Abishek Porel": 3.00, "Kusal Mendis": 1.50,
        "Ben Sears": 2.60, "Harvik Desai": 0.50, "Mayank Gusain": 0.40,
    }
    names_24 = list(realistic_prices.keys())
    pids_24 = [pid_of(nm) for nm in names_24]
    costs_24 = np.array([realistic_prices[nm] for nm in names_24], dtype=np.float64)
    os_24 = np.array([1 if os_map.get(p, False) else 0 for p in pids_24], dtype=np.int8)
    mat_24 = U.loc[pids_24, dyn.SKILLS].to_numpy(dtype=np.float64)
    mat_ret = U.loc[rr_ret, dyn.SKILLS].to_numpy(dtype=np.float64)

    rr_mix = team_fixture_mix["RR"]
    sw_avg = np.array([sum(rr_mix[p] * pitch_sw[p][s] for p in dyn.PITCHES) for s in dyn.SKILLS], dtype=np.float64)
    tau_arr = np.array([taus[s] for s in dyn.SKILLS], dtype=np.float64)
    topk_list = [np.asarray(config.TOPK_CAPS[s], dtype=np.float64) for s in dyn.SKILLS]

    all_combs = np.array(list(itertools.combinations(range(24), 6)), dtype=np.int16)
    os_sums = os_24[all_combs].sum(axis=1)
    cost_sums = costs_24[all_combs].sum(axis=1)
    mask_os = os_sums <= 3

    valid_combs = all_combs[mask_os]
    valid_costs = cost_sums[mask_os]
    valid_os = os_sums[mask_os]

    ret_sorted = [np.sort(mat_ret[:, j])[::-1][:len(topk_list[j])] for j in range(9)]
    ws_scores = np.zeros(len(valid_combs), dtype=np.float64)
    for start in range(0, len(valid_combs), 10000):
        end = min(len(valid_combs), start + 10000)
        ch = valid_combs[start:end]
        m = end - start
        sc = np.zeros(m, dtype=np.float64)
        for j in range(9):
            w = topk_list[j]
            k = len(w)
            merged = np.concatenate([np.broadcast_to(ret_sorted[j], (m, k)), mat_24[ch, j]], axis=1)
            part = np.sort(np.partition(merged, merged.shape[1] - k, axis=1)[:, -k:], axis=1)[:, ::-1]
            sc += 100.0 * sw_avg[j] * (1.0 - np.exp(-(part @ w) / tau_arr[j]))
        ws_scores[start:end] = sc

    idx_path = names_24.index("Matheesha Pathirana")
    idx_has = names_24.index("Wanindu Hasaranga")
    has_path = np.any(valid_combs == idx_path, axis=1)
    has_has = np.any(valid_combs == idx_has, axis=1)
    in_bud = valid_costs <= 27.05 + 1e-9
    base_b12, _, _ = dyn.score_roster_best12_venue(rr_ret, os_map, U, taus, pitch_sw, rr_mix)

    regimes = [
        ("Price-Free (No Budget Cap)", np.ones(len(valid_combs), dtype=bool)),
        ("Within ₹27.05 Cr (All 24)", in_bud),
        ("Within ₹27.05 Cr (No Hasaranga / SRH Trap)", in_bud & (~has_has)),
        ("Within ₹27.05 Cr (No Pathirana / Plan B)", in_bud & (~has_path)),
    ]

    out_rows = []
    for rname, mask in regimes:
        sub_idx = np.flatnonzero(mask)
        order = sub_idx[np.argsort(-ws_scores[sub_idx])[:40]]
        exact = []
        for i in order:
            comb = valid_combs[i]
            pids = [pids_24[c] for c in comb]
            b12, _, _ = dyn.score_roster_best12_venue(rr_ret + pids, os_map, U, taus, pitch_sw, rr_mix)
            exact.append((b12, ws_scores[i], valid_costs[i], int(valid_os[i]), [names_24[c] for c in comb]))
        exact.sort(key=lambda x: (-round(x[0], 4), -round(x[1], 4), x[2]))
        for rk, (b12, ws, cost, osc, nms) in enumerate(exact[:10], 1):
            out_rows.append({
                "regime": rname,
                "valid_combos_searched": int(len(sub_idx)),
                "rank": rk,
                "best12_score": round(b12, 2),
                "gain_vs_67_04": round(b12 - base_b12, 2),
                "whole_squad_score": round(ws, 2),
                "est_spend_cr": round(cost, 2),
                "os_bought": osc,
                "six_players": " | ".join(nms),
            })

    pd.DataFrame(out_rows).to_csv(OUT / "08_exhaustive_24c6_top_portfolios.csv", index=False)
    print(f"Saved 08_exhaustive_24c6_top_portfolios.csv ({len(out_rows)} rows).")


if __name__ == "__main__":
    main()
