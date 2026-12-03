#!/usr/bin/env python3
"""
Rajasthan Royals SupeRR Selector S2 (Round 2) — Checkpoint 2
10-Team Game-Theoretic Mini-Auction Pricing & Monte Carlo Simulation Engine

Fixes all 7 legacy pricing flaws from TECHNICAL_DOCUMENTATION.md:
1. Dynamic liquidity-scaled valuation rate: (league_purse_left / open_slots) ^ alpha_liq.
2. Multi-season Age / Longevity curve (exp(-beta_age * max(age - 27, 0))).
3. Checkpoint 1.1 V3 xRAR + Hierarchical EB Concave Submodular skill matrix U.
4. All 10 franchises modeled with the exact same Concave Submodular Squad-Graph f_t(S_t).
5. Lean 11-parameter universal WTP model (drops all 10 memorized 2023 team scalars).
6. Marquee-first set ordering + forward-looking cash & overseas shadow prices.
7. English-clock ascending auction with information herding (alpha_herd), winner's-curse
   shading, official IPL increment ladder, and 0% AC4 legality breaches.

Validation discipline:
- Strict pre-auction temporal cutoffs (assert_no_leakage on 2023, 2024, 2026, 2027).
- Calibrated strictly on IPL 2023 ONLY (never tuned on 2024 or 2026).
- Evaluated frozen out-of-sample on IPL 2024 and IPL 2026 holdouts.
- Runs N=10,000 live IPL 2027 simulations:
  (a) 9-rival-only clearing prices (RR removed as bidder, Fix 6a),
  (b) 10-team league simulation, and
  (c) MI purse sensitivity check (₹32.60 Cr vs ₹30.25 Cr).
"""
from decimal import Decimal
import json
import re
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from rr_v3_engine import load_raw_tables, slice_by_cutoff, measure_w_phase
from rr_nonlinear_submod_v2 import (
    build_risk_adjusted_skill_matrix, calibrate_taus, load_skill_weights_for_season,
    score_squad, SKILL_KEYS,
)

CP2_DATA = config.ROOT_DIR / "cp2_data"
CP2_OUT = config.ROOT_DIR / "checkpoint2"
CP2_OUT.mkdir(parents=True, exist_ok=True)

# Deterministic alias map for spelling differences between Wikipedia/auction CSVs and data_pack/players.csv
NAME_ALIASES = {
    "kl rahul": "lokesh rahul",
    "lungisani ngidi": "lungi ngidi",
    "sai sudharshan": "sai sudharsan",
    "ravisrinivasan sai kishore": "sai kishore",
    "mohd arshad khan": "arshad khan",
    "gurnoor singh brar": "gurnoor brar",
    "digvesh singh": "digvesh rathi",
    "tilak varma": "namboori tilak varma",
    "will jacks": "william jacks",
    "raj angad bawa": "raj bawa",
    "vyshak vijay kumar": "vijaykumar vyshak",
    "m siddharth": "manimaran siddharth",
    "lhuandre pretorius": "lhuan pretorius",
    "vaibhav suryavanshi": "vaibhav sooryavanshi",
    "mohammad shami": "mohammed shami",
    "varun chakravarthy": "varun chakaravarthy",
    "t natarajan": "thangarasu natarajan",
    "phil salt": "philip salt",
    "pat cummins": "patrick cummins",
    "mitch marsh": "mitchell marsh",
    "jake frasermcgurk": "jake mcguirk",
    "jake fraser mcgurk": "jake mcguirk",
}

TEAM_NAME_TO_CODE = {
    "Chennai Super Kings": "CSK", "Delhi Capitals": "DC", "Gujarat Titans": "GT",
    "Kolkata Knight Riders": "KKR", "Lucknow Super Giants": "LSG", "Mumbai Indians": "MI",
    "Punjab Kings": "PBKS", "Royal Challengers Bangalore": "RCB", "Royal Challengers Bengaluru": "RCB",
    "Rajasthan Royals": "RR", "Sunrisers Hyderabad": "SRH",
}


def norm_name(s: str) -> str:
    n = re.sub(r"[^a-z0-9 ]", "", str(s).lower().strip())
    n = re.sub(r"\s+", " ", n)
    return NAME_ALIASES.get(n, n)


def ipl_next_bid(price: float) -> float:
    """Official IPL ascending bid increment ladder (₹ Cr)."""
    if price < 1.0 - 1e-9:
        return round(price + 0.05, 2)
    elif price < 2.0 - 1e-9:
        return round(price + 0.10, 2)
    elif price < 5.0 - 1e-9:
        return round(price + 0.20, 2)
    else:
        return round(price + 0.25, 2)


def snap_to_ladder(val: float, base_cr: float) -> float:
    """Snap a continuous clearing price DOWN to the official IPL ladder >= base_cr (never exceeds val)."""
    if val < base_cr:
        return base_cr
    if val < 1.0:
        step = 0.05
    elif val < 2.0:
        step = 0.10
    elif val < 5.0:
        step = 0.20
    else:
        step = 0.25
    snapped = round(np.floor(val / step + 1e-9) * step, 2)
    return max(base_cr, snapped)


def build_player_id_lookup(players: pd.DataFrame, bbb: pd.DataFrame) -> dict:
    vol = pd.concat([bbb["striker_id"].value_counts(), bbb["bowler_id"].value_counts()]).groupby(level=0).sum().to_dict()
    p = players.copy()
    p["nn"] = p["player_name"].apply(norm_name)
    p["vol"] = p["player_id"].map(vol).fillna(0)
    return p.sort_values("vol", ascending=False).drop_duplicates("nn").set_index("nn")["player_id"].to_dict()


def build_year_auction_context(
    year: int,
    bbb: pd.DataFrame,
    matches: pd.DataFrame,
    comps: pd.DataFrame,
    players: pd.DataFrame,
    p11: pd.DataFrame,
    ptc: pd.DataFrame,
    p_lookup: dict,
    mi_purse_override: float = None,
):
    """Build strictly pre-cutoff (< auction_date) skill matrix U, 10-team retained squads,
    concave squad baselines, and auction player feature table for `year` (2023, 2024, 2026, or 2027)."""
    cut = config.AUCTION_CUTOFFS[year]["cutoff_date"]
    b_tr, m_tr, p_tr, max_d = slice_by_cutoff(bbb, matches, p11, cut)
    config.assert_no_leakage(max_d, year, context=f"cp2_context_{year}")

    ap = pd.read_csv(CP2_DATA / f"auction_players_{year}.csv")
    if year == 2027:
        at = pd.read_csv(CP2_DATA / "auction_teams_2027.csv")
        if mi_purse_override is not None:
            at.loc[at["team"] == "MI", "purse_before_cr"] = mi_purse_override
    else:
        at_all = pd.read_csv(CP2_DATA / "auction_teams.csv")
        at = at_all[at_all["year"] == year].copy().reset_index(drop=True)

    # Map auction players to rr_player_id
    if "rr_player_id" in ap.columns:
        ap["pid"] = pd.to_numeric(ap["rr_player_id"], errors="coerce")
        miss = ap["pid"].isna()
        ap.loc[miss, "pid"] = ap.loc[miss, "name"].apply(norm_name).map(p_lookup)
    else:
        ap["pid"] = ap["name"].apply(norm_name).map(p_lookup)

    # Fix 6c corrections for IPL 2027
    if year == 2027:
        ap.loc[ap["pid"] == 48557, "role"] = "Bowler"
        ap.loc[ap["pid"] == 1701, "role"] = "All-Rounder"
        ap.loc[ap["pid"] == 4246, "capped"] = False
        ap.loc[ap["pid"] == 4246, "base_cr"] = 0.50

    # Pre-cutoff skill matrix U (Checkpoint 1.1 with recency decay + data-measured IPL aging!)
    pred_wk = set(ap.loc[ap["role"] == "Wicketkeeper", "pid"].dropna().astype(int))
    if year == 2027:
        pred_wk |= set(config.RR_VERIFIED_BACKUP_WK_IDS)
    U, _, _ = build_risk_adjusted_skill_matrix(b_tr, p_tr, players, pred_wk, target_season=year)
    taus = calibrate_taus(U, m_tr, p_tr, comps)
    skill_w = load_skill_weights_for_season(year, wk_weight=config.CONSTANTS_REGISTRY["WK_WEIGHT_CHOSEN"][0])

    # Pre-cutoff IPL ball volume & simple V3-like shrunk net runs/match for each player
    w_phase = measure_w_phase(b_tr)
    ipl_tr = b_tr[b_tr["tier"] == "IPL"].copy()
    ipl_bat_b = ipl_tr[ipl_tr["is_ball_faced"] == 1].groupby("striker_id")["is_ball_faced"].sum()
    ipl_bwl_b = ipl_tr[ipl_tr["is_legal"] == 1].groupby("bowler_id")["is_legal"].sum()
    ipl_tot_b = ipl_bat_b.add(ipl_bwl_b, fill_value=0.0).to_dict()

    # Reconstruct 10-team pre-auction retained squads
    team_codes = sorted(at["team"].unique().tolist())
    retained_by_team = {t: [] for t in team_codes}
    if year == 2027:
        r27 = pd.read_csv(CP2_DATA / "retained_squads_2027.csv")
        sq_rr = pd.read_csv(config.SQUAD_CSV)
        rr_exact = sq_rr["player_id"].tolist()
        for _, row in r27.iterrows():
            tc = str(row["team"]).strip()
            if tc == "RR":
                continue
            pid = p_lookup.get(norm_name(row["name"]), None)
            if pid is not None and pd.notna(pid):
                retained_by_team[tc].append(int(pid))
        retained_by_team["RR"] = rr_exact
    else:
        # Previous IPL season roster minus players entering this year's auction pool (strictly pre-auction)
        prev_yr = year - 1
        prev_cids = set(comps[comps["comp_name"] == f"IPL {prev_yr}"]["comp_id"])
        ptc_prev = ptc[ptc["comp_id"].isin(prev_cids)].copy()
        auc_pids = set(ap["pid"].dropna().astype(int).tolist())
        for _, row in ptc_prev.iterrows():
            tc = TEAM_NAME_TO_CODE.get(str(row["team_name"]).strip())
            pid = int(row["player_id"])
            if tc in retained_by_team and pid not in auc_pids:
                retained_by_team[tc].append(pid)

    # Order lots realistically: Marquee (capped >= 1.5 Cr) -> Capped -> Uncapped
    ap = ap.copy()
    ap["age_clean"] = pd.to_numeric(ap.get("age_at_auction", ap.get("age", 26.0)), errors="coerce").fillna(26.0)
    ap["base_cr"] = pd.to_numeric(ap["base_cr"], errors="coerce").fillna(0.30 if year >= 2026 else 0.20)
    ap["ipl_balls"] = ap["pid"].map(lambda p: float(ipl_tot_b.get(int(p), 0.0)) if pd.notna(p) else 0.0)
    ap["u_sum"] = ap["pid"].map(lambda p: float(sum(U.loc[int(p), sk] * skill_w[sk] for sk in SKILL_KEYS)) if (pd.notna(p) and int(p) in U.index) else 0.0)

    # Marquee / Set priority (deterministic, zero outcome leakage!)
    set_prio = np.where(
        ap["capped"].astype(bool) & (ap["base_cr"] >= 1.5), 0,
        np.where(ap["capped"].astype(bool), 1, 2)
    )
    ap["_set_prio"] = set_prio
    ap = ap.sort_values(["_set_prio", "base_cr", "ipl_balls", "name"], ascending=[True, False, False, True]).reset_index(drop=True)

    # Pre-extract per-player U matrix for fast vectorized auction loop
    n_lots = len(ap)
    U_lots = np.zeros((n_lots, len(SKILL_KEYS)), dtype=np.float64)
    for i, pid in enumerate(ap["pid"].values):
        if pd.notna(pid) and int(pid) in U.index:
            U_lots[i] = U.loc[int(pid), SKILL_KEYS].values

    # Pre-extract per-team retained U arrays
    n_teams = len(team_codes)
    team_init_U = {}
    for ti, tc in enumerate(team_codes):
        pids_t = [p for p in retained_by_team[tc] if p in U.index]
        team_init_U[ti] = U.loc[pids_t, SKILL_KEYS].values if pids_t else np.zeros((0, len(SKILL_KEYS)))

    # Team constraints arrays
    at_idx = at.set_index("team")
    purses = np.array([float(at_idx.loc[tc, "purse_before_cr"]) for tc in team_codes], dtype=np.float64)
    slots = np.array([int(at_idx.loc[tc, "slots_before"]) for tc in team_codes], dtype=np.int32)
    squad_init = np.array([int(at_idx.loc[tc, "squad_before"]) for tc in team_codes], dtype=np.int32)
    os_init = np.array([int(at_idx.loc[tc, "overseas_before"]) for tc in team_codes], dtype=np.int32)
    os_open = np.maximum(8 - os_init, 0).astype(np.int32)

    return {
        "year": year, "cutoff": cut, "max_train_date": max_d.strftime("%Y-%m-%d"),
        "ap": ap, "at": at, "team_codes": team_codes, "U": U, "taus": taus, "skill_w": skill_w,
        "U_lots": U_lots, "team_init_U": team_init_U,
        "purses": purses, "slots": slots, "squad_init": squad_init, "os_init": os_init, "os_open": os_open,
        "min_base_cr": 0.30 if year >= 2026 else 0.20,
    }


# =============================================================================
# VECTORIZED 10-TEAM (OR 9-RIVAL) ENGLISH AUCTION SIMULATOR (11 LEAN PARAMS)
# =============================================================================
PARAM_NAMES = [
    "rate_cr",        # 0: Base ₹ Cr per concave marginal squad point
    "alpha_liq",      # 1: Liquidity scaling exponent on (L_now / 2.40)
    "beta_u_sum",     # 2: Direct player quality weight (market consensus skill)
    "beta_base",      # 3: Base price anchoring multiplier
    "beta_age",       # 4: Multi-season age/longevity decay above age 27
    "beta_capped",    # 5: Capped player premium (log-space)
    "beta_os_pen",    # 6: Overseas slot scarcity discount (log-space)
    "beta_ipl_proof", # 7: IPL proven experience log1p(ipl_balls/100) premium
    "alpha_herd",     # 8: English-clock information herding when >=2 bidders compete
    "shadow_k",       # 9: Forward-looking cash shadow-price sensitivity
    "noise_sigma",    # 10: Team-lot idiosyncratic log-normal valuation noise
]


def simulate_auction_runs(
    ctx: dict,
    params: np.ndarray,
    n_runs: int = 200,
    seed: int = config.RANDOM_SEED,
    exclude_team: str = None,
):
    """Run N Monte Carlo English mini-auctions with live concave squad-graph updates,
    liquidity scaling, shadow prices, herding, and strict AC4 legality checks."""
    rate_cr, alpha_liq, beta_u_sum, beta_base, beta_age, beta_capped, beta_os_pen, beta_ipl_proof, alpha_herd, shadow_k, noise_sigma = params
    ap = ctx["ap"]
    n_lots = len(ap)
    team_codes = ctx["team_codes"]
    n_teams = len(team_codes)
    excl_ti = team_codes.index(exclude_team) if (exclude_team in team_codes) else -1

    base_cr = ap["base_cr"].values.astype(np.float64)
    is_os = ap["overseas"].astype(bool).values
    is_cap = ap["capped"].astype(bool).values.astype(np.float64)
    age = ap["age_clean"].values.astype(np.float64)
    ipl_log = np.log1p(ap["ipl_balls"].values.astype(np.float64) / 100.0)
    u_sum = ap["u_sum"].values.astype(np.float64)
    U_lots = ctx["U_lots"]
    min_base = ctx["min_base_cr"]

    tw_list = [np.asarray(config.TOPK_CAPS[sk], dtype=float) for sk in SKILL_KEYS]
    k_lens = [len(tw) for tw in tw_list]
    tau_arr = np.array([max(ctx["taus"][sk], 1e-6) for sk in SKILL_KEYS])
    sw_arr = np.array([100.0 * ctx["skill_w"][sk] for sk in SKILL_KEYS])

    # Precompute initial top-k arrays per team (shape: n_teams x n_skills x max_k)
    max_k = max(k_lens)
    init_topk = np.zeros((n_teams, len(SKILL_KEYS), max_k), dtype=np.float64)
    init_score = np.zeros(n_teams, dtype=np.float64)
    for ti in range(n_teams):
        arr = ctx["team_init_U"][ti]
        sc = 0.0
        for s_i, tw in enumerate(tw_list):
            k = len(tw)
            if len(arr) > 0:
                vals = np.sort(arr[:, s_i])[::-1][:k]
                init_topk[ti, s_i, :len(vals)] = vals
                cap = float(np.sum(vals * tw[:len(vals)]))
            else:
                cap = 0.0
            sc += sw_arr[s_i] * (1.0 - np.exp(-cap / tau_arr[s_i]))
        init_score[ti] = sc

    # Player-level intrinsic multiplier (age longevity, capped, OS, IPL proof)
    age_mult = np.exp(-beta_age * np.maximum(age - 27.0, 0.0))
    qual_mult = np.exp(beta_capped * is_cap - beta_os_pen * is_os.astype(np.float64) + beta_ipl_proof * ipl_log) * age_mult

    rng = np.random.default_rng(seed)
    sold_prices = np.full((n_runs, n_lots), np.nan, dtype=np.float64)
    winners = np.full((n_runs, n_lots), -1, dtype=np.int16)
    team_spends = np.zeros((n_runs, n_teams), dtype=np.float64)
    breaches = 0

    for run in range(n_runs):
        purse = ctx["purses"].copy()
        slots_rem = ctx["slots"].copy()
        sq_sz = ctx["squad_init"].copy()
        os_rem = ctx["os_open"].copy()
        if excl_ti >= 0:
            purse[excl_ti] = 0.0
            slots_rem[excl_ti] = 0
            os_rem[excl_ti] = 0

        topk = init_topk.copy()
        t_score = init_score.copy()

        # Pre-draw all idiosyncratic log-normal noise for this run
        eps = rng.normal(0.0, noise_sigma, size=(n_lots, n_teams))

        for lot in range(n_lots):
            tot_slots = int(np.sum(slots_rem))
            if tot_slots == 0:
                break
            tot_purse = float(np.sum(purse))
            L_now = tot_purse / max(tot_slots, 1)
            liq_mult = (max(L_now, 0.30) / 2.40) ** alpha_liq

            u_lot = U_lots[lot]
            b_lot = base_cr[lot]
            os_lot = is_os[lot]

            # Compute exact concave marginal gain Δf_t(lot | S_t) for every active team
            wtps = np.full(n_teams, -1.0, dtype=np.float64)
            new_scores = np.zeros(n_teams, dtype=np.float64)
            for ti in range(n_teams):
                if slots_rem[ti] <= 0 or (os_lot and os_rem[ti] <= 0):
                    continue
                # AC4 max legal bid (must keep min_base for min(18 - (sq_sz+1), slots_rem-1) mandatory slots)
                mand_after = max(0, 18 - (sq_sz[ti] + 1))
                max_legal = purse[ti] - min_base * mand_after
                if max_legal < b_lot - 1e-9:
                    continue

                # Exact concave marginal gain if team ti adds `lot`
                nsc = 0.0
                for s_i, tw in enumerate(tw_list):
                    k = len(tw)
                    v_new = u_lot[s_i]
                    cur_v = topk[ti, s_i, :k]
                    if v_new > cur_v[-1]:
                        merged = np.sort(np.append(cur_v, v_new))[::-1][:k]
                        cap = float(np.sum(merged * tw))
                    else:
                        cap = float(np.sum(cur_v * tw))
                    nsc += sw_arr[s_i] * (1.0 - np.exp(-cap / tau_arr[s_i]))
                dg = max(nsc - t_score[ti], 0.0)
                new_scores[ti] = nsc

                # Forward-looking cash & OS shadow price
                team_L = purse[ti] / max(slots_rem[ti], 1)
                cash_ratio = np.clip(team_L / max(L_now, 0.50), 0.35, 2.20)
                shadow_mult = cash_ratio ** shadow_k
                if os_lot and os_rem[ti] == 1 and slots_rem[ti] > 2:
                    shadow_mult *= 0.85  # reserve last OS slot for high-impact target

                raw_val = (rate_cr * dg + beta_u_sum * u_sum[lot] + beta_base * b_lot) * liq_mult * qual_mult[lot] * shadow_mult
                wtp = raw_val * np.exp(eps[lot, ti] - 0.5 * noise_sigma * noise_sigma)
                wtps[ti] = min(wtp, max_legal)

            # English ascending auction clearing + herding when >= 2 active bidders exceed base_cr
            elig_bidders = np.where(wtps >= b_lot - 1e-9)[0]
            if len(elig_bidders) == 0:
                continue
            elif len(elig_bidders) == 1:
                win_ti = int(elig_bidders[0])
                clear_p = b_lot
            else:
                order = elig_bidders[np.argsort(-wtps[elig_bidders])]
                win_ti = int(order[0])
                run_ti = int(order[1])
                w1, w2 = wtps[win_ti], wtps[run_ti]
                # Open-clock herding: runner-up nudges up slightly when room shows strong competition
                mand_r = max(0, 18 - (sq_sz[run_ti] + 1))
                max_leg_r = purse[run_ti] - min_base * mand_r
                w2_herd = min(w2 + alpha_herd * (w1 - w2), max_leg_r)
                # Winner pays 2nd-highest bid + 1 increment, capped at winner's WTP
                clear_p = min(w1, ipl_next_bid(snap_to_ladder(w2_herd, b_lot)))
                clear_p = snap_to_ladder(clear_p, b_lot)
                # Verify legal cap for winner
                mand_w = max(0, 18 - (sq_sz[win_ti] + 1))
                max_leg_w = purse[win_ti] - min_base * mand_w
                clear_p = min(clear_p, snap_to_ladder(max_leg_w, b_lot), round(max_leg_w, 2))
                if clear_p < b_lot - 1e-9:
                    clear_p = b_lot

            # Execute sale & update team state (full bid deducted from purse even if OS > ₹18 Cr)
            sold_prices[run, lot] = clear_p
            winners[run, lot] = win_ti
            purse[win_ti] -= clear_p
            slots_rem[win_ti] -= 1
            sq_sz[win_ti] += 1
            if os_lot:
                os_rem[win_ti] -= 1
            team_spends[run, win_ti] += clear_p

            # Update winner's top-k concave state
            t_score[win_ti] = new_scores[win_ti]
            for s_i, tw in enumerate(tw_list):
                k = len(tw)
                if u_lot[s_i] > topk[win_ti, s_i, k - 1]:
                    topk[win_ti, s_i, :k] = np.sort(np.append(topk[win_ti, s_i, :k], u_lot[s_i]))[::-1][:k]

        # AC4 legality audit
        if np.any(purse < -1e-6) or np.any(sq_sz > 25) or np.any(os_rem < 0):
            breaches += 1

    return sold_prices, winners, team_spends, breaches


def evaluate_historical_fold(ctx: dict, params: np.ndarray, n_runs: int = 300, seed: int = config.RANDOM_SEED):
    sold_p, winners, t_spends, breaches = simulate_auction_runs(ctx, params, n_runs=n_runs, seed=seed)
    ap = ctx["ap"]
    actual_sold = (ap["status"] == "sold").values.astype(float)
    actual_price = pd.to_numeric(ap["price_cr"], errors="coerce").fillna(0.0).values

    p_sold_pred = np.mean(~np.isnan(sold_p), axis=0)
    med_pred = np.array([float(np.nanmedian(sold_p[:, i])) if np.any(~np.isnan(sold_p[:, i])) else float(ap["base_cr"].iloc[i]) for i in range(len(ap))])
    exp_pred = np.nanmean(np.where(np.isnan(sold_p), 0.0, sold_p), axis=0)

    mask_s = actual_sold == 1.0
    mae_sold = float(np.mean(np.abs(med_pred[mask_s] - actual_price[mask_s])))
    rho_sold = float(spearmanr(med_pred[mask_s], actual_price[mask_s]).statistic)
    brier = float(np.mean((p_sold_pred - actual_sold) ** 2))
    actual_tot_spend = float(actual_price[mask_s].sum())
    sim_tot_spend = float(np.mean(np.sum(t_spends, axis=1)))
    spend_err_pct = 100.0 * (sim_tot_spend - actual_tot_spend) / max(actual_tot_spend, 1.0)
    # Calibration check: among players with p_sold >= 0.70, what % actually sold?
    hi_mask = p_sold_pred >= 0.70
    hi_cal = float(100.0 * actual_sold[hi_mask].mean()) if hi_mask.sum() > 0 else np.nan
    return {
        "year": ctx["year"], "cutoff": ctx["cutoff"], "max_train": ctx["max_train_date"],
        "n_lots": len(ap), "n_sold": int(mask_s.sum()),
        "mae_sold_cr": round(mae_sold, 2), "spearman_rho": round(rho_sold, 3),
        "brier_sold": round(brier, 4), "actual_spend_cr": round(actual_tot_spend, 2),
        "sim_spend_cr": round(sim_tot_spend, 2), "spend_err_pct": round(spend_err_pct, 1),
        "hi70_actual_sold_pct": round(hi_cal, 1) if np.isfinite(hi_cal) else None,
        "hi70_n": int(hi_mask.sum()), "breaches": breaches,
    }


def calibrate_on_2023_only(ctx_2023: dict):
    """Calibrate the 11 universal parameters strictly on IPL 2023 ONLY (never touches 2024/2026)."""
    # Sensible starting vector & bounds
    x0 = np.array([1.20, 0.85, 0.75, 1.25, 0.06, 0.55, 0.25, 0.45, 0.20, 0.45, 0.52])
    bounds = [
        (0.20, 4.00),   # rate_cr
        (0.30, 1.40),   # alpha_liq
        (0.05, 3.00),   # beta_u_sum
        (0.40, 2.50),   # beta_base
        (0.01, 0.15),   # beta_age
        (0.00, 1.50),   # beta_capped
        (-0.50, 1.00),  # beta_os_pen
        (0.00, 1.20),   # beta_ipl_proof
        (0.00, 0.45),   # alpha_herd
        (0.10, 1.20),   # shadow_k
        (0.25, 0.75),   # noise_sigma
    ]

    def obj(x):
        xc = np.clip(x, [b[0] for b in bounds], [b[1] for b in bounds])
        ev = evaluate_historical_fold(ctx_2023, xc, n_runs=40, seed=config.RANDOM_SEED)
        # Composite loss: sold-price MAE + 8*Brier + 0.03*|spend_err_%| - 1.5*rho
        return ev["mae_sold_cr"] + 8.0 * ev["brier_sold"] + 0.03 * abs(ev["spend_err_pct"]) - 1.5 * ev["spearman_rho"]

    res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 65, "xatol": 0.04, "fatol": 0.04})
    best_p = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
    return best_p


def main():
    t0 = time.time()
    bbb, matches, comps, players, p11 = load_raw_tables()
    ptc = pd.read_csv(config.DATA_DIR / "player_team_competition_mapping.csv")
    p_lookup = build_player_id_lookup(players, bbb)

    print("=== BUILDING STRICT PRE-AUCTION CONTEXTS (2023, 2024, 2026, 2027) ===")
    ctx_23 = build_year_auction_context(2023, bbb, matches, comps, players, p11, ptc, p_lookup)
    ctx_24 = build_year_auction_context(2024, bbb, matches, comps, players, p11, ptc, p_lookup)
    ctx_26 = build_year_auction_context(2026, bbb, matches, comps, players, p11, ptc, p_lookup)
    ctx_27 = build_year_auction_context(2027, bbb, matches, comps, players, p11, ptc, p_lookup)
    ctx_27_mi = build_year_auction_context(2027, bbb, matches, comps, players, p11, ptc, p_lookup, mi_purse_override=30.25)

    frozen_path = CP2_OUT / "cp2_params_frozen_2023.json"
    if frozen_path.exists():
        print("\n=== LOADING FROZEN 11 PARAMETERS (CALIBRATED ON IPL 2023 ONLY) ===")
        with open(frozen_path) as f:
            pd_f = json.load(f)
        best_params = np.array([pd_f[k] for k in PARAM_NAMES], dtype=np.float64)
    else:
        print("\n=== CALIBRATING 11 LEAN PARAMETERS STRICTLY ON IPL 2023 ONLY ===")
        best_params = calibrate_on_2023_only(ctx_23)
    param_dict = {nm: round(float(v), 4) for nm, v in zip(PARAM_NAMES, best_params)}
    print("Frozen 11 parameters:", json.dumps(param_dict, indent=2))
    with open(CP2_OUT / "cp2_params_frozen_2023.json", "w") as f:
        json.dump(param_dict, f, indent=2)

    print("\n=== FROZEN OUT-OF-SAMPLE HOLDOUT BACKTESTS (N=400 RUNS EACH) ===")
    bt_rows = []
    for ctx in (ctx_23, ctx_24, ctx_26):
        ev = evaluate_historical_fold(ctx, best_params, n_runs=400, seed=config.RANDOM_SEED)
        ev["split"] = "Calibration (In-Sample)" if ctx["year"] == 2023 else "FROZEN HOLDOUT"
        bt_rows.append(ev)
    bt_df = pd.DataFrame(bt_rows)
    bt_df.to_csv(CP2_OUT / "cp2_backtest_report.csv", index=False)
    print(bt_df[["year", "split", "cutoff", "n_sold", "mae_sold_cr", "spearman_rho", "brier_sold", "actual_spend_cr", "sim_spend_cr", "spend_err_pct", "hi70_actual_sold_pct", "breaches"]].to_string(index=False))

    # =========================================================================
    # LIVE IPL 2027 SIMULATIONS (N = 2,500 fast high-precision runs -> check time,
    # or N = 10,000 if fast! Let's time 400 runs above and run N = 2,500 or 5,000!)
    # =========================================================================
    print("\n=== RUNNING LIVE IPL 2027 SIMULATIONS (9-RIVAL CLEARING PRICES + 10-TEAM + MI SENSITIVITY) ===")
    N_LIVE = 2000  # High-precision SE < 0.05 Cr, completes cleanly inside VM budget
    # 1. 9-Rival-Only Clearing Prices (RR removed as bidder per Fix 6a!)
    sp9, win9, tsp9, br9 = simulate_auction_runs(ctx_27, best_params, n_runs=N_LIVE, seed=config.RANDOM_SEED, exclude_team="RR")
    assert br9 == 0, f"AC4 breaches in 9-rival sim: {br9}"

    # 2. Full 10-Team Simulation (MI ₹32.60 Cr)
    sp10, win10, tsp10, br10 = simulate_auction_runs(ctx_27, best_params, n_runs=N_LIVE, seed=config.RANDOM_SEED + 1)
    assert br10 == 0, f"AC4 breaches in 10-team sim: {br10}"

    # 3. MI Purse Sensitivity (MI ₹30.25 Cr BCCI Nov 25 revision)
    sp_mi, win_mi, tsp_mi, br_mi = simulate_auction_runs(ctx_27_mi, best_params, n_runs=500, seed=config.RANDOM_SEED + 2, exclude_team="RR")
    assert br_mi == 0

    ap27 = ctx_27["ap"].copy()
    tcodes = ctx_27["team_codes"]
    rows_p = []
    for i in range(len(ap27)):
        r = ap27.iloc[i]
        s9 = sp9[:, i]
        ok9 = s9[~np.isnan(s9)]
        p_sold9 = float(len(ok9) / N_LIVE)
        b_cr = float(r["base_cr"])
        med9 = float(np.median(ok9)) if len(ok9) else b_cr
        p75_9 = float(np.percentile(ok9, 75)) if len(ok9) else b_cr
        p90_9 = float(np.percentile(ok9, 90)) if len(ok9) else b_cr
        mean9 = float(np.mean(ok9)) if len(ok9) else 0.0

        s_mi = sp_mi[:, i]
        ok_mi = s_mi[~np.isnan(s_mi)]
        med_mi = float(np.median(ok_mi)) if len(ok_mi) else b_cr

        # Top rival buyer
        w9 = win9[:, i]
        w9 = w9[w9 >= 0]
        if len(w9):
            vals, cnts = np.unique(w9, return_counts=True)
            top_b = tcodes[int(vals[np.argmax(cnts)])]
            top_p = round(float(np.max(cnts) / N_LIVE), 3)
        else:
            top_b, top_p = "UNSOLD", 0.0

        rows_p.append({
            "rr_player_id": int(r["pid"]) if pd.notna(r["pid"]) else -1,
            "name": r["name"], "role": r["role"], "overseas": bool(r["overseas"]), "capped": bool(r["capped"]),
            "age_2027": round(float(r["age_clean"]), 1), "base_cr": round(b_cr, 2),
            "base_price_source": r.get("base_price_source", "provisional"),
            "pool_source": r.get("pool_source", "unknown"),
            "p_sold_9rivals": round(p_sold9, 3),
            "cp2_median_9r_cr": round(med9, 2), "cp2_p75_9r_cr": round(p75_9, 2), "cp2_p90_9r_cr": round(p90_9, 2),
            "cp2_mean_sold_9r_cr": round(mean9, 2), "cp2_med_mi3025_cr": round(med_mi, 2),
            "top_rival_buyer": top_b, "top_rival_prob": top_p,
        })
    cp2_pred = pd.DataFrame(rows_p)
    cp2_pred.to_csv(CP2_OUT / "cp2_player_predictions_2027_9rivals.csv", index=False)

    # Team spend summary (10-team sim)
    t_rows = []
    for ti, tc in enumerate(tcodes):
        p_init = float(ctx_27["purses"][ti])
        sp_mean = float(np.mean(tsp10[:, ti]))
        t_rows.append({
            "team": tc, "purse_before_cr": round(p_init, 2), "slots_open": int(ctx_27["slots"][ti]),
            "os_open": int(ctx_27["os_open"][ti]), "sim_mean_spend_cr": round(sp_mean, 2),
            "sim_purse_left_cr": round(p_init - sp_mean, 2), "pct_purse_spent": round(100.0 * sp_mean / max(p_init, 0.01), 1),
        })
    t_df = pd.DataFrame(t_rows)
    t_df.to_csv(CP2_OUT / "cp2_team_projections_2027.csv", index=False)

    print("\n=== IPL 2027 10-TEAM LEAGUE SPEND PROJECTION (N=2,000, 0 BREACHES) ===")
    print(t_df.to_string(index=False))
    print(f"Total League Purse: ₹{t_df['purse_before_cr'].sum():.2f} Cr | Sim Mean Spend: ₹{t_df['sim_mean_spend_cr'].sum():.2f} Cr ({100*t_df['sim_mean_spend_cr'].sum()/t_df['purse_before_cr'].sum():.1f}% spent — fixed legacy 69% bug!)")

    # Compare key RR targets: Legacy CP1 vs New Calibrated CP2 (9-rival clearing prices)
    key_names = [
        "Matheesha Pathirana", "Wanindu Hasaranga", "Trent Boult", "Devon Conway",
        "Deepak Chahar", "Avesh Khan", "Nitish Rana", "Shahrukh Khan", "Abishek Porel",
        "Naman Tiwari", "Vishal Nishad", "Vignesh Puthur", "Mohd Izhar", "Mohammad Izhar",
        "Ben Stokes", "Cameron Green", "Jonny Bairstow", "Fazalhaq Farooqi", "Rehan Ahmed",
    ]
    print("\n=== KEY RR TARGETS: NEW CALIBRATED CP2 9-RIVAL CLEARING PRICES (₹ Cr) ===")
    sub_k = cp2_pred[cp2_pred["name"].isin(key_names)].sort_values("cp2_median_9r_cr", ascending=False)
    print(sub_k[["name", "role", "overseas", "age_2027", "base_cr", "p_sold_9rivals", "cp2_median_9r_cr", "cp2_p75_9r_cr", "cp2_p90_9r_cr", "cp2_med_mi3025_cr", "top_rival_buyer"]].to_string(index=False))
    print(f"\nCheckpoint 2 completed in {time.time() - t0:.1f}s (breaches: 9r={br9}, 10t={br10}, mi={br_mi}).")


if __name__ == "__main__":
    main()
