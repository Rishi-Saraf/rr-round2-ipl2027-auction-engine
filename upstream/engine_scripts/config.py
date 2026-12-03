import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import config
#!/usr/bin/env python3
"""
Centralized configuration, paths, verified auction cutoffs, and tagged constants
for Rajasthan Royals SupeRR Selector Season 2 Round 2 (Checkpoint 1.1).

Every path is relative to the archive root. Every constant is tagged MEASURED,
CHOSEN, or DATA with its exact source and rationale.
"""
from pathlib import Path
import pandas as pd

# =============================================================================
# 1. RELATIVE DIRECTORIES (Fix 9a: zero hardcoded absolute container paths)
# =============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent
_PKG = ROOT_DIR.parent  # RR package root (data shared with the package inputs/ folder)
DATA_DIR = (_PKG / "inputs" / "data_pack") if (_PKG / "inputs" / "data_pack").exists() else ROOT_DIR / "data_pack"
INT_DIR = ROOT_DIR / "intermediate"
OUT_DIR = ROOT_DIR / "leaderboards"
NONLINEAR_DIR = ROOT_DIR / "nonlinear"
CUTOFFS_DIR = (_PKG / "inputs" / "leak_free_cutoffs") if (_PKG / "inputs" / "leak_free_cutoffs").exists() else ROOT_DIR / "leak_free_cutoffs"
WORKBOOK_DIR = ROOT_DIR / "workbook"
AUCTION_SIM_DIR = ROOT_DIR / "auction_sim_data"
SKILL_DIR = ROOT_DIR / "skill_data"
DOCS_DIR = ROOT_DIR / "docs"
REPORTS_DIR = ROOT_DIR / "reports"

SQUAD_CSV = AUCTION_SIM_DIR / "08_rr_current_squad.csv"
VENUES_CSV = SKILL_DIR / "07_venues.csv"
PRED_CSV = AUCTION_SIM_DIR / "player_predictions_2027.csv"
FAM_BAT_CSV = AUCTION_SIM_DIR / "families_bat.csv"
FAM_BOWL_CSV = AUCTION_SIM_DIR / "families_bowl.csv"

for _d in (INT_DIR, OUT_DIR, NONLINEAR_DIR, CUTOFFS_DIR, WORKBOOK_DIR, DOCS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 2. REPRODUCIBILITY & FIXED DATA RULES
# =============================================================================
RANDOM_SEED = 42
BOWLER_WKT_TYPES = {"Caught", "Bowled", "LBW", "Stump", "Hit Wicket"}
NB_TYPES = {"Overstep", "other"}

# =============================================================================
# 3. VERIFIED IPL AUCTION DATES & STRICT LEAK-FREE CUTOFFS (Fix 3a, 3c)
# =============================================================================
# Each training cutoff is strictly the day BEFORE the auction for that season.
AUCTION_CUTOFFS = {
    2023: {
        "auction_date": "2022-12-23",
        "cutoff_date": "2022-12-22",
        "venue": "Kochi",
        "source_1": "https://www.iplt20.com/auction/2023",
        "source_2": "https://scroll.in/field/1040423/ipl-2023-player-auction-live-blog-player-updates-purse-remaining-reactions-ben-stokes-sam-curran-expected-to-go-big",
    },
    2024: {
        "auction_date": "2023-12-19",
        "cutoff_date": "2023-12-18",
        "venue": "Dubai",
        "source_1": "https://www.iplt20.com/auction/2024",
        "source_2": "https://www.business-standard.com/cricket/ipl/ipl-2024-auction-moves-out-of-india-set-to-take-place-on-december-19-123102601445_1.html",
    },
    2025: {
        "auction_date": "2024-11-24",
        "cutoff_date": "2024-11-23",
        "venue": "Jeddah (24-25 Nov 2024)",
        "source_1": "https://www.iplt20.com/auction/2025",
        "source_2": "https://timesofindia.indiatimes.com/technology/tech-news/tata-ipl-2025-player-auction-how-and-where-to-watch-live-stream-start-time-and-more/articleshow/115597630.cms",
    },
    2026: {
        "auction_date": "2025-12-16",
        "cutoff_date": "2025-12-15",
        "venue": "Abu Dhabi",
        "source_1": "https://www.iplt20.com/auction/2026",
        "source_2": "https://www.business-standard.com/cricket/ipl/ipl-2026-auction-date-time-ist-format-and-live-streaming-details-125121500292_1.html",
    },
    2027: {
        "auction_date": "2026-12-16",
        "cutoff_date": "2026-12-15",
        "venue": "Goa",
        "source_1": "https://www.iplt20.com/auction/2027",
        "source_2": "https://www.iplt20.com/news/article/1-220-players-feature-on-auction-register-for-tata-ipl-2027-player-auction",
    },
}


def assert_no_leakage(max_train_date, season: int, context: str = "") -> None:
    """Fix 3c: Hard assertion that max training date is strictly below the auction date."""
    auc_dt = pd.Timestamp(AUCTION_CUTOFFS[season]["auction_date"])
    cut_dt = pd.Timestamp(AUCTION_CUTOFFS[season]["cutoff_date"])
    max_dt = pd.Timestamp(max_train_date)
    assert max_dt < auc_dt, (
        f"LEAKAGE DETECTED ({context} / IPL {season}): "
        f"max_train_date={max_dt.strftime('%Y-%m-%d')} >= auction_date={auc_dt.strftime('%Y-%m-%d')}"
    )
    assert max_dt <= cut_dt, (
        f"CUTOFF BREACH ({context} / IPL {season}): "
        f"max_train_date={max_dt.strftime('%Y-%m-%d')} > cutoff_date={cut_dt.strftime('%Y-%m-%d')}"
    )


# =============================================================================
# 4. SINGLE UNIFIED TIER WEIGHTS (Fix 4a: Joint Ridge MEASURED across all scripts)
# =============================================================================
# Replaces the conflicting TIER_W (SMAT 0.455, STATE 0.426) vs TIER_SLICE_W (0.35, 0.30).
TIER_WEIGHTS = {
    "IPL": 1.000,
    "T20_WC": 0.680,
    "T20I": 0.600,
    "MAJOR_T20": 0.550,
    "SMAT": 0.455,
    "STATE_OTHER": 0.426,
}

# =============================================================================
# 5. COMPLETE CONSTANTS REGISTRY (Fix 4b, 4c: MEASURED / CHOSEN / DATA)
# =============================================================================
# Format: key -> (value, tag, source_or_rationale)
CONSTANTS_REGISTRY = {
    # --- Tier weights (unified, MEASURED) ---
    "TIER_WEIGHT_IPL": (1.000, "MEASURED", "Reference tier (IPL = 1.000) in Joint Ridge tier calibration"),
    "TIER_WEIGHT_T20_WC": (0.680, "MEASURED", "Joint Ridge cross-tier calibration (tier_exchange_rates.json)"),
    "TIER_WEIGHT_T20I": (0.600, "MEASURED", "Joint Ridge cross-tier calibration (tier_exchange_rates.json)"),
    "TIER_WEIGHT_MAJOR_T20": (0.550, "MEASURED", "Joint Ridge cross-tier calibration"),
    "TIER_WEIGHT_SMAT": (0.455, "MEASURED", "Joint Ridge cross-tier calibration (unified across all scripts; replaces 0.35)"),
    "TIER_WEIGHT_STATE_OTHER": (0.426, "MEASURED", "Joint Ridge cross-tier calibration (unified across all scripts; replaces 0.30)"),

    # --- V3 Ranking Engine Constants (CHOSEN) ---
    "RECENCY_DECAY": (0.75, "CHOSEN", "Exponential decay per season played (Switch E absence-safe decay)"),
    "PROVEN_IPL_WEIGHTED_BALLS": (300.0, "CHOSEN", "Minimum recency-weighted IPL balls to qualify for Proven pool"),
    "CONSENSUS_WEIGHT_XRAR": (0.50, "CHOSEN", "50:50 rank-percentile blend between xRAR and secondary metric (RPI / Econ vs Par)"),
    "OPP_SHRINK_INN": (15.0, "CHOSEN", "Prior innings strength shrinking player balls/match toward role mean"),
    "LOW80_Z": (0.8416, "CHOSEN", "Standard normal 20th-percentile z-score for 80% lower bound"),
    "TARGET_MIN_BAT_INN": (8, "CHOSEN", "Minimum test-season innings for single-season batting backtest target"),
    "TARGET_MIN_BWL_BALLS": (60, "CHOSEN", "Minimum test-season legal balls for single-season bowling backtest target"),
    "TWO_SEASON_MIN_BAT_INN": (14, "CHOSEN", "Minimum combined 2-season innings for Switch G batting target"),
    "TWO_SEASON_MIN_BWL_BALLS": (120, "CHOSEN", "Minimum combined 2-season legal balls for Switch G bowling target"),

    # --- Nonlinear Squad-Graph Constants (CHOSEN) ---
    "TAU_MULTIPLIER": (0.75, "CHOSEN", "Concave saturation scale tau = 0.75 * Playoff P75 skill capacity"),
    "Z_RISK_SLICE": (0.6745, "CHOSEN", "Lower-quartile (25th-pct) risk adjustment on per-slice posterior rate"),
    "WK_WEIGHT_CHOSEN": (0.060, "CHOSEN", "Keeper depth weight (cricket reason: ensures specialist backup WK cover for Dhruv Jurel; measured wk_bat share is ~0.7% because wicketkeeping gloves/dismissals are outside batting margin; portfolio also run with measured weight)"),
    "PRICE_EXPONENT": (0.35, "CHOSEN", "Price-efficiency exponent in diagnostic score gain/(price^0.35); exact knapsack uses hard purse constraint"),
    "MIN_VALUE_FILTER": (-0.50, "CHOSEN", "Minimum V3 value_per_match floor for non-WK candidates in portfolio selection"),
    "MIN_SLOT_RESERVE_CR": (0.30, "CHOSEN", "Minimum ₹0.30 Cr (₹30 lakh) uncapped base-price reserve per remaining open slot"),
    "MIN_SCOUTING_WEIGHTED_BALLS": (120.0, "CHOSEN", "Minimum weighted sample balls for Scouting-pool auction eligibility (Reliability Rule 3)"),

    # --- Top-k Diminishing Slot Caps (CHOSEN) ---
    "TOPK_CAP_BOWL_DEATH": ([1.0, 0.85, 0.35], "CHOSEN", "Top-3 death bowling slot weights (2 primary death bowlers + 3rd cover)"),
    "TOPK_CAP_BAT_DEATH": ([1.0, 0.85, 0.50, 0.20], "CHOSEN", "Top-4 finisher slot weights (nos. 5-7 + impact cover)"),
    "TOPK_CAP_BAT_PP": ([1.0, 1.00, 0.45], "CHOSEN", "Top-3 powerplay batting slot weights (2 openers + #3)"),
    "TOPK_CAP_BOWL_MID_SPIN": ([1.0, 0.85, 0.35], "CHOSEN", "Top-3 middle-overs spin weights (2 frontline spinners + 3rd option)"),
    "TOPK_CAP_BAT_MID_SPIN": ([1.0, 0.90, 0.70, 0.35], "CHOSEN", "Top-4 middle-order vs spin weights (nos. 3-6)"),
    "TOPK_CAP_BOWL_PP_PACE": ([1.0, 0.85, 0.35], "CHOSEN", "Top-3 powerplay pace weights (2 new-ball pacers + 3rd seamer)"),
    "TOPK_CAP_BOWL_MID_PACE": ([1.0, 0.80, 0.35], "CHOSEN", "Top-3 middle-overs pace weights (enforcer + 2nd seamer + cover)"),
    "TOPK_CAP_BAT_MID_PACE": ([1.0, 0.90, 0.70, 0.35], "CHOSEN", "Top-4 middle-order vs pace weights (nos. 3-6)"),
    "TOPK_CAP_WK_DEPTH": ([1.0, 0.35, 0.05], "CHOSEN", "Top-3 keeper depth weights (1 starting WK + backup + emergency)"),

    # --- RR IPL 2027 Auction Constraints (DATA) ---
    "RR_TOTAL_CAP_CR": (130.00, "DATA", "IPL 2027 franchise salary cap (₹130.00 Cr, Round 2 Data Pack)"),
    "RR_COMMITTED_CR": (102.95, "DATA", "Sum of 19 retained RR player salaries (08_rr_current_squad.csv)"),
    "RR_PURSE_CR": (27.05, "DATA", "Remaining RR auction purse = 130.00 - 102.95 (Round 2 Data Pack)"),
    "RR_RETAINED_COUNT": (19, "DATA", "Retained RR squad size (08_rr_current_squad.csv)"),
    "RR_RETAINED_OVERSEAS": (5, "DATA", "Retained RR overseas players: Archer, Burger, Shanaka, Ferreira, Pretorius"),
    "RR_MAX_SQUAD_SIZE": (25, "DATA", "IPL maximum squad size (Round 2 brief)"),
    "RR_MIN_SQUAD_SIZE": (18, "DATA", "IPL minimum squad size (Round 2 brief)"),
    "RR_MAX_BUYS": (6, "DATA", "Maximum RR buys = 25 - 19"),
    "RR_MAX_SQUAD_OVERSEAS": (8, "DATA", "IPL maximum overseas players in squad"),
    "RR_MAX_OVERSEAS_BUYS": (3, "DATA", "Maximum RR overseas buys = 8 - 5"),
    "BEST_XII_MAX_OVERSEAS": (4, "DATA", "IPL playing XII maximum overseas players"),
    "BEST_XII_MIN_WK": (1, "DATA", "Minimum wicketkeepers in playing XII"),
    "BEST_XII_MIN_BOWLERS": (5, "DATA", "Minimum bowling options in playing XII"),
    "BEST_XII_MAX_OPENERS": (2, "CHOSEN", "At most 2 specialist non-bowling BAT_1-2 openers in a Playing XII (prevents redundant top-order stacking behind locked openers Jaiswal & Sooryavanshi)"),
    "NON_IPL_WK_DISCOUNT": (0.25, "CHOSEN", "Discount factor on wk_depth for players with >=10 IPL matches and 0 IPL wicketkeeping appearances"),
    "AGE_PEAK_REF": (28.0, "CHOSEN", "Reference prime age (years) above which data-measured IPL YoY aging decline applies"),
    "AGE_RIDGE_L2": (5000.0, "CHOSEN", "Ridge L2 penalty on empirical IPL YoY aging slope (prevents small-sample overfitting)"),
}

# Convenience dictionary matching rr_v3_engine.CHOSEN_CONSTANTS interface
CHOSEN_CONSTANTS = {
    k: v for k, v in CONSTANTS_REGISTRY.items()
    if k in {
        "RECENCY_DECAY", "PROVEN_IPL_WEIGHTED_BALLS", "CONSENSUS_WEIGHT_XRAR",
        "OPP_SHRINK_INN", "LOW80_Z", "TARGET_MIN_BAT_INN", "TARGET_MIN_BWL_BALLS",
        "TWO_SEASON_MIN_BAT_INN", "TWO_SEASON_MIN_BWL_BALLS",
    }
}

TOPK_CAPS = {
    "bowl_death": CONSTANTS_REGISTRY["TOPK_CAP_BOWL_DEATH"][0],
    "bat_death": CONSTANTS_REGISTRY["TOPK_CAP_BAT_DEATH"][0],
    "bat_pp": CONSTANTS_REGISTRY["TOPK_CAP_BAT_PP"][0],
    "bowl_mid_spin": CONSTANTS_REGISTRY["TOPK_CAP_BOWL_MID_SPIN"][0],
    "bat_mid_spin": CONSTANTS_REGISTRY["TOPK_CAP_BAT_MID_SPIN"][0],
    "bowl_pp_pace": CONSTANTS_REGISTRY["TOPK_CAP_BOWL_PP_PACE"][0],
    "bowl_mid_pace": CONSTANTS_REGISTRY["TOPK_CAP_BOWL_MID_PACE"][0],
    "bat_mid_pace": CONSTANTS_REGISTRY["TOPK_CAP_BAT_MID_PACE"][0],
    "wk_depth": CONSTANTS_REGISTRY["TOPK_CAP_WK_DEPTH"][0],
}


def write_constants_md(measured_runtime: dict | None = None) -> Path:
    """Fix 4c: Generate docs/CONSTANTS.md directly from config.py (+ optional runtime MEASURED values)."""
    lines = [
        "# Constants Registry & Provenance (`config.py`)",
        "",
        "Generated directly from `scripts/config.py`. Every constant is tagged `DATA`, `MEASURED`, or `CHOSEN`.",
        "",
        "## 1. Verified IPL Auction Cutoffs (`AUCTION_CUTOFFS`)",
        "",
        "| Season | Auction Date | Training Cutoff (`<=`) | Venue | Official Source (`iplt20.com`) | Second Source |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for yr, info in sorted(AUCTION_CUTOFFS.items()):
        lines.append(
            f"| IPL {yr} | `{info['auction_date']}` | `{info['cutoff_date']}` | {info['venue']} | "
            f"[iplt20.com]({info['source_1']}) | [Second source]({info['source_2']}) |"
        )

    lines += [
        "",
        "## 2. Static & Design Constants (`CONSTANTS_REGISTRY`)",
        "",
        "| Constant | Value | Tag | Source / Rationale |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for k, (val, tag, desc) in CONSTANTS_REGISTRY.items():
        lines.append(f"| `{k}` | `{val}` | **{tag}** | {desc} |")

    if measured_runtime:
        lines += [
            "",
            "## 3. Runtime-Measured Model Constants (Full Pre-2027 Training Window)",
            "",
            "| Constant | Value | Tag | Source / Training Window |",
            "| :--- | :--- | :--- | :--- |",
        ]
        for k, (val, desc) in measured_runtime.items():
            lines.append(f"| `{k}` | `{val}` | **MEASURED** | {desc} |")

    out_path = DOCS_DIR / "CONSTANTS.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = write_constants_md()
    print(f"Wrote {p}")

# Verified RR retained backup wicketkeepers (rajasthanroyals.com & iplt20.com profiles)
RR_VERIFIED_BACKUP_WK_IDS = {8182, 43798}  # Donovan Ferreira (8182), Lhuan-dre Pretorius (43798)
