"""Shared constants, loaders and the Best-12 scorer for RR Auction Engine v5.

Import with:
    import sys; sys.path.insert(0, "<package root>/lib"); import rr_common as rc
"""
from __future__ import annotations
import pickle
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

V5 = Path(os.environ.get("RR_ROOT") or Path(__file__).resolve().parents[1])
INPUTS = V5 / "inputs"
DATA_PACK = INPUTS / "data_pack"
ENGINE_SCRIPTS = V5 / "upstream" / "engine_scripts"  # user's v4.x engine (read-only)

PURSE_CR = 27.05
SALARY_CAP_CR = 130.00
COMMITTED_CR = 102.95
MAX_BUYS = 6
MAX_OS_BUYS = 3
MAX_SQUAD = 25
MAX_SQUAD_OS = 8
MAX_PLAYING_OS = 4
ACTIVITY_CUTOFF = pd.Timestamp("2025-11-26")  # last T20 match must be after this date (12 months to 26.11.2026)
DATA_END = pd.Timestamp("2026-11-26")
AUCTION_DATE = pd.Timestamp("2026-12-16")
BID_INCREMENTS_NOTE = ("WARN (data/external/rules_2027.md): +0.05 up to 1.00; +0.10 from 1.00 to 2.00; +0.20 above 2.00 "
                       "(2026 mini-auction pattern; 2025 mega used +0.25 above about 5.00)")

RR_IDS = {6819: "Yashasvi Jaiswal", 7260: "Dhruv Jurel", 152: "Ravindra Jadeja", 6423: "Riyan Parag",
          3298: "Jofra Archer", 1566: "Mohammed Shami", 7503: "Ravi Bishnoi", 2411: "Sandeep Sharma",
          7312: "Nandre Burger", 2436: "Dasun Shanaka", 50284: "Vaibhav Sooryavanshi", 8182: "Donovan Ferreira",
          7269: "Sushant Mishra", 25139: "Shubham Dubey", 6237: "Manimaran Siddharth", 47523: "Aman Rao Perala",
          67036: "Brijesh Sharma", 43798: "Lhuan-dre Pretorius", 41503: "Yash Punja"}
RR_OS = {3298, 7312, 2436, 8182, 43798}
SKILLS = ["bowl_death", "bat_death", "bat_pp", "bowl_mid_spin", "bat_mid_spin",
          "bowl_pp_pace", "bowl_mid_pace", "bat_mid_pace", "wk_depth"]


def bid_step(price_cr: float) -> float:
    """IPL increment at the current bid (lib/ipl_rules.py; 2027 = the 2026 ladder, verified on every 2026 sold price)."""
    import ipl_rules
    return ipl_rules.increment(price_cr)


def snap_up(price_cr: float, base_cr: float) -> float:
    """A valid hammer price: the base itself, or the smallest bid on the IPL grid at or above the price.
    (Fixed 03.12.2026: bids sit on a fixed grid, so after a 1.25 crore base the next bid is 1.30 crore, not 1.35 crore.)"""
    import ipl_rules
    return ipl_rules.snap_up(price_cr, base_cr)


def load_engine_state(path: Path | None = None) -> dict:
    """U (players x 9 skills, v4.2 engine rebuilt 02.12.2026), os_map, ret_ids, scoring params."""
    return pickle.load(open(path or INPUTS / "engine" / "engine_state.pkl", "rb"))


def make_scorer(U: pd.DataFrame | None = None, os_map: dict | None = None):
    """Best-12 scorer (4 pitch types, fixture-weighted). Uses the user's FastVenueScorer."""
    if str(ENGINE_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(ENGINE_SCRIPTS))
    from rr_role_cluster_pipeline_p2 import FastVenueScorer  # noqa: E402
    st = load_engine_state()
    U = st["U"] if U is None else U
    om = dict(st["os_map"]) if os_map is None else os_map
    return FastVenueScorer(U, om, *st["params"]), st


def load_pool_2027() -> pd.DataFrame:
    p = V5 / "s0_setup" / "out" / "pool_2027.csv"
    return pd.read_csv(p)
