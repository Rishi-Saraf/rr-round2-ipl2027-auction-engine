"""Optional inputs of the brief: the organisers' own auction pool and their own player scores.

Pool: if every player in the organisers' list already has a price, the prices are reused. If some have none, the price steps of the
engine (s5_02_features.py and s5_03_model.py, unchanged) are run again on the new pool inside the run folder; the Round 2 price files
are not touched."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import market as MK
import rr_common as rc
from name_match import AUCTION, yes
from squad_config import LIST_FILES, LISTS, OFFICIAL, data_file

ROLE = {"Batter": "Batter", "Bowler": "Bowler", "All-rounder": "All-Rounder", "Wicketkeeper": "Wicketkeeper", "No record": "Batter", "": "Batter"}


def read_table(path):
    path = Path(path)
    d = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    d.columns = [str(c).strip().lower().replace(" ", "_") for c in d.columns]
    for a in ("name", "player", "list_name"):
        if "player_name" not in d.columns and a in d.columns:
            d = d.rename(columns={a: "player_name"})
    return d


COPIED = "copied_for_this_run.txt"


def _link(target, link):
    """A folder link (no copy of the 100 MB data pack)."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def unlink_overlay(ov):
    """Remove the overlay: the links first, so that the real folders are never touched."""
    for n in ("inputs", "data", "lib", "s5_prices/code"):
        p = Path(ov) / n
        if n == "data" and (p / COPIED).exists():
            continue  # a copy, not a link: it goes with the overlay
        if p.exists() or p.is_symlink():
            os.rmdir(p) if os.name == "nt" else os.unlink(p)
    shutil.rmtree(ov, ignore_errors=True)


def auction_pool(world, squad, index, work, log=print):
    """Puts the auction list of the settings in place, and the brief's own pool if it gives one. Returns a dictionary of facts for the report."""
    name = squad.cfg["auction_list"]
    world.use_list(name)
    which = {"list": name, "list_name": LISTS[name], "official": name == OFFICIAL}
    f = data_file(squad, "auction_pool_file")
    if f is None:
        if name == OFFICIAL:  # kept with the run, so that the run can be opened again if the list changes later
            for n, d in zip(("auction_pool.csv", *LIST_FILES[1:]), (world.pool, world.price, world.pmf, world.neigh)):
                d.to_csv(Path(work) / n, index=False)
        return {**which, "source": LISTS[name], "rows": int(len(world.pool)), "repriced": False, "unresolved": []}
    d = read_table(f)
    rows, unresolved, no_data = [], [], []
    old = world.pool[world.pool.pid.notna()].copy()
    old["pid"] = old.pid.astype(int)
    old = old.drop_duplicates("pid").set_index("pid")
    for r in d.to_dict("records"):
        m = index.match(r["player_name"], r.get("player_id"), yes(r.get("overseas")), r.get("role", ""))
        if m["pid"] is None:
            (unresolved if m["status"] == "unresolved" else no_data).append(r["player_name"])
            continue
        pid, P = m["pid"], index.pl.loc[m["pid"]]
        base = pd.to_numeric(pd.Series([r.get("base_cr")]), errors="coerce").iloc[0]
        os_ = yes(r.get("overseas"))
        cap = yes(r.get("capped"))
        if pid in old.index:
            x = {**old.loc[pid].to_dict(), "pid": pid}
            if pd.notna(base):
                x["base_cr"], x["base_price_source"], x["base_verified"] = float(base), "official", True
            if os_ is not None:
                x["overseas"] = os_
            if cap is not None:
                x["capped"] = cap
            if pd.notna(r.get("set_no")):
                x["set_no"] = int(r["set_no"])
        else:
            os_ = (not bool(P.indian)) if os_ is None and pd.notna(P.indian) else bool(os_)
            cap = bool(cap) if cap is not None else bool(os_ or P.ipl_matches > 0)
            act = bool(pd.notna(P.last_match) and P.last_match > rc.ACTIVITY_CUTOFF)
            x = {"pid": pid, "list_name": r["player_name"], "nationality": P.nationality, "overseas": os_, "capped": cap, "role": ROLE.get(P.role, "Batter"),
                 "base_cr": float(base) if pd.notna(base) else (MK.MIN_PRICE_CAPPED if cap else MK.MIN_PRICE), "base_price_source": "official" if pd.notna(base) else "unverified_added",
                 "pool_source": "organisers_pool", "age_at_auction": P.age, "pack_name": P.player_name, "batting_type": P.batting_type, "bowling_type": P.bowling_type,
                 "date_of_birth": P.date_of_birth, "last_match": P.last_match, "matches_played": P.matches, "in_data_pack": True, "eligible": True,
                 "base_verified": pd.notna(base), "correction_note": "added from the organisers' pool", "base_unknown": pd.isna(base),
                 "active_12m_raw": act, "active_12m": act, "added_source": "organisers_pool", "registration_confirmed": True, "set_no": r.get("set_no")}
        rows.append(x)
    N = pd.DataFrame(rows).drop_duplicates("pid")
    if str(squad.cfg.get("auction_pool_mode") or "replace") == "add":
        N = pd.concat([world.pool[~world.pool.pid.isin(N.pid)], N], ignore_index=True)
    N["pid"] = N.pid.astype("Int64")
    N = N[[c for c in world.pool.columns if c in N.columns]]
    priced = set(world.price.pid.dropna().astype(int))
    base_old = world.price[world.price.pid.notna()].drop_duplicates("pid").set_index("pid").base_cr
    new = [int(p) for p in N.pid.dropna() if int(p) not in priced]
    moved = [int(p) for p, b in zip(N.pid, N.base_cr) if pd.notna(p) and int(p) in priced and abs(float(base_old[int(p)]) - float(b)) > 1e-9]
    use_pool(world, N)
    N.to_csv(Path(work) / "auction_pool.csv", index=False)
    facts = {**which, "official": False, "source_file": Path(f).name, "source": f"the organisers' pool file ({Path(f).name})", "rows": int(len(N)), "new_players": len(new), "changed_base": len(moved),
             "repriced": bool(new or moved), "unresolved": unresolved, "no_data": no_data}
    if new or moved:
        reprice(world, squad, N, work, log)
    return facts


def use_pool(world, pool):
    world.pool = pool
    for p, o in zip(pool.pid, pool.overseas):
        if pd.notna(p):
            world._base_os[int(p)] = bool(o)


def world_of_run(world, run_dir):
    """The pool and prices that a finished run used: the engine's own, or the organisers' pool saved with the run."""
    d = Path(run_dir) / "1_squad" / "out"
    if (d / "auction_pool.csv").exists():
        use_pool(world, pd.read_csv(d / "auction_pool.csv"))
    if (d / "price_2027.csv").exists():
        world.price, world.pmf = pd.read_csv(d / "price_2027.csv"), pd.read_csv(d / "price_2027_pmf.csv")
    if (d / "neighbours.csv").exists():
        world.neigh = pd.read_csv(d / "neighbours.csv")
    return world


def reprice(world, squad, pool, work, log=print):
    T = world.teams.reset_index().copy()
    i = T.index[T.team == squad.seat][0]
    T.loc[i, ["purse_cr", "open_slots", "open_os_slots"]] = [squad.purse, squad.slots, squad.os_slots]
    T["open_slots"], T["open_os_slots"] = T.open_slots.astype(int), T.open_os_slots.astype(int)
    world.price, world.pmf = price_model(world.root, pool, T, work, log)


def price_model(root, pool, teams, work, log=print):
    """The price steps of the engine (unchanged code) on another pool or other teams, in a folder of their own. Writes price_2027.csv and price_2027_pmf.csv
    to `work`. If every base price is official, the media register of 02.12.2026 must not correct them, so the steps see an empty register."""
    root, ov = Path(root), Path(work) / "price_model"
    if ov.exists():
        unlink_overlay(ov)
    (ov / "s0_setup/out").mkdir(parents=True)
    (ov / "s5_prices/out").mkdir(parents=True)
    official = bool((pool.base_price_source == "official").all())
    for n in ("inputs", "lib", "s5_prices/code") if official else ("inputs", "data", "lib", "s5_prices/code"):
        _link(root / n, ov / n)
    if official:
        shutil.copytree(root / "data", ov / "data")
        (ov / "data" / COPIED).write_text("A copy for this run. The register is empty because every base price is official.", encoding="utf8")
        reg = ov / "data/external/ipl_2027_register_check.csv"
        pd.read_csv(reg).iloc[:0].to_csv(reg, index=False)
    pool.to_csv(ov / "s0_setup/out/pool_2027.csv", index=False)
    teams.to_csv(ov / "s0_setup/out/teams_2027.csv", index=False)
    for f in (root / "s5_prices/out").glob("*.csv"):
        if f.name.startswith(("auction_pid_map", "demand_by_year")):
            shutil.copy2(f, ov / "s5_prices/out" / f.name)
    env = dict(os.environ, RR_ROOT=str(ov), PYTHONHASHSEED="0")
    for s in ("s5_02_features.py", "s5_03_model.py"):
        log(f"price model: {s}")
        p = subprocess.run([sys.executable, "-I", "-X", "utf8", str(ov / "s5_prices/code" / s), str(ov)], cwd=ov, env=env, capture_output=True, text=True, encoding="utf8")
        if p.returncode:
            raise RuntimeError(f"The price model failed in {s}:\n{p.stderr[-2000:]}")
    for n in ("price_2027.csv", "price_2027_pmf.csv"):
        shutil.copy2(ov / "s5_prices/out" / n, Path(work) / n)
    unlink_overlay(ov)
    return pd.read_csv(Path(work) / "price_2027.csv"), pd.read_csv(Path(work) / "price_2027_pmf.csv")


def organiser_scores(squad, index, A):
    """(Series player ID -> score, facts, comparison table). Our own ratings are never replaced: the weight in the config only blends."""
    f = data_file(squad, "organiser_scores_file")
    if f is None:
        return None, {"given": False}, pd.DataFrame()
    d = read_table(f)
    col = next((c for c in ("score", "rating", "points", "value") if c in d.columns), None)
    if col is None:
        num = [c for c in d.columns if c != "player_id" and pd.api.types.is_numeric_dtype(d[c])]
        if not num:
            raise ValueError("The organisers' score file has no numeric score column.")
        col = num[-1]
    out, unresolved = {}, []
    for r in d.to_dict("records"):
        m = index.match(r["player_name"], r.get("player_id"), yes(r.get("overseas")), r.get("role", ""))
        if m["pid"] is None:
            unresolved.append(str(r["player_name"]))
        elif pd.notna(r[col]):
            out[m["pid"]] = float(r[col])
    S = pd.Series(out, dtype=float)
    C = A[A.pid.isin(S.index)][["pid", "list_name", "role_name", "blend_ours", "price"]].copy()
    C["organiser_score"] = C.pid.map(S)
    C["our_rank"] = C.blend_ours.rank(ascending=False, method="min").astype(int)
    C["their_rank"] = C.organiser_score.rank(ascending=False, method="min").astype(int)
    C["rank_gap"] = C.our_rank - C.their_rank
    rho = float(C.blend_ours.corr(C.organiser_score, method="spearman")) if len(C) > 2 else np.nan
    return S, {"given": True, "file": Path(f).name, "column": col, "scored": int(len(S)), "in_pool": int(len(C)), "rank_correlation": rho,
               "weight": float(squad.cfg.get("organiser_weight") or 0), "unresolved": unresolved}, C.sort_values("rank_gap", key=np.abs, ascending=False)
