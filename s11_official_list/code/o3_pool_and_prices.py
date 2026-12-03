"""The auction pool, prices and look-alikes of the official list, in the format of the Round 2 files. No Round 2 file is changed.

  pool        the 282 players of the list, with their official reserve price, capped status and set number
  prices      the engine's own price steps (unchanged code) on this pool. The purses and slots are those of the ten real teams
  look-alikes the engine's own role steps (unchanged code) on this pool. Only the table of look-alikes is taken from them; the roles must not change

Writes out/pool_2027.csv, price_2027.csv, price_2027_pmf.csv, neighbours.csv and POOL_AND_PRICES.md.

    .venv/Scripts/python -X utf8 s11_official_list/code/o3_pool_and_prices.py"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("RR_ROOT", str(ROOT))
sys.path[:0] = [str(ROOT), str(ROOT / "lib"), str(ROOT / "s5_prices" / "code")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ipl_rules as IR  # noqa: E402
import rr_common as rc  # noqa: E402
import squad_pool as SP  # noqa: E402
from name_match import AUCTION, NameIndex  # noqa: E402

OUT = ROOT / "s11_official_list/out"


def build_pool():
    D = pd.read_csv(OUT / "official_list_matched.csv", keep_default_na=False)
    pl = NameIndex(ROOT).pl
    rows = []
    for r in D.itertuples():
        p = int(r.pid) if str(r.pid) else None
        P = pl.loc[p] if p else None
        act = bool(p and pd.notna(P.last_match) and P.last_match > rc.ACTIVITY_CUTOFF)
        rows.append({"pid": p, "list_name": r.player_name, "nationality": r.country, "overseas": r.overseas, "capped": r.capped, "role": r.role, "base_cr": r.base_cr, "base_price_source": "official",
                     "pool_source": "official_list_2027", "age_at_auction": round((AUCTION - pd.Timestamp(r.date_of_birth)).days / 365.25, 2), "pack_name": P.player_name if p else None,
                     "batting_type": P.batting_type if p else None, "bowling_type": P.bowling_type if p else None, "date_of_birth": r.date_of_birth, "last_match": P.last_match if p else None,
                     "matches_played": P.matches if p else 0, "in_data_pack": bool(p), "eligible": True, "base_verified": True, "correction_note": "", "base_unknown": False, "active_12m_raw": act,
                     "active_12m": act, "added_source": "", "registration_confirmed": True, "list_no": r.list_no, "set_no": r.set_no, "set_name": r.set, "team_2026": r.team_2026})
    N = pd.DataFrame(rows)
    N["pid"] = N.pid.astype("Int64")
    return N


def look_alikes(pool):
    """(look-alikes, number of roles that differ from the Round 2 roles)."""
    ov = Path(tempfile.mkdtemp()) / "roles"
    (ov / "s0_setup/out").mkdir(parents=True)
    shutil.copytree(ROOT / "s2_roles/out", ov / "s2_roles/out")
    links = ("inputs", "data", "lib", "upstream", "s1_features", "s2_roles/code")
    for n in links:
        SP._link(ROOT / n, ov / n)
    try:
        pool.to_csv(ov / "s0_setup/out/pool_2027.csv", index=False)
        shutil.copy2(ROOT / "s0_setup/out/rr_retained.csv", ov / "s0_setup/out")
        env = dict(os.environ, RR_ROOT=str(ov), PYTHONHASHSEED="0")
        for s in ("s2_02_roles.py", "s2_03_outputs.py"):
            p = subprocess.run([sys.executable, "-I", "-X", "utf8", str(ov / "s2_roles/code" / s), str(ov)], cwd=ov, env=env, capture_output=True, text=True, encoding="utf8")
            assert p.returncode == 0, p.stderr[-3000:]
        key = ["pid", "role_id"]
        a, b = (pd.read_csv(x / "s2_roles/out/roles.csv")[key].sort_values(key).reset_index(drop=True) for x in (ROOT, ov))
        diff = len(pd.concat([a, b]).drop_duplicates(keep=False))
        return pd.read_csv(ov / "s2_roles/out/neighbours.csv"), diff
    finally:
        for n in links:
            q = ov / n
            if q.exists():
                os.rmdir(q) if os.name == "nt" else os.unlink(q)
        shutil.rmtree(ov.parent, ignore_errors=True)


def main():
    t0 = time.time()
    N = build_pool()
    N.to_csv(OUT / "pool_2027.csv", index=False)
    T = pd.read_csv(ROOT / "s0_setup/out/teams_2027.csv")
    price, pmf = SP.price_model(ROOT, N, T, OUT)
    t1 = time.time()
    nb, role_diff = look_alikes(N)
    nb.to_csv(OUT / "neighbours.csv", index=False)
    old = pd.read_csv(ROOT / "s5_prices/out/price_2027.csv")
    both = price[price.pid.notna()].merge(old[old.pid.notna()], on="pid", suffixes=("", "_old"))
    both["change"] = both.expected_price - both.expected_price_old
    g = pmf.groupby("list_name").prob_if_sold.sum()
    grid_ok = all(abs(IR.snap_up(r.price_cr, b) - r.price_cr) < 1e-9 for r, b in zip(pmf.itertuples(), pmf.list_name.map(price.drop_duplicates("list_name").set_index("list_name").base_cr)))
    m2 = (pmf.price_cr * pmf.prob_if_sold).groupby(pmf.list_name).sum()
    m1 = price.set_index("list_name").mean_price_if_sold
    money = float((price.p_sold * price.mean_price_if_sold).sum())
    sold, sold_old = float(price.p_sold.sum()), float(old.p_sold.sum())
    act = N[N.active_12m]
    ch = [("Every player on the list is priced", len(price) == len(N) == 282, f"{len(price)} of {len(N)}"),
          ("The price step used the official reserve prices", bool(np.allclose(price.base_cr.to_numpy(float), N.base_cr.to_numpy(float))), "all 282 equal to the list"),
          ("The chances of each player's prices add up to 1", bool((g - 1).abs().max() < 1e-4), f"largest error {(g - 1).abs().max():.6f}"),
          ("Every price is on the bid ladder", bool(grid_ok), f"{len(pmf):,} prices"),
          ("Mean price, worked out again from the chances", bool((m1 - m2.reindex(m1.index)).abs().max() < 0.02), f"largest gap ₹{(m1 - m2.reindex(m1.index)).abs().max():.3f} crore"),
          ("Expected number of sales", bool(abs(sold - sold_old) < 0.5), f"{sold:.1f} (Round 2 pool: {sold_old:.1f}; {int(T.open_slots.sum())} open slots)"),
          ("The roles of the players do not change with the pool", role_diff == 0, f"{role_diff} differences in {len(pd.read_csv(ROOT / 's2_roles/out/roles.csv')):,} rows"),
          ("Every look-alike is on the list", set(nb.nb_pid.astype(int)) <= set(act.pid.astype(int)), f"{nb.nb_pid.nunique()} different players")]
    L = ["# Pool and prices of the official list", "", "The pool is Data. The prices are Model. Money is in ₹ crore.", "",
         f"- {len(N)} players are on the list. {int(N.pid.notna().sum())} have a record in the data pack, and {len(act)} of them played a T20 match in the 12 months to 26.11.2026 (our activity rule). Plans choose from these {len(act)} ({int(act.overseas.sum())} overseas).",
         f"- Expected money spent if each player sells at his mean price: ₹{money:.2f} crore. The ten purses hold ₹{T.purse_cr.sum():.2f} crore.",
         f"- For the {len(both)} players who were also in the Round 2 pool, the expected price changed by ₹{both.change.median():+.2f} crore at the median, between ₹{both.change.min():+.2f} and ₹{both.change.max():+.2f} crore. The chance of a sale rose from {both.p_sold_old.mean():.0%} to {both.p_sold.mean():.0%} on average, because fewer players compete for the same slots.", "",
         "| Check | Result | Status |", "|---|---|---|"] + [f"| {a} | {c} | {'PASS' if b else 'FAIL'} |" for a, b, c in ch]
    top = price.sort_values("expected_price", ascending=False).head(25).merge(old[["pid", "expected_price"]].rename(columns={"expected_price": "old"}).dropna().drop_duplicates("pid"), on="pid", how="left").merge(N[["list_name", "set_name"]], on="list_name", how="left")
    L += ["", "## The 25 dearest players (Model)", "", "| Player | Set | Reserve price | Expected price | Round 2 expected price | Chance of a sale |", "|---|---|---|---|---|---|"]
    L += [f"| {r.list_name} | {r.set_name} | {r.base_cr:.2f} | {r.expected_price:.2f} | {'' if pd.isna(r.old) else f'{r.old:.2f}'} | {r.p_sold:.0%} |" for r in top.itertuples()]
    c = both.reindex(both.change.abs().sort_values(ascending=False).index).head(12)
    L += ["", "## Largest changes from the Round 2 prices (Model)", "", "| Player | Reserve price before and now | Expected price before and now |", "|---|---|---|"]
    L += [f"| {r.list_name} | {r.base_cr_old:.2f}, {r.base_cr:.2f} | {r.expected_price_old:.2f}, {r.expected_price:.2f} |" for r in c.itertuples()]
    L += ["", f"Time: prices {t1 - t0:.0f} s, look-alikes {time.time() - t1:.0f} s.", ""]
    (OUT / "POOL_AND_PRICES.md").write_text("\n".join(L), encoding="utf8", newline="\n")
    print("\n".join(L))
    assert all(b for _, b, _ in ch)


if __name__ == "__main__":
    main()
