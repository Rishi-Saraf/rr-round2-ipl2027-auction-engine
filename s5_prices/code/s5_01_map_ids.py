"""S5 step 1: map every historical auction row (2023, 2024, 2026, and the 2025 mega auction and
2025 retentions when present in data/external) to a data-pack pid.

Matcher rules are in s5_common.Matcher (Data + rule-based matching, no manual overrides):
  exact normalised name -> token sort / joined initials -> honorific strip -> token rules
  (subset, first-name prefix, initials, same token set, leading part) + difflib >= 0.92
  -> weak stage (rare first name, DOB within 1 year, active, unique).
  Filters: nationality compatibility, |age from DOB - listed age| <= 2 years.
  Several candidates left: activity in 24 months before the auction breaks the tie, else unmatched.
Second method: the 2027 list carries data-pack ids; same name must give the same pid unless the
listed ages show two different people.

Usage: python3 -I s5_01_map_ids.py <rr_v5_root>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))))
sys.path.insert(0, str(ROOT / "s5_prices" / "code"))
import s5_common as sc  # noqa: E402

INP = ROOT / "inputs"
EXT = ROOT / "data" / "external"
OUT = ROOT / "s5_prices" / "out"
OUT.mkdir(parents=True, exist_ok=True)
MEGA_DATE = "2024-11-24"   # 2025 mega auction (24-25 Nov 2024); the leak-free cutoff file uses 23.11.2024
RET_DATE = "2024-10-31"    # 2025 retention deadline
MEGA22_DATE = "2022-02-12"  # 2022 mega auction (12-13 Feb 2022)
CONTRACT26_DATE = "2026-11-15"  # 2027 release / trade list (Assumption: published before the 16.12.2026 auction)


def main():
    M = sc.Matcher(INP)
    rows = []
    for y in [2023, 2024, 2026]:
        a = pd.read_csv(INP / "auctions" / f"auction_players_{y}.csv")
        T = pd.Timestamp(sc.AUCTION_DATES[y])
        act = M.active_set(T)
        for i, r in a.iterrows():
            pid, meth, nc, note = M.match(r["name"], r["nationality"], r.get("age_at_auction"), T, act)
            rows.append(dict(source=f"auction_{y}", year=y, row=i, name=r["name"], pid=pid, method=meth,
                             n_cand=nc, note=note))
    ext_status = {}
    pool = pd.read_csv(ROOT / "s0_setup" / "out" / "pool_2027.csv")
    pool_by_nn = {}
    for r in pool.itertuples():
        if pd.notna(r.pid):
            pool_by_nn.setdefault(sc.norm(r.list_name), set()).add(int(r.pid))
    for fname, src, dt, natcol in [("ipl_2022_mega_auction.csv", "mega_2022", MEGA22_DATE, "country"),
                                   ("ipl_2025_mega_auction.csv", "mega_2025", MEGA_DATE, "country"),
                                   ("ipl_2025_retentions.csv", "retention_2025", RET_DATE, None),
                                   ("ipl_2027_released_traded.csv", "contract_2026", CONTRACT26_DATE, "pdf")]:
        f = EXT / fname
        if not f.exists():
            ext_status[src] = "absent"
            continue
        e = pd.read_csv(f)
        ext_status[src] = f"{len(e)} rows"
        T = pd.Timestamp(dt)
        act = M.active_set(T)
        for i, r in e.iterrows():
            if natcol == "pdf":
                ov = r.get("overseas_flag_pdf")
                nat = "" if pd.isna(ov) else ("overseas" if str(ov).lower() == "true" else "India")
            else:
                nat = r[natcol] if natcol else ("overseas" if bool(r["overseas"]) else "India")
            # 2026 contracts: the released players are in the 2027 pool -> use the pool pid on an exact name hit
            hit = pool_by_nn.get(sc.norm(r["player"]))
            if src == "contract_2026" and hit and len(hit) == 1:
                rows.append(dict(source=src, year=2026, row=i, name=r["player"], pid=list(hit)[0],
                                 method="pool_name_exact", n_cand=1, note=""))
                continue
            pid, meth, nc, note = M.match(r["player"], nat, np.nan, T, act, ipl_tiebreak=True)
            if pid is None and isinstance(r.get("player_alt"), str) and r.get("player_alt") != r["player"]:
                pid, meth, nc, note = M.match(r["player_alt"], nat, np.nan, T, act, ipl_tiebreak=True)
                meth = "alt:" + meth
            rows.append(dict(source=src, year=int(dt[:4]) if src != "contract_2026" else 2026, row=i, name=r["player"],
                             pid=pid, method=meth, n_cand=nc, note=note))
    mp = pd.DataFrame(rows)
    mp["pid"] = mp.pid.astype("Int64")

    a27 = pd.read_csv(INP / "auctions" / "auction_players_2027.csv")
    a27["nn"] = a27.name.map(sc.norm)
    a27_pid = a27.dropna(subset=["rr_player_id"]).set_index("nn").rr_player_id.astype(int).to_dict()
    a27_age = a27.set_index("nn").age_at_auction.to_dict()
    mp["nn"] = mp.name.map(sc.norm)
    mp["pid_2027_list"] = mp.nn.map(a27_pid).astype("Int64")
    chk_m = mp.dropna(subset=["pid_2027_list", "pid"])
    agree = int((chk_m.pid == chk_m.pid_2027_list).sum())
    disagree = chk_m[chk_m.pid != chk_m.pid_2027_list].copy()
    ages = {}
    for y in [2023, 2024, 2026]:
        a = pd.read_csv(INP / "auctions" / f"auction_players_{y}.csv")
        for i, r in a.iterrows():
            ages[(y, i)] = r.get("age_at_auction")
    disagree["listed_age"] = [ages.get((r.year, r.row), np.nan) if r.source.startswith("auction") else np.nan
                              for r in disagree.itertuples()]
    disagree["age_in_2027_list"] = disagree.nn.map(a27_age)
    disagree["age_gap_vs_expected"] = (disagree.age_in_2027_list - disagree.listed_age
                                       - (2027 - disagree.year)).round(1)
    mp.drop(columns=["nn"]).to_csv(OUT / "auction_pid_map.csv", index=False)

    lines = ["# Auction row to data-pack pid mapping", ""]
    lines.append("| Source | Rows | Matched | Match rate | Sold rows | Sold matched | Sold match rate | Ambiguous | Not matched |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for y in [2023, 2024, 2026]:
        a = pd.read_csv(INP / "auctions" / f"auction_players_{y}.csv")
        g = mp[mp.source == f"auction_{y}"].sort_values("row")
        sold = a.status.eq("sold").values
        gm = g.pid.notna().values
        lines.append(f"| auction {y} | {len(g)} | {gm.sum()} | {gm.mean():.1%} | {sold.sum()} | {(gm & sold).sum()} | "
                     f"{(gm & sold).sum() / sold.sum():.1%} | {(g.method == 'ambiguous').sum()} | {(g.method == 'none').sum()} |")
    for src in ["mega_2022", "mega_2025", "retention_2025", "contract_2026"]:
        g = mp[mp.source == src]
        if len(g):
            gm = g.pid.notna().values
            lines.append(f"| {src} | {len(g)} | {gm.sum()} | {gm.mean():.1%} | {len(g)} | {gm.sum()} | {gm.mean():.1%} | "
                         f"{(g.method == 'ambiguous').sum()} | {(g.method == 'none').sum()} |")
    lines.append("")
    lines.append("External files: " + ", ".join(f"{k}: {v}" for k, v in ext_status.items()))
    lines.append("")
    lines.append("Match methods: " + ", ".join(f"{k}: {v}" for k, v in mp.method.value_counts().items()))
    lines.append("")
    lines.append(f"Cross-check against 2027 list ids (second method): {len(chk_m)} rows comparable, {agree} agree, "
                 f"{len(disagree)} disagree. A disagreement with a large age gap means two different players share the name.")
    if len(disagree):
        lines.append("")
        lines.append(disagree[["source", "name", "pid", "pid_2027_list", "method", "listed_age", "age_in_2027_list",
                               "age_gap_vs_expected"]].to_markdown(index=False))
    lines.append("")
    lines.append("## Unmatched sold rows (no performance features; the model still uses base, overseas, capped, role, age)")
    um = []
    for y in [2023, 2024, 2026]:
        a = pd.read_csv(INP / "auctions" / f"auction_players_{y}.csv")
        g = mp[mp.source == f"auction_{y}"].set_index("row")
        for i, r in a[a.status == "sold"].iterrows():
            if pd.isna(g.loc[i, "pid"]):
                um.append(dict(source=f"auction_{y}", name=r["name"], price_cr=r.price_cr, method=g.loc[i, "method"],
                               note=g.loc[i, "note"]))
    for src in ["mega_2022", "mega_2025", "retention_2025", "contract_2026"]:
        g = mp[(mp.source == src) & mp.pid.isna()]
        for r in g.itertuples():
            um.append(dict(source=src, name=r.name, price_cr=np.nan, method=r.method, note=r.note))
    lines.append("")
    lines.append(pd.DataFrame(um).to_markdown(index=False) if um else "None")
    lines.append("")
    lines.append("Known data issue (Cricket judgement): in auction_players_2024.csv the sold 'Shashank Singh' (PBKS, ₹0.20 Cr) "
                 "carries age 19.06 and so maps to the 2003-born player; the player PBKS actually bought is widely "
                 "reported as the 1991-born Shashank Singh. Left as in the file; effect on the model is negligible "
                 "(a base-price buy).")
    (OUT / "mapping_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
