"""S5 step 2: leak-free features for every auction row (2023, 2024, 2026, the 2025 mega auction
sold rows) and every 2027 pool row.

For an auction on date T only deliveries / XIs with match_date < T are used (asserted per row).
Windows: W12 = [T - 365 days, T). Each W12 holds exactly one IPL season (the one before T).

Tiers (Assumption, weights only scale the tier-weighted value features):
  IPL 1.0 | T20I between two full members 1.0 | other T20I 0.5 | SMAT / Emerging / Rising Stars 0.6
  | state leagues and warm-ups (OTHER T20) 0.4
Values are "runs above the competition average" (sum counts, then divide):
  batting  bat_raa  = sum_w [runs - rpb_comp * balls_faced]
  bowling  bowl_rs  = sum_w [rpb_bowl_comp * legal_balls - runs_conceded]
           bowl_wka = sum_w [wickets - wpb_comp * legal_balls]
  value    = bat_raa + bowl_rs + R * bowl_wka,  R = runs per wicket in the window (Data)
Rules from PLAN: innings 1-2; wide = 'wide'; no-ball = 'Overstep' or 'other'; batter runs = runs;
bowler runs = runs + extras1_runs on wides/no-balls; bowler wicket = Caught, Bowled, LBW, Stump, Hit Wicket.

Last contract price: most recent sold price before T from auction files (2023, 2024, 2026),
the 2025 mega auction and the 2025 retentions (data/external, if present).

Usage: python3 -I s5_02_features.py <rr_v5_root>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))))
sys.path.insert(0, str(ROOT / "s5_prices" / "code"))
import s5_common as sc  # noqa: E402

INP = ROOT / "inputs"
DP = INP / "data_pack"
EXT = ROOT / "data" / "external"
OUT = ROOT / "s5_prices" / "out"
FULL = {"india", "australia", "england", "south africa", "new zealand", "pakistan", "sri lanka", "west indies",
        "bangladesh", "afghanistan", "ireland", "zimbabwe"}
TIER_W = {"IPL": 1.0, "INT_FULL": 1.0, "INT_ASSOC": 0.5, "DOM_A": 0.6, "DOM_B": 0.4}
MEGA_DATE = "2024-11-24"
RET_DATE = "2024-10-31"
MEGA22_DATE = "2022-02-12"
CONTRACT26_DATE = "2026-11-15"   # Assumption: 2027 release/trade list known before the 16.12.2026 auction
WKT_TYPES = {"Caught", "Bowled", "LBW", "Stump", "Hit Wicket"}


def load_balls():
    m = pd.read_csv(DP / "matches.csv", usecols=["match_id", "comp_id", "match_date", "home_team", "away_team"])
    m["match_date"] = pd.to_datetime(m.match_date)
    c = pd.read_csv(DP / "comps.csv")
    m = m.merge(c[["comp_id", "comp_name", "match_format"]], on="comp_id", how="left")

    def tier(r):
        if str(r.comp_name).startswith("IPL"):
            return "IPL"
        if r.match_format == "T20I":
            h, a = sc.norm(r.home_team), sc.norm(r.away_team)
            return "INT_FULL" if (h in FULL and a in FULL) else "INT_ASSOC"
        if r.match_format == "T20":
            return "DOM_A"
        return "DOM_B"
    m["tier"] = m.apply(tier, axis=1)
    cols = ["match_id", "innings", "striker_id", "bowler_id", "runs", "extras_type", "extras1_runs", "dismissal_type"]
    b = pd.read_csv(DP / "ball_by_ball (1).csv", usecols=cols)
    b = b[b.innings.isin([1, 2])].copy()
    wide = b.extras_type.eq("wide")
    nb = b.extras_type.isin(["Overstep", "other"])
    b["bat_ball"] = (~wide).astype(int)
    b["legal"] = (~wide & ~nb).astype(int)
    b["bowl_runs"] = b.runs + np.where(wide | nb, b.extras1_runs.fillna(0), 0)
    b["bowl_wkt"] = b.dismissal_type.isin(WKT_TYPES).astype(int)
    b["any_wkt"] = b.dismissal_type.notna().astype(int)
    b = b.merge(m[["match_id", "comp_id", "match_date", "tier"]], on="match_id", how="left")
    xi = pd.read_csv(DP / "playing_eleven.csv", usecols=["match_id", "player_id", "is_played"])
    xi = xi[xi.is_played.astype(str).str.lower() == "true"].merge(m[["match_id", "comp_id", "match_date", "tier", "comp_name"]],
                                                                   on="match_id", how="left")
    return b, xi, m


def perf_at(T, b, xi, m):
    """Per-pid features from data strictly before T."""
    T = pd.Timestamp(T)
    lo = T - pd.Timedelta(days=365)
    w = b[(b.match_date < T) & (b.match_date >= lo)].copy()
    x = xi[(xi.match_date < T) & (xi.match_date >= lo)]
    # comp baselines inside the window
    g = w.groupby("comp_id").agg(r=("runs", "sum"), bb=("bat_ball", "sum"), br=("bowl_runs", "sum"),
                                 lg=("legal", "sum"), wk=("bowl_wkt", "sum"))
    g["rpb"] = g.r / g.bb
    g["brpb"] = g.br / g.lg
    g["wpb"] = g.wk / g.lg
    R = w.runs.sum() / max(w.any_wkt.sum(), 1)  # runs per wicket in the window
    w = w.join(g[["rpb", "brpb", "wpb"]], on="comp_id")
    w["tw"] = w.tier.map(TIER_W)
    w["raa"] = w.runs - w.rpb * w.bat_ball
    w["rs"] = w.brpb * w.legal - w.bowl_runs
    w["wka"] = w.bowl_wkt - w.wpb * w.legal
    for c in ["raa", "rs", "wka", "bat_ball", "legal", "bowl_wkt"]:
        w[c + "_w"] = w[c] * w.tw
    bat = w.groupby("striker_id").agg(bat_balls=("bat_ball", "sum"), bat_balls_w=("bat_ball_w", "sum"),
                                      bat_raa_w=("raa_w", "sum"))
    bowl = w.groupby("bowler_id").agg(bowl_legal=("legal", "sum"), bowl_legal_w=("legal_w", "sum"),
                                      bowl_rs_w=("rs_w", "sum"), bowl_wkt_w=("bowl_wkt_w", "sum"),
                                      bowl_wka_w=("wka_w", "sum"))
    ipl = w[w.tier == "IPL"]
    ibat = ipl.groupby("striker_id").agg(ipl_bat_balls=("bat_ball", "sum"), ipl_bat_raa=("raa", "sum"))
    ibowl = ipl.groupby("bowler_id").agg(ipl_bowl_legal=("legal", "sum"), ipl_bowl_rs=("rs", "sum"),
                                         ipl_wka=("wka", "sum"), ipl_wkts=("bowl_wkt", "sum"))
    mx = x.groupby(["player_id", "tier"]).match_id.nunique().unstack(fill_value=0)
    for t in TIER_W:
        if t not in mx:
            mx[t] = 0
    mx = mx.rename(columns={"IPL": "m_ipl", "INT_FULL": "m_t20i_full", "INT_ASSOC": "m_t20i_assoc",
                            "DOM_A": "m_dom_a", "DOM_B": "m_dom_b"})
    mx["m_all"] = mx[["m_ipl", "m_t20i_full", "m_t20i_assoc", "m_dom_a", "m_dom_b"]].sum(axis=1)
    f = mx.join(bat, how="outer").join(bowl, how="outer").join(ibat, how="outer").join(ibowl, how="outer").fillna(0)
    f["value_w"] = f.bat_raa_w + f.bowl_rs_w + R * f.bowl_wka_w
    f["ipl_value"] = f.ipl_bat_raa + f.ipl_bowl_rs + R * f.ipl_wka
    f["bat_raa_rate"] = f.bat_raa_w / (f.bat_balls_w + 60)       # shrunk per-ball rates (k = 60)
    f["bowl_rs_rate"] = (f.bowl_rs_w + R * f.bowl_wka_w) / (f.bowl_legal_w + 60)
    # previous IPL season (the one before the IPL inside W12); NaN when that season is before the pack
    ipl_comps = m[m.comp_name.str.startswith("IPL", na=False)].groupby("comp_id").match_date.max()
    done = ipl_comps[ipl_comps < T].sort_values()
    prev_m = pd.Series(dtype=float)
    if len(done) >= 2:
        pc = done.index[-2]
        prev_m = xi[xi.comp_id == pc].groupby("player_id").match_id.nunique()
    f["m_ipl_prev"] = prev_m.reindex(f.index).fillna(0) if len(done) >= 2 else np.nan
    # recency
    xa = xi[xi.match_date < T]
    last = xa.groupby("player_id").match_date.max()
    f = f.reindex(f.index.union(last.index))
    num = [c for c in f.columns if c != "m_ipl_prev"]
    f[num] = f[num].fillna(0)
    if len(done) >= 2:
        f["m_ipl_prev"] = prev_m.reindex(f.index).fillna(0)
    f["days_since_last"] = ((T - last.reindex(f.index)).dt.days).clip(upper=730).fillna(730)
    f["max_date_used"] = xa.groupby("player_id").match_date.max().reindex(f.index)
    f.index.name = "pid"
    f.attrs["R"] = R
    f.attrs["window_max_date"] = w.match_date.max()
    return f


def price_history(mp):
    """Price events (pid or name key, date, price, type)."""
    ev = []
    for y in [2023, 2024, 2026]:
        a = pd.read_csv(INP / "auctions" / f"auction_players_{y}.csv")
        g = mp[mp.source == f"auction_{y}"].set_index("row")
        for i, r in a.iterrows():
            ev.append(dict(pid=g.loc[i, "pid"], nn=sc.norm(r["name"]), os=bool(r.overseas),
                           date=pd.Timestamp(sc.AUCTION_DATES[y]), price=r.price_cr if r.status == "sold" else np.nan,
                           base=r.base_cr, typ="auction" if r.status == "sold" else "unsold", src=f"auction_{y}",
                           capped=bool(r.capped)))
    for fname, src, dt, pc, typ in [("ipl_2022_mega_auction.csv", "mega_2022", MEGA22_DATE, "price_cr", "mega"),
                                    ("ipl_2025_mega_auction.csv", "mega_2025", MEGA_DATE, "price_cr", "mega"),
                                    ("ipl_2025_retentions.csv", "retention_2025", RET_DATE, "retention_price_cr", "retention"),
                                    ("ipl_2027_released_traded.csv", "contract_2026", CONTRACT26_DATE, "contract_2026_cr", "contract")]:
        f = EXT / fname
        if not f.exists():
            continue
        e = pd.read_csv(f)
        g = mp[mp.source == src].set_index("row")
        for i, r in e.iterrows():
            if src == "contract_2026":
                ov = r.get("overseas_flag_pdf")
                os_ = str(ov).lower() == "true"
                t = "release_contract" if r["status"] == "released" else "trade_contract"
            else:
                os_, t = bool(r.overseas), typ
            ev.append(dict(pid=g.loc[i, "pid"], nn=sc.norm(r["player"]), os=os_, date=pd.Timestamp(dt),
                           price=r[pc], base=r.get("base_cr", np.nan), typ=t, src=src,
                           capped=(str(r["capped"]) == "True") if "capped" in r.index else np.nan))
    ev = pd.DataFrame(ev)
    ev["pid"] = ev.pid.astype("Int64")
    return ev


def last_price(ev, pid, nn, os_, T):
    T = pd.Timestamp(T)
    e = ev[ev.date < T]
    if pd.notna(pid):
        h = e[e.pid == pid]
        key = "pid"
        if len(h) == 0:
            h = e[(e.pid.isna()) & (e.nn == nn) & (e.os == os_)]
            key = "name"
    else:
        h = e[(e.nn == nn) & (e.os == os_) & e.pid.isna()]
        key = "name"
    sold = h[h.price.notna()].sort_values("date")
    uns = h[h.typ == "unsold"].sort_values("date")
    out = dict(lp=np.nan, lp_type="", lp_src="", lp_key="", unsold_since_last=0, n_prev_unsold=len(uns),
               capped_before=int(((h.capped == True) & h.src.isin(["mega_2022", "mega_2025"])).any()))  # noqa: E712
    # capped at an earlier MEGA auction (two-source files); mini-auction files' capped flags are noisy
    if len(sold):
        s = sold.iloc[-1]
        out.update(lp=s.price, lp_type=s.typ, lp_src=s.src, lp_key=key)
        out["unsold_since_last"] = int((uns.date > s.date).any())
    return out


def apply_register(pool):
    """2027 register corrections (data/external/ipl_2027_register_check.csv, lead's message of 02.12.2026):
    official bases reported by 2+ outlets; five-year-rule uncapped players; Ben Duckett ineligible;
    base unverified for TBA / not-reported rows."""
    pool = pool.copy()
    pool["capped_list_original"] = pool.capped
    pool["base_list_original"] = pool.base_cr
    pool["base_status"] = np.where(pool.base_price_source == "official", "official_list", "provisional_default")
    # S0b additions (lead, 02.12.2026): released players with unknown base -> base-free model; domestic adds keep the 0.30 default
    if "added_source" in pool.columns:
        rel_add = pool.added_source.astype(str).str.startswith("released")
        pool.loc[rel_add, "base_status"] = "unverified_added_released"
    pool["eligible"] = pool["eligible"].astype(bool) if "eligible" in pool else True   # S0 (Lead) column when present
    pool["register_note"] = pool["correction_note"].fillna("").str.strip("; ") if "correction_note" in pool else ""
    f = EXT / "ipl_2027_register_check.csv"
    if not f.exists():
        return pool
    rg = pd.read_csv(f)
    rg["nn"] = rg.list_name.map(sc.norm)
    pnn = pool.list_name.map(sc.norm)
    for r in rg.itertuples():
        idx = pool.index[pnn == r.nn]
        if len(idx) == 0:   # e.g. 'William Orourke' vs 'Will O'Rourke'
            def k3(x):  # first-name prefix + joined surname: 'william orourke' ~ 'will o rourke'
                t = x.split()
                return (t[0][:3], "".join(t[1:])) if len(t) >= 2 else (x, "")
            cand = [i for i, n in pnn.items() if k3(n) == k3(r.nn)]
            if len(cand) != 1:
                cand = [i for i, n in pnn.items() if sc.prefix_match(r.nn, n) or sc.subset_match(r.nn, n)
                        or n.replace(" ", "") == r.nn.replace(" ", "")]
            idx = pd.Index(cand)
        if len(idx) != 1:
            continue
        i = idx[0]
        notes = []
        if r.base_status == "reported_2plus_sources" and pd.notna(r.official_base_cr):
            if abs(pool.at[i, "base_cr"] - r.official_base_cr) > 1e-9:
                notes.append(f"base {pool.at[i, 'base_cr']:.2f} -> {r.official_base_cr:.2f} (register, 2+ sources)")
            pool.at[i, "base_cr"] = r.official_base_cr
            pool.at[i, "base_status"] = "register_2plus_sources"
        elif pool.at[i, "base_price_source"] != "official":
            pool.at[i, "base_status"] = "unverified_" + str(r.base_status)
        if r.base_status == "reported_2plus_sources" and not notes:
            notes.append(f"base {r.official_base_cr:.2f} confirmed (register, 2+ sources)")
        if isinstance(r.official_capped, (bool, np.bool_)) or str(r.official_capped) in ("True", "False"):
            oc = str(r.official_capped) == "True"
            if bool(pool.at[i, "capped"]) != oc:
                notes.append(f"capped {bool(pool.at[i, 'capped'])} -> {oc} (register)")
            elif not oc and str(r.pool_capped) == "True":
                notes.append("uncapped for 2027 under the five-year rule (register; pool already corrected)")
            elif not oc:
                notes.append("uncapped for 2027 (register)")
            pool.at[i, "capped"] = oc
        if str(r.base_status).startswith(("TBA", "not_rep")):
            notes.append(f"base {str(r.base_status)}: provisional {pool.at[i, 'base_cr']:.2f} not verified")
        if sc.norm(r.list_name) == "ben duckett":
            pool.at[i, "eligible"] = False
            notes.append("INELIGIBLE (not on official release list; two-season ban reported)")
        prev = pool.at[i, "register_note"]
        pool.at[i, "register_note"] = "; ".join([x for x in [prev] + notes if x])
    return pool


def main():
    b, xi, m = load_balls()
    mp = pd.read_csv(OUT / "auction_pid_map.csv")
    mp["pid"] = mp.pid.astype("Int64")
    ev = price_history(mp)
    pl = pd.read_csv(DP / "players.csv")
    dob = pd.to_datetime(pl.date_of_birth, errors="coerce")
    dob = dob.where(dob.dt.year > 1950)
    dob_by = pd.Series(dob.values, index=pl.player_id)

    # demand: purse per open slot (known before each auction)
    at = pd.read_csv(INP / "auctions" / "auction_teams.csv")
    dem = at.groupby("year").agg(purse=("purse_before_cr", "sum"), slots=("slots_before", "sum"),
                                 os_slots=("overseas_before", lambda s: 0))
    os_open = at.assign(o=8 - at.overseas_before).groupby("year").o.sum()
    dem["os_slots"] = os_open
    t27 = pd.read_csv(ROOT / "s0_setup" / "out" / "teams_2027.csv")
    dem.loc[2027] = [t27.purse_cr.sum(), t27.open_slots.sum(), t27.open_os_slots.sum()]
    dem["pps"] = dem.purse / dem.slots
    dem.to_csv(OUT / "demand_by_year.csv")

    rows = []
    perf_cache = {}
    leak = []
    srcs = [(y, f"auction_{y}") for y in [2023, 2024, 2026]]
    for y, src in srcs:
        T = pd.Timestamp(sc.AUCTION_DATES[y])
        f = perf_at(T, b, xi, m)
        perf_cache[src] = f
        leak.append(dict(source=src, cutoff=T.date(), window_max=f.attrs["window_max_date"].date(),
                         max_any_used=f.max_date_used.max().date(), R=round(f.attrs["R"], 2)))
        a = pd.read_csv(INP / "auctions" / f"auction_players_{y}.csv")
        g = mp[mp.source == src].set_index("row")
        for i, r in a.iterrows():
            pid = g.loc[i, "pid"]
            d = dict(src=src, year=y, T=T, name=r["name"], pid=pid, overseas=int(bool(r.overseas)),
                     capped=int(bool(r.capped)), role=r.role, base_cr=r.base_cr,
                     sold=int(r.status == "sold"), price_cr=r.price_cr if r.status == "sold" else np.nan,
                     age_list=r.age_at_auction, map_method=g.loc[i, "method"])
            rows.append((d, f))
    # 2025 mega auction (sold rows only; price model training option)
    fm = EXT / "ipl_2025_mega_auction.csv"
    if fm.exists():
        T = pd.Timestamp(MEGA_DATE)
        f = perf_at(T, b, xi, m)
        perf_cache["mega_2025"] = f
        leak.append(dict(source="mega_2025", cutoff=T.date(), window_max=f.attrs["window_max_date"].date(),
                         max_any_used=f.max_date_used.max().date(), R=round(f.attrs["R"], 2)))
        e = pd.read_csv(fm)
        g = mp[mp.source == "mega_2025"].set_index("row")
        for i, r in e.iterrows():
            d = dict(src="mega_2025", year=2025, T=T, name=r["player"], pid=g.loc[i, "pid"],
                     overseas=int(bool(r.overseas)), capped=int(bool(r.capped)), role=r.role, base_cr=r.base_cr,
                     sold=1, price_cr=r.price_cr, age_list=np.nan, map_method=g.loc[i, "method"])
            rows.append((d, f))
    # 2027 pool
    T = pd.Timestamp(sc.AUCTION_DATES[2027])
    f = perf_at(T, b, xi, m)
    perf_cache["pool_2027"] = f
    leak.append(dict(source="pool_2027", cutoff=T.date(), window_max=f.attrs["window_max_date"].date(),
                     max_any_used=f.max_date_used.max().date(), R=round(f.attrs["R"], 2)))
    pool = pd.read_csv(ROOT / "s0_setup" / "out" / "pool_2027.csv")
    pool = apply_register(pool)
    M = sc.Matcher(INP)
    act27 = M.active_set(T)
    for i, r in pool.iterrows():
        pid = int(r.pid) if pd.notna(r.pid) else pd.NA
        how = "pool_pid"
        if pd.isna(r.pid):   # S0 left 14 rows without pid: try the S5 matcher (features only; S0 pid untouched)
            mpid, mm, _, _ = M.match(r.list_name, r.nationality, r.age_at_auction, T, act27)
            if mpid is not None:
                pid, how = mpid, f"s5_matcher:{mm}"
            else:
                how = "none"
        d = dict(src="pool_2027", year=2027, T=T, name=r.list_name, pid=pid, overseas=int(bool(r.overseas)),
                 capped=int(bool(r.capped)), role=r.role, base_cr=r.base_cr, sold=np.nan, price_cr=np.nan,
                 age_list=r.age_at_auction, map_method=how, pool_pid=r.pid,
                 base_price_source=r.base_price_source, pool_source=r.pool_source, active_12m=r.active_12m,
                 base_status=r.base_status, eligible=r.eligible, register_note=r.register_note,
                 capped_list_original=r.capped_list_original, base_list_original=r.base_list_original)
        rows.append((d, f))

    recs = []
    feat_cols = None
    for d, f in rows:
        pid = d["pid"]
        if pd.notna(pid) and int(pid) in f.index:
            fv = f.loc[int(pid)].to_dict()
            d["in_pack_window"] = 1
        else:
            fv = {c: (730 if c == "days_since_last" else (np.nan if c in ("m_ipl_prev", "max_date_used") else 0))
                  for c in f.columns}
            if "m_ipl_prev" in f.columns and f["m_ipl_prev"].notna().any():
                fv["m_ipl_prev"] = 0
            d["in_pack_window"] = 0
        feat_cols = list(f.columns)
        d.update(fv)
        # age: DOB from pack if valid, else listed age
        dd = dob_by.get(int(pid)) if pd.notna(pid) else pd.NaT
        if isinstance(dd, pd.Series):
            dd = dd.iloc[0]
        d["age"] = (d["T"] - dd).days / 365.25 if pd.notna(dd) else d["age_list"]
        lp = last_price(ev, pid, sc.norm(d["name"]), bool(d["overseas"]), d["T"])
        d.update(lp)
        d["pps"] = dem.loc[d["year"], "pps"] if d["year"] in dem.index else np.nan
        recs.append(d)
    X = pd.DataFrame(recs)
    X["pid"] = X.pid.astype("Int64")
    X["max_date_used"] = pd.to_datetime(X.max_date_used)
    # leak assertion: no row uses data on/after its auction date
    bad = X[X.max_date_used.notna() & (X.max_date_used >= X["T"])]
    assert len(bad) == 0, f"leak: {len(bad)} rows use data on/after T"
    X.to_csv(OUT / "features_all.csv", index=False)
    L = pd.DataFrame(leak)
    L["assert_window_max_lt_cutoff"] = [pd.Timestamp(r.window_max) < pd.Timestamp(r.cutoff) for r in L.itertuples()]
    L["assert_max_any_lt_cutoff"] = [pd.Timestamp(r.max_any_used) < pd.Timestamp(r.cutoff) for r in L.itertuples()]
    L.to_csv(OUT / "leak_check.csv", index=False)
    print(L.to_string())
    print(X.groupby("src").agg(n=("name", "size"), in_pack=("in_pack_window", "sum"), lp_known=("lp", lambda s: s.notna().sum()),
                               sold=("sold", "sum")).to_string())
    print(dem)


if __name__ == "__main__":
    main()
