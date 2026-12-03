"""S0b: widen the 2027 pool (runs after s0_build.py; rewrites s0_setup/out/pool_2027.csv and keeps the base as pool_2027_base.csv).

Adds two groups, each flagged registration_confirmed = False until the BCCI list of 04.12.2026:
  A. Released by a franchise (official BCCI release list, data/external/ipl_2027_released_traded.csv) but missing from the
     provisional pool. Overseas players are eligible only because they entered the 2025 mega auction (IPL rule; checked
     against ipl_2025_mega_auction.csv). Base price unknown: priced by the S5 base-free model; floor 0.75 capped, 0.30 uncapped.
  B. Top Indian domestic players who have never played an IPL match (2022-2026 in the pack): active in the 12 months to
     26.11.2026, not retained by any team, qualified sample (120+ balls) in their main discipline. Ranked by the user's
     Cautious RAR per match: top N batters and top N bowlers (N = 25). Base assumed Rs 0.30 Cr (uncapped minimum).
Usage: python3 -I s0b_expand_pool.py [N]"""
import re
import sys
import unicodedata
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc

N = int(sys.argv[1]) if len(sys.argv) > 1 else 25
OUT = rc.V5 / "s0_setup" / "out"
dp = rc.DATA_PACK
base = pd.read_csv(OUT / "pool_2027.csv")
if "added_source" in base.columns:  # already expanded: start again from the base copy
    base = pd.read_csv(OUT / "pool_2027_base.csv")
base.to_csv(OUT / "pool_2027_base.csv", index=False)
base["added_source"] = ""
base["registration_confirmed"] = base.pool_source.isin(["official_registered"])
have = set(base.pid.dropna().astype(int))

players = pd.read_csv(dp / "players.csv")
matches = pd.read_csv(dp / "matches.csv", usecols=["match_id", "comp_id", "match_date"], parse_dates=["match_date"])
p11 = pd.read_csv(dp / "playing_eleven.csv")
p11 = p11[p11.is_played.astype(str).str.lower() == "true"].merge(matches, on="match_id")
last = p11.groupby("player_id").match_date.agg(["max", "count"])
IPL = {1358, 1715, 2193, 2725, 3298}
ipl_players = set(p11[p11.comp_id.isin(IPL)].player_id)
rost = pd.read_csv(rc.V5 / "s4_squad_audit" / "out" / "team_rosters_pid.csv").dropna(subset=["pid"])
retained = set(rost.pid.astype(int))
fb = pd.read_csv(rc.V5 / "s1_features" / "out" / "features_bat_clean.csv")
fw = pd.read_csv(rc.V5 / "s1_features" / "out" / "features_bowl_clean.csv")
lb = pd.read_csv(rc.V5 / "s1_features" / "out" / "legacy_v3_bat.csv").set_index("pid").cautious_rar_per_match
lw = pd.read_csv(rc.V5 / "s1_features" / "out" / "legacy_v3_bowl.csv").set_index("pid").cautious_rar_per_match
info = players.set_index("player_id")


def role_of(pid):
    bb = fb.set_index("pid").balls_faced.get(pid, 0) if pid in set(fb.pid) else 0
    lgl = fw.set_index("pid").legal_balls.get(pid, 0) if pid in set(fw.pid) else 0
    wk = fb.set_index("pid").is_wk_pct.get(pid, 0) if pid in set(fb.pid) else 0
    if wk and wk >= 0.3:
        return "Wicketkeeper"
    if bb >= 120 and lgl >= 120:
        return "All-Rounder"
    return "Bowler" if lgl > bb else "Batter"


def age(pid):
    d = pd.to_datetime(info.date_of_birth.get(pid), errors="coerce")
    return round((rc.AUCTION_DATE - d).days / 365.25, 2) if pd.notna(d) and 15 <= (rc.AUCTION_DATE - d).days / 365.25 <= 50 else np.nan


def row(pid, name, overseas, capped, base_cr, src, note):
    lm = last["max"].get(pid, pd.NaT)
    return {"pid": pid, "list_name": name, "nationality": info.nationality.get(pid, np.nan), "overseas": bool(overseas), "capped": bool(capped),
            "role": role_of(pid), "base_cr": base_cr, "base_price_source": "unverified_added", "pool_source": src, "age_at_auction": age(pid),
            "pack_name": info.player_name.get(pid, np.nan), "batting_type": info.batting_type.get(pid, np.nan), "bowling_type": info.bowling_type.get(pid, np.nan),
            "date_of_birth": info.date_of_birth.get(pid, np.nan), "last_match": lm, "matches_played": last["count"].get(pid, 0),
            "in_data_pack": True, "eligible": True, "base_verified": False, "correction_note": note, "base_unknown": src.startswith("released"),
            "active_12m_raw": bool(pd.notna(lm) and lm > rc.ACTIVITY_CUTOFF), "active_12m": bool(pd.notna(lm) and lm > rc.ACTIVITY_CUTOFF),
            "added_source": src, "registration_confirmed": False}


add = []
# ---- A. released players missing from the pool (pids from the S5 mapping of the release list)
rel = pd.read_csv(rc.V5 / "data" / "external" / "ipl_2027_released_traded.csv")
rel = rel[rel.status == "released"].reset_index().rename(columns={"index": "row"})
mp = pd.read_csv(rc.V5 / "s5_prices" / "out" / "auction_pid_map.csv")
mp = mp[mp.source == "contract_2026"][["row", "pid"]]
rel = rel.merge(mp, on="row", how="left")
MANUAL_PID = {"MS Dhoni": 8}  # pack name "Mahendra Singh Dhoni"; the S5 matcher left it unmapped
rel["pid"] = [MANUAL_PID.get(n, p_) for n, p_ in zip(rel.player, rel.pid)]
mega = pd.read_csv(rc.V5 / "data" / "external" / "ipl_2025_mega_auction.csv")
mega_n = set(mega.player.str.lower())
for _, r in rel.iterrows():
    if pd.isna(r.pid) or int(r.pid) in have or int(r.pid) in retained:
        continue
    pid = int(r.pid)
    os_ = bool(r.overseas_flag_pdf) if pd.notna(r.overseas_flag_pdf) else info.nationality.get(pid, "India") != "India"
    # IPL rule: an overseas player who did not register for the 2025 mega auction cannot enter this mini auction. Our files list only
    # SOLD mega-auction players and 2025 retentions, so a registered-but-unsold player cannot be confirmed: flag, do not drop.
    ret25 = set(pd.read_csv(rc.V5 / "data" / "external" / "ipl_2025_retentions.csv").iloc[:, 0].astype(str).str.lower())
    elig_note = "" if (not os_ or r.player.lower() in mega_n or r.player.lower() in ret25) else " overseas: 2025 mega-auction registration not confirmed in our files (sold list only);"
    capped = os_ or (r.contract_2026_cr >= 1.0)
    add.append(row(pid, r.player, os_, capped, 0.75 if capped else 0.30, "released_2026_official_registration_unconfirmed",
                   f"released by {r.team_2026} (2026 contract ₹{r.contract_2026_cr:.2f} Cr, official release list); not in provisional pool; base unknown;{elig_note}"))
have |= {a["pid"] for a in add}

# ---- B. top domestic Indian players who have never played IPL
cand = []
for disc, df, val, nball in [("bat", fb, lb, "balls_faced"), ("bowl", fw, lw, "legal_balls")]:
    d = df[(df.nationality == "India") & (df[nball] >= 120)].copy()
    d = d[~d.pid.isin(ipl_players) & ~d.pid.isin(retained) & ~d.pid.isin(have)]
    d["last"] = d.pid.map(last["max"])
    d = d[d["last"] > rc.ACTIVITY_CUTOFF]
    d["rar"] = d.pid.map(val)
    d = d.dropna(subset=["rar"]).sort_values("rar", ascending=False).head(N)
    for _, r in d.iterrows():
        cand.append((int(r.pid), r.player_name, disc, float(r.rar), int(r[nball])))
seen = set()
for pid, nm, disc, rar, nb in cand:
    if pid in seen:
        continue
    seen.add(pid)
    add.append(row(pid, nm, False, False, 0.30, "domestic_top_no_ipl_2022_26_registration_unconfirmed",
                   f"no IPL match in 2022-26 (pack window; earlier seasons not visible); top {N} domestic {disc} by Cautious RAR/match ({rar:+.2f}, {nb} balls); base assumed ₹0.30 Cr"))
A = pd.DataFrame(add)
pool = pd.concat([base, A], ignore_index=True)
pool["pid"] = pool.pid.astype("Int64")
# ---- players out of IPL 2027 (opted out or injured; two sources each): data/external/ipl_2027_withdrawn.csv
wd = pd.read_csv(rc.V5 / "data" / "external" / "ipl_2027_withdrawn.csv")
out_ids = set(wd[wd.exclude.astype(str) == "True"].pid.astype(int))
removed = pool[pool.pid.isin(out_ids)].copy()
pool = pool[~pool.pid.isin(out_ids)].reset_index(drop=True)
removed.to_csv(OUT / "pool_withdrawn.csv", index=False)
pool.to_csv(OUT / "pool_2027.csv", index=False)
A = A[~A.pid.isin(out_ids)].reset_index(drop=True)  # additions that stay in the pool
A.to_csv(OUT / "pool_additions.csv", index=False)
dups = pool.pid.dropna().duplicated().sum()
lines = ["", "## S0b pool expansion (registration unconfirmed until 04.12.2026)", "", "| Check | Result | Status |", "|---|---|---|",
         f"| Released players added | {int((A.added_source.str.startswith('released')).sum())}: {', '.join(A[A.added_source.str.startswith('released')].list_name)} | WARN |",
         f"| Domestic players with no IPL match in 2022-26 added | {int((A.added_source.str.startswith('domestic')).sum())} (top {N} batters and top {N} bowlers by Cautious RAR/match) | WARN |",
         f"| Duplicate pids after expansion | {dups} | {'PASS' if dups == 0 else 'FAIL'} |",
         f"| Players out of IPL 2027 removed (two sources each) | {len(removed)}: {', '.join(removed.list_name)} | {'PASS' if len(removed) == len(out_ids) else 'FAIL'} |",
         f"| Reported out by one source only, kept until 04.12.2026 | {', '.join(wd[wd.exclude.astype(str) != 'True'].list_name) or 'none'} | WARN |",
         f"| Pool rows | {len(base)} base - {int(base.pid.isin(out_ids).sum())} out of IPL 2027 + {len(A)} added = {len(pool)}; active {int(pool.active_12m.sum())} | {'PASS' if len(base) - int(base.pid.isin(out_ids).sum()) + len(A) == len(pool) else 'FAIL'} |"]
with open(OUT / "VALIDATION.md", "a") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
print(A[["list_name", "pool_source", "overseas", "capped", "role", "base_cr", "age_at_auction", "last_match", "active_12m"]].to_string(index=False))
