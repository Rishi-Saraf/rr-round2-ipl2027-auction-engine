"""S0: auction pool 2027, RR retained squad and the 10 teams, keyed on data-pack player_id (pid)."""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import pandas as pd
import numpy as np
import rr_common as rc

OUT = rc.V5 / "s0_setup" / "out"
dp = rc.DATA_PACK
players = pd.read_csv(dp / "players.csv")
matches = pd.read_csv(dp / "matches.csv", usecols=["match_id", "match_date"], parse_dates=["match_date"])
p11 = pd.read_csv(dp / "playing_eleven.csv")
p11 = p11[p11["is_played"].astype(str).str.lower().isin(["true", "1"])] if "is_played" in p11.columns else p11
pid_col = "player_id"
last = p11.merge(matches, on="match_id").groupby(pid_col)["match_date"].agg(["max", "count"]).rename(columns={"max": "last_match", "count": "matches_played"})

a = pd.read_csv(rc.INPUTS / "auctions" / "auction_players_2027.csv")
a["pid"] = pd.to_numeric(a["rr_player_id"], errors="coerce")
pool = a.rename(columns={"name": "list_name"})[["pid", "list_name", "nationality", "overseas", "capped", "role", "base_cr", "base_price_source", "pool_source", "age_at_auction"]].copy()
pool = pool.merge(players.rename(columns={pid_col: "pid", "player_name": "pack_name"})[["pid", "pack_name", "batting_type", "bowling_type", "date_of_birth"]], on="pid", how="left")
pool = pool.merge(last.reset_index().rename(columns={pid_col: "pid"}), on="pid", how="left")
pool["in_data_pack"] = pool["pid"].notna() & pool["pack_name"].notna()

# ---- two-source corrections from data/external/ipl_2027_register_check.csv (Agent R, 02.12.2026)
reg = pd.read_csv(rc.V5 / "data" / "external" / "ipl_2027_register_check.csv")
pool["eligible"] = True
pool["base_verified"] = False
pool["correction_note"] = ""
for _, r in reg.iterrows():
    m = pool.list_name.str.lower() == str(r.list_name).lower()
    if not m.any():
        continue
    if r.base_status == "reported_2plus_sources" and pd.notna(r.official_base_cr):
        if abs(pool.loc[m, "base_cr"].iloc[0] - r.official_base_cr) > 1e-9:
            pool.loc[m, "correction_note"] += f"base {pool.loc[m, 'base_cr'].iloc[0]:.2f} -> {r.official_base_cr:.2f}; "
        pool.loc[m, "base_cr"] = r.official_base_cr
        pool.loc[m, "base_verified"] = True
    if pd.notna(r.official_capped) and str(r.official_capped) in ("False", "True") and bool(r.official_capped == True) != bool(pool.loc[m, "capped"].iloc[0]):
        pool.loc[m, "correction_note"] += f"capped {bool(pool.loc[m, 'capped'].iloc[0])} -> {r.official_capped}; "
        pool.loc[m, "capped"] = r.official_capped == True
    if "duckett" in str(r.list_name).lower():
        pool.loc[m, "eligible"] = False
        pool.loc[m, "correction_note"] += "ineligible: two-season ban after withdrawing from IPL 2026 (three outlets); "
dup = pool.list_name.eq("William Orourke") & pool.pid.isna()
pool.loc[dup, "eligible"] = False
pool.loc[dup, "correction_note"] += "duplicate of Will O'Rourke (pid 8614); dropped; "
pool["base_unknown"] = pool.list_name.isin(reg[reg.base_status.astype(str).str.startswith("TBA")].list_name) & ~pool.base_verified
pool["active_12m_raw"] = pool["last_match"] > rc.ACTIVITY_CUTOFF
pool["active_12m"] = (pool["last_match"] > rc.ACTIVITY_CUTOFF) & pool["eligible"]
pool["pid"] = pool["pid"].astype("Int64")
pool.to_csv(OUT / "pool_2027.csv", index=False)

rr = pd.DataFrame({"pid": list(rc.RR_IDS), "name": list(rc.RR_IDS.values())})
rr["overseas"] = rr.pid.isin(rc.RR_OS)
sq = pd.read_csv(rc.INPUTS / "squads" / "08_rr_current_squad.csv")
rr = rr.merge(sq[["player_id", "salary_crore"]].rename(columns={"player_id": "pid"}), on="pid", how="left")
rr.to_csv(OUT / "rr_retained.csv", index=False)

gm = pd.read_csv(rc.INPUTS / "v4_reference" / "01_ten_team_gap_matrix.csv")
gm[["team", "purse_cr", "purse_pbks_refund_cr", "open_slots", "open_os_slots", "best12_score_now"]].to_csv(OUT / "teams_2027.csv", index=False)

# ---- validation
lines = ["# S0 validation", "", "| Check | Result | Status |", "|---|---|---|"]
def chk(name, ok, detail):
    lines.append(f"| {name} | {detail} | {'PASS' if ok else 'FAIL'} |")
chk("Pool rows", len(pool) == 369, f"{len(pool)} rows from auction_players_2027.csv")
chk("Pool pids unique", pool.pid.dropna().is_unique, f"{pool.pid.notna().sum()} with pid, {pool.pid.isna().sum()} without")
chk("RR retained", len(rr) == 19 and rr.overseas.sum() == 5, f"{len(rr)} players, {rr.overseas.sum()} overseas")
chk("RR salaries", abs(rr.salary_crore.sum() - rc.COMMITTED_CR) < 1e-9, f"sum {rr.salary_crore.sum():.2f} (second method: brief table 102.95)")
chk("RR in pool overlap", not pool.pid.isin(rr.pid).any(), "no retained RR player is in the pool")
chk("Purses", abs(gm.purse_cr.sum() - 295.60) < 1e-9, f"sum {gm.purse_cr.sum():.2f} (BCCI advisory of 25 Nov 2026, the later of two releases; MI ₹30.25 Cr)")
lines += ["", f"Active (match after {rc.ACTIVITY_CUTOFF.date()}): {int(pool.active_12m.sum())} of {int(pool.in_data_pack.sum())} pool players with data.",
          f"Overseas in pool: {int(pool.overseas.sum())}. Capped: {int(pool.capped.sum())}. Base-price source: {pool.base_price_source.value_counts().to_dict()}.",
          "", "Corrections applied from data/external/ipl_2027_register_check.csv (two sources each):"] + \
         [f"- {r.list_name}: {r.correction_note}" for _, r in pool[pool.correction_note != ""].iterrows()] + \
         ["", f"Base price verified by two outlets: {int(pool.base_verified.sum())} rows. Base 'TBA' in media lists: {int(pool.base_unknown.sum())} rows.",
          "WARN: the final list and sets are due on Friday 4 December 2026 (BCCI advisory of 25 Nov). Re-run S0 then."]
(OUT / "VALIDATION.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
