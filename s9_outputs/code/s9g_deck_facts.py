"""S9 deck facts (Model): plain-English tables for the presentation.

Reads the 10-team before/after files for Plan A (FINAL8), Plan B (FINAL7B), the fallback (FINAL7) and the Dream 6
(DREAM6), the plan files and the plan summaries. Writes three files to s9_outputs/out/:
  deck_department_ranks.csv   RR's rank of 10 in each of the nine departments, now and after each option
  deck_plan_overview.csv      players, cost, Best-12 gain and overall rank for each option
  deck_facts_VALIDATION.md    two-route checks (PASS / FAIL)
No figure is typed in by hand: every number is read from an S7 output.
Usage: python3 -I s9g_deck_facts.py"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("RR_ROOT") or Path(__file__).resolve().parents[2])
S7 = ROOT / "s7_optimiser" / "out"
OUT = ROOT / "s9_outputs" / "out"
OUT.mkdir(parents=True, exist_ok=True)

DEPTS = [  # code, plain name, overs
    ("bat_pp", "Powerplay batting", "1-6"),
    ("bat_mid_pace", "Middle-overs batting against pace", "7-15"),
    ("bat_mid_spin", "Middle-overs batting against spin", "7-15"),
    ("bat_death", "Death-overs batting", "16-20"),
    ("bowl_pp_pace", "Powerplay pace bowling", "1-6"),
    ("bowl_mid_pace", "Middle-overs pace bowling", "7-15"),
    ("bowl_mid_spin", "Middle-overs spin bowling", "7-15"),
    ("bowl_death", "Death-overs bowling", "16-20"),
    ("wk_depth", "Wicket-keeping depth", "All"),
]
OPTIONS = [  # tag, deck name, plan file, summary file
    ("FINAL8", "Plan A (need-first)", "FINAL8_final_plan.csv", "FINAL8_final_summary.json"),
    ("FINAL7B", "Plan B (registration confirmed)", "FINAL7B_final_plan.csv", "FINAL7B_final_summary.json"),
    ("FINAL7", "Plan C (value-first fallback)", "FINAL7_final_plan.csv", "FINAL7_final_summary.json"),
    ("DREAM6", "Dream 6 (no purse limit)", "dream6_plan.csv", "dream6_summary.json"),
]
ENGINES = {"v5": "Current skills (v5)", "v42": "Checkpoint skills (v4.2)"}

checks = []


def check(name, ok, detail):
    checks.append((name, "PASS" if ok else "FAIL", detail))


ba = {t: pd.read_csv(S7 / f"{t}_rr_vs_all10_before_after.csv") for t, *_ in OPTIONS}

# Department ranks: one row per department and engine.
rows = []
for eng, eng_name in ENGINES.items():
    before = {t: ba[t][(ba[t].engine == eng) & (ba[t].rr_state == "before")].iloc[0] for t in ba}
    after = {t: ba[t][(ba[t].engine == eng) & (ba[t].rr_state == "after")].iloc[0] for t in ba}
    ref = before["FINAL8"]
    for t in ba:  # route 2: the "before" row must be the same in every file
        same = all(int(before[t][f"rank_{c}"]) == int(ref[f"rank_{c}"]) for c, *_ in DEPTS)
        check(f"Before ranks identical, {t} vs FINAL8, {eng}", same, "nine department ranks compared")
    for code, name, overs in DEPTS:
        r = {"skills": eng_name, "department": name, "overs": overs, "code": code,
             "rr_now": int(ref[f"rank_{code}"])}
        for t, deck, *_ in OPTIONS:
            r[deck] = int(after[t][f"rank_{code}"])
            check(f"Rank in 1..10, {t} {eng} {code}", 1 <= r[deck] <= 10, str(r[deck]))
        rows.append(r)
    rows.append({"skills": eng_name, "department": "Overall Best-12 (expected availability)", "overs": "All",
                 "code": "overall", "rr_now": int(ref.rr_rank_expected),
                 **{deck: int(after[t].rr_rank_expected) for t, deck, *_ in OPTIONS}})
dept = pd.DataFrame(rows)
dept.to_csv(OUT / "deck_department_ranks.csv", index=False)

# Plan overview.
ov = []
for t, deck, plan_f, sum_f in OPTIONS:
    plan = pd.read_csv(S7 / plan_f)
    summ = json.load(open(S7 / sum_f))
    name_col = "player" if "player" in plan.columns else plan.columns[0]
    cost_col = "expected_price_cr" if "expected_price_cr" in plan.columns else None
    cost_sum = round(float(plan[cost_col].sum()), 2) if cost_col else None
    rec = {"option": deck, "tag": t, "players": "; ".join(plan[name_col].astype(str)), "n_players": len(plan),
           "n_overseas": int(plan["overseas"].astype(str).str.strip().str.lower().isin(["true", "yes", "1"]).sum())
           if "overseas" in plan.columns else None,
           "cost_expected_cr_sum_of_rows": cost_sum}
    for eng in ENGINES:
        b = ba[t][(ba[t].engine == eng) & (ba[t].rr_state == "before")].iloc[0]
        a = ba[t][(ba[t].engine == eng) & (ba[t].rr_state == "after")].iloc[0]
        gain_file = round(float(a.rr_expected) - float(b.rr_expected), 3)
        key = "b12_gain_v5" if eng == "v5" else "b12_gain_v42"
        gain_sum = summ.get(key)
        rec[f"best12_before_{eng}"] = round(float(b.rr_expected), 3)
        rec[f"best12_after_{eng}"] = round(float(a.rr_expected), 3)
        rec[f"best12_gain_{eng}"] = gain_file
        rec[f"rank_before_{eng}"] = int(b.rr_rank_expected)
        rec[f"rank_after_{eng}"] = int(a.rr_rank_expected)
        if gain_sum is not None:  # route 2: gain in the summary file
            check(f"Gain {t} {eng}: after - before = summary", abs(gain_file - float(gain_sum)) <= 0.002,
                  f"{gain_file} vs {gain_sum}")
    sc = summ.get("final_cost_mean_prices", summ.get("cost_expected_cr"))
    rec["cost_expected_cr_summary"] = sc
    if cost_sum is not None and sc is not None:  # route 2: cost in the summary file
        check(f"Cost {t}: sum of rows = summary", abs(cost_sum - float(sc)) <= 0.011, f"{cost_sum} vs {sc}")
    check(f"At most 6 buys, {t}", len(plan) <= 6, str(len(plan)))
    if rec["n_overseas"] is not None:
        check(f"At most 3 overseas buys, {t}", rec["n_overseas"] <= 3, str(rec["n_overseas"]))
    ov.append(rec)
pd.DataFrame(ov).to_csv(OUT / "deck_plan_overview.csv", index=False)

n_fail = sum(1 for c in checks if c[1] == "FAIL")
with open(OUT / "deck_facts_VALIDATION.md", "w") as f:
    f.write("# Deck facts: validation\n\n")
    f.write(f"{len(checks)} checks, {len(checks) - n_fail} PASS, {n_fail} FAIL.\n\n")
    f.write("| Check | Result | Detail |\n|---|---|---|\n")
    for c in checks:
        f.write(f"| {c[0]} | {c[1]} | {c[2]} |\n")
print(dept.to_string(index=False))
print(pd.DataFrame(ov).T.to_string())
print(f"{len(checks)} checks, {n_fail} FAIL")
sys.exit(1 if n_fail else 0)
