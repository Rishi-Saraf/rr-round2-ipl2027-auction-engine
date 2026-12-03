"""Run the Rajasthan Royals IPL 2027 auction engine end to end, from the data pack to the submission files.

Usage (from this folder):
    python3 run_pipeline.py                 run every step in order
    python3 run_pipeline.py --list          list the steps
    python3 run_pipeline.py --from S7.01    start at a step (earlier outputs must exist)
    python3 run_pipeline.py --to S5.06      stop after a step
    python3 run_pipeline.py --only S9.01,S9.02

Every step is a separate script run as `python3 -I <script> <args>` with RR_ROOT set to this folder. Each step writes only
to its own stage folder (sNN_*/out). Logs go to run_logs/<step>.log. The run stops at the first failed step.
Optional: RR_RECALC=<path to a LibreOffice recalc script> to recalculate the workbook formulas (Excel recalculates on open
in any case); Node.js with the `docx` package to rebuild the maths guide.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = [sys.executable, "-I", "-X", "utf8"]  # utf8: Windows cannot write the rupee sign in its default encoding
X4 = "s7_optimiser/out/X4_main_three_lens_pool.csv"
X1 = "s7_optimiser/out/X1_main_three_lens_pool.csv"
PRICES = "s5_prices/out/price_2027.csv"
# Plans fixed by decision on 03.12.2026 (see AGENTS.md, section "Decisions"). S7.10 checks that FINAL7 and FINAL7B are
# still the top rows of the robust lists; if the inputs change, re-read those lists before you rerun S7.07 to S7.09.
FINAL7 = "4246,2320,4373,19714,1071,49670"    # Fallback: top row of R14_robust_candidates.csv
FINAL7B = "4246,2320,1941,1071,49670,4807"    # Plan B: top row of R14C_robust_candidates.csv (registration confirmed)
FINAL8 = "1071,4807,7059,8661,49670,58135"    # Plan A: need-first plan (Cricket judgment): Pathirana, Tejasvi, Wadhera, Bedi, Little, Unadkat
TAGS_ENV = {"PLAN_TAG": "FINAL8", "PLANB_TAG": "FINAL7", "POOL_TAG": "X4_main", "EXTRA_TAGS": "FINAL7,FINAL7B"}
V3_CUT = {"V3_TAG": "cut2026", "V3_CUTOFF": "2025-12-15", "V3_REF": "2025", "V3_AVAIL": "2024,2025", "V3_STOP": "1",
          "V3_OUT": "s3_skills/out/v3_cut2026"}

STEPS = [
    # id, description, command (list; "py" = python -I), extra env
    ("S0.01", "Auction pool (base), RR retained squad, team purses", ["py", "s0_setup/code/s0_build.py"], {}),
    ("S1.01", "Clean feature vectors and Cautious RAR (first pass)", ["py", "s1_features/code/s1_build.py"], {}),
    ("S4.01", "Squad audit, team rosters and all-10 benchmark", ["py", "s4_squad_audit/code/s4_build.py"], {}),
    ("S5.01", "Map auction names to player IDs (base pool)", ["py", "s5_prices/code/s5_01_map_ids.py", "."], {}),
    ("S0.02", "Add released players and top domestic players to the pool (25)", ["py", "s0_setup/code/s0b_expand_pool.py", "25"], {}),
    ("S1.02", "Clean feature vectors and Cautious RAR (full pool coverage)", ["py", "s1_features/code/s1_build.py"], {}),
    ("S5.02", "Map auction names to player IDs (full pool)", ["py", "s5_prices/code/s5_01_map_ids.py", "."], {}),
    ("S2.01", "Phase-usage and delivery-style shares", ["py", "s2_roles/code/s2_01_usage_features.py", "inputs/data_pack/ball_by_ball (1).csv", "s2_roles/out"], {}),
    ("S2.02", "Roles: PCA + Gaussian mixture + bootstrap stability", ["py", "s2_roles/code/s2_02_roles.py"], {}),
    ("S2.03", "Role outputs and look-alike neighbours", ["py", "s2_roles/code/s2_03_outputs.py"], {}),
    ("S2.04", "Role validation", ["py", "s2_roles/code/s2_04_validate.py"], {}),
    ("S3.01", "Skill components (nine phase skills)", ["py", "s3_skills/code/s3_01_components.py", "s3_skills/out"], {}),
    ("S3.02", "Prior blend and gates", ["py", "s3_skills/code/s3_02_prior_blend.py", "s3_skills/out"], {}),
    ("S3.03", "Production skills and engine_state_v5.pkl", ["py", "s3_skills/code/s3_03_production.py", "s3_skills/out"], {}),
    ("S3.04", "Control test: feature prior vs constant", ["py", "s3_skills/code/s3_04_control.py", "s3_skills/out"], {}),
    ("S3.05", "Quality prior test (not used in the score)", ["py", "s3_skills/code/s3b_quality_prior.py"], {}),
    ("S3.06", "Main-discipline subset test", ["py", "s3_skills/code/s3c_primary_subset_test.py"], {}),
    ("S3.06b", "Quality file for sensitivity run X3", ["py", "s3_skills/code/s3e_quality_x3.py"], {}),
    ("S3.07", "V3 engine, final (Checkpoint 1 rebuild)", ["py", "s3_skills/code/v3/rr_v3_build_final.py"], {"V3_OUT": "s3_skills/out/v3_final"}),
    ("S3.08", "V3 engine at the 2026 cutoff (backtest)", ["py", "s3_skills/code/v3/rr_v3_build_final.py"], V3_CUT),
    ("S3.09", "V3 reproduction check against Checkpoint 1", ["py", "s3_skills/code/s3d_v3_check.py"], {}),
    ("S4.02", "Availability", ["py", "s4_squad_audit/code/s4b_availability.py"], {}),
    ("S4.03", "Absence rates (IPL 2024 to 2026)", ["py", "s4_squad_audit/code/s4c_absence_rate.py"], {}),
    ("S4.04", "Venue clusters from the owner's venue script (copy of inputs/upstream_venue)", ["copy", "inputs/upstream_venue/intermediate/venue_clusters.csv", "s4_squad_audit/out/venue_clusters_rebuilt.csv"], {}),
    ("S4.05", "Pitch-split reliability", ["py", "s4_squad_audit/code/s4d_pitch_split_reliability.py", "inputs/upstream_venue"], {}),
    ("S4.06", "Batter pitch fit", ["py", "s4_squad_audit/code/s4e_batter_pitch_fit.py", "inputs/upstream_venue"], {}),
    ("S5.03", "Price features", ["py", "s5_prices/code/s5_02_features.py", "."], {}),
    ("S5.04", "IPL bid-rule check (base slabs, ladders)", ["py", "s5_prices/code/s5_00_rules_check.py"], {}),
    ("S5.05", "Price model, discrete ladder distribution, 2026 backtest", ["py", "s5_prices/code/s5_03_model.py", "."], {}),
    ("S5.06", "Price report", ["py", "s5_prices/code/s5_04_report.py", "."], {}),
    ("S6.01", "Team gain matrix (v4.2 skills)", ["py", "s6_auction_sim/code/s6a_team_gains.py"], {}),
    ("S8.01", "Leak-free 2026 backtest: players and squads", ["py", "s8_backtest/code/s8_backtest_2026.py"], {}),
    ("S8.02", "Policy backtest", ["py", "s8_backtest/code/s8_policy_backtest_2026.py", "0.30"], {}),
    ("S8.03", "Value validity", ["py", "s8_backtest/code/s8_value_validity.py"], {}),
    ("S8.04", "Predictor race (rows used for calibration)", ["py", "s8_backtest/code/s8_predictor_race.py"], {}),
    ("S8.05", "Three-lens blend test", ["py", "s8_backtest/code/s8_blend_test.py"], {}),
    ("S8.06", "Quality variants (X1 sum vs X4 main discipline)", ["py", "s8_backtest/code/s8_quality_variants.py"], {}),
    ("S8.07", "V3 as the quality lens", ["py", "s8_backtest/code/s8_quality_v3.py"], {}),
    ("S8.08", "V3 on its own target", ["py", "s8_backtest/code/s8_quality_v3_owntarget.py"], {}),
    ("S8.09", "Domestic translation test", ["py", "s8_backtest/code/s8_domestic_translation.py"], {}),
    ("S7.01", "Three-lens value, X1 (quality = batting + bowling)", ["py", "s7_optimiser/code/s7_three_lens.py", PRICES, "X1_main", "expected_price", "on", "none", "none", "sum"], {}),
    ("S7.02", "Three-lens value, X4 (quality = main discipline)", ["py", "s7_optimiser/code/s7_three_lens.py", PRICES, "X4_main", "expected_price", "on", "none", "none", "primary"], {}),
    ("S7.02b", "Sensitivity: X2 (X1 + contact-quality prior, thin samples)", ["py", "s7_optimiser/code/s7_three_lens.py", PRICES, "X2_main", "expected_price", "on", "none", "s3_skills/out/quality_2027.csv", "sum"], {}),
    ("S7.02c", "Sensitivity: X3 (X2 without the prior on part-time bowling)", ["py", "s7_optimiser/code/s7_three_lens.py", PRICES, "X3_main", "expected_price", "on", "none", "s3_skills/out/quality_2027_x3.csv", "sum"], {}),
    ("S7.03", "Plan search and 93% band, X1", ["py", "s7_optimiser/code/s7_final_select.py", X1, "FINAL3", "0.93"], {}),
    ("S7.03b", "Sensitivity: band at 95%, X1", ["py", "s7_optimiser/code/s7_final_select.py", X1, "FINAL2", "0.95"], {}),
    ("S7.03c", "Sensitivity: band at 90%, X1", ["py", "s7_optimiser/code/s7_final_select.py", X1, "FINAL2_tol090", "0.90"], {}),
    ("S7.03d", "Sensitivity: plan search, X2", ["py", "s7_optimiser/code/s7_final_select.py", "s7_optimiser/out/X2_main_three_lens_pool.csv", "FINAL4", "0.93"], {}),
    ("S7.03e", "Sensitivity: plan search, X3", ["py", "s7_optimiser/code/s7_final_select.py", "s7_optimiser/out/X3_main_three_lens_pool.csv", "FINAL5", "0.93"], {}),
    ("S7.04", "Plan search and 93% band, X4", ["py", "s7_optimiser/code/s7_final_select.py", X4, "FINAL6", "0.93"], {}),
    ("S7.05", "Robust list across X1 and X4", ["py", "s7_optimiser/code/s7_robust_select.py", "R14", "0.93", "X1_main:FINAL3,X4_main:FINAL6"], {}),
    ("S7.06", "Robust list, registration-confirmed only", ["py", "s7_optimiser/code/s7_robust_select.py", "R14C", "0.93", "X1_main:FINAL3,X4_main:FINAL6", "confirmed"], {}),
    ("S7.07", "Fallback plan (FINAL7)", ["py", "s7_optimiser/code/s7_final_select.py", X4, "FINAL7", "0.93", FINAL7], {}),
    ("S7.08", "Plan B (FINAL7B)", ["py", "s7_optimiser/code/s7_final_select.py", X4, "FINAL7B", "0.93", FINAL7B], {}),
    ("S7.09", "Plan A, need-first (FINAL8)", ["py", "s7_optimiser/code/s7_final_select.py", X4, "FINAL8", "0.93", FINAL8], {}),
    ("S7.10", "Check that FINAL7 and FINAL7B are still the robust picks", ["check_robust"], {}),
    ("S7.11", "Plan A walk-aways (purse rule for Pathirana)", ["py", "s7_optimiser/code/s7_judgment_walkaway.py"], {}),
    ("S7.12", "Benchmark after the auction, FINAL3", ["py", "s7_optimiser/code/s7_after_benchmark.py", "FINAL3_final_plan.csv", "FINAL3"], {}),
    ("S7.13", "Benchmark after the auction, FINAL7", ["py", "s7_optimiser/code/s7_after_benchmark.py", "FINAL7_final_plan.csv", "FINAL7"], {}),
    ("S7.14", "Benchmark after the auction, FINAL8", ["py", "s7_optimiser/code/s7_after_benchmark.py", "FINAL8_final_plan.csv", "FINAL8"], {}),
    ("S7.14b", "Benchmark after the auction, FINAL7B", ["py", "s7_optimiser/code/s7_after_benchmark.py", "FINAL7B_final_plan.csv", "FINAL7B"], {}),
    ("S6.02", "Auction simulation, fallback (2,000 runs)", ["py", "s6_auction_sim/code/s6c_simulate_three_lens.py", X4, "s7_optimiser/out/FINAL7_final_plan.csv", "s7_optimiser/out/FINAL7_final_summary.json", "FINAL7_sim", "2000"], {}),
    ("S6.03", "Auction simulation, Plan A (2,000 runs)", ["py", "s6_auction_sim/code/s6c_simulate_three_lens.py", X4, "s7_optimiser/out/FINAL8_final_plan.csv", "s7_optimiser/out/FINAL8_final_summary.json", "FINAL8_sim", "2000"], {}),
    ("S6.04", "Market regime (demand and supply)", ["py", "s6_auction_sim/code/s6d_regime.py"], TAGS_ENV),
    ("S4.07", "Pitch and physical flags for the picks", ["py", "s4_squad_audit/code/s4f_pitch_flags.py"], TAGS_ENV),
    ("S7.15", "Feature-sheet check files (pandas ranks used by S7.16)", ["py", "s9_outputs/code/s9b_feature_sheets.py", "--checks-only"], {}),
    ("S7.16", "Need-first evidence and each pick's Best-12 share", ["py", "s7_optimiser/code/s7_need_first_evidence.py"], {}),
    ("S7.17", "Ladder-risk sensitivity", ["py", "s7_optimiser/code/s7l_ladder_sensitivity.py"], {}),
    ("S7.18", "Plan validation report", ["py", "s7_optimiser/code/s7_validate_plan.py"], {}),
    ("S7.19", "Dream 6: best six with no purse limit (squad rules only), with rival demand", ["py", "s7_optimiser/code/s7m_dream_six.py"], {}),
    ("S7.20", "Benchmark after the auction, Dream 6", ["py", "s7_optimiser/code/s7_after_benchmark.py", "dream6_plan.csv", "DREAM6"], {}),
    ("S9.01", "Workbook", ["py", "s9_outputs/code/s9_workbook.py"], {}),
    ("S9.02", "Workbook: 60+ feature sheets with live formulas", ["py", "s9_outputs/code/s9b_feature_sheets.py"], {}),
    ("S9.02b", "Workbook: Dream 6 sheet", ["py", "s9_outputs/code/s9f_dream_sheet.py"], {}),
    ("S9.02c", "Deck facts: department ranks and option overview in plain words", ["py", "s9_outputs/code/s9g_deck_facts.py"], {}),
    ("S9.03", "Recalculate workbook formulas (needs RR_RECALC)", ["recalc"], {}),
    ("S9.04", "Check feature sheets against pandas", ["py", "s9_outputs/code/s9c_check_feature_sheets.py"], {"_needs_recalc": "1"}),
    ("S9.05", "Maths guide: worked examples, two-route checks", ["py", "s9_outputs/code/s9d_maths_examples.py"], {}),
    ("S9.06", "Maths guide: Word file (needs Node.js + docx)", ["node_doc"], {}),
    ("S9.07", "Copy deliverables to submission/", ["collect"], {}),
]
OUT_DIRS = ["s0_setup/out", "s1_features/out", "s2_roles/out", "s3_skills/out/cache", "s3_skills/out/v3_final", "s3_skills/out/v3_cut2026",
            "s4_squad_audit/out", "s5_prices/out", "s6_auction_sim/out", "s7_optimiser/out", "s8_backtest/out", "s9_outputs/out", "submission"]
WORKBOOK = "s9_outputs/out/Rajasthan Royals_IPL 2027 auction engine v5.xlsx"
GUIDE = "s9_outputs/out/RR IPL 2027 model maths guide.docx"


def check_robust():
    import pandas as pd
    o = ROOT / "s7_optimiser" / "out"
    names = pd.read_csv(ROOT / X4).set_index("pid").list_name
    ok = True
    for tag, pids in [("R14", FINAL7), ("R14C", FINAL7B)]:
        top = set(pd.read_csv(o / f"{tag}_robust_candidates.csv").players.iloc[0].split(" + "))
        want = {names[int(p)] for p in pids.split(",")}
        print(f"{tag} top row {'matches' if top == want else 'DIFFERS FROM'} the fixed plan: {sorted(top)}")
        ok &= top == want
    return ok


def collect():
    sub = ROOT / "submission"; sub.mkdir(exist_ok=True)
    files = [WORKBOOK, GUIDE, "s7_optimiser/out/FINAL8_final_plan.csv", "s7_optimiser/out/FINAL7_final_plan.csv",
             "s7_optimiser/out/FINAL7B_final_plan.csv", "s7_optimiser/out/dream6_plan.csv", "s7_optimiser/out/dream6_summary.json", "s7_optimiser/out/robust_VALIDATION.md",
             "s9_outputs/out/maths_examples_VALIDATION.md", "s9_outputs/out/feature_sheets_VALIDATION.md"]
    for f in files:
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, sub / Path(f).name); print("copied", f)
        else:
            print("missing", f)
    return True


def run(step, env_extra, log):
    sid, desc, cmd, extra = step
    env = dict(os.environ, RR_ROOT=str(ROOT), PYTHONHASHSEED="0")
    for k, v in extra.items():
        if not k.startswith("_"):
            env[k] = str(ROOT / v) if k == "V3_OUT" else v
    if cmd[0] == "check_robust":
        return check_robust()
    if cmd[0] == "collect":
        return collect()
    if cmd[0] == "copy":
        shutil.copy2(ROOT / cmd[1], ROOT / cmd[2]); print("copied", cmd[1], "->", cmd[2]); return True
    if cmd[0] == "recalc":
        rec = os.environ.get("RR_RECALC")
        if not rec:
            print("SKIP: set RR_RECALC to a LibreOffice recalc script to store formula results (Excel recalculates on open).")
            return "skip"
        cmd = [sys.executable, rec, str(ROOT / WORKBOOK), "300"]
    elif cmd[0] == "node_doc":
        if not shutil.which("node"):
            print("SKIP: Node.js not found; the Word maths guide in submission/ is the last built copy.")
            return "skip"
        cmd = ["node", str(ROOT / "s9_outputs/code/s9e_maths_doc.js"), str(ROOT / "s9_outputs/out/maths_examples.json"), str(ROOT / GUIDE)]
    else:
        cmd = PY + [str(ROOT / cmd[1])] + [str(ROOT / a) if a == "." else a for a in cmd[2:]]
    with open(log, "w") as fh:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true"); ap.add_argument("--from", dest="start"); ap.add_argument("--to", dest="stop")
    ap.add_argument("--only")
    a = ap.parse_args()
    if a.list:
        for s in STEPS:
            print(f"{s[0]:6s} {s[1]}")
        return
    ids = [s[0] for s in STEPS]
    sel = STEPS
    if a.only:
        want = a.only.split(","); sel = [s for s in STEPS if s[0] in want]
    else:
        i0 = ids.index(a.start) if a.start else 0
        i1 = ids.index(a.stop) + 1 if a.stop else len(STEPS)
        sel = STEPS[i0:i1]
    (ROOT / "run_logs").mkdir(exist_ok=True)
    for d in OUT_DIRS:  # folders the scripts expect to exist
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    recalc_done = False
    t_all = time.time()
    for s in sel:
        if s[3].get("_needs_recalc") and not recalc_done and not os.environ.get("RR_RECALC"):
            print(f"{s[0]:6s} SKIP  {s[1]} (needs recalculated workbook)"); continue
        t0 = time.time()
        r = run(s, s[3], ROOT / "run_logs" / f"{s[0]}.log")
        if s[2][0] == "recalc" and r is True:
            recalc_done = True
        status = "SKIP" if r == "skip" else ("OK" if r else "FAIL")
        print(f"{s[0]:6s} {status:5s} {time.time() - t0:7.1f}s  {s[1]}", flush=True)
        if status == "FAIL":
            print(f"Stopped. See run_logs/{s[0]}.log"); sys.exit(1)
    print(f"Done in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
