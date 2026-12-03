#!/usr/bin/env python3
"""
Master reproducible pipeline runner for Rajasthan Royals IPL 2027 Checkpoint 1.1.
Runs every stage in strict dependency order, stopping immediately on the first failure.
All random seeds are fixed via scripts/config.py (RANDOM_SEED = 42).
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

STEPS = [
    ("1. Generate docs/CONSTANTS.md from config.py", ["python3", str(SCRIPTS / "config.py")]),
    ("2. Rebuild leak-free auction-cutoff features (2024-11-23 & 2025-12-15)", ["python3", str(SCRIPTS / "build_r2_vectors_cutoff.py")]),
    ("3. Run V3 Switches A-G backtest with auction cutoffs & leakage asserts", ["python3", str(SCRIPTS / "rr_v3_engine.py")]),
    ("4. Build final V3 leaderboards, eye-tests & RR Best-XII hook", ["python3", str(SCRIPTS / "rr_v3_build_final.py")]),
    ("5. Run Fix 1 Match-Win Margin Decomposition & Pre-Season Predictive Test", ["python3", str(SCRIPTS / "test_win_decomp_weights.py")]),
    ("6. Run Fixes 2, 4, 5, 6, 7 Nonlinear Submodular & Exact Knapsack Engine", ["python3", str(SCRIPTS / "rr_nonlinear_submod_v2.py")]),
    ("7. Integrate V3 rankings into feature CSVs & rebuild/validate Excel workbook", ["python3", str(SCRIPTS / "update_r2_excel_to_v3.py")]),
    ("8. Build & LibreOffice-validate RR_Player_Feature_Vectors.xlsx (0 errors)", ["python3", str(SCRIPTS / "build_r2_excel.py")]),
    ("9. Run dual-method verification & reconciliation audit", ["python3", str(SCRIPTS / "verify_checkpoint_1_1.py")]),
]


def main():
    t0 = time.time()
    print("=" * 72)
    print("RAJASTHAN ROYALS IPL 2027 — CHECKPOINT 1.1 FULL PIPELINE RUNNER")
    print("=" * 72)
    for label, cmd in STEPS:
        ts = time.time()
        print(f"\n>>> {label}")
        res = subprocess.run(cmd, cwd=str(ROOT))
        if res.returncode != 0:
            print(f"\n[FAIL] Stopped at: {label} (exit code {res.returncode})")
            sys.exit(res.returncode)
        print(f"[PASS] {label} ({time.time() - ts:.1f}s)")
    print(f"\nALL {len(STEPS)} STAGES PASSED in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
