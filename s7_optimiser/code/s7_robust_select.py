"""S7 robust selection (Model). Value differences inside the band are noise (calibration slope SE about 30%), and the plan
moves with the quality-lens definition. So a portfolio is kept only if it is within TOL of the best three-lens value under
EVERY listed value set; then the s7_final_select rule: max Best-12 gain (rounded 0.01), ties on mean value fraction, then
P(within purse). Value sets are given as POOLTAG:SELECTTAG pairs (pool file X*_main_three_lens_pool.csv, best value and
candidate list from SELECTTAG_*). Option 'confirmed' drops players whose 2027 registration is unconfirmed.
Usage: python3 -I s7_robust_select.py TAG TOL X1_main:FINAL3,X4_main:FINAL6 [confirmed]"""
import json, sys
import pandas as pd
TAG = sys.argv[1]; TOL = float(sys.argv[2]); SETS = [s.split(":") for s in sys.argv[3].split(",")]
CONF = len(sys.argv) > 4 and sys.argv[4] == "confirmed"
O = (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/s7_optimiser/out/"
P = {pt: pd.read_csv(O + f"{pt}_three_lens_pool.csv") for pt, _ in SETS}
Bv = {pt: json.load(open(O + f"{st}_final_summary.json"))["best_value"] for pt, st in SETS}
first = P[SETS[0][0]]; name2pid = dict(zip(first.list_name, first.pid))
unconf = set(first[first.pool_source.astype(str).str.contains("registration_unconfirmed")].pid)
C = pd.concat([pd.read_csv(O + f"{st}_candidates_within_tol.csv") for _, st in SETS])
C["pids"] = C.players.apply(lambda s: tuple(sorted(name2pid[n] for n in s.split(" + "))))
C = C.drop_duplicates("pids").copy()
fc = []
for pt, _ in SETS:
    v = P[pt].set_index("pid").value_above_floor
    C[f"frac_{pt}"] = C.pids.apply(lambda p: v.loc[list(p)].sum()) / Bv[pt]; fc.append(f"frac_{pt}")
C["frac_min"] = C[fc].min(axis=1); C["frac_mean"] = C[fc].mean(axis=1)
C["has_unconfirmed"] = C.pids.apply(lambda p: bool(set(p) & unconf))
R = C[C.frac_min >= TOL - 1e-9]
if CONF:
    R = R[~R.has_unconfirmed]
R = R.sort_values(["b12_rounded", "frac_mean", "p_within_purse"], ascending=False).reset_index(drop=True)
cols = ["players", "cost", "cost_q50", "os_buys"] + fc + ["b12_gain_v5", "b12_gain_v42", "b12_rounded", "p_within_purse", "has_pathirana", "has_unconfirmed"]
R[cols].round(4).to_csv(O + f"{TAG}_robust_candidates.csv", index=False)
C[cols].round(4).to_csv(O + f"{TAG}_all_pooled_candidates.csv", index=False)
print(f"{TAG}: {len(C)} pooled candidates; {len(R)} within {TOL} under all of {[s[0] for s in SETS]}" + (" (registration-confirmed only)" if CONF else ""))
print(R[cols].head(6).round(3).to_string())
