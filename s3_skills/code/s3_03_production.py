"""S3 step 3: 2027 production skills (engine + gated feature-prior blend), U_v5 pickle, validation, impact check.
Usage: python3 -I s3_03_production.py <out_dir>
"""
import sys, pickle
from pathlib import Path
OUT = Path(sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import importlib.util
spec = importlib.util.spec_from_file_location("pb", str(Path(__file__).resolve().parent / "s3_02_prior_blend.py"))
# reuse helpers without rerunning the backtest: exec only the definitions
src = open(Path(__file__).resolve().parent / "s3_02_prior_blend.py").read()
defs = src.split("rows, tuned = [], {}")[0]
G_ = {"__name__": "pb_defs"}
sys.argv = [sys.argv[0], str(OUT)]
exec(compile(defs, "s3_02_defs", "exec"), G_)
R, fit_prior, blend = G_["R"], G_["fit_prior"], G_["blend"]
SKILLS9 = G_["SKILLS9"]

gates = pd.read_csv(OUT / "skills_gate_decisions.csv")
adopt = gates[gates.decision == "blend"].set_index("skill")
C = R["prod_2027"]["COMP"]; U_eng = R["prod_2027"]["U"].copy(); z = C["_meta"]["z_risk"]
SK_SLICES = [s for s in SKILLS9 if s != "wk_depth"]


def u_from_mu(sk, mu):
    c = C[sk]
    cons = mu - z * c["se"]
    qual = cons[c["ipl"] >= 40]
    repl = float(qual.quantile(0.20)) if len(qual) >= 15 else -0.10
    return (np.maximum((cons - repl) * c["bpm"], 0.0) * c["gate"]).round(3), repl


# sanity: formula with engine mu reproduces engine U exactly
repro = {sk: float((u_from_mu(sk, C[sk]["mu"])[0] - U_eng[sk]).abs().max()) for sk in SK_SLICES}
U5 = U_eng.copy(); src = pd.DataFrame("engine", index=U5.index, columns=SKILLS9); prior_meta = {}
for sk, row in adopt.iterrows():
    pr, meta = fit_prior("prod_2027", sk, row["variant"])
    kf = float(row["kf_forward"])
    mu_b = blend("prod_2027", sk, pr, kf)
    U5[sk], repl = u_from_mu(sk, mu_b)
    changed = pr.reindex(U5.index).notna()
    src.loc[changed, sk] = f"blend(kf={kf:g},{row['variant']})"
    prior_meta[sk] = dict(variant=row["variant"], kf=kf, n_fit=meta["n_fit"], alpha=meta["alpha"], n_features=len(meta["cols"]), repl=repl,
                          top_coefs=sorted(zip(meta["cols"], meta["model"].coef_), key=lambda x: -abs(x[1]))[:6])
    print(f"{sk}: prior fitted on {meta['n_fit']} players, {len(meta['cols'])} MECH features, alpha {meta['alpha']:.2f}; top coefs {[(c, round(v, 4)) for c, v in prior_meta[sk]['top_coefs']]}")

# ---- skills_2027.csv
names = R["_names"]
se = pd.DataFrame({f"se_{sk}": C[sk]["se"] for sk in SK_SLICES})
balls = pd.DataFrame({"bat_balls_weighted": sum(C[s]["wn"] for s in ["bat_pp", "bat_mid_pace", "bat_mid_spin", "bat_death"]),
                      "bowl_legal_balls_weighted": sum(C[s]["wn"] for s in ["bowl_pp_pace", "bowl_mid_spin", "bowl_mid_pace", "bowl_death"]),
                      "ipl_balls_faced": C["bat_pp"]["ipl"] + C["bat_mid_pace"]["ipl"] + C["bat_mid_spin"]["ipl"] + C["bat_death"]["ipl"]})
out = U5[SKILLS9].copy()
out.insert(0, "player_name", names.reindex(out.index).values)
out = out.join(se).join(src.add_prefix("source_")).join(balls.round(1))
out.index.name = "pid"
out.to_csv(OUT / "skills_2027.csv")

# ---- U_v5 pickle, same structure as engine_state.pkl
st = pickle.load(open((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/inputs/engine/engine_state.pkl", "rb"))
st5 = dict(st); st5["U"] = U5[SKILLS9].copy(); st5["note"] = "S3 v5: engine U with gated feature-prior blend for " + ", ".join(adopt.index)
pickle.dump(st5, open(OUT / "engine_state_v5.pkl", "wb"))

# ---- impact check with the user's scorer
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/upstream/engine_scripts")
from rr_role_cluster_pipeline_p2 import FastVenueScorer
ret = st["ret_ids"]
v42 = pd.read_csv((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/inputs/v4_reference/v4_2_best_six_realistic.csv")
planB = v42[v42.plan == "B"].sort_values("slot").pack_player_id.astype(int).tolist()
planA43 = [8661, 4807, 3782]
imp = []
for lab, U in [("v4.2 U", st["U"]), ("U_v5", st5["U"])]:
    sc = FastVenueScorer(U, st["os_map"], *st["params"])
    imp.append(dict(U=lab, retained=round(sc.score_14games(ret), 3), planA_v43=round(sc.score_14games(ret + planA43), 3), planB_v42=round(sc.score_14games(ret + planB), 3)))
imp = pd.DataFrame(imp); imp.to_csv(OUT / "impact_check.csv", index=False); print(imp.to_string(index=False))

# ---- movers among pool + RR for the blended skills
pool = pd.read_csv((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/s0_setup/out/pool_2027.csv") if Path((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/s0_setup/out/pool_2027.csv").exists() else None
ids_int = set(st["ret_ids"]) | (set(pool.pid.dropna().astype(int)) if pool is not None else set())
mv = []
for sk in adopt.index:
    d = pd.DataFrame({"pid": U5.index, "player": names.reindex(U5.index).values, "v42": st["U"][sk].reindex(U5.index).values, "v5": U5[sk].values})
    d["delta"] = d.v5 - d.v42; d["skill"] = sk; d["rr_or_pool"] = d.pid.isin(ids_int)
    mv.append(d[d.rr_or_pool & ((d.v42 > 0) | (d.v5 > 0))])
mv = pd.concat(mv)
mv.to_csv(OUT / "blend_movers_rr_and_pool.csv", index=False)
for sk in adopt.index:
    m = mv[mv.skill == sk]
    print(f"\n{sk}: RR+pool players with value: {len(m)}; rank corr v4.2 vs v5 = {m[['v42','v5']].corr(method='spearman').iloc[0,1]:.3f}")
    print(" top 8 v5:", m.sort_values("v5", ascending=False).head(8)[["player", "v42", "v5"]].round(2).values.tolist())
    print(" biggest rises:", m.sort_values("delta", ascending=False).head(5)[["player", "v42", "v5"]].round(2).values.tolist())
    print(" biggest falls:", m.sort_values("delta").head(5)[["player", "v42", "v5"]].round(2).values.tolist())

# ---- VALIDATION.md
bt = pd.read_csv(OUT / "skills_backtest.csv")
L = ["# S3 skills — validation", "", "Prepared 02.12.2026. Engine = user's v4.x `build_risk_adjusted_skill_matrix` (instrumented copy, body verbatim).", "",
     "| Check | Result | Status |", "|---|---|---|"]
def row(c, r, ok, warn=False): L.append(f"| {c} | {r} | {'PASS' if ok and not warn else ('WARN' if ok else 'FAIL')} |")
row("Leak: train fold cutoff", f"max delivery date {R['fold_train']['max_date']} <= 2024-11-23; targets {R['fold_train']['target_window']}", R['fold_train']['max_date'] <= "2024-11-23")
row("Leak: test fold cutoff", f"max delivery date {R['fold_test']['max_date']} <= 2025-12-15; targets {R['fold_test']['target_window']}", R['fold_test']['max_date'] <= "2025-12-15")
row("Feature files", "fold features = leak_free_cutoffs/features_*_2024 (cutoff 23.11.2024) and _2025 (15.12.2025); 2027 = user's batters/bowlers_vectors.csv", True)
row("Engine reproduction (2027, all 9 skills)", f"max |U_rebuilt - U_v4.2| = {R['_repro']['max_abs_diff']}", R['_repro']['max_abs_diff'] == 0.0)
row("U formula reproduction from components", f"max diff per slice skill = {max(repro.values())}", max(repro.values()) == 0.0)
kept = [s for s in SKILLS9 if s not in adopt.index]
d_kept = float((U5[kept] - st["U"][kept].reindex(U5.index)).abs().max().max())
row("Engine kept exactly where gate says 'engine'", f"{len(kept)} skills, max diff {d_kept}", d_kept == 0.0)
row("Rows", f"skills_2027.csv {len(out)} players (= v4.2 U {len(st['U'])})", len(out) == len(st["U"]))
row("Gate sample size", "out-of-sample n per skill 22-46 per fold; bootstrap required >= 75% wins on RMSE and Spearman", True, warn=True)
L += ["", "## Gate decisions (out of sample; target = realized per-ball slice value in the next IPL season, players with >= 40 balls)", "",
      "| Skill | Prior features | kf | n fwd / rev | RMSE engine → blend (fwd) | Spearman engine → blend (fwd) | Pooled RMSE | Pooled Spearman | Boot P(RMSE better) | Boot P(Spearman better) | Decision |",
      "|---|---|---:|---|---|---|---|---|---:|---:|---|"]
for _, g in gates[gates.skill != "wk_depth"].iterrows():
    L.append(f"| {g.skill} | {g.variant} | {g.kf_forward:g} | {int(g.n_forward)} / {int(g.n_reverse)} | {g.rmse_engine_fwd:.4f} → {g.rmse_blend_fwd:.4f} | {g.rho_engine_fwd:.3f} → {g.rho_blend_fwd:.3f} | "
             f"{g.rmse_engine_pooled:.4f} → {g.rmse_blend_pooled:.4f} | {g.rho_engine_pooled:.3f} → {g.rho_blend_pooled:.3f} | {g.p_boot_rmse_better:.2f} | {g.p_boot_rho_better:.2f} | **{g.decision}** |")
L.append("| wk_depth | — | — | — | — | — | — | — | — | — | **engine** (no per-ball keeping target) |")
L += ["", "Rule: adopt only if pooled RMSE and Spearman both improve, the forward fold (train 2024→2025, test 2025→2026) does not get worse on either, and the paired bootstrap shows the blend better in at least 75% of resamples on both.",
      "MECH = style and mechanics features only (no outcome rates, pressure, form or selection features); ALL = every feature. Variant chosen on the training fold only.",
      "kf capped at 1,000 weighted balls so the player's own data always keep weight.", "",
      "## Impact on squad scores (Model)", "", imp.to_markdown(index=False), "",
      "Note: SE columns are the engine's rate-scale posterior SE per slice; for blended skills the engine SE is kept (conservative). wk_depth SE not exported by the engine."]
(OUT / "VALIDATION.md").write_text("\n".join(L) + "\n")
pickle.dump(prior_meta, open(OUT / "cache" / "prior_meta.pkl", "wb"))
print("\nwritten")
