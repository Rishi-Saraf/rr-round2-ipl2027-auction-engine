"""S3 step 4: control test — does the feature prior beat a constant prior (same kf)? If not, the gain is shrinkage, not features.
Usage: python3 -I s3_04_control.py <out_dir>"""
import sys
from pathlib import Path
OUT = Path(sys.argv[1])
import numpy as np, pandas as pd
src = open(Path(__file__).resolve().parent / "s3_02_prior_blend.py").read()
G_ = {"__name__": "pb_defs"}; exec(compile(src.split("rows, tuned = [], {}")[0], "defs", "exec"), G_)
R, fit_prior, blend, arrays, boot_gain, KF_GRID, evaluate = (G_[k] for k in ["R", "fit_prior", "blend", "arrays", "boot_gain", "KF_GRID", "evaluate"])
gates = pd.read_csv(OUT / "skills_gate_decisions.csv")
rows = []
for _, g in gates[gates.skill != "wk_depth"].iterrows():
    sk, variant = g.skill, g.variant
    parts_feat_vs_const = []; res = {}
    for tune_tag, test_tag in [("fold_train", "fold_test"), ("fold_test", "fold_train")]:
        C_t = R[tune_tag]["COMP"][sk]; fit = C_t["wn"] >= G_["W_FIT"]
        const_t = pd.Series(np.average(C_t["mu"][fit], weights=C_t["wn"][fit]), index=C_t["mu"].index)
        kf_c = min((evaluate(tune_tag, sk, blend(tune_tag, sk, const_t, kf))["rmse"], kf) for kf in KF_GRID)[1]
        pr_t, _ = fit_prior(tune_tag, sk, variant)
        kf_f = min((evaluate(tune_tag, sk, blend(tune_tag, sk, pr_t, kf))["rmse"], kf) for kf in KF_GRID)[1]
        C_s = R[test_tag]["COMP"][sk]; fit_s = C_s["wn"] >= G_["W_FIT"]
        const_s = pd.Series(np.average(C_s["mu"][fit_s], weights=C_s["wn"][fit_s]), index=C_s["mu"].index)
        pr_s, _ = fit_prior(test_tag, sk, variant)
        y, w, a = arrays(test_tag, sk, blend(test_tag, sk, const_s, kf_c)); _, _, b = arrays(test_tag, sk, blend(test_tag, sk, pr_s, kf_f))
        _, _, e = arrays(test_tag, sk, C_s["mu"])
        parts_feat_vs_const.append((y, w, a, b))
        res[test_tag] = dict(n=len(y), kf_const=kf_c, kf_feat=kf_f,
                             rmse_eng=np.sqrt(np.sum(w*(y-e)**2)/np.sum(w)), rmse_const=np.sqrt(np.sum(w*(y-a)**2)/np.sum(w)), rmse_feat=np.sqrt(np.sum(w*(y-b)**2)/np.sum(w)),
                             rho_eng=pd.Series(e).corr(pd.Series(y), method="spearman"), rho_const=pd.Series(a).corr(pd.Series(y), method="spearman"), rho_feat=pd.Series(b).corr(pd.Series(y), method="spearman"))
    p_r, p_s = boot_gain(parts_feat_vs_const)
    f = res["fold_test"]
    rows.append(dict(skill=sk, variant=variant, gate_decision=g.decision, n_fwd=f["n"], kf_const_fwd=f["kf_const"], kf_feat_fwd=f["kf_feat"],
                     rmse_engine_fwd=f["rmse_eng"], rmse_const_fwd=f["rmse_const"], rmse_feat_fwd=f["rmse_feat"],
                     rho_engine_fwd=f["rho_eng"], rho_const_fwd=f["rho_const"], rho_feat_fwd=f["rho_feat"],
                     p_boot_feat_beats_const_rmse=p_r, p_boot_feat_beats_const_rho=p_s))
ctl = pd.DataFrame(rows); ctl.to_csv(OUT / "skills_control_feature_vs_constant.csv", index=False)
pd.set_option("display.width", 250); print(ctl.round(4).to_string(index=False))
