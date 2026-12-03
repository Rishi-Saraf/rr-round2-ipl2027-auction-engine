"""S3c: does the contact-quality prior still pass if applied only to a player's PRIMARY discipline? (Model check)
Primary = the discipline with more balls in the cutoff feature files. Same fold-2 target, same k (3200) as S3b."""
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
src = open((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/s3_skills/code/s3b_quality_prior.py").read()
exec(src.split('print("fold 1 (earlier)')[0])
rng2 = np.random.default_rng(7)
F2 = fold("2025", "2025-12-15", "2025-12-15", "2026-11-26")
fb = pd.read_csv(f"{V}/inputs/leak_free_cutoffs/features_bat_2025.csv").set_index("player_id")["Balls Faced"]
fw = pd.read_csv(f"{V}/inputs/leak_free_cutoffs/features_bowl_2025.csv").set_index("player_id")["Legal Balls"]
rows = []
for disc, other in [("batting", fw), ("bowling", fb)]:
    d = F2[disc]["d"].copy()
    d["n_other"] = d.pid.map(other).fillna(0)
    for lab, sub in [("low_all (as tested)", d[d.n < 300]), ("low_primary_only", d[(d.n < 300) & (d.n >= d.n_other)]),
                     ("low_secondary_only", d[(d.n < 300) & (d.n < d.n_other)]),
                     ("thin_player (both < 300)", d[(d.n < 300) & (d.n_other < 300)]),
                     ("specialist_offdiscipline (other >= 300)", d[(d.n < 300) & (d.n_other >= 300)])]:
        if len(sub) < 10:
            rows.append({"discipline": disc, "group": lab, "n": len(sub)}); continue
        r0 = spearmanr(sub.rar, sub.val).statistic; r1 = spearmanr(blend(sub, 3200), sub.val).statistic
        w = 0
        for _ in range(1000):
            s = sub.sample(len(sub), replace=True, random_state=int(rng2.integers(1e9)))
            w += spearmanr(blend(s, 3200), s.val).statistic > spearmanr(s.rar, s.val).statistic
        rows.append({"discipline": disc, "group": lab, "n": len(sub), "rho_rar": round(r0, 3), "rho_blend": round(r1, 3), "boot_win": w / 1000})
T = pd.DataFrame(rows); print(T.to_string()); T.to_csv((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/s3_skills/out/quality_primary_subset_test.csv", index=False)
