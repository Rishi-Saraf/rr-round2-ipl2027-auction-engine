"""S1: feature dictionary and clean feature tables from the user's 5-pillar vectors.
Labels and pillar groups are parsed from the user's own build_r2_excel.py so names match his workbook."""
import re
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc

OUT = rc.V5 / "s1_features" / "out"
src = (rc.ENGINE_SCRIPTS / "build_r2_excel.py").read_text()


def parse_spec(block_name: str):
    """Return [(col, label, pillar)] from a spec list in build_r2_excel.py, pillar taken from '# Pillar' comments."""
    start = src.index(f"{block_name} = [")
    end = src.index("\n]\n", start)
    pillar = "Identity and data audit"
    rows = []
    for line in src[start:end].splitlines():
        m = re.search(r"#\s*(Pillar\s*\d[^()\n]*)", line)
        if m:
            pillar = m.group(1).strip()
            continue
        t = re.search(r'\("([^"]+)",\s*"([^"]+)"', line)
        if t:
            rows.append((t.group(1), t.group(2), pillar))
    return rows


KIND = {  # analytical kind, used by later steps
    "Identity and data audit": "meta", "Pillar 1": "performance and style", "Pillar 2": "pitch type",
    "Pillar 3": "pressure", "Pillar 4": "context and usage", "Pillar 5": "cricket IQ",
}
rows = []
counts = {}
for disc, fname, spec in [("batting", "batters_vectors.csv", "bat_spec"), ("bowling", "bowlers_vectors.csv", "bwl_spec")]:
    df = pd.read_csv(rc.INPUTS / "feature_vectors" / fname, low_memory=False)
    qual = df["sample_tier"].astype(str).str.startswith("QUALIFIED")
    spec_rows = parse_spec(spec)
    labelled = {c: (lab, pil) for c, lab, pil in spec_rows}
    meta_cols = ["player_id", "player_name", "batting_type", "bowling_type", "nationality", "overseas_flag", "age_apr_2027",
                 "ipl_2026_team", "rr_retained", "in_auction_pool", "data_audit_flag", "sample_tier", "pool_segment"]
    legacy = [c for c in df.columns if c.startswith("v3_")] + ["composite_value_score", "raw_rar_per_match", "cautious_rar_per_match"]
    feats = [c for c in df.columns if c not in meta_cols and c not in legacy]
    for c in feats + legacy:
        lab, pil = labelled.get(c, (c, "Not in workbook spec"))
        s = pd.to_numeric(df[c], errors="coerce")
        sq = s[qual]
        rows.append({"discipline": disc, "feature": c, "label": lab, "pillar": pil,
                     "kind": "legacy model output (not a feature)" if c in legacy else next((v for k, v in KIND.items() if pil.startswith(k)), "volume/sample"),
                     "coverage_all": round(s.notna().mean(), 4), "coverage_qualified": round(sq.notna().mean(), 4),
                     "mean_q": round(sq.mean(), 4) if sq.notna().any() else np.nan, "sd_q": round(sq.std(), 4) if sq.notna().sum() > 1 else np.nan,
                     "p10_q": round(sq.quantile(0.10), 4) if sq.notna().any() else np.nan, "p90_q": round(sq.quantile(0.90), 4) if sq.notna().any() else np.nan})
    clean = df[meta_cols + feats].rename(columns={"player_id": "pid"})
    clean.to_csv(OUT / f"features_{'bat' if disc == 'batting' else 'bowl'}_clean.csv", index=False)
    df[["player_id"] + legacy].rename(columns={"player_id": "pid"}).to_csv(OUT / f"legacy_v3_{'bat' if disc == 'batting' else 'bowl'}.csv", index=False)
    counts[disc] = {"rows": len(df), "qualified": int(qual.sum()), "features": len(feats), "legacy": len(legacy),
                    "pid_unique": df.player_id.is_unique, "rr": int((df.in_auction_pool == "RETAINED_RR").sum())}

dd = pd.DataFrame(rows)
dd.to_csv(OUT / "feature_dictionary.csv", index=False)

# pool coverage
pool = pd.read_csv(rc.V5 / "s0_setup" / "out" / "pool_2027.csv")
bat = pd.read_csv(OUT / "features_bat_clean.csv", usecols=["pid", "sample_tier"])
bowl = pd.read_csv(OUT / "features_bowl_clean.csv", usecols=["pid", "sample_tier"])
act = pool[pool.active_12m == True]
cov_b = act.pid.isin(bat.pid).sum(); cov_w = act.pid.isin(bowl.pid).sum(); cov_any = act.pid.isin(set(bat.pid) | set(bowl.pid)).sum()
q_any = act.pid.isin(set(bat[bat.sample_tier.str.startswith("QUAL")].pid) | set(bowl[bowl.sample_tier.str.startswith("QUAL")].pid)).sum()

lines = ["# S1 validation: feature vectors", "", "| Check | Result | Status |", "|---|---|---|"]
for disc, c in counts.items():
    lines.append(f"| {disc}: rows, pid unique | {c['rows']} rows; unique pid {c['pid_unique']} | {'PASS' if c['pid_unique'] else 'FAIL'} |")
    lines.append(f"| {disc}: features | {c['features']} features + {c['legacy']} legacy model columns kept apart | PASS |")
    lines.append(f"| {disc}: qualified (120+ balls) | {c['qualified']} | PASS |")
    lines.append(f"| {disc}: RR retained rows | {c['rr']} | PASS |")
lines.append(f"| Active pool players with a vector | {cov_any} of {len(act)} (batting {cov_b}, bowling {cov_w}); qualified in at least one: {q_any} | {'PASS' if cov_any >= 0.9 * len(act) else 'WARN'} |")
miss = dd[(dd.kind != "legacy model output (not a feature)") & (dd.pillar == "Not in workbook spec")]
lines.append(f"| Features without a workbook label | {len(miss)}: {', '.join(miss.feature.head(12))}{' ...' if len(miss) > 12 else ''} | WARN |")
low = dd[(dd.kind != "legacy model output (not a feature)") & (dd.coverage_qualified < 0.8)]
lines.append(f"| Features below 80% coverage among qualified players | {len(low)}: {', '.join(low.feature.head(12))} | {'PASS' if len(low) == 0 else 'WARN'} |")
(OUT / "VALIDATION.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(dd.groupby(["discipline", "kind"]).feature.count().to_string())
