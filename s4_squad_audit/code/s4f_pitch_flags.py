"""S4f: pitch flags for batters and physical-evidence notes for the picks (descriptive; no change to values).

Pitch flag (from s4e, shrunk split, runs per ball above par; low-scoring = C1+C2, high-scoring = C0+C3):
  "Untested on slow pitches"   if fewer than 120 soft balls on low-scoring pitches
  "Flat-track lean"            if shrunk split <= -0.05 (5 runs per 100 balls worse on low-scoring pitches)
  "Better on slow pitches"     if shrunk split >= +0.05
  "No clear pitch lean"        otherwise
Bowlers get no individual pitch flag: their splits did not repeat across eras (s4d, r = -0.07).
Physical notes: the player's percentile among qualified peers (120+ balls) on process features from the user's vectors."""
import os
import re
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc

V = rc.V5
OUT = V / "s4_squad_audit" / "out"
sp = pd.read_csv(OUT / "batter_pitch_split.csv").rename(columns={"striker_id": "pid"})
if "pid" not in sp.columns:
    sp = sp.rename(columns={sp.columns[0]: "pid"})


def flag(r):
    if r.nl < 120:
        return "Untested on slow pitches"
    if r.split_shrunk <= -0.05:
        return "Flat-track lean"
    if r.split_shrunk >= 0.05:
        return "Better on slow pitches"
    return "No clear pitch lean"


sp["pitch_flag"] = sp.apply(flag, axis=1)
pool = pd.read_csv(V / "s0_setup" / "out" / "pool_2027.csv")
ids = set(pool.pid.dropna().astype(int)) | set(rc.RR_IDS)
keep = sp[sp.pid.isin(ids)][["pid", "player", "n", "nl", "nh", "share_low", "low", "high", "split", "shrink", "split_shrunk", "rr_pitch_adj_per_100b", "pitch_flag"]]
keep.round(4).to_csv(OUT / "pitch_flags.csv", index=False)

# physical-evidence percentiles
fb = pd.read_csv(V / "s1_features" / "out" / "features_bat_clean.csv")
fw = pd.read_csv(V / "s1_features" / "out" / "features_bowl_clean.csv")
BAT = {"clean_contact_pct": ("clean contact", +1), "false_shot_pct": ("false shots", -1), "rae_good": ("value vs good length", +1),
       "rae_short": ("value vs short balls", +1), "rae_yorker": ("value vs yorkers", +1), "rae_vs_spin": ("value vs spin", +1),
       "rae_vs_pace": ("value vs pace", +1), "crease_disruption_pct": ("crease movement", +1)}
BWL = {"len_yorker_full_pct": ("yorker/full share", +1), "len_good_hard_pct": ("good/hard length share", +1), "median_speed_kph": ("pace", +1),
       "induced_false_shot_pct": ("false shots induced", +1), "econ_vs_par_death": ("death economy vs par", -1),
       "econ_vs_par_mid": ("middle-overs economy vs par", -1), "dot_pct": ("dot balls", +1), "variation_mix_pct": ("variations", +1)}


def pct_table(df, cols, nball):
    q = df[df[nball] >= 120].copy()
    out = df[["pid"]].copy()
    for c, (lab, sgn) in cols.items():
        ref = pd.to_numeric(q[c], errors="coerce").dropna() * sgn
        vals = pd.to_numeric(df[c], errors="coerce") * sgn
        out[c] = [np.nan if pd.isna(v) else round(float((ref < v).mean() * 100), 0) for v in vals]
    return out.set_index("pid")


PB, PW = pct_table(fb, BAT, "balls_faced"), pct_table(fw, BWL, "legal_balls")
nb = fb.set_index("pid").balls_faced; nw = fw.set_index("pid").legal_balls
plan = pd.read_csv(V / "s7_optimiser" / "out" / f"{os.environ.get('PLAN_TAG', 'FINAL3')}_final_plan.csv")
names = list(plan.player) + ["Trent Boult", "Mustafizur Rahman", "Abishek Porel", "Lockie Ferguson", "Nitish Rana", "Avesh Khan"]
for extra in [t for t in os.environ.get("EXTRA_TAGS", "").split(",") if t]:  # Plan B and the marquee alternative
    names += list(pd.read_csv(V / "s7_optimiser" / "out" / f"{extra}_final_plan.csv").player)
for c in ("alt_1", "alt_2"):
    names += [re.sub(r" \(₹.*$", "", str(x)) for x in plan[c] if str(x) not in ("", "—", "nan")]
names = list(dict.fromkeys(names))
nm2pid = dict(zip(pool.list_name, pool.pid))
rows = []
for nm in names:
    p = nm2pid.get(nm)
    if p is None or pd.isna(p):
        continue
    p = int(p)
    bwl_n, bat_n = float(nw.get(p, 0) or 0), float(nb.get(p, 0) or 0)
    if bwl_n > bat_n:
        tab, cols, n = PW, BWL, bwl_n
    else:
        tab, cols, n = PB, BAT, bat_n
    r = tab.loc[p] if p in tab.index else None
    if r is None:
        continue
    ranked = sorted([(c, r[c]) for c in cols if pd.notna(r[c])], key=lambda x: -x[1])
    strong = "; ".join(f"{cols[c][0]} (percentile {int(v)})" for c, v in ranked[:2])
    weak = "; ".join(f"{cols[c][0]} (percentile {int(v)})" for c, v in ranked[-2:])
    if bwl_n > bat_n:
        pf = "Bowler: no individual pitch flag (bowler splits did not repeat across eras)"
    else:
        pf = keep.set_index("pid").pitch_flag.get(p, "No data")
    rows.append({"player": nm, "pid": p, "discipline": "bowling" if bwl_n > bat_n else "batting", "balls": int(n),
                 "strongest (percentile among qualified peers)": strong, "weakest": weak, "pitch_flag": pf, **{cols[c][0]: r[c] for c in cols}})
N = pd.DataFrame(rows)
N.to_csv(OUT / "pick_physical_notes.csv", index=False)
print(keep.pitch_flag.value_counts().to_string())
print(N[["player", "discipline", "balls", "strongest (percentile among qualified peers)", "weakest", "pitch_flag"]].to_string(index=False))
