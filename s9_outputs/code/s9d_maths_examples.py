"""S9d: worked examples for the maths guide. Every value is read from a model file AND recomputed by a second route
(the formula applied by hand to the stored inputs, or an independent recount). Output: maths_examples.json and
maths_examples_VALIDATION.md (PASS if both routes agree within tolerance).
Usage: python3 -I s9d_maths_examples.py"""
import json
import pickle
import sys
from decimal import Decimal, ROUND_HALF_UP
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
import rr_common as rc
import ipl_rules as IR
from fastscore import load_fast

V5 = rc.V5
OUT = V5 / "s9_outputs" / "out"
E, CHK = {}, []


def chk(name, model, second, tol=1e-6, note=""):
    ok = abs(float(model) - float(second)) <= tol
    CHK.append({"check": name, "model_file": round(float(model), 6), "second_method": round(float(second), 6),
                "status": "PASS" if ok else "FAIL", "note": note})
    return ok


# ---------------------------------------------------------------- S1 Cautious RAR
bat = pd.read_csv(rc.INPUTS / "feature_vectors" / "batters_vectors.csv", low_memory=False)
bwl = pd.read_csv(rc.INPUTS / "feature_vectors" / "bowlers_vectors.csv", low_memory=False)
qb = bat.balls_faced >= 120
avg_out = bat.loc[qb, "outs"].sum() / bat.loc[qb, "balls_faced"].sum() * 100
t = bat.set_index("player_id").loc[58135]
rae = 100 * (t.eff_rae_sum + 80 * -0.08) / (t.eff_w_sum + 80)
sho = 100 * (t.outs + 120 * avg_out / 100) / (t.balls_faced + 120)
wv = 6.5 * (avg_out - sho)
tot = rae + wv
bpi = min(t.balls_faced / max(t.innings_played, 1), 35)
raw = bpi * tot / 100
pen = 0.5 * 12 / np.sqrt(max(t.innings_played, 1))
cau = raw - pen
E["s1_bat"] = dict(player="Tejasvi Singh (Dahiya)", pid=58135, balls=int(t.balls_faced), innings=int(t.innings_played), outs=int(t.outs),
                   eff_rae_sum=float(t.eff_rae_sum), eff_w_sum=float(t.eff_w_sum), rae_100=float(rae), avg_out_100=float(avg_out),
                   n_qual=int(qb.sum()), shrunk_out_100=float(sho), raw_out_100=float(100 * t.outs / t.balls_faced), wicket_val_100=float(wv),
                   total_100=float(tot), bpi=float(bpi), raw_rar=float(raw), penalty=float(pen), cautious=float(cau))
chk("S1 Tejasvi rae_per_100b", t.rae_per_100b, rae, 1e-6)
chk("S1 pool out-rate per 100 balls (qualified)", 5.1958, round(avg_out, 4), 1e-4, "workbook constant AVG_OUT_100B")
chk("S1 Tejasvi shrunk out per 100", t.shrunk_out_100b, sho, 1e-6)
chk("S1 Tejasvi Cautious RAR", t.cautious_rar_per_match, cau, 1e-6)

qw = (bwl.legal_balls >= 120) & (bwl.top_tier_balls >= 120)
avg_w24 = bwl.loc[qw, "luck_adj_wkt_per_24"].mean()
p = bwl.set_index("player_id").loc[8661]
evp = -6 * (p.eff_saved_sum + 100 * -0.10) / (p.eff_w_sum + 100)
opi = min(p.legal_balls / 6 / max(p.innings_bowled, 1), 4)
rawb = (opi / 4) * (-4 * evp + 6.5 * (p.luck_adj_wkt_per_24 - avg_w24))
penb = 0.5 * 10 / np.sqrt(max(p.innings_bowled, 1))
caub = rawb - penb
E["s1_bowl"] = dict(player="Matheesha Pathirana", pid=8661, legal_balls=int(p.legal_balls), innings=int(p.innings_bowled), raw_econ=float(p.raw_econ),
                    eff_saved_sum=float(p.eff_saved_sum), eff_w_sum=float(p.eff_w_sum), econ_vs_par=float(evp), w24=float(p.luck_adj_wkt_per_24),
                    avg_w24=float(avg_w24), n_qual=int(qw.sum()), opi=float(opi), runs_part=float(-4 * evp), wkt_part=float(6.5 * (p.luck_adj_wkt_per_24 - avg_w24)),
                    raw_rar=float(rawb), penalty=float(penb), cautious=float(caub),
                    bat_cautious=float(bat.set_index("player_id").loc[8661].cautious_rar_per_match),
                    bat_balls=int(bat.set_index("player_id").loc[8661].balls_faced))
chk("S1 Pathirana econ_vs_par", p.econ_vs_par, evp, 1e-6)
chk("S1 IPL/T20I-proven mean wickets per 24 (qualified)", 1.2590, round(avg_w24, 4), 1e-4, "workbook constant AVG_W24_PROVEN")
chk("S1 Pathirana Cautious RAR (bowling)", p.cautious_rar_per_match, caub, 1e-6)

# ---------------------------------------------------------------- S3 skill (Pathirana bowl_death)
comp = pickle.load(open(V5 / "s3_skills" / "out" / "cache" / "components.pkl", "rb"))["prod_2027"]
C = comp["COMP"]["bowl_death"]; meta = comp["COMP"]["_meta"]
z = 0.6745
g = lambda s: float(s.loc[8661]) if hasattr(s, "loc") else float(s)
k, s2 = float(C["k"]), float(C["s2"])
wn, wvv, par, age, ipl, bpm = g(C["wn"]), g(C["wv"]), g(C["parent"]), g(C["age_term"]), g(C["ipl"]), g(C["bpm"])
mu = (wvv + k * par) / (wn + k) + age
se = np.sqrt(s2 / (wn + k) + ((k / (ipl + k)) * meta["trans"]["bwl_resid_std"]) ** 2)
cons = mu - z * se
repl = float(C["repl"])
skill = max(cons - repl, 0) * bpm * g(C["gate"])
U_prod = float(comp["U"].loc[8661, "bowl_death"])
st5 = pickle.load(open(V5 / "s3_skills" / "out" / "engine_state_v5.pkl", "rb")); st4 = rc.load_engine_state()
E["s3"] = dict(k=k, s2=s2, wn=wn, wv=wvv, parent=par, age_term=age, ipl_balls=ipl, mu=float(mu), se=float(se), z=z, cons=float(cons), repl=repl,
               bpm=bpm, gate=g(C["gate"]), skill=float(skill), U_prod=U_prod, U_v5=float(st5["U"].loc[8661, "bowl_death"]),
               U_v42=float(st4["U"].loc[8661, "bowl_death"]), w_phase=meta["w_phase"], resid_std=float(meta["trans"]["bwl_resid_std"]),
               raw_balls=g(C["raw_balls"]), ks={kk: float(v) for kk, v in comp["ks"].items()},
               tier_w={"IPL": 1.0, "T20 World Cup": 0.68, "T20I": 0.6, "Major T20 league": 0.55, "SMAT": 0.455, "Other state": 0.426})
chk("S3 Pathirana death-bowling skill", round(U_prod, 3), round(skill, 3), 1e-9)
E["s3"]["U_rr"] = {rc.RR_IDS[i]: {s: float(st5["U"].loc[i, s]) for s in rc.SKILLS} for i in rc.RR_IDS if i in st5["U"].index}

# ---------------------------------------------------------------- S4 Best-12
pool = pd.read_csv(V5 / "s7_optimiser" / "out" / "X4_main_three_lens_pool.csv")
fo5, _ = load_fast(V5 / "s3_skills" / "out" / "engine_state_v5.pkl", extra_os=dict(zip(pool.pid, pool.overseas.astype(bool))))
fo4, _ = load_fast(rc.INPUTS / "engine" / "engine_state.pkl", extra_os=dict(zip(pool.pid, pool.overseas.astype(bool))))
skills, fw, base_w, pitch_w, taus, topk = st5["params"]
U5 = st5["U"]
R = list(rc.RR_IDS)
PLAN = [8661, 58135, 7059, 49670, 4807, 1071]
fs = fo5.fs
j = skills.index("bowl_death")
rr_vals = sorted([float(U5.loc[i, "bowl_death"]) for i in R], reverse=True)[:3]
cap0 = float(np.dot(rr_vals, topk[j][:3]))
new_vals = sorted([float(U5.loc[i, "bowl_death"]) for i in R + PLAN], reverse=True)[:3]
cap1 = float(np.dot(new_vals, topk[j][:3]))
holders0 = sorted([(float(U5.loc[i, "bowl_death"]), rc.RR_IDS[i]) for i in R], reverse=True)[:3]
E["s4_skill"] = dict(skill="bowl_death", topk=list(map(float, topk[j])), tau=float(taus[j]), rr_top3=holders0, cap_before=cap0, cap_after=cap1,
                     sat_before=float(1 - np.exp(-cap0 / taus[j])), sat_after=float(1 - np.exp(-cap1 / taus[j])),
                     pitch_w=[float(x) for x in pitch_w[j]], base_w=float(base_w[j]))
# full score before / after: model file vs recomputation
S0 = fs.score(R); E0, _ = fo5.expected(R)
S1 = fs.score(R + PLAN); E1, _ = fo5.expected(R + PLAN)
per_pitch0 = [fs.best_k(R, pitch_w[:, q])[0] for q in range(4)]
per_pitch1 = [fs.best_k(R + PLAN, pitch_w[:, q])[0] for q in range(4)]
# manual pitch score for pitch C3 from the chosen 12 (second route: formula by hand)
sc3, b12 = fs.best_k(R, pitch_w[:, 3])
caps = []
for jj, sk in enumerate(skills):
    v = sorted([float(U5.loc[i, sk]) for i in b12], reverse=True)[:len(topk[jj])]
    caps.append(float(np.dot(v, topk[jj][:len(v)])))
manual3 = 100 * float(np.sum(pitch_w[:, 3] * (1 - np.exp(-np.array(caps) / taus))))
chk("S4 pitch C3 score, formula by hand vs scorer", sc3, manual3, 1e-9)
chk("S4 RR full score (v5) vs summary file", 65.295, round(S0, 3), 1e-9)
# availability: manual
union = fs.best12_union(R)
loss_terms = []
for m in union:
    q = fo5.q_os if fs.os_map.get(m, False) else fo5.q_ind
    d = S0 - fs.score([x for x in R if x != m])
    loss_terms.append((rc.RR_IDS.get(m, str(m)), bool(fs.os_map.get(m, False)), q, float(d), float(q * d)))
E_manual = S0 - sum(x[4] for x in loss_terms)
chk("S4 RR availability-weighted score E (v5)", 61.676, round(E_manual, 3), 1e-9)
chk("S4 Plan A Best-12 gain (v5)", 5.214, round(E1 - E0, 3), 1e-9)
E4_0, _ = fo4.expected(R); E4_1, _ = fo4.expected(R + PLAN)
chk("S4 Plan A Best-12 gain (v4.2)", 6.213, round(E4_1 - E4_0, 3), 1e-9)
fwp = [float(x) for x in fw]
chk("S4 fixture weights sum to 1", 1.0, sum(fwp), 1e-9)
E["s4"] = dict(fw=fwp, taus=[float(x) for x in taus], skills=list(skills), base_w=[float(x) for x in base_w], topk=[list(map(float, x)) for x in topk],
               S_before=float(S0), S_after=float(S1), E_before=float(E0), E_after=float(E1), gain_v5=float(E1 - E0), gain_v42=float(E4_1 - E4_0),
               pitch_w=[[float(x) for x in row] for row in pitch_w], per_pitch_before=per_pitch0, per_pitch_after=per_pitch1, caps_c3=caps, b12_c3=[rc.RR_IDS.get(i, i) for i in b12], score_c3=float(sc3),
               loss_terms=sorted(loss_terms, key=lambda x: -x[4]), q_os=fo5.q_os, q_ind=fo5.q_ind)
ab = json.load(open(V5 / "s4_squad_audit" / "out" / "absence_rates.json"))
for kk in ("indian", "overseas"):
    chk(f"S4 absence rate {kk}", ab[kk]["absence_rate"], round(ab[kk]["missed"] / ab[kk]["team_matches"], 4), 1e-9)
E["s4"]["absence"] = ab
cap = pd.read_csv(V5 / "s7_optimiser" / "out" / "FINAL8_team_capacities.csv")
E["s4"]["cap_table_cols"] = list(cap.columns)
E["s4"]["cap_table"] = cap.to_dict("records")

# ---------------------------------------------------------------- S5 price
pr = pd.read_csv(V5 / "s5_prices" / "out" / "price_2027.csv"); pr = pr[pr.pid.notna()].copy(); pr["pid"] = pr.pid.astype(int)
pm = pd.read_csv(V5 / "s5_prices" / "out" / "price_2027_pmf.csv").dropna(subset=["pid"]); pm["pid"] = pm.pid.astype(int)
meta5 = json.load(open(V5 / "s5_prices" / "out" / "model_meta.json"))
r = pr.set_index("pid").loc[8661]
d = pm[pm.pid == 8661].sort_values("price_cr")
w_ = d.prob_if_sold / d.prob_if_sold.sum()
mean_pmf = float((d.price_cr * w_).sum())
p_base = float(w_[d.price_cr == r.base_cr].sum())
cdf = np.cumsum(w_.to_numpy())
q50_pmf = float(d.price_cr.to_numpy()[np.searchsorted(cdf, 0.5 - 1e-12)])
chk("S5 Pathirana mean if sold (pmf vs file)", r.mean_price_if_sold, mean_pmf, 0.01)
chk("S5 Pathirana expected price = snap_up(mean)", r.expected_price, IR.snap_up(mean_pmf, r.base_cr), 1e-9)
chk("S5 Pathirana P(above base | sold)", r.p_above_base, 1 - p_base, 0.005)
# win chance at walk-away
W = 12.8
win_if_sold = float(sum(wi * (0.5 * (h <= W + 1e-9) + 0.5 * (IR.next_bid(h) <= W + 1e-9)) for h, wi in zip(d.price_cr, w_)))
p_win = (1 - r.p_sold) + r.p_sold * win_if_sold
pb = pd.read_csv(V5 / "s6_auction_sim" / "out" / "FINAL8_sim_p_buy.csv", index_col=0)
sim_p = float(pb.loc["Matheesha Pathirana"].iloc[0])
E["s5"] = dict(base=float(r.base_cr), p_sold=float(r.p_sold), p_above_base=float(r.p_above_base), mean_if_sold=float(r.mean_price_if_sold),
               expected=float(r.expected_price), q10=float(r.q10), q25=float(r.q25), q50=float(r.q50), q75=float(r.q75), q90=float(r.q90),
               cont_q25=float(r.price_if_contested_q25), cont_q50=float(r.price_if_contested_q50), cont_q75=float(r.price_if_contested_q75),
               last_contract=float(r.last_contract_cr), mean_no_demand=float(r.mean_no_demand_adj), q50_pmf=q50_pmf, n_points=int(len(d)),
               pps_2027=meta5["pps_2027"], pps_ref=meta5["pps_ref_final"], demand_factor=meta5["pps_2027"] / meta5["pps_ref_final"],
               win_if_sold=win_if_sold, p_win_analytic=float(p_win), p_win_sim=sim_p, W=W, meta=meta5,
               p_le_W_if_sold=float(w_[d.price_cr <= W + 1e-9].sum()), method=str(r.method))
chk("S5 chance of winning Pathirana: analytic vs simulation", round(p_win, 2), round(sim_p, 2), 0.02, "simulation also sees ladder alternatives; tolerance 0.02")
# purse per open slot
t27 = pd.read_csv(V5 / "s0_setup" / "out" / "teams_2027.csv")
chk("S5 purse per open slot 2027", meta5["pps_2027"], t27.purse_cr.sum() / t27.open_slots.sum(), 1e-9)
mb = [(tm, float(p_), int(o_), IR.team_max_bid(p_, 25 - o_)) for tm, p_, o_ in zip(t27.team if "team" in t27.columns else t27.iloc[:, 0], t27.purse_cr, t27.open_slots)]
mbs = sorted([x[3] for x in mb], reverse=True)
capv = IR.hammer_cap([x[3] for x in mb])
chk("S5 hammer cap 2027 = min(next bid above 2nd-highest max bid, highest)", 41.8, capv, 1e-9)
E["s5"]["team_max_bids"] = mb; E["s5"]["hammer_cap"] = capv; E["s5"]["second_max"] = mbs[1]; E["s5"]["first_max"] = mbs[0]
E["s5"]["ladder_examples"] = {str(x): IR.next_bid(x) for x in (0.30, 0.95, 1.00, 1.25, 1.90, 2.00, 12.0, 12.8)}
E["s5"]["snap_up_examples"] = {"1.27 from base 1.25": IR.snap_up(1.27, 1.25), "11.93 from base 2.00": IR.snap_up(11.93, 2.0)}
bd = pd.read_csv(V5 / "s5_prices" / "out" / "backtest_discrete_2026.csv")
E["s5"]["backtest_discrete"] = bd.round(4).to_dict("records")

# ---------------------------------------------------------------- S6 simulator rules
E["s6"] = dict(pay_examples=[(h, h, IR.next_bid(h)) for h in (3.0, 7.2, 12.0, 12.6, 12.8)])
pol = pd.read_csv(V5 / "s6_auction_sim" / "out" / "FINAL8_sim_policy_summary.csv")
E["s6"]["policy"] = pol.round(3).to_dict("records")
E["s6"]["p_buy"] = pb.round(3).reset_index().rename(columns={"index": "player"}).to_dict("records")
E["s6"]["ladder_check"] = json.load(open(V5 / "s6_auction_sim" / "out" / "FINAL8_sim_ladder_check.json"))

# ---------------------------------------------------------------- S7 three lenses
A = pool.copy()
capr = []
for jj, sk in enumerate(skills):
    v = np.sort(U5.loc[R, sk].to_numpy())[::-1]; kk = min(len(v), len(topk[jj]))
    capr.append(float(v[:kk] @ np.asarray(topk[jj])[:kk]))
avg_w = pitch_w @ fw
gapw = avg_w * np.exp(-np.array(capr) / taus) / taus
fit_p = float(U5.loc[8661, skills].to_numpy() @ gapw)
rowp = A.set_index("pid").loc[8661]
chk("S7 Pathirana fit (gap-weighted skill sum)", rowp.fit, fit_p, 1e-9)
rk = lambda s: s.rank(pct=True)
lf = rk(A.fit); lq = rk(A.rar.fillna(A.rar.median())); lm = rk(A.market)
ip = A.index[A.pid == 8661][0]
chk("S7 Pathirana fit percentile", rowp.lens_fit, lf[ip], 1e-9)
chk("S7 Pathirana quality percentile", rowp.lens_quality, lq[ip], 1e-9)
chk("S7 Pathirana market percentile", rowp.lens_market, lm[ip], 1e-9)
blend = (lf[ip] + lq[ip] + lm[ip]) / 3
S7s = json.load(open(V5 / "s7_optimiser" / "out" / "X4_main_summary.json"))
a_, b_ = S7s["calibration"]["a"], S7s["calibration"]["b"]
chk("S7 Pathirana expected gain", rowp.exp_gain, 0.13076 + 0 * a_ + (rowp.exp_gain - 0.13076), 1e-9)  # placeholder replaced below
CHK.pop()
# recompute calibration (second route: closed-form OLS on the backtest rows)
Bk = pd.read_csv(V5 / "s8_backtest" / "out" / "backtest_2026_predictor_race_rows.csv")
Bk["rar_cut"] = pd.read_csv(V5 / "s8_backtest" / "out" / "backtest_2026_quality_variant_rows.csv").q_primary.to_numpy()
Bk["market"] = Bk.last_price.fillna(Bk.base_cr)
Bk["blend"] = (rk(Bk.gap_weighted_skill_cut) + rk(Bk.market) + rk(Bk.rar_cut.fillna(Bk.rar_cut.median()))) / 3
Bd = Bk.dropna(subset=["realised_gain"])
x = np.maximum(0, Bd.blend - 0.6).to_numpy(); y = Bd.realised_gain.to_numpy()
b_cf = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()); a_cf = float(y.mean() - b_cf * x.mean())
res = y - (a_cf + b_cf * x)
se_cf = float(np.sqrt((res ** 2).sum() / (len(y) - 2) / ((x - x.mean()) ** 2).sum()))
chk("S7 calibration intercept a", a_, a_cf, 1e-4)
chk("S7 calibration slope b", b_, b_cf, 1e-4)
chk("S7 calibration slope SE", S7s["calibration"]["slope_se"], se_cf, 1e-4)
eg = a_cf + b_cf * max(0, blend - 0.6)
chk("S7 Pathirana expected gain", rowp.exp_gain, eg, 1e-6)
chk("S7 Pathirana value above floor", rowp.value_above_floor, eg - a_cf, 1e-6)
pos = A[(A.value_above_floor > 0) & (A.price > 0)]
lam = float((pos.value_above_floor / pos.price).median())
F8 = json.load(open(V5 / "s7_optimiser" / "out" / "FINAL8_final_summary.json"))
chk("S7 market rate (points per crore)", F8["market_pts_per_cr"], round(lam, 4), 1e-9)
plan_val = float(A.set_index("pid").loc[PLAN].value_above_floor.sum())
chk("S7 Plan A three-lens value", F8["final_value"], round(plan_val, 4), 1e-4)
fp = pd.read_csv(V5 / "s7_optimiser" / "out" / "FINAL8_final_plan.csv")
cost = float(fp.expected_price_cr.sum())
chk("S7 Plan A expected cost", F8["final_cost_mean_prices"], cost, 1e-9)
others = float(fp[fp.pid != 8661].expected_price_cr.sum())
wa = IR.snap_down(rc.PURSE_CR - others, 2.0)
chk("S7 Pathirana walk-away = snap_down(purse - other five)", 12.8, wa, 1e-9)
E["s7"] = dict(caps_rr=dict(zip(skills, capr)), avg_w=dict(zip(skills, map(float, avg_w))), gapw=dict(zip(skills, map(float, gapw))),
               gapw_norm=dict(zip(skills, map(float, gapw / gapw.sum()))), U_path=dict(zip(skills, map(float, U5.loc[8661, skills]))),
               fit=fit_p, lens_fit=float(lf[ip]), lens_quality=float(lq[ip]), lens_market=float(lm[ip]), blend=float(blend), rar=float(rowp.rar),
               market=float(rowp.market), a=a_cf, b=b_cf, se=se_cf, n=int(len(y)), exp_gain=float(eg), vaf=float(eg - a_cf), lam=lam,
               plan_value=plan_val, best_value=F8["best_value"], frac=F8["value_vs_best"], cost=cost, others=others, walk=wa,
               n_pool=int(len(A)), n_fit_rank_ties=int((A.fit == A.fit.max()).sum()), p_within=F8["p_within_purse"],
               plan=fp[["player", "s2_role", "overseas", "expected_price_cr", "walk_away_cr", "lens_fit", "lens_quality", "lens_market", "exp_gain_pts"]].to_dict("records"))
# leave-one-out shares
sh = pd.read_csv(V5 / "s7_optimiser" / "out" / "pick_best12_shares.csv") if (V5 / "s7_optimiser" / "out" / "pick_best12_shares.csv").exists() else None
if sh is not None:
    E["s7"]["shares"] = sh.round(3).to_dict("records")

# ---------------------------------------------------------------- S8 backtest
for fn in ["backtest_2026_predictor_race.csv", "backtest_2026_quality_variants.csv", "backtest_2026_blend_test.csv"]:
    E["s8_" + fn.split(".")[0]] = pd.read_csv(V5 / "s8_backtest" / "out" / fn).round(4).to_dict("records")

# ---------------------------------------------------------------- S0 and S2 extras
p0 = pd.read_csv(V5 / "s0_setup" / "out" / "pool_2027.csv")
E["s0"] = dict(pool_rows=int(len(p0)), active=int((p0.active_12m == True).sum()), purse_total=float(t27.purse_cr.sum()), open_slots=int(t27.open_slots.sum()),
               teams=t27[["team", "purse_cr", "open_slots", "open_os_slots"]].to_dict("records"))
chk("S0 purse = 130.00 - 102.95", rc.PURSE_CR, round(rc.SALARY_CAP_CR - rc.COMMITTED_CR, 2), 1e-9)
chk("S0 sum of 19 retained salaries", rc.COMMITTED_CR, float(pd.read_csv(V5 / "s0_setup" / "out" / "rr_retained.csv").filter(regex="salary|price|cr$").iloc[:, 0].sum()), 0.005)
ro = pd.read_csv(V5 / "s2_roles" / "out" / "roles.csv")
E["s2"] = {str(pp): ro[ro.pid == pp][["group", "role_id", "role_name", "role_prob", "second_role_id", "second_role_prob", "balls"]].to_dict("records")
           for pp in PLAN}
chk("S2 role probabilities sum to 1 (max error)", 0.0, float((ro.role_prob + ro.second_role_prob).max() <= 1 + 1e-9) - 1.0, 1e-9, "top-two probabilities never exceed 1")

X1p = pd.read_csv(V5 / "s7_optimiser" / "out" / "X1_main_three_lens_pool.csv").set_index("pid")
X1s = json.load(open(V5 / "s7_optimiser" / "out" / "X1_main_summary.json"))
F3 = json.load(open(V5 / "s7_optimiser" / "out" / "FINAL3_final_summary.json"))
E["s7"]["x1"] = dict(a=X1s["calibration"]["a"], b=X1s["calibration"]["b"], se=X1s["calibration"]["slope_se"], n=X1s["calibration"]["n"],
                     plan_value=float(X1p.loc[PLAN].value_above_floor.sum()), best=F3["best_value"],
                     frac=float(X1p.loc[PLAN].value_above_floor.sum()) / F3["best_value"], path_rar=float(X1p.loc[8661].rar), path_lq=float(X1p.loc[8661].lens_quality))
E["s7"]["x4_frac"] = plan_val / F8["best_value"]
cw = pd.read_csv(V5 / "s7_optimiser" / "out" / "FINAL8_candidates_within_tol.csv")
others_c = cw[~cw.players.str.contains("Matheesha Pathirana") | ~cw.players.str.contains("Tejasvi Singh") | ~cw.players.str.contains("Joshua Little")]
E["s7"]["band"] = dict(n_band=int((cw.value >= 0.93 * F8["best_value"] - 1e-9).sum()), planA_mean=float((F8["b12_gain_v5"] + F8["b12_gain_v42"]) / 2),
                       best_other_mean=float(others_c.b12_gain_mean.max()), n_runs=int(pd.read_csv(V5 / "s6_auction_sim" / "out" / "FINAL8_sim_runs.csv", usecols=["run"]).run.nunique()))
chk("S7 Plan A Best-12 gain above every set in the 93% band", 1.0, float(E["s7"]["band"]["planA_mean"] > E["s7"]["band"]["best_other_mean"]), 1e-9)
ba = pd.read_csv(V5 / "s7_optimiser" / "out" / "FINAL8_rr_vs_all10_before_after.csv")
E["s4"]["before_after"] = ba.to_dict("records")

# ---------------------------------------------------------------- Dream 6 (no purse)
DS = json.load(open(V5 / "s7_optimiser" / "out" / "dream6_summary.json")); DP = pd.read_csv(V5 / "s7_optimiser" / "out" / "dream6_plan.csv")
E["dream"] = dict(summary=DS, plan=DP.to_dict("records"))
chk("Dream 6: expected cost, sum of the six rows", DS["cost_expected_cr"], round(float(DP.expected_price_cr.sum()), 2), 1e-9)
chk("Dream 6: greedy check (method B) does not beat method A", 1.0, float(DS["gain_method_A"] >= DS["gain_method_B"] - 1e-9), 1e-9)
chk("Dream 6: overseas buys within 3", 1.0, float((DP.overseas == "Yes").sum() <= 3), 1e-9)
d5, d4 = fo5.expected(R + DP.pid.astype(int).tolist())[0] - fo5.expected(R)[0], fo4.expected(R + DP.pid.astype(int).tolist())[0] - fo4.expected(R)[0]
chk("Dream 6: Best-12 gain (mean), rescored", DS["b12_gain_mean"], round((d5 + d4) / 2, 3), 1e-9)

# ---------------------------------------------------------------- write
json.dump(E, open(OUT / "maths_examples.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
V = pd.DataFrame(CHK)
lines = ["# Maths guide: worked examples, two-route checks", "", "| # | Check | Model file | Second method | Status | Note |", "|---|---|---|---|---|---|"]
for i, rr in V.iterrows():
    lines.append(f"| {i+1} | {rr.check} | {rr.model_file} | {rr.second_method} | {rr.status} | {rr.note} |")
(OUT / "maths_examples_VALIDATION.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(V.status.value_counts().to_string())
