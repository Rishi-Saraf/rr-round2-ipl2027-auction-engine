#!/usr/bin/env python3
"""S2.03  Name roles, write roles.csv, role_profiles.csv, stability.csv, latent_coords.csv,
neighbours.csv, rr_role_counts.csv. Reads the state written by s2_02_roles.py.

Role names are Cricket judgement written after reading the profiles; each name carries
checks on the role means so that a re-run that changes the clusters fails loudly instead of
attaching a stale name.
"""
import pickle
import sys

sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

import rr_common as rc

V5 = rc.V5
OUT = V5 / "s2_roles" / "out"
SEED = 20261202
QUAL = "QUALIFIED (120+)"
st = pickle.load(open(OUT / "_s2_state.pkl", "rb"))

# role code -> (name, checks on QUALIFIED role means)
NAMES = {
    "BAT-A": ("Attacking opener (powerplay boundary hitter)",
              [("median_entry_over", "<", 3), ("share_pp", ">", 0.45), ("boundary_pct", ">", 0.19)]),
    "BAT-B": ("Anchor opener (ground game, high dot share)",
              [("median_entry_over", "<", 3), ("share_pp", ">", 0.45), ("dot_pct", ">", 0.40), ("deep_ring_pct", "<", 0.47)]),
    "BAT-C": ("Innovative No. 3-4 (ramps, sweeps, uses the crease)",
              [("median_bat_order", "between", (3, 4.5)), ("unorthodox_stroke_pct", ">", 0.05), ("behind_square_run_pct", ">", 0.17)]),
    "BAT-D": ("Middle-order power hitter No. 4-6 (enters overs 7-15)",
              [("median_entry_over", "between", (8, 13)), ("deep_ring_pct", ">", 0.53), ("share_pp", "<", 0.2)]),
    "BAT-E": ("Lower-order death finisher No. 7 and below",
              [("median_entry_over", ">", 14), ("share_death", ">", 0.5), ("balls_per_inn", "<", 10)]),
    "PACE-A": ("Powerplay swing bowler (new ball, full quota)",
               [("share_pp", ">", 0.45), ("swing_style_pct", ">", 0.25), ("overs_per_inn", ">", 3.0)]),
    "PACE-B": ("Express hit-the-deck enforcer (short balls and bouncers, all phases)",
               [("median_speed_kph", ">", 133), ("len_short_pct", ">", 0.28), ("bouncer_style_pct", ">", 0.045)]),
    "PACE-C": ("Middle-overs change pacer (2-3 overs)",
               [("share_pp", "<", 0.25), ("overs_per_inn", "<", 2.7), ("share_death", "<", 0.25)]),
    "PACE-D": ("Death-overs slower-ball specialist",
               [("share_death", ">", 0.33), ("slower_ball_pct", ">", 0.25), ("pace_off_gap_kph", ">", 18)]),
    "SPIN-A": ("Stump-to-stump finger spinner, full quota (mostly left-arm orthodox)",
               [("wrist_style_pct", "<", 0.1), ("stumps_off_line_pct", ">", 0.77), ("overs_per_inn", ">", 3.0)]),
    "SPIN-B": ("Part-time finger spinner (2-3 overs, middle overs)",
               [("wrist_style_pct", "<", 0.1), ("overs_per_inn", "<", 2.7)]),
    "SPIN-C": ("Quicker finger spinner with variations (powerplay-capable)",
               [("wrist_style_pct", "<", 0.2), ("median_speed_kph", ">", 93), ("arm_ball_pct", ">", 0.1), ("share_pp", ">", 0.25)]),
    "SPIN-D": ("Wrist-spinner, middle overs",
               [("wrist_style_pct", ">", 0.7), ("share_pp", "<", 0.12)]),
}


def check(means, rules, code):
    for f, op, v in rules:
        x = means[f]
        ok = (x < v) if op == "<" else (x > v) if op == ">" else (v[0] <= x <= v[1])
        if not ok:
            raise SystemExit(f"Name check failed for {code}: {f}={x:.4f} not {op} {v}")


pool = pd.read_csv(V5 / "s0_setup/out/pool_2027.csv")
pool = pool[pool["pid"].notna()].copy()
pool["pid"] = pool["pid"].astype(int)
pmeta = pool.set_index("pid")
rr = pd.read_csv(V5 / "s0_setup/out/rr_retained.csv")
RR = set(rr["pid"].astype(int))
ACTIVE = set(pool.loc[pool["active_12m"] == True, "pid"])  # noqa: E712
rr_top12 = set(rr.sort_values("salary_crore", ascending=False).head(12)["pid"].astype(int))
b12 = pd.read_csv(V5 / "inputs/v4_reference/04_rr_squad_matchups_best12.csv")
rr_b12_v42 = set(b12.loc[(b12["status"] == "Retained") & (b12["in_best12_now"] == True), "pack_player_id"].astype(int))  # noqa: E712

role_rows, prof_rows, stab_rows, lat_frames, nb_rows = [], [], [], [], []
for g, R in st.items():
    df, X, qm, feats = R["df"], R["X"], R["qmask"], R["feats"]
    rp = R["rp_all"]
    lab = rp.argmax(axis=1)
    Xq = X.loc[qm]
    lq = lab[qm]
    idx2code = R["role_code"]  # set in s2_02 from the same argmax labels
    for r, c in idx2code.items():
        check(Xq[lq == r].mean(), NAMES[c][1], c)

    # ---- roles.csv rows
    order = np.argsort(-rp, axis=1)
    for i in range(len(df)):
        pid = int(df.at[i, "player_id"])
        r1, r2 = order[i, 0], order[i, 1]
        row = {
            "pid": pid, "player_name": df.at[i, "player_name"],
            "discipline": "Batting" if g == "BAT" else "Bowling", "group": g,
            "pace_or_spin": "" if g == "BAT" else df.at[i, "pace_or_spin"],
            "bowling_type": df.at[i, "bowling_type"] if isinstance(df.at[i, "bowling_type"], str) else "",
            "role_id": idx2code[r1], "role_name": NAMES[idx2code[r1]][0], "role_prob": round(float(rp[i, r1]), 4),
            "second_role_id": idx2code[r2], "second_role_prob": round(float(rp[i, r2]), 4),
            "sample_tier": df.at[i, "sample_tier"], "indicative": df.at[i, "sample_tier"] != QUAL,
            "balls": int(df.at[i, "balls_faced"] if g == "BAT" else df.at[i, "legal_balls"]),
            "n_features_imputed": int(R["nmiss"].iat[i]),
            "outside_role_space": bool(R["ll_all"][i] < R["ll_p01"]),
            "role_reliability": ("weak: outside fitted role space" if R["ll_all"][i] < R["ll_p01"]
                                 else "firm" if (df.at[i, "sample_tier"] == QUAL and rp[i, r1] >= 0.80)
                                 else "indicative"),
            "share_pp": round(float(df.at[i, "share_pp"]), 4), "share_death": round(float(df.at[i, "share_death"]), 4),
            "in_pool": pid in pmeta.index,
            "active_12m": bool(pmeta.at[pid, "active_12m"]) if pid in pmeta.index else "",
            "pool_overseas": bool(pmeta.at[pid, "overseas"]) if pid in pmeta.index else "",
            "pool_base_cr": float(pmeta.at[pid, "base_cr"]) if pid in pmeta.index else "",
            "rr_retained": pid in RR,
        }
        if g != "BAT":
            shares = {"PP": df.at[i, "share_pp"], "MID": df.at[i, "share_mid"], "DEATH": df.at[i, "share_death"]}
            row["phase_lean"] = max(shares, key=shares.get)
        role_rows.append(row)

    # ---- profiles (QUALIFIED, role vs rest)
    for r in range(R["n_roles"]):
        c = idx2code[r]
        inr = lq == r
        for f in feats:
            a, b_ = Xq.loc[inr, f], Xq.loc[~inr, f]
            sp = np.sqrt((a.var(ddof=1) + b_.var(ddof=1)) / 2)
            prof_rows.append({"group": g, "role_id": c, "role_name": NAMES[c][0], "n_qualified": int(inr.sum()),
                              "n_all_tiers": int((lab == r).sum()), "feature": f,
                              "role_mean": round(a.mean(), 4), "rest_mean": round(b_.mean(), 4),
                              "smd": round((a.mean() - b_.mean()) / sp, 3) if sp > 0 else 0.0})

    # ---- stability
    ari = R["ari"]
    for r in range(R["n_roles"]):
        c = idx2code[r]
        stab_rows.append({"group": g, "role_id": c, "role_name": NAMES[c][0], "n_qualified": int((lq == r).sum()),
                          "n_all_tiers": int((lab == r).sum()), "gmm_components_in_role": sum(1 for v in R["cmap"].values() if v == r),
                          "ari_mean": round(float(ari[:, r].mean()), 3), "ari_p10": round(float(np.percentile(ari[:, r], 10)), 3),
                          "ari_median": round(float(np.median(ari[:, r])), 3), "n_bootstrap": ari.shape[0],
                          "partition_ari_mean": round(float(R["whole"].mean()), 3), "k_bic": R["k"], "n_pcs": R["n_comp"],
                          "pca_var_explained": round(float(R["cumvar"]), 3), "pass_ari_0_60": bool(ari[:, r].mean() >= 0.60)})

    # ---- latent coordinates
    P = R["Pall"]
    ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED, learning_rate="auto").fit_transform(P)
    lat = pd.DataFrame({"pid": df["player_id"].astype(int), "player_name": df["player_name"], "group": g,
                        "role_id": [idx2code[r] for r in lab], "sample_tier": df["sample_tier"]})
    for j in range(P.shape[1]):
        lat[f"PC{j+1}"] = np.round(P[:, j], 5)
    lat["pca2_x"], lat["pca2_y"] = np.round(P[:, 0], 5), np.round(P[:, 1], 5)
    lat["map_x"], lat["map_y"] = np.round(ts[:, 0], 4), np.round(ts[:, 1], 4)
    lat["map_method"] = "t-SNE (umap not installed), perplexity 30, seed 20261202, on PCA scores"
    lat["in_pool"] = lat["pid"].isin(pmeta.index)
    lat["active_12m"] = lat["pid"].isin(ACTIVE)
    lat["rr_retained"] = lat["pid"].isin(RR)
    lat_frames.append(lat)

    # ---- neighbours: 5 nearest ACTIVE pool players, same group, cosine distance in PCA space
    pids = df["player_id"].astype(int).values
    Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
    cand_idx = np.where(np.isin(pids, list(ACTIVE)))[0]
    tgt_idx = np.where(np.isin(pids, list(RR | ACTIVE)))[0]
    for t in tgt_idx:
        cidx = cand_idx[cand_idx != t]
        d = 1.0 - Pn[cidx] @ Pn[t]
        top = cidx[np.argsort(d, kind="stable")[:5]]
        dt = np.sort(d, kind="stable")[:5]
        tcode = idx2code[lab[t]]
        for rank, (j, dist) in enumerate(zip(top, dt), 1):
            pj = int(pids[j])
            nb_rows.append({
                "target_pid": int(pids[t]), "target_name": df.at[t, "player_name"], "group": g,
                "target_role_id": tcode, "target_sample_tier": df.at[t, "sample_tier"],
                "target_is_rr": int(pids[t]) in RR, "rank": rank,
                "nb_pid": pj, "nb_name": pmeta.at[pj, "list_name"], "cosine_distance": round(float(dist), 5),
                "nb_role_id": idx2code[lab[j]], "role_match": idx2code[lab[j]] == tcode,
                "nb_overseas": bool(pmeta.at[pj, "overseas"]), "nb_base_cr": float(pmeta.at[pj, "base_cr"]),
                "nb_sample_tier": df.at[j, "sample_tier"], "nb_indicative": df.at[j, "sample_tier"] != QUAL,
            })

roles = pd.DataFrame(role_rows)
roles.to_csv(OUT / "roles.csv", index=False)
prof = pd.DataFrame(prof_rows)
prof["abs_smd_rank"] = prof.groupby(["group", "role_id"])["smd"].transform(lambda s: s.abs().rank(ascending=False, method="first")).astype(int)
prof = prof.sort_values(["group", "role_id", "abs_smd_rank"])
prof["top_separating"] = prof["abs_smd_rank"] <= 5
prof.to_csv(OUT / "role_profiles.csv", index=False)
pd.DataFrame(stab_rows).to_csv(OUT / "stability.csv", index=False)
pd.concat(lat_frames, ignore_index=True).to_csv(OUT / "latent_coords.csv", index=False)
nb = pd.DataFrame(nb_rows)
nb.to_csv(OUT / "neighbours.csv", index=False)

# ---- RR role counts vs active pool supply
cnt = []
for (g, c), sub in roles.groupby(["group", "role_id"]):
    rrsub = sub[sub["rr_retained"]]
    act = sub[sub["pid"].isin(ACTIVE)]
    cnt.append({
        "group": g, "role_id": c, "role_name": NAMES[c][0],
        "rr_retained_n": len(rrsub),
        "rr_retained_players": "; ".join(f"{n}{' (ind.)' if i else ''}" for n, i in zip(rrsub["player_name"], rrsub["indicative"])),
        "rr_top12_by_salary_n": int(rrsub["pid"].isin(rr_top12).sum()),
        "rr_best12_v42_ref_n": int(rrsub["pid"].isin(rr_b12_v42).sum()),
        "pool_active_n": len(act), "pool_active_qualified_n": int((~act["indicative"]).sum()),
        "pool_active_firm_n": int((act["role_reliability"] == "firm").sum()),
        "pool_active_outside_role_space_n": int(act["outside_role_space"].sum()),
        "pool_active_overseas_n": int(act["pid"].map(pmeta["overseas"]).astype(bool).sum()),
        "pool_active_indian_n": int((~act["pid"].map(pmeta["overseas"]).astype(bool)).sum()),
    })
cnt = pd.DataFrame(cnt)
cnt.to_csv(OUT / "rr_role_counts.csv", index=False)
print(pd.DataFrame(stab_rows)[["group", "role_id", "role_name", "n_qualified", "n_all_tiers", "ari_mean", "ari_p10"]].to_string())
print(cnt.drop(columns=["rr_retained_players"]).to_string())
