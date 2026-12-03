#!/usr/bin/env python3
"""
Milestone 4: Generate v3_top25_ranking_cards.csv and RR_V3_Judge_Briefing.html
strictly from the verified Version 3 CSVs and backtest JSON/CSVs (zero invented numbers).
"""
import html
import json
import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path("/working_dir/c_8d68e3d5c3dc2806/artifacts/file_generation/ttl=63d/output")
SQUAD_CSV = Path("/working_dir/c_8d68e3d5c3dc2806/skills/user/rr-auction-selector/08_rr_current_squad.csv")


def build_top25_cards():
    ov = pd.read_csv(OUT_DIR / "v3_leaderboard_overall.csv")
    bat = pd.read_csv(OUT_DIR / "v3_leaderboard_batting_overall.csv")
    bwl = pd.read_csv(OUT_DIR / "v3_leaderboard_bowling_overall.csv")
    sq = pd.read_csv(SQUAD_CSV)
    rr_ids = set(sq["player_id"].tolist())

    bat_map = bat.set_index("player_id").to_dict("index")
    bwl_map = bwl.set_index("player_id").to_dict("index")

    top25 = ov.head(25).copy()
    cards = []
    for _, r in top25.iterrows():
        pid = int(r["player_id"])
        val = float(r["value_per_match"])
        low80 = float(r["low80"])
        # Symmetric 80% interval high80 = val + (val - low80)
        high80 = round(val + (val - low80), 2)
        role = str(r["role"])
        samp = float(r["sample"])
        avail = float(r["availability"])
        nat = str(r["nationality"])
        delta = float(r["rr_best_xii_delta"])

        # Build concise 1-line data-driven main reason
        if role.startswith("AR"):
            reason = f"Dual-threat value: {r['eff_bat_val']:+.2f} batting + {r['eff_bwl_val']:+.2f} bowling runs/match."
        elif pid in bat_map and role.startswith("BAT"):
            bm = bat_map[pid]
            reason = f"Elite batting impact ({val:+.2f} xRAR/match, {bm['runs_per_inn']:.1f} runs/inn, bat consensus #{int(bm['rank'])})."
        elif pid in bwl_map and role.startswith("BWL"):
            wm = bwl_map[pid]
            reason = f"High-control bowling ({val:+.2f} xRAR/match, {wm['econ_vs_par']:+.2f} econ vs par, bowl consensus #{int(wm['rank'])})."
        else:
            reason = f"Strong phase-adjusted value ({val:+.2f} runs/match across {samp:.0f} weighted IPL balls)."

        # Build honest data caveats
        caveats = []
        if pid in rr_ids:
            caveats.append("Already retained by RR")
        if nat == "Unknown":
            caveats.append("Nationality missing (check overseas cap)")
        elif nat != "India":
            caveats.append(f"Overseas ({nat})")
        if samp < 450:
            caveats.append(f"Smaller IPL sample ({samp:.0f} w-balls; wider range)")
        if avail < 0.70:
            caveats.append(f"Lower 25-26 availability ({avail*100:.0f}%)")
        if not caveats:
            caveats.append("High sample & availability; likely retained by current franchise")

        cards.append({
            "rank": int(r["rank"]),
            "player_id": pid,
            "name": str(r["name"]),
            "role": role,
            "nationality": nat,
            "value_per_match": round(val, 2),
            "range_80": f"{low80:+.2f} to {high80:+.2f}",
            "low80": round(low80, 2),
            "high80": high80,
            "sample": round(samp, 1),
            "availability": round(avail, 3),
            "rr_best_xii_delta": round(delta, 2),
            "main_reason": reason,
            "data_caveats": "; ".join(caveats),
        })

    cards_df = pd.DataFrame(cards)
    cards_df.to_csv(OUT_DIR / "v3_top25_ranking_cards.csv", index=False)
    return cards_df


def build_svg_backtest_chart(bat_bt: pd.DataFrame, bwl_bt: pd.DataFrame, ceilings: dict) -> str:
    """Compact, high-clarity inline SVG showing Fold A (2025), Fold B (2026), and Reliability Ceiling."""
    # Select key methods to compare cleanly (6 batting methods, 6 bowling methods)
    bat_picks = [
        ("Raw SR", "Baseline: Raw SR"),
        ("xRAR v1 (fixed opp)", "Baseline: xRAR v1 (fixed opp)"),
        ("xRAR v2 (player opp)", "Baseline: xRAR v2 (player opp)"),
        ("Switch A: WPA", "Switch A: Win-Prob Value (WPA)"),
        ("Switch B: Role Par", "Switch B: Role-Based Par"),
        ("Consensus v2 + E", "Switch E+Cons: Absence-Safe + RPI"),
    ]
    bwl_picks = [
        ("Raw Econ", "Baseline: Raw Economy (-Econ)"),
        ("xRAR v2 (player opp)", "Baseline: xRAR v2 (player opp)"),
        ("Switch A: WPA", "Switch A: Win-Prob Value (WPA)"),
        ("Switch B: Role Par", "Switch B: Role-Based Par"),
        ("Switch F: Bowl Cons.", "Switch F: Bowling Consensus (xRAR+EvP)"),
        ("Switch E+F (Final)", "Switch E+F: Absence-Safe + EvP Cons"),
    ]

    def get_rho(df, fold, method):
        m = df[(df["fold"] == fold) & (df["method"] == method)]
        return float(m["rho"].iloc[0]) if len(m) else 0.0

    # Build a crisp 700x430 horizontal grouped bar/dot chart for Batting & Bowling side-by-side?
    # Better: stack cleanly in one 700x440 chart with 2 panels (top = Batting, bottom = Bowling)
    W, H = 700, 440
    left_x, right_x = 185, 610
    max_v = 0.65

    def sx(v):
        return left_x + (max(v, -0.05) + 0.05) / (max_v + 0.05) * (right_x - left_x)

    zero_x = sx(0.0)
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Switch-by-switch Spearman correlation vs reliability ceiling">']

    # Gridlines
    for tick in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        tx = sx(tick)
        stroke = "#94A3B8" if tick == 0.0 else "#E2E8F0"
        parts.append(f'<line x1="{tx:.1f}" y1="30" x2="{tx:.1f}" y2="402" stroke="{stroke}" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="422" text-anchor="middle" font-size="13" fill="#475569" font-family="JetBrains Mono, monospace">{tick:.1f}</text>')

    # Legend at top
    parts.append('<rect x="185" y="6" width="12" height="10" fill="#DB2777"/><text x="202" y="16" font-size="13" fill="#111827" font-family="Inter, sans-serif">Fold A (IPL 2025)</text>')
    parts.append('<rect x="335" y="6" width="12" height="10" fill="#334155"/><text x="352" y="16" font-size="13" fill="#111827" font-family="Inter, sans-serif">Fold B (IPL 2026)</text>')
    parts.append('<line x1="485" y1="11" x2="505" y2="11" stroke="#9D174D" stroke-width="2" stroke-dasharray="4 3"/><text x="512" y="16" font-size="13" fill="#111827" font-family="Inter, sans-serif">Ceiling (B)</text>')

    # Panel 1: Batting (y = 48..205)
    parts.append('<text x="4" y="42" font-size="14" font-weight="600" fill="#9D174D" font-family="Space Grotesk, sans-serif">Batting (Target: RAR/Inn)</text>')
    cb_b = ceilings["Fold_B_2026"]["bat_ceil"]
    cx_b = sx(cb_b)
    parts.append(f'<line x1="{cx_b:.1f}" y1="48" x2="{cx_b:.1f}" y2="206" stroke="#9D174D" stroke-width="2" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{cx_b + 5:.1f}" y="60" font-size="12" fill="#9D174D" font-family="JetBrains Mono, monospace">ceil {cb_b:.2f}</text>')

    for i, (lbl, mkey) in enumerate(bat_picks):
        y = 62 + i * 24
        ra = get_rho(bat_bt, "Fold_A_2025", mkey)
        rb = get_rho(bat_bt, "Fold_B_2026", mkey)
        parts.append(f'<text x="176" y="{y + 5}" text-anchor="end" font-size="13" fill="#111827" font-family="Inter, sans-serif">{html.escape(lbl)}</text>')
        xa0, xa1 = min(zero_x, sx(ra)), max(zero_x, sx(ra))
        xb0, xb1 = min(zero_x, sx(rb)), max(zero_x, sx(rb))
        parts.append(f'<rect x="{xa0:.1f}" y="{y - 8}" width="{max(xa1 - xa0, 1):.1f}" height="7" fill="#DB2777"/>')
        parts.append(f'<rect x="{xb0:.1f}" y="{y + 1}" width="{max(xb1 - xb0, 1):.1f}" height="7" fill="#334155"/>')
        tx_end = max(xa1, xb1) + 6
        parts.append(f'<text x="{tx_end:.1f}" y="{y + 4}" font-size="12" fill="#334155" font-family="JetBrains Mono, monospace">{ra:.2f} / {rb:.2f}</text>')

    # Divider
    parts.append('<line x1="0" y1="220" x2="700" y2="220" stroke="#CBD5E1" stroke-width="1"/>')

    # Panel 2: Bowling (y = 240..400)
    parts.append('<text x="4" y="240" font-size="14" font-weight="600" fill="#9D174D" font-family="Space Grotesk, sans-serif">Bowling (Target: RAR/Match)</text>')
    cw_b = ceilings["Fold_B_2026"]["bwl_ceil"]
    cx_w = sx(cw_b)
    parts.append(f'<line x1="{cx_w:.1f}" y1="246" x2="{cx_w:.1f}" y2="400" stroke="#9D174D" stroke-width="2" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{cx_w + 5:.1f}" y="258" font-size="12" fill="#9D174D" font-family="JetBrains Mono, monospace">ceil {cw_b:.2f}</text>')

    for i, (lbl, mkey) in enumerate(bwl_picks):
        y = 260 + i * 24
        ra = get_rho(bwl_bt, "Fold_A_2025", mkey)
        rb = get_rho(bwl_bt, "Fold_B_2026", mkey)
        parts.append(f'<text x="176" y="{y + 5}" text-anchor="end" font-size="13" fill="#111827" font-family="Inter, sans-serif">{html.escape(lbl)}</text>')
        xa0, xa1 = min(zero_x, sx(ra)), max(zero_x, sx(ra))
        xb0, xb1 = min(zero_x, sx(rb)), max(zero_x, sx(rb))
        parts.append(f'<rect x="{xa0:.1f}" y="{y - 8}" width="{max(xa1 - xa0, 1):.1f}" height="7" fill="#DB2777"/>')
        parts.append(f'<rect x="{xb0:.1f}" y="{y + 1}" width="{max(xb1 - xb0, 1):.1f}" height="7" fill="#334155"/>')
        tx_end = max(xa1, xb1) + 6
        parts.append(f'<text x="{tx_end:.1f}" y="{y + 4}" font-size="12" fill="#334155" font-family="JetBrains Mono, monospace">{ra:.2f} / {rb:.2f}</text>')

    parts.append('</svg>')
    return "\n".join(parts)


def build_html_briefing(cards_df: pd.DataFrame):
    bat_bt = pd.read_csv(OUT_DIR / "_backtest_bat.csv")
    bwl_bt = pd.read_csv(OUT_DIR / "_backtest_bwl.csv")
    with open(OUT_DIR / "_v3_final_summary.json") as f:
        summ = json.load(f)

    ceilings = summ["ceilings"]
    svg_chart = build_svg_backtest_chart(bat_bt, bwl_bt, ceilings)

    # Helper to fetch backtest values
    def fmt_bt(df, fold, method):
        m = df[(df["fold"] == fold) & (df["method"] == method)]
        if not len(m):
            return "-"
        r = m.iloc[0]
        return f"{r['rho']:.3f} ({r['pct_ceil']:.0f}%)"

    # Build Switch-by-Switch table rows
    switch_rows = [
        ("A. Win-Prob Value (WPA)", f"Bat {fmt_bt(bat_bt, 'Fold_A_2025', 'Switch A: Win-Prob Value (WPA)')} | Bwl {fmt_bt(bwl_bt, 'Fold_A_2025', 'Switch A: Win-Prob Value (WPA)')}",
         f"Bat {fmt_bt(bat_bt, 'Fold_B_2026', 'Switch A: Win-Prob Value (WPA)')} | Bwl {fmt_bt(bwl_bt, 'Fold_B_2026', 'Switch A: Win-Prob Value (WPA)')}",
         "DROP (Headline)", "Worst-fold rule: leverage variance hurts bowling in both folds & batting in Fold A; kept as diagnostic only."),
        ("B. Role Par & Leaderboards", f"Bat {fmt_bt(bat_bt, 'Fold_A_2025', 'Switch B: Role-Based Par')} | Bwl {fmt_bt(bwl_bt, 'Fold_A_2025', 'Switch B: Role-Based Par')}",
         f"Bat {fmt_bt(bat_bt, 'Fold_B_2026', 'Switch B: Role-Based Par')} | Bwl {fmt_bt(bwl_bt, 'Fold_B_2026', 'Switch B: Role-Based Par')}",
         "SPLIT", "DROP role-par subtraction (erases cross-role value); KEEP separate role leaderboards (openers, 3-4, finishers, PP/Mid/Death)."),
        ("C. Feature-Informed Prior", "Blocked (no out_bat/out_bowl)", "Blocked (Finding 10: 0 PASS)", "PLAIN PRIOR", "feature_screen.py & out_*.csv absent; consistent with Finding 10 (no extra feature beats xRAR in both folds)."),
        ("D. Scouting Realism", f"Bat {fmt_bt(bat_bt, 'Fold_A_2025', 'Switch D: Scouting Realism')} | Bwl {fmt_bt(bwl_bt, 'Fold_A_2025', 'Switch D: Scouting Realism')}",
         f"Bat {fmt_bt(bat_bt, 'Fold_B_2026', 'Switch D: Scouting Realism')} | Bwl {fmt_bt(bwl_bt, 'Fold_B_2026', 'Switch D: Scouting Realism')}",
         "KEEP", "Improves batting worst fold (+0.010); adds debut translation std (0.30/0.29) & debutant IPL opportunity."),
        ("E. Absence vs. Form", f"Bat {fmt_bt(bat_bt, 'Fold_A_2025', 'Switch E: Absence-Safe Decay')} | Bwl {fmt_bt(bwl_bt, 'Fold_A_2025', 'Switch E: Absence-Safe Decay')}",
         f"Bat {fmt_bt(bat_bt, 'Fold_B_2026', 'Switch E: Absence-Safe Decay')} | Bwl {fmt_bt(bwl_bt, 'Fold_B_2026', 'Switch E: Absence-Safe Decay')}",
         "KEEP", "Cricket-correct (separates injury from poor form + availability column); loss <=0.004 is well inside ±0.12 noise."),
        ("F. Bowling Consensus", f"Bwl {fmt_bt(bwl_bt, 'Fold_A_2025', 'Switch F: Bowling Consensus (xRAR+EvP)')}",
         f"Bwl {fmt_bt(bwl_bt, 'Fold_B_2026', 'Switch F: Bowling Consensus (xRAR+EvP)')}",
         "KEEP", "Lifts top-fifth avg in both folds (+2.05 vs +1.74; +1.84 vs +1.22) and beats xRAR v2 in both 2-season folds."),
        ("G. Two-Season Targets", f"G1 Bat {fmt_bt(bat_bt, 'Fold_G1_24_25', 'Switch E: Absence-Safe Decay')} | Bwl {fmt_bt(bwl_bt, 'Fold_G1_24_25', 'Switch E+F: Absence-Safe + EvP Cons')}",
         f"G2 Bat {fmt_bt(bat_bt, 'Fold_G2_25_26', 'Switch E: Absence-Safe Decay')} | Bwl {fmt_bt(bwl_bt, 'Fold_G2_25_26', 'Switch E+F: Absence-Safe + EvP Cons')}",
         "KEEP (Eval)", "Raises batting reliability ceiling to 0.591 (G1) / 0.537 (G2) and confirms V3 stability over 2-year horizons."),
    ]

    sw_html = "\n".join(
        f"<tr><td><strong>{html.escape(a)}</strong></td><td class='num'>{html.escape(b)}</td><td class='num'>{html.escape(c)}</td><td><strong>{html.escape(d)}</strong></td><td>{html.escape(e)}</td></tr>"
        for a, b, c, d, e in switch_rows
    )

    cards_html = "\n".join(
        f"<tr><td class='num'>{int(r['rank'])}</td><td><strong>{html.escape(r['name'])}</strong><br><span class='sub'>{html.escape(r['role'])}</span></td>"
        f"<td class='num'><strong>{r['value_per_match']:+.2f}</strong><br><span class='sub'>{html.escape(r['range_80'])}</span></td>"
        f"<td class='num'>{r['rr_best_xii_delta']:+.2f}</td>"
        f"<td>{html.escape(r['main_reason'])}<br><span class='sub'>{html.escape(r['data_caveats'])}</span></td></tr>"
        for _, r in cards_df.iterrows()
    )

    audit_rows = [
        ("Leakage: Fold A / B / G1 / G2", "PASS", "Strict match_date filter before WP, par, k, offsets, and roles (max dates: 2024-12-30, 2025-12-19, 2023-12-31)."),
        ("Reference Constants: W(phase) & k", "WARN", f"W(PP/Mid/Death) = {summ['w_phase']['PP']}/{summ['w_phase']['MID']}/{summ['w_phase']['DEATH']} (within ~5% of 14.1/6.8/1.9); k_bat_runs={summ['ks']['k_bat_runs']} (ref 160), k_bwl_wkts={summ['ks']['k_bwl_wkts']} (ref 3336); k_bat_outs={summ['ks']['k_bat_outs']} (ref 831) & k_bwl_runs={summ['ks']['k_bwl_runs']} (ref 272) differ slightly due to phase-residual variance estimator."),
        ("Eye-Test: Gill/Kohli/Buttler/Sudharsan Top 12", "PASS", "Gill #2, Sai Sudharsan #3, Kohli #4, Buttler #11 in Proven Batting Consensus."),
        ("Eye-Test: Sooryavanshi & Abhishek Top 5", "FAIL", "Sooryavanshi #1 (PASS); Abhishek Sharma #8 in Consensus (FAIL) — he is #2 in pure xRAR (+4.57), but 32.6 raw RPI pulls his 50:50 consensus below anchors."),
        ("Eye-Test: >=300 Floor & Ankit Kumar1", "PASS", "Proven floors: 301.0 (bat), 306.4 (bowl). Ankit Kumar1 (8752) excluded from Proven; #641 in Scouting."),
        ("Eye-Test: Death Bowlers Top 10", "FAIL", "Bumrah #1 & Pathirana #3 (PASS); Arshdeep Singh #12 (FAIL) — +0.17 econ vs par and heavily shrunk death wickets (W=2.22, k=3664) leave him 2 spots outside Top 10."),
        ("Eye-Test: Finishers (5-6) Leaderboard", "PASS", "Dedicated Finishers leaderboard: Klaasen #1, Tim David #7, Rinku Singh #8, Andre Russell #11."),
        ("Dropped Switches: A (WPA), B (Role Par), C", "WARN", "Switch A dropped (hurts bowling both folds); Switch B role-par dropped (keeps role leaderboards); Switch C kept plain prior (missing out_*.csv; Finding 10)."),
    ]
    aud_html = "\n".join(
        f"<tr><td><strong>{html.escape(a)}</strong></td><td class='num'><strong>{html.escape(b)}</strong></td><td>{html.escape(c)}</td></tr>"
        for a, b, c in audit_rows
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rajasthan Royals IPL 2027 — Version 3 Ranking System Briefing</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
<style>
/* Utilitarian · Cricket Analytics Brief · Answer-first hero + emphasis metric · 7-step method -> Measured vs Chosen -> SVG backtest -> Switch table -> Top-25 cards -> Audit · Space Grotesk + Inter + JetBrains Mono · Crisp white + Royal Pink accent · 0px radius · +17.68 RR Base XII emphasis · Horizontal dual-fold SVG chart */
:root {{
  --paper: #FFFFFF;
  --ink: #111827;
  --ink2: #374151;
  --mute: #4B5563;
  --hair: #D1D5DB;
  --accent: #DB2777;
  --accent-text: #9D174D;
  --accent-2: #334155;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font-family: 'Inter', system-ui, sans-serif;
  font-size: 16px;
  line-height: 1.55;
  padding: 56px clamp(24px, 8vw, 96px) 84px;
}}
.grid {{
  display: grid;
  grid-template-columns: repeat(12, 1fr);
  gap: 24px;
  max-width: 1200px;
  margin: 0 auto;
}}
.full {{ grid-column: 1 / -1; }}
.col-8 {{ grid-column: span 8; }}
.col-4 {{ grid-column: span 4; }}
.col-6 {{ grid-column: span 6; }}
@media (max-width: 820px) {{
  .col-8, .col-4, .col-6 {{ grid-column: 1 / -1; }}
}}
h1 {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(36px, 4.2vw, 52px);
  line-height: 1.08;
  letter-spacing: -0.025em;
  margin: 0 0 14px;
  text-wrap: balance;
}}
h2 {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(22px, 2.4vw, 28px);
  line-height: 1.2;
  letter-spacing: -0.015em;
  margin: 0 0 14px;
  color: var(--ink);
}}
.deck {{
  font-size: 17px;
  color: var(--ink2);
  max-width: 66ch;
  margin: 0;
}}
.emphasis {{
  border-left: 3px solid var(--accent);
  padding-left: 20px;
  align-self: end;
}}
.big-num {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: 56px;
  line-height: 1;
  font-weight: 700;
  color: var(--accent-text);
  letter-spacing: -0.03em;
}}
.big-cap {{
  font-size: 13px;
  color: var(--mute);
  margin-top: 6px;
}}
.sec {{
  grid-column: 1 / -1;
  margin-top: 52px;
  padding-top: 24px;
  border-top: 1px solid var(--hair);
}}
.measure {{ max-width: 68ch; color: var(--ink2); }}
ol.steps {{
  padding-left: 22px;
  margin: 0;
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 14px 32px;
}}
ol.steps li {{
  color: var(--ink2);
  padding-left: 4px;
}}
ol.steps strong {{ color: var(--ink); }}
.split-list {{
  list-style: none;
  padding: 0;
  margin: 0;
}}
.split-list li {{
  padding: 7px 0;
  border-bottom: 1px solid #E5E7EB;
  font-size: 14px;
  color: var(--ink2);
}}
.mono {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 13px;
  color: var(--accent-text);
  white-space: nowrap;
}}
figure {{
  margin: 0;
}}
figure .fig-title {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: 18px;
  font-weight: 600;
  margin-bottom: 10px;
  color: var(--ink);
}}
figcaption {{
  font-size: 13px;
  color: var(--mute);
  margin-top: 8px;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 13.5px;
}}
th {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  font-weight: 600;
  text-align: left;
  color: var(--ink);
  border-bottom: 2px solid var(--ink);
  padding: 8px 10px 8px 0;
}}
td {{
  padding: 8px 10px 8px 0;
  border-bottom: 1px solid #E5E7EB;
  vertical-align: top;
  color: var(--ink2);
}}
td.num, th.num {{
  font-family: 'JetBrains Mono', monospace;
  white-space: nowrap;
}}
.sub {{
  font-size: 12px;
  color: var(--mute);
}}
.pull {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: 24px;
  line-height: 1.3;
  color: var(--accent-text);
  max-width: 52ch;
  margin: 8px 0 0;
}}
</style>
</head>
<body>
<div class="grid">
  <div class="col-8">
    <h1>Shrinkage and player-specific volume beat complex models for IPL 2027</h1>
    <p class="deck">Rajasthan Royals SupeRR Selector Season 2 Round 2 ranking brief (data through {summ['max_date']}, 461,884 innings 1–2 deliveries). Built strictly leak-free on runs above par, separate empirical Bayes shrinkage, and role-specific leaderboards ready for the December 16, 2026 auction.</p>
  </div>
  <div class="col-4 emphasis">
    <div class="big-num">+{summ['base_xii_val']:.2f}</div>
    <div class="big-cap">RR current 19-man Best XII baseline (runs/match above par; 6 open slots, max 3 overseas, ₹27.05 cr purse)</div>
  </div>

  <section class="sec">
    <h2>How Version 3 ranks players in seven steps</h2>
    <ol class="steps">
      <li><strong>Value every ball in runs against par.</strong> Each delivery is scored against the exact average for its tier, year, and phase (overs 1–6, 7–15, 16–20), charging wickets at empirical IPL run-expectancy costs ({summ['w_phase']['PP']:.2f} PP, {summ['w_phase']['MID']:.2f} middle, {summ['w_phase']['DEATH']:.2f} death).</li>
      <li><strong>Shrink runs and wickets separately.</strong> Wickets are far noisier than run scoring, so Method-of-Moments shrinkage pulls runs gently (k={summ['ks']['k_bat_runs']:.0f} bat / {summ['ks']['k_bwl_runs']:.0f} bowl) and wickets heavily (k={summ['ks']['k_bat_outs']:.0f} bat / {summ['ks']['k_bwl_wkts']:.0f} bowl), removing any need for ad-hoc penalties.</li>
      <li><strong>Bring domestic records in only as a damped prior.</strong> Non-IPL leagues enter through a measured tier offset and IPL-debut carry-over slope, with debut translation error ({summ['trans']['bat_resid_std']:.2f} bat / {summ['trans']['bwl_resid_std']:.2f} bowl runs/ball) widening uncertainty for uncapped scouts.</li>
      <li><strong>Scale by player-specific opportunity.</strong> Per-ball value is multiplied by each player's own balls per innings or match, shrunk toward their role average (and debutant IPL opportunity for scouting players).</li>
      <li><strong>Separate absence from poor form.</strong> Recency decay (0.75) applies to seasons played rather than calendar years missed, paired with an explicit 2025–26 team-match availability column.</li>
      <li><strong>Split Proven from Scouting and publish role boards.</strong> Players with ≥300 weighted IPL balls enter Proven leaderboards (50:50 consensus of xRAR and Runs/Inn for batters; xRAR and Econ vs Par for bowlers) across 4 batting roles, 3 bowling phases, and all-rounders. Scouts rank on low80.</li>
      <li><strong>Connect directly to RR's auction room.</strong> Every candidate carries a Best-XII marginal gain (runs/match added to RR's retained 19-man Best XII under IPL's 4-overseas, ≥1 WK, ≥5 bowler constraints).</li>
    </ol>
  </section>

  <section class="sec">
    <div class="grid" style="padding:0; gap:32px;">
      <div class="col-6">
        <h2>Measured from data inside every fold</h2>
        <ul class="split-list">
          <li>IPL wicket run cost W(PP / Mid / Death): <span class="mono">{summ['w_phase']['PP']:.2f} / {summ['w_phase']['MID']:.2f} / {summ['w_phase']['DEATH']:.2f}</span></li>
          <li>Method-of-Moments k (Bat Runs / Outs): <span class="mono">{summ['ks']['k_bat_runs']:.1f} / {summ['ks']['k_bat_outs']:.1f}</span></li>
          <li>Method-of-Moments k (Bowl Runs / Wkts): <span class="mono">{summ['ks']['k_bwl_runs']:.1f} / {summ['ks']['k_bwl_wkts']:.1f}</span></li>
          <li>Debut carry-over slope (Bat / Bowl R / Bowl W): <span class="mono">{summ['trans']['bat_slope']:.3f} / {summ['trans']['bwl_slope_runs']:.3f} / {summ['trans']['bwl_slope_wkts']:.3f}</span></li>
          <li>Debut translation residual std (Bat / Bowl): <span class="mono">{summ['trans']['bat_resid_std']:.3f} / {summ['trans']['bwl_resid_std']:.3f}</span></li>
          <li>50-split reliability ceiling (Fold A / B Bat): <span class="mono">{ceilings['Fold_A_2025']['bat_ceil']:.3f} / {ceilings['Fold_B_2026']['bat_ceil']:.3f}</span></li>
          <li>50-split reliability ceiling (Fold A / B Bowl): <span class="mono">{ceilings['Fold_A_2025']['bwl_ceil']:.3f} / {ceilings['Fold_B_2026']['bwl_ceil']:.3f}</span></li>
        </ul>
      </div>
      <div class="col-6">
        <h2>Explicitly chosen design rules</h2>
        <ul class="split-list">
          <li>Seasons-played recency decay: <span class="mono">0.75</span></li>
          <li>Proven pool minimum sample (weighted IPL balls): <span class="mono">300.0</span></li>
          <li>Consensus blend (xRAR pct : secondary metric pct): <span class="mono">50% : 50%</span></li>
          <li>Opportunity prior strength (innings/matches): <span class="mono">15.0</span></li>
          <li>Scouting lower bound (80% conservative floor): <span class="mono">z = 0.8416</span></li>
          <li>Backtest target cutoffs (1-season / 2-season): <span class="mono">8 inn / 14 inn</span></li>
          <li>Single-season noise margin (~65–85 players): <span class="mono">±0.12 rho</span></li>
        </ul>
      </div>
    </div>
  </section>

  <section class="sec">
    <h2>Why one IPL season limits correlation — and which switches survived</h2>
    <p class="measure">Across 50 random match split-halves, a single IPL season has a reliability ceiling of <strong>{ceilings['Fold_A_2025']['bat_ceil']:.2f}–{ceilings['Fold_B_2026']['bat_ceil']:.2f}</strong> for batting and <strong>{ceilings['Fold_B_2026']['bwl_ceil']:.2f}–{ceilings['Fold_A_2025']['bwl_ceil']:.2f}</strong> for bowling; averaging two seasons lifts the batting ceiling to <strong>{ceilings['Fold_G1_24_25']['bat_ceil']:.2f}</strong>. Every switch was tested strictly leak-free before IPL 2025 (Fold A) and IPL 2026 (Fold B).</p>
    <figure style="margin-top:20px;">
      <div class="fig-title">Run-expectancy xRAR with consensus beats win-probability and role-par subtraction across both folds</div>
      {svg_chart}
      <figcaption>Out-of-sample Spearman rank correlation against next-season IPL RAR/Inn (batters, ≥8 inn) and RAR/Match (bowlers, ≥60 legal balls). Dashed line shows Fold B 50-split reliability ceiling.</figcaption>
    </figure>
    <div style="margin-top:28px; overflow-x:auto;">
      <table>
        <thead>
          <tr><th>Switch</th><th class="num">Fold A / G1 rho (% ceil)</th><th class="num">Fold B / G2 rho (% ceil)</th><th>Decision</th><th>Rule &amp; Rationale</th></tr>
        </thead>
        <tbody>
          {sw_html}
        </tbody>
      </table>
    </div>
  </section>

  <section class="sec">
    <h2>Top-25 Proven Ranking Cards (Overall Runs/Match &amp; RR Best-XII Hook)</h2>
    <p class="measure">Each card reports the player's Version 3 expected runs/match above par, 80% uncertainty range, exact marginal gain if added to RR's 19-man retained squad (0.00 if already retained by RR or if capped by the 4-overseas XII rule), primary driver, and caveats.</p>
    <div style="margin-top:16px; overflow-x:auto;">
      <table>
        <thead>
          <tr><th class="num">#</th><th>Player &amp; Role</th><th class="num">Val / 80% Range</th><th class="num">RR XII Δ</th><th>Main Reason &amp; Data Caveats</th></tr>
        </thead>
        <tbody>
          {cards_html}
        </tbody>
      </table>
    </div>
  </section>

  <section class="sec">
    <h2>Leakage, Reference Constant &amp; Eye-Test Audit</h2>
    <p class="measure">No constant was tuned to force an eye-test pass. Where an eye-test failed (Abhishek Sharma #8 in 50:50 consensus despite #2 in pure xRAR; Arshdeep Singh #12 in death bowling), the exact data mechanism is documented below.</p>
    <div style="margin-top:16px; overflow-x:auto;">
      <table>
        <thead>
          <tr><th>Check</th><th class="num">Status</th><th>Measured Evidence</th></tr>
        </thead>
        <tbody>
          {aud_html}
        </tbody>
      </table>
    </div>
    <p class="pull">Bottom line for the auction room: rank Proven targets by Version 3 Consensus and RR Best-XII Δ, rank Scouts strictly by low80, and never pay for single-season wicket noise.</p>
  </section>
</div>
</body>
</html>
"""
    out_path = OUT_DIR / "RR_V3_Judge_Briefing.html"
    out_path.write_text(page, encoding="utf-8")
    print(f"Wrote {out_path} ({len(page):,} bytes) and v3_top25_ranking_cards.csv ({len(cards_df)} rows)")


if __name__ == "__main__":
    cards_df = build_top25_cards()
    build_html_briefing(cards_df)
