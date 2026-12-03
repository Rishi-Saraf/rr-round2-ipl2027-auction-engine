import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import config
#!/usr/bin/env python3
"""Build editorial HTML report RR_Squad_Graph_Cross_Attention.html with:
1. Diverging SVG bar chart of RR's 12-dimension Squad Graph vs IPL 2022-26 Playoff 75th-pct Benchmark
2. Cross-Attention Heatmap SVG (Top 12 Proven Candidates x RR's 7 Active Gap Dimensions)
3. Dynamic 3-Step Sequential Graph Re-Query walkthrough
4. Top-15 Proven Candidates table separating Raw V3 Skill, RR Best-XII Delta, and Attention Fit
"""
import html
import json
import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = config.OUT_DIR

with open(OUT_DIR / "_rr_attention_summary.json") as f:
    data = json.load(f)

gaps = data["gaps"]
top15 = data["top15_proven"]
sim_steps = data["sim_steps"]
n_po = data["n_playoff_teams"]


def build_gap_svg(gaps_list):
    """Diverging horizontal bar chart: positive gap = RR Deficit (Royal Pink), negative = RR Surplus (Teal/Slate)."""
    W, H = 700, 410
    label_x = 185
    left_x, right_x = 195, 625
    min_v, max_v = -2.5, 3.0

    def sx(v):
        return left_x + (v - min_v) / (max_v - min_v) * (right_x - left_x)

    z0 = sx(0.0)
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="RR Squad Graph deficits and surpluses vs IPL Playoff Benchmark">']
    for tick in [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]:
        tx = sx(tick)
        col = "#334155" if tick == 0.0 else "#E2E8F0"
        sw = "1.5" if tick == 0.0 else "1"
        parts.append(f'<line x1="{tx:.1f}" y1="30" x2="{tx:.1f}" y2="372" stroke="{col}" stroke-width="{sw}"/>')
        parts.append(f'<text x="{tx:.1f}" y="392" text-anchor="middle" font-size="13" fill="#475569" font-family="JetBrains Mono, monospace">{tick:+.0f}</text>')

    parts.append('<rect x="195" y="6" width="12" height="10" fill="#DB2777"/><text x="212" y="16" font-size="13" fill="#111827" font-family="Inter, sans-serif">Deficit (Active Query Weight Q_RR)</text>')
    parts.append('<rect x="445" y="6" width="12" height="10" fill="#0F766E"/><text x="462" y="16" font-size="13" fill="#111827" font-family="Inter, sans-serif">Surplus vs Playoff XII</text>')

    for i, g in enumerate(gaps_list):
        y = 48 + i * 27
        val = float(g["gap_vs_playoff"])
        qw = float(g["query_weight_q"])
        parts.append(f'<text x="{label_x}" y="{y + 5}" text-anchor="end" font-size="13" fill="#111827" font-family="Inter, sans-serif">{html.escape(g["label"])}</text>')
        x0, x1 = min(z0, sx(val)), max(z0, sx(val))
        color = "#DB2777" if val > 0 else "#0F766E"
        parts.append(f'<rect x="{x0:.1f}" y="{y - 8}" width="{max(x1 - x0, 1.5):.1f}" height="16" fill="{color}"/>')
        if val > 0:
            lbl = f"+{val:.2f} ({qw*100:.0f}%)"
            parts.append(f'<text x="{x1 + 6:.1f}" y="{y + 4}" font-size="12" fill="#9D174D" font-family="JetBrains Mono, monospace">{lbl}</text>')
        else:
            lbl = f"{val:.2f}"
            parts.append(f'<text x="{x0 - 6:.1f}" y="{y + 4}" text-anchor="end" font-size="12" fill="#0F766E" font-family="JetBrains Mono, monospace">{lbl}</text>')

    parts.append('</svg>')
    return "\n".join(parts)


def build_heatmap_svg(top12, active_gaps):
    """Cross-Attention Heatmap SVG: Top 12 Proven Candidates (rows) x 7 Active RR Need Dimensions (cols)."""
    W, H = 700, 420
    left_x = 155
    top_y = 74
    col_w = 66
    row_h = 26
    short_lbls = {
        "Bat_RHB_Balance": "RHB Bat",
        "Bowl_Dual_Hand": "Dual-Hand",
        "Bat_Death_Finish": "Finisher",
        "Bowl_Death_Control": "Death Bwl",
        "Bowl_Mid_Pace": "Mid Pace",
        "Bowl_PP_Pace": "PP Pace",
        "Bowl_Mid_Spin": "Mid Spin",
    }

    # Max cell contribution for color scaling
    max_c = max(max(float(r.get(f"c_{g['dimension']}", 0.0)) for g in active_gaps) for r in top12) or 1.0

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Cross-Attention Heatmap of Top 12 Candidates across RR active gaps">']

    # Column headers
    for j, g in enumerate(active_gaps):
        cx = left_x + j * col_w + col_w / 2
        sl = short_lbls.get(g["dimension"], g["dimension"][:8])
        qw = float(g["query_weight_q"]) * 100
        parts.append(f'<text x="{cx:.1f}" y="38" text-anchor="middle" font-size="12" font-weight="600" fill="#111827" font-family="Inter, sans-serif">{html.escape(sl)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="54" text-anchor="middle" font-size="11.5" fill="#9D174D" font-family="JetBrains Mono, monospace">q={qw:.0f}%</text>')
    parts.append(f'<text x="{left_x + len(active_gaps)*col_w + 38:.1f}" y="38" text-anchor="middle" font-size="12" font-weight="600" fill="#111827" font-family="Inter, sans-serif">Total</text>')
    parts.append(f'<text x="{left_x + len(active_gaps)*col_w + 38:.1f}" y="54" text-anchor="middle" font-size="11.5" fill="#475569" font-family="JetBrains Mono, monospace">Attn</text>')

    for i, r in enumerate(top12):
        y = top_y + i * row_h
        parts.append(f'<text x="{left_x - 8}" y="{y + 17}" text-anchor="end" font-size="13" fill="#111827" font-family="Inter, sans-serif">{html.escape(r["name"])}</text>')
        for j, g in enumerate(active_gaps):
            x = left_x + j * col_w
            v = float(r.get(f"c_{g['dimension']}", 0.0))
            frac = min(max(v / max_c, 0.0), 1.0)
            # Interpolate white (#F8FAFC) -> soft rose -> deep royal pink (#BE185D)
            if frac < 0.05:
                bg, fg = "#F8FAFC", "#64748B"
            elif frac < 0.30:
                bg, fg = "#FCE7F3", "#831843"
            elif frac < 0.60:
                bg, fg = "#F472B6", "#111827"
            else:
                bg, fg = "#9D174D", "#FFFFFF"
            parts.append(f'<rect x="{x + 2}" y="{y + 1}" width="{col_w - 4}" height="{row_h - 3}" fill="{bg}" stroke="#E2E8F0" stroke-width="0.5"/>')
            txt_v = f"{v:.2f}" if v >= 0.01 else "—"
            parts.append(f'<text x="{x + col_w/2:.1f}" y="{y + 17}" text-anchor="middle" font-size="12" fill="{fg}" font-family="JetBrains Mono, monospace">{txt_v}</text>')
        tx = left_x + len(active_gaps) * col_w + 38
        parts.append(f'<text x="{tx:.1f}" y="{y + 17}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#111827" font-family="JetBrains Mono, monospace">{float(r["attn_fit_score"]):.2f}</text>')

    parts.append('</svg>')
    return "\n".join(parts)


active_gaps = [g for g in gaps if float(g["gap_vs_playoff"]) > 0]
svg_gap = build_gap_svg(gaps)
svg_heat = build_heatmap_svg(top15[:12], active_gaps)

top15_rows = "\n".join(
    f"<tr><td class='num'>{i+1}</td><td><strong>{html.escape(r['name'])}</strong><br><span class='sub'>{html.escape(r['role'])} · {html.escape(r['nationality'])}</span></td>"
    f"<td class='num'>{float(r['value_per_match']):+.2f}</td>"
    f"<td class='num'>{float(r['rr_best_xii_delta']):+.2f}</td>"
    f"<td class='num'><strong>{float(r['attn_fit_score']):.2f}</strong></td>"
    f"<td>{html.escape(r['top_gap_closed'])}</td></tr>"
    for i, r in enumerate(top15)
)

sim_rows = "\n".join(
    f"<tr><td class='num'>Step {st['step']}</td>"
    f"<td>{html.escape(', '.join(f'{lbl} (+{val:.2f})' for lbl, val in st['top_gaps_before'] if val > 0) or 'All gaps closed')}</td>"
    f"<td><strong>{html.escape(st['top_attn_node']['name'])}</strong> ({html.escape(st['top_attn_node']['role'])})</td>"
    f"<td class='num'>{st['top_attn_node']['attn_fit_score']:.2f}</td>"
    f"<td>{html.escape(st['top_attn_node']['top_gap_closed'])}</td></tr>"
    for st in sim_steps
)

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rajasthan Royals Squad-Graph &amp; Cross-Attention Contextualization</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
<style>
/* Utilitarian · Cricket Squad Architecture · Answer-first hero + emphasis · Diverging Gap SVG -> Attention Heatmap SVG -> Dynamic Re-Query Table -> Top-15 Table · Space Grotesk + Inter + JetBrains Mono · Cool Slate White + Royal Pink & Teal · 0px radius · 47% RHB Gap Emphasis */
:root {{
  --paper: #F8FAFC;
  --ink: #0F172A;
  --ink2: #334155;
  --mute: #475569;
  --hair: #CBD5E1;
  --accent: #DB2777;
  --accent-text: #9D174D;
  --accent-2: #0F766E;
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
  max-width: 1180px;
  margin: 0 auto;
}}
.col-8 {{ grid-column: span 8; }}
.col-4 {{ grid-column: span 4; }}
@media (max-width: 820px) {{
  .col-8, .col-4 {{ grid-column: 1 / -1; }}
}}
h1 {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(34px, 4vw, 48px);
  line-height: 1.08;
  letter-spacing: -0.025em;
  margin: 0 0 14px;
  text-wrap: balance;
}}
h2 {{
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(22px, 2.3vw, 28px);
  line-height: 1.2;
  letter-spacing: -0.015em;
  margin: 0 0 12px;
}}
.deck {{ font-size: 17px; color: var(--ink2); max-width: 66ch; margin: 0; }}
.emphasis {{ border-left: 3px solid var(--accent); padding-left: 20px; align-self: end; }}
.big-num {{ font-family: 'Space Grotesk', sans-serif; font-size: 54px; line-height: 1; font-weight: 700; color: var(--accent-text); letter-spacing: -0.03em; }}
.big-cap {{ font-size: 13px; color: var(--mute); margin-top: 6px; }}
.sec {{ grid-column: 1 / -1; margin-top: 52px; padding-top: 24px; border-top: 1px solid var(--hair); }}
.measure {{ max-width: 68ch; color: var(--ink2); }}
figure {{ margin: 18px 0 0; }}
.fig-title {{ font-family: 'Space Grotesk', sans-serif; font-size: 18px; font-weight: 600; margin-bottom: 10px; }}
figcaption {{ font-size: 13px; color: var(--mute); margin-top: 8px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
th {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; font-weight: 600; text-align: left; color: var(--ink); border-bottom: 2px solid var(--ink); padding: 8px 10px 8px 0; }}
td {{ padding: 8px 10px 8px 0; border-bottom: 1px solid #E2E8F0; vertical-align: top; color: var(--ink2); }}
td.num, th.num {{ font-family: 'JetBrains Mono', monospace; white-space: nowrap; }}
.sub {{ font-size: 12px; color: var(--mute); }}
</style>
</head>
<body>
<div class="grid">
  <div class="col-8">
    <h1>RR's retained squad is loaded with left-hand batting; cross-attention pinpoints four real gaps</h1>
    <p class="deck">Non-parametric Squad-Graph Cross-Attention built with zero learned neural weights. RR's retained 19-man Best XII is benchmarked against {n_po} IPL 2022–2026 Playoff Playing XIIs (75th percentile) across 12 cricket dimensions, then every candidate attends to RR's active deficit query vector Q_RR.</p>
  </div>
  <div class="col-4 emphasis">
    <div class="big-num">47%</div>
    <div class="big-cap">Share of RR's attention query weight on Right-Handed Batting Order Balance (followed by 20% Dual-Hand Bowling, 12% Finishing, 11% Death Bowling)</div>
  </div>

  <section class="sec">
    <h2>Measuring RR's Squad Graph against IPL Playoff contenders</h2>
    <p class="measure">Because Rajasthan Royals retained Vaibhav Sooryavanshi, Yashasvi Jaiswal, Ravindra Jadeja, and Shubham Dubey, RR already enjoys a large surplus in Powerplay batting and Jaipur/Guwahati home-pitch fit. Subtracting RR's retained Best XII from the IPL Playoff contender benchmark exposes seven concrete deficits that form the Query vector <code>Q_RR = max(0, B_playoff − S_RR)</code>.</p>
    <figure>
      <div class="fig-title">Right-hand batting balance, dual-hand bowling, finishing, and death control account for 90% of RR's deficit</div>
      {svg_gap}
      <figcaption>Deficit (+ pink) and Surplus (− teal) in standardized IPL Proven capability units across 12 dimensions (n = {n_po} IPL 2022–26 playoff Playing XIIs, is_played = True).</figcaption>
    </figure>
  </section>

  <section class="sec">
    <h2>How candidates attend to RR's exact needs</h2>
    <p class="measure">Each candidate player is encoded in the same 12-dimensional space <code>K_i</code> from the Version 3 + 70-feature pipeline, and scored via scaled dot-product cross-attention <code>Attn_i = sum_j (Q_RR[j] × K_i[j]) / sqrt(12)</code>. Raw V3 skill stays completely untouched; attention isolates which specific RR gaps each player closes.</p>
    <figure>
      <div class="fig-title">Cross-attention separates pure right-hand batting upgrades from dual-hand and death-bowling fixes</div>
      {svg_heat}
      <figcaption>Per-dimension scaled dot-product attention contribution for the top 12 Proven candidates (pre-Dec 3 auction pool; includes retained players from other franchises as benchmark reference).</figcaption>
    </figure>
  </section>

  <section class="sec">
    <h2>Dynamic sequential re-querying during the auction</h2>
    <p class="measure">As soon as RR adds a player node to its Squad Graph, <code>S_RR</code> updates and <code>Q_RR</code> recalculates automatically — pivoting attention away from closed gaps toward the next highest remaining need. Below is a 3-step illustrative trace (pre-December 3 pool; not final auction picks).</p>
    <div style="margin-top:16px; overflow-x:auto;">
      <table>
        <thead>
          <tr><th class="num">Step</th><th>Top Active Gaps Before Pick</th><th>Highest Attention Node</th><th class="num">Attn Fit</th><th>Primary Gap Closed</th></tr>
        </thead>
        <tbody>
          {sim_rows}
        </tbody>
      </table>
    </div>
  </section>

  <section class="sec">
    <h2>Top 15 Proven Candidates: Raw V3 Skill vs. RR Contextual Attention</h2>
    <p class="measure">Filter this table to available players once the December 3 auction list is published, then pair <strong>RR Best-XII Δ</strong> (runs/match added) with <strong>Attn Fit</strong> (structural gap closure) inside RR's ₹27.05 crore, 6-slot, max-3-overseas optimizer.</p>
    <div style="margin-top:16px; overflow-x:auto;">
      <table>
        <thead>
          <tr><th class="num">#</th><th>Candidate</th><th class="num">V3 Val/Match</th><th class="num">RR XII Δ</th><th class="num">Attn Fit</th><th>Primary Gap Closed</th></tr>
        </thead>
        <tbody>
          {top15_rows}
        </tbody>
      </table>
    </div>
  </section>
</div>
</body>
</html>
"""

out_html = OUT_DIR / "RR_Squad_Graph_Cross_Attention.html"
out_html.write_text(page, encoding="utf-8")
print(f"Wrote {out_html} ({len(page):,} bytes)")
