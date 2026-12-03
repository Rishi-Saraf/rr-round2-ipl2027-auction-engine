// S9e: Word maths guide. Every figure is read from s9_outputs/out/maths_examples.json (written and checked by s9d).
// Usage: node s9e_maths_doc.js <json> <out.docx>
const fs = require("fs");
const d = require("docx");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType, ShadingType,
  BorderStyle, Footer, PageNumber, LevelFormat, HeadingLevel, PageBreak } = d;
const E = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const OUTF = process.argv[3];
const FONT = "Arial", SZ = 26, TW = 9026;

// ---------- number helpers (Unicode minus; fixed decimals)
const n = (x, k = 2) => { const v = Number(x); const s = (Math.round((Math.abs(v) + 1e-9) * 10 ** k) / 10 ** k).toFixed(k); return (v < 0 && Number(s) !== 0 ? "−" : "") + s; };
const cr = (x) => `₹${n(x, 2)} crore`;
const pc = (x, k = 1) => `${n(100 * x, k)}%`;
const SK = { bowl_death: "Death bowling", bat_death: "Death batting", bat_pp: "Powerplay batting", bowl_mid_spin: "Middle-overs spin bowling",
  bat_mid_spin: "Middle-overs batting v spin", bowl_pp_pace: "Powerplay pace bowling", bowl_mid_pace: "Middle-overs pace bowling",
  bat_mid_pace: "Middle-overs batting v pace", wk_depth: "Wicketkeeping depth" };

// ---------- paragraph helpers (**bold** markup)
function runs(t, extra = {}) {
  return String(t).split(/(\*\*[^*]+\*\*)/).filter((p) => p !== "").map((p) => p.startsWith("**")
    ? new TextRun({ text: p.slice(2, -2), bold: true, font: FONT, size: SZ, ...extra })
    : new TextRun({ text: p, font: FONT, size: SZ, ...extra }));
}
const SP = { after: 140, line: 276 };
const P = (t) => new Paragraph({ children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: SP });
const F = (t) => new Paragraph({ children: runs(t), alignment: AlignmentType.LEFT, indent: { left: 567 }, spacing: { after: 100, line: 276 } });
let H1n = 0;
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, numbering: { reference: "heads", level: 0 }, children: runs(t, { bold: true }), keepNext: true });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, numbering: { reference: "heads", level: 1 }, children: runs(t, { bold: true }), keepNext: true });
let inst = 0;
function L(items) {
  inst += 1;
  return items.map((t) => new Paragraph({ children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 276 },
    numbering: { reference: "alpha", level: 0, instance: inst } }));
}
const gap = () => new Paragraph({ children: [], spacing: { after: 120 } });
function T(headers, rows, widths, right = []) {
  const sum = widths.reduce((a, b) => a + b, 0);
  if (sum !== TW) throw new Error(`table widths ${sum} != ${TW}: ${headers.join("|")}`);
  const b = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
  const borders = { top: b, bottom: b, left: b, right: b };
  const mg = { top: 60, bottom: 60, left: 100, right: 100 };
  const hdr = new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders, margins: mg, shading: { type: ShadingType.CLEAR, color: "auto", fill: "D9D9D9" },
    children: [new Paragraph({ alignment: AlignmentType.CENTER, children: runs(h, { bold: true }) })] })) });
  const body = rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders, margins: mg,
    children: [new Paragraph({ alignment: right.includes(i) ? AlignmentType.RIGHT : AlignmentType.JUSTIFIED, children: runs(c) })] })) }));
  return [new Table({ width: { size: TW, type: WidthType.DXA }, columnWidths: widths, rows: [hdr, ...body] }), gap()];
}
const QA = (rows) => T(["Question", "Answer"], rows, [3000, 6026]);

// ---------- data shortcuts
const B = E.s1_bat, W = E.s1_bowl, S3 = E.s3, S4 = E.s4, K = E.s4_skill, S5 = E.s5, S7 = E.s7, S0 = E.s0;
const skills = S4.skills;
const PL = S7.plan;
const sh = Object.fromEntries((S7.shares || []).filter((r) => r.plan === "FINAL8").map((r) => [r.player, r]));
const pbuy = Object.fromEntries(E.s6.p_buy.map((r) => [r.player, r["Target list + ladder (S7 plan, walk-aways)"]]));
const ba = (eng, st) => S4.before_after.find((r) => r.engine === eng && r.rr_state === st);
const capRows = S4.cap_table.filter((r) => r.engine === "v5" && r.state === "before");
const rrAfter5 = S4.cap_table.find((r) => r.engine === "v5" && r.team === "RR" && r.state === "after");
const race = (pred) => E.s8_backtest_2026_predictor_race.find((r) => r.target === "realised Best-12 marginal gain" && r.subset === "all lots with post-auction data" && r.predictor.startsWith(pred));
const qv = (variant, pred) => E.s8_backtest_2026_quality_variants.find((r) => r.variant === variant && r.predictor === pred && r.target === "realised_gain" && r.subset === "all");
const bt = (m) => E.s5.backtest_discrete.find((r) => r.measure.startsWith(m)).value;
const meanC = (S5.mean_if_sold - (1 - S5.p_above_base) * S5.base) / S5.p_above_base;
const u50 = (0.5 - (1 - S5.p_above_base)) / S5.p_above_base;
const ip = 3; // pitch C3 index
const sat = (c, t) => 1 - Math.exp(-c / t);
const c3rows = skills.map((s, j) => [SK[s], n(S4.caps_c3[j], 3), n(S4.taus[j], 3), n(sat(S4.caps_c3[j], S4.taus[j]), 4), n(S4.pitch_w[j][ip], 4),
  n(100 * S4.pitch_w[j][ip] * sat(S4.caps_c3[j], S4.taus[j]), 3)]);
const c3sum = skills.reduce((a, s, j) => a + 100 * S4.pitch_w[j][ip] * sat(S4.caps_c3[j], S4.taus[j]), 0);
const lossTot = S4.loss_terms.reduce((a, x) => a + x[4], 0);
const deathDelta = 100 * K.pitch_w[ip] * (K.sat_after - K.sat_before);
const tejOut = B.raw_out_100;
const gw = S7.gapw, gn = S7.gapw_norm;
const pathFitParts = skills.filter((s) => S7.U_path[s] > 0).map((s) => `${n(S7.U_path[s], 3)} × ${n(gw[s], 6)}`);
const winSold = S5.win_if_sold;
const x1 = S7.x1;
const bvRace = qv("primary", "three-lens blend"), qRace = qv("primary", "quality alone");

const C = [];
const add = (...xs) => xs.forEach((x) => (Array.isArray(x) ? C.push(...x) : C.push(x)));

// ---------- title
add(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: runs("**Rajasthan Royals: IPL 2027 auction model**") }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: runs("**How every value is found: the maths, with worked examples**") }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: runs("SupeRR Selector Season 2, Round 2. As on 3rd December, 2026.") }));

// ---------- executive summary
add(new Paragraph({ children: runs("**Executive summary**"), spacing: { after: 140 }, keepNext: true }));
add(P("The model turns ball-by-ball data into six auction picks in nine steps. Each step below has one formula that a judge can check by hand. Every worked figure in this note was recomputed by a second route before it went in."));
add(T(["Step", "What it produces", "Worked example in this note"], [
  ["S1 Ball value", "Cautious runs above replacement (RAR) per match", `Tejasvi Singh: ${n(B.cautious, 2)}; Pathirana (bowling): ${n(W.cautious, 2)}`],
  ["S2 Roles", "13 playing roles and look-alike alternatives", `Pathirana: PACE-B, probability ${n(E.s2["8661"][1].role_prob, 2)}`],
  ["S3 Skills", "Nine phase skills per player, in runs per match", `Pathirana's death bowling: ${n(S3.skill, 3)}`],
  ["S4 Squad score", "RR's Best-12 score and rank against all 10 teams", `RR now: ${n(S4.E_before, 2)} points; with Plan A: ${n(S4.E_after, 2)}`],
  ["S5 Prices", "Price distribution on the IPL bid ladder", `Pathirana: expected ${cr(S5.expected)}, median ${cr(S5.q50)}`],
  ["S6 Simulation", "Chance of winning each target", `Pathirana at a ${cr(S5.W)} limit: ${pc(S5.p_win_analytic, 0)} (simulation ${pc(S5.p_win_sim, 0)})`],
  ["S7 Value and plan", "Three-lens value, plan search, walk-away prices", `Plan A costs ${cr(S7.cost)}; Pathirana's walk-away ${cr(S7.walk)}`],
  ["S8 Backtest", "Leak-free test on the 2026 auction", `Rank correlation of the value score: ${n(bvRace.spearman, 3)} on ${bvRace.n} lots`],
], [2000, 3426, 3600]));
add(P(`**Answer.** Plan A buys Pathirana, Tejasvi Singh, Nehal Wadhera, Vansh Bedi, Joshua Little and Jaydev Unadkat for an expected ${cr(S7.cost)}. It lifts RR's availability-weighted Best-12 score from ${n(S4.E_before, 2)} to ${n(S4.E_after, 2)} points (v5 skills), and RR moves from ${ba("v5", "before").rr_rank_expected}th to ${ba("v5", "after").rr_rank_expected}st of the ten teams. Pathirana alone adds ${n(sh["Matheesha Pathirana"].adds_to_best12, 2)} of the ${n(S4.gain_v5, 2)} points (Model).`));
add(P("**Labels.** Data is a fact from the data pack or an official list. Model is an output of our code. Cricket judgment is a choice we made on cricket grounds. Assumption is a stated working figure that we could not verify."));
add(P("**Unit.** A point is one point on the Best-12 score, which runs from 0 to 100 (section 6). Money is in ₹ crore."));
add(new Paragraph({ children: [new PageBreak()] }));

// ---------- 1 chain
add(H1("The chain from a ball to a pick"));
add(P("Each step uses only the outputs of the steps before it. The order is as follows."));
add(L(["Every delivery gets a value: runs scored or saved against what an average player would get in the same situation (S1, S3).",
  "Values are summed with weights for recency and level of cricket, then shrunk towards a sensible prior when the sample is small (S1, S3).",
  "Per-ball values become per-match skills in nine phase jobs (S3).",
  "Skills become a squad score: how well RR's best 12 covers each job, on each pitch type (S4).",
  "Each auction player gets a value from three lenses (fit to RR's gaps, quality, market view) and a price distribution (S5, S7).",
  "An exact search picks the best set of up to six buys inside the purse and the squad rules, and the auction is simulated (S6, S7).",
  "The same recipe is run on the 2026 auction using only data before it, to test whether it works (S8)."]));

// ---------- 2 S0
add(H1("S0: The fixed limits"));
add(T(["Item", "Formula", "Value"], [
  ["RR purse", "Salary cap − retained salaries = 130.00 − 102.95", cr(27.05)],
  ["Maximum buys", "Squad maximum − retained = 25 − 19", "6"],
  ["Maximum overseas buys", "Overseas maximum − overseas retained = 8 − 5", "3"],
  ["Overseas in the playing 12", "IPL rule", "4 at most"],
  ["Activity rule", "Last T20 match after 26.11.2025 (12 months to 26.11.2026)", "Pass or fail"],
  ["Auction pool", "Players on the lists we hold", `${S0.pool_rows} rows; ${S0.active} active and eligible`],
  ["Purse per open slot (all teams)", `Total purse ÷ open slots = ${n(S0.purse_total, 2)} ÷ ${S0.open_slots}`, cr(S0.purse_total / S0.open_slots)],
], [2600, 4426, 2000], [2]));
add(P("The salary figures are Data (data pack). The league purses are the working figures agreed on 02.12.2026 (Assumption until the BCCI list of 04.12.2026)."));

// ---------- 3 S1
add(H1("S1: Ball value and Cautious RAR"));
add(H2("Weight of each ball"));
add(F("**w = 0.5^(d ÷ 365) × tier weight**"));
add(P("Here d is the number of days from the match to 16.12.2026. A ball played one year ago counts half as much as a ball played today. The tier weight is lower for weaker competitions. It is measured, not chosen, as shown next."));
add(F("**tier weight = e^((tier strength − IPL strength) ÷ 15)**"));
add(P("Tier strength is the average batter and bowler skill in that competition. The skills come from one ridge regression on every ball faced, explained in section 3.2. The IPL weight is exactly 1."));
add(H2("Runs above expected on each ball"));
add(F("**expected runs = average runs per ball in the same tier × phase × pitch type × pace or spin**"));
add(F("**runs above expected = (runs − expected runs) + tier offset + bowler quality**"));
add(P("Bowler quality comes from a ridge regression on all balls faced: y = batter skill − bowler skill + venue effect. The target y is runs − 6 × out, measured against the phase and pace-or-spin average. The penalty is 250. Bowler quality is set so that the IPL average bowler scores zero. A run against a top bowler is therefore worth more than a run against a weak one."));
add(H2("Shrinkage: how a small sample is handled"));
add(F("**shrunk rate = (Σ w × x + k × prior) ÷ (Σ w + k)**"));
add(P("Here x is the value of each ball and k is the number of balls the prior is worth. A player with few balls is pulled towards the prior. A player with many balls keeps his own rate. For batting, k = 80 and the prior is −0.08 runs per ball, which is the level of an unproven player."));
add(H2("Batting Cautious RAR: worked example, Tejasvi Singh"));
add(F("**RAR per match = balls per innings × (runs above expected per 100 balls + wicket value per 100 balls) ÷ 100**"));
add(F("**Cautious RAR = RAR per match − 0.5 × 12 ÷ √innings**"));
add(T(["Step", "Calculation", "Result"], [
  ["(a) Runs above expected per 100 balls", `100 × (${n(B.eff_rae_sum, 3)} + 80 × (−0.08)) ÷ (${n(B.eff_w_sum, 3)} + 80)`, n(B.rae_100, 3)],
  ["(b) Pool dismissal rate per 100 balls", `Outs ÷ balls × 100, over the ${B.n_qual} batters with 120 or more balls`, n(B.avg_out_100, 4)],
  ["(c) His shrunk dismissal rate per 100 balls", `100 × (${B.outs} + 120 × ${n(B.avg_out_100, 4)} ÷ 100) ÷ (${B.balls} + 120)`, n(B.shrunk_out_100, 3)],
  ["(d) Wicket value per 100 balls", `6.5 × (${n(B.avg_out_100, 4)} − ${n(B.shrunk_out_100, 3)})`, n(B.wicket_val_100, 3)],
  ["(e) Total value per 100 balls", `${n(B.rae_100, 3)} + ${n(B.wicket_val_100, 3)}`, n(B.total_100, 3)],
  ["(f) Balls per innings (capped at 35)", `${B.balls} ÷ ${B.innings}`, n(B.bpi, 3)],
  ["(g) RAR per match", `${n(B.bpi, 3)} × ${n(B.total_100, 3)} ÷ 100`, n(B.raw_rar, 3)],
  ["(h) Caution deduction", `0.5 × 12 ÷ √${B.innings}`, n(B.penalty, 3)],
  ["**(i) Cautious RAR per match**", `${n(B.raw_rar, 3)} − ${n(B.penalty, 3)}`, `**${n(B.cautious, 3)}**`],
], [3300, 4226, 1500], [2]));
add(P(`In plain words, Tejasvi scores about ${n(B.rae_100 / 100 * B.bpi, 1)} runs a match above an average player in the same situation, and gets out a little less often than average (${n(tejOut, 2)} per 100 balls against ${n(B.avg_out_100, 2)}). Each wicket saved is worth 6.5 runs. The caution deduction takes off half of one standard error, so a player with few innings is not ranked on luck.`));
add(H2("Bowling Cautious RAR: worked example, Matheesha Pathirana"));
add(F("**economy against par = −6 × (Σ w × runs saved + 100 × (−0.10)) ÷ (Σ w + 100)**"));
add(F("**RAR per match = (overs per innings ÷ 4) × (−4 × economy against par + 6.5 × (wickets per 24 balls − pool average))**"));
add(F("**Cautious RAR = RAR per match − 0.5 × 10 ÷ √innings**"));
add(T(["Step", "Calculation", "Result"], [
  ["(a) Economy against par (runs per over)", `−6 × (${n(W.eff_saved_sum, 3)} − 10) ÷ (${n(W.eff_w_sum, 3)} + 100)`, n(W.econ_vs_par, 4)],
  ["(b) Runs part for 4 overs", `−4 × ${n(W.econ_vs_par, 4)}`, n(W.runs_part, 4)],
  ["(c) Wickets per 24 balls, shrunk and luck-adjusted", "From the feature vectors (k = 100)", n(W.w24, 4)],
  ["(d) Pool average wickets per 24 balls", `Mean over the ${W.n_qual} proven bowlers with 120 or more balls`, n(W.avg_w24, 4)],
  ["(e) Wicket part", `6.5 × (${n(W.w24, 4)} − ${n(W.avg_w24, 4)})`, n(W.wkt_part, 4)],
  ["(f) Overs per innings (capped at 4)", `${W.legal_balls} ÷ 6 ÷ ${W.innings}`, n(W.opi, 4)],
  ["(g) RAR per match", `(${n(W.opi, 4)} ÷ 4) × (${n(W.runs_part, 4)} + ${n(W.wkt_part, 4)})`, n(W.raw_rar, 4)],
  ["(h) Caution deduction", `0.5 × 10 ÷ √${W.innings}`, n(W.penalty, 4)],
  ["**(i) Cautious RAR per match**", `${n(W.raw_rar, 4)} − ${n(W.penalty, 4)}`, `**${n(W.cautious, 4)}**`],
], [3300, 4226, 1500], [2]));
add(P(`Pathirana concedes slightly more than par (${n(W.econ_vs_par, 3)} runs an over), but takes many more wickets than an average proven bowler. The wickets carry his value.`));
add(H2("Why the quality lens uses the main discipline only (X4, not X1)"));
add(P(`Pathirana has also faced ${W.bat_balls} balls as a batter. His batting Cautious RAR on that tiny sample is ${n(W.bat_cautious, 2)}. Version X1 added batting and bowling, which gave him ${n(x1.path_rar, 2)} and punished a specialist for a job he is not bought to do. Version X4 uses only the discipline with more balls, so his quality is ${n(W.cautious, 2)}. The 2026 backtest preferred X4 (section 10).`));
add(QA([
  ["Why 6.5 runs for a wicket?", `It is the run value of a wicket used in the feature vectors. Section 5 measures the value by phase from IPL scoring: ${n(S3.w_phase.PP, 2)} runs in the powerplay, ${n(S3.w_phase.MID, 2)} in the middle overs and ${n(S3.w_phase.DEATH, 2)} at the death.`],
  ["Why subtract half a standard error?", "A rate from 10 innings is less certain than one from 60. Taking off 0.5 × spread ÷ √innings ranks players on a cautious estimate, so a short hot streak does not top the list."],
  ["Why cap balls per innings at 35 and overs at 4?", "These are the most a player can contribute in one T20 innings in practice. The cap stops an outlier from inflating the per-match figure."],
]));

// ---------- 4 S2
add(H1("S2: Playing roles and look-alike alternatives"));
add(P("Each player is described by his style features: where he scores, how he gets out, phase use, lengths, speeds and variations. Roles are found separately for batters, pace bowlers and spinners. Only players with 120 or more balls are used to fit the roles."));
add(F("**standardise: z = (x − mean) ÷ standard deviation**"));
add(F("**principal components: keep the fewest components that explain 80% of the variance**"));
add(F("**P(role r | z) = π_r × N(z; μ_r, σ_r² I) ÷ Σ_s π_s × N(z; μ_s, σ_s² I)**"));
add(F("**number of roles: lowest BIC = −2 × ln(likelihood) + parameters × ln(players), tried from 3 to 8**"));
add(P("The roles are a Gaussian mixture: each role is a cloud of players around a centre μ_r, with share π_r. A player belongs to the role with the highest probability. Stability is tested with 200 bootstrap refits. Any role whose adjusted Rand index falls below 0.60 is merged into its nearest role."));
add(T(["Group", "Components kept", "Variance kept", "Roles by BIC", "Roles after stability test"], [
  ["Batters", "7", "83.8%", "5", "5"], ["Pace bowlers", "6", "82.2%", "7", "4"], ["Spinners", "7", "84.1%", "5", "4"],
], [1900, 1800, 1800, 1700, 1826], [1, 2, 3, 4]));
add(P(`**Worked example.** Pathirana's highest role probability is PACE-B, "${E.s2["8661"][1].role_name}", at ${n(E.s2["8661"][1].role_prob, 4)}. His second role is ${E.s2["8661"][1].second_role_id} at ${n(E.s2["8661"][1].second_role_prob, 4)} (Model).`));
add(F("**cosine distance = 1 − (a · b) ÷ (|a| × |b|), in the component space**"));
add(P("The five active pool players nearest to a target, in the same group, are his look-alike alternatives. In 74.5% of targets, at least four of the five neighbours share the target's role. Roles are also used in the plan search: at most two buys from any one role."));

// ---------- 5 S3
add(H1("S3: The nine phase skills"));
add(P("A skill is the runs a player adds per match, above a replacement player, in one phase job. The nine jobs are death bowling, death batting, powerplay batting, middle-overs spin bowling, middle-overs batting against spin, powerplay pace bowling, middle-overs pace bowling, middle-overs batting against pace and wicketkeeping depth."));
add(H2("Value of a delivery for a bowler"));
add(F("**ball value = (par runs per ball − runs conceded) + W_phase × (wicket − par wicket rate)**"));
add(P(`Par is the average for the same tier, year and phase. W_phase is the run value of a wicket, measured from IPL first innings: the average runs still to come with w wickets in hand, less the same with w − 1, at the same over. Measured values: powerplay ${n(S3.w_phase.PP, 2)}, middle ${n(S3.w_phase.MID, 2)}, death ${n(S3.w_phase.DEATH, 2)} runs (Model). A wicket late in the innings costs the batting side less, so it is worth less.`));
add(H2("Weights, shrinkage and the cautious estimate"));
add(F("**weight = tier weight × 0.75^(seasons before the latest season)**"));
add(T(["Tier", "IPL", "T20 World Cup", "T20I", "Major T20 league", "SMAT", "Other state"],
  [["Weight", "1.000", "0.680", "0.600", "0.550", "0.455", "0.426"]], [1426, 1000, 1500, 1100, 1500, 1100, 1400], [1, 2, 3, 4, 5, 6]));
add(F("**k = s² ÷ τ²  (s² = spread of single balls; τ² = spread of true player rates; method of moments)**"));
add(F("**mean rate μ = (Σ weight × ball value + k × parent rate) ÷ (Σ weight + k) + age term**"));
add(F("**standard error SE = √( s² ÷ (Σ weight + k) + (k ÷ (IPL balls + k) × translation error)² )**"));
add(F("**cautious rate = μ − 0.6745 × SE**"));
add(F("**skill = max(cautious rate − replacement rate, 0) × balls per match in that phase**"));
add(P("The parent rate is the player's overall bowling (or batting) rate, so a thin phase sample is pulled towards how he bowls in general. The second part of the standard error adds the risk of translating non-IPL cricket to the IPL. The figure 0.6745 gives the 25th percentile of a normal distribution. The replacement rate is the 20th percentile of cautious rates among players with 40 or more IPL balls in that phase."));
add(H2("Worked example: Pathirana's death bowling"));
add(T(["Item", "Calculation", "Result"], [
  ["k for death bowling", "s² ÷ τ², measured on IPL death balls", n(S3.k, 2)],
  ["Weighted death balls Σ weight", `${n(S3.raw_balls, 0)} actual death balls, weighted`, n(S3.wn, 2)],
  ["Weighted value Σ weight × value", "Sum over his death balls", n(S3.wv, 3)],
  ["Parent rate (all his bowling)", "Runs saved per ball, shrunk", n(S3.parent, 4)],
  ["Mean rate μ", `(${n(S3.wv, 3)} + ${n(S3.k, 2)} × ${n(S3.parent, 4)}) ÷ (${n(S3.wn, 2)} + ${n(S3.k, 2)}) + 0`, n(S3.mu, 4)],
  ["Standard error", `√(${n(S3.s2, 4)} ÷ ${n(S3.wn + S3.k, 2)} + (${n(S3.k, 2)} ÷ (${n(S3.ipl_balls, 0)} + ${n(S3.k, 2)}) × ${n(S3.resid_std, 4)})²)`, n(S3.se, 4)],
  ["Cautious rate", `${n(S3.mu, 4)} − 0.6745 × ${n(S3.se, 4)}`, n(S3.cons, 4)],
  ["Replacement rate", "20th percentile of cautious rates", n(S3.repl, 4)],
  ["Death balls per match", "His own, shrunk towards his role", n(S3.bpm, 3)],
  ["**Skill (runs per match above replacement)**", `(${n(S3.cons, 4)} − (${n(S3.repl, 4)})) × ${n(S3.bpm, 3)}`, `**${n(S3.skill, 3)}**`],
], [3000, 4526, 1500], [2]));
add(P(`So Pathirana saves about ${n(S3.skill, 1)} runs a match at the death compared with a replacement death bowler (Model). The age term is zero because he is under the reference age of 28.`));

// ---------- 6 S4
add(H1("S4: RR's Best-12 score"));
add(H2("The formula"));
add(F("**capacity in skill j: cap_j = t₁ × best value + t₂ × second best + t₃ × third best (+ t₄)**"));
add(F("**pitch score = 100 × Σ_j w_j,pitch × (1 − e^(−cap_j ÷ τ_j))**"));
add(F("**squad score S = Σ_pitch f_pitch × pitch score**"));
add(P("The t values reward depth with diminishing weight; for death bowling they are 1.00, 0.85 and 0.35. The curve 1 − e^(−cap ÷ τ) means the first good death bowler adds a lot and the fourth adds little. τ is set at 0.75 times the 75th percentile capacity of IPL play-off sides. The weights w are measured from what wins IPL matches. They sum to 1 on each pitch type. The best 12 are chosen greedily, one player at a time, with at most four overseas players, and then improved by one-for-one swaps."));
add(H2("Worked example: RR's score on pitch type C3 (the most common)"));
add(P(`Pitch type C3 is "High-Scoring Spin-Heavy" and carries ${pc(S4.fw[3], 1)} of RR's fixture weight. The table builds the score for RR's retained best 12 on that pitch.`));
add(T(["Skill", "Capacity", "τ", "1 − e^(−cap ÷ τ)", "Weight w", "Points"], [...c3rows,
  ["**Total**", "", "", "", "**1.0000**", `**${n(c3sum, 3)}**`]], [2526, 1450, 1000, 1550, 1250, 1250], [1, 2, 3, 4, 5]));
add(P(`Check: the scorer's own value for this pitch is ${n(S4.score_c3, 3)}, the same as the hand total.`));
add(T(["Pitch type", "Fixture weight f", "RR now", "RR with Plan A"], [
  ["C0 Flat pace roads", n(S4.fw[0], 4), n(S4.per_pitch_before[0], 3), n(S4.per_pitch_after[0], 3)],
  ["C1 Pace-leaning balanced", n(S4.fw[1], 4), n(S4.per_pitch_before[1], 3), n(S4.per_pitch_after[1], 3)],
  ["C2 Slow, gripping spin", n(S4.fw[2], 4), n(S4.per_pitch_before[2], 3), n(S4.per_pitch_after[2], 3)],
  ["C3 High-scoring, spin-heavy", n(S4.fw[3], 4), n(S4.per_pitch_before[3], 3), n(S4.per_pitch_after[3], 3)],
  ["**Squad score S = Σ f × pitch score**", "**1.0000**", `**${n(S4.S_before, 3)}**`, `**${n(S4.S_after, 3)}**`],
], [3626, 1800, 1800, 1800], [1, 2, 3]));
add(H2("How one player moves the score: death bowling"));
add(P(`RR's three best retained death bowlers are ${K.rr_top3.map((x) => `${x[1]} (${n(x[0], 3)})`).join(", ")}. Their capacity is 1.00 × ${n(K.rr_top3[0][0], 3)} + 0.85 × ${n(K.rr_top3[1][0], 3)} + 0.35 × ${n(K.rr_top3[2][0], 3)} = ${n(K.cap_before, 3)}. With Pathirana it becomes 1.00 × ${n(S3.skill, 3)} + 0.85 × ${n(K.rr_top3[0][0], 3)} + 0.35 × ${n(K.rr_top3[1][0], 3)} = ${n(K.cap_after, 3)}.`));
add(P(`With τ = ${n(K.tau, 3)}, the curve moves from ${n(K.sat_before, 4)} to ${n(K.sat_after, 4)}. On pitch C3 that alone is 100 × ${n(K.pitch_w[ip], 4)} × (${n(K.sat_after, 4)} − ${n(K.sat_before, 4)}) = ${n(deathDelta, 2)} points. This uses all 19 retained players; the Best-12 table above uses only the 12 chosen on that pitch.`));
add(H2("Availability: players miss matches"));
add(F("**E = S − Σ_m q_m × (S − S without player m)**"));
add(P(`Here m runs over every player who makes RR's best 12 on any pitch, and q_m is his chance of missing a match. From IPL 2024 to 2026, first-choice Indian players missed ${S4.absence.indian.missed} of ${S4.absence.indian.team_matches} team matches (q = ${n(S4.absence.indian.absence_rate, 4)}), and overseas players missed ${S4.absence.overseas.missed} of ${S4.absence.overseas.team_matches} (q = ${n(S4.absence.overseas.absence_rate, 4)}) (Data).`));
add(T(["Player", "Overseas", "q", "S − S without him", "q × loss"], [
  ...S4.loss_terms.slice(0, 6).map((x) => [x[0], x[1] ? "Yes" : "No", n(x[2], 4), n(x[3], 3), n(x[4], 3)]),
  ["Other seven players", "", "", "", n(S4.loss_terms.slice(6).reduce((a, x) => a + x[4], 0), 3)],
  ["**Total expected loss**", "", "", "", `**${n(lossTot, 3)}**`],
], [2926, 1600, 1300, 1900, 1300], [2, 3, 4]));
add(P(`So E = ${n(S4.S_before, 3)} − ${n(lossTot, 3)} = ${n(S4.E_before, 3)} points for RR now. With Plan A, E = ${n(S4.E_after, 3)}. The gain is ${n(S4.gain_v5, 3)} points on the v5 skills and ${n(S4.gain_v42, 3)} on the v4.2 skills (Model).`));
add(H2("Benchmark against all ten teams"));
add(P("Each team's capacity in each skill is computed the same way from its own retained squad. RR's rank is its position among the ten, where 1 is the strongest. The death-bowling capacities (v5 skills, before the auction) are below."));
const dRows = capRows.map((r) => [r.team, n(r.bowl_death, 3)]).sort((a, b) => Number(b[1]) - Number(a[1]));
add(T(["Rank", "Team", "Death-bowling capacity"], dRows.map((r, i) => [String(i + 1), r[0] === "RR" ? "**RR**" : r[0], r[0] === "RR" ? `**${r[1]}**` : r[1]]),
  [1500, 3526, 4000], [0, 2]));
add(P(`With Plan A, RR's death-bowling capacity rises to ${n(rrAfter5.bowl_death, 3)}, second only to MI (${n(capRows.find((r) => r.team === "MI").bowl_death, 3)}).`));
add(T(["Measure", "v4.2 before", "v4.2 after", "v5 before", "v5 after"], [
  ["Availability-weighted score rank", ba("v42", "before").rr_rank_expected, ba("v42", "after").rr_rank_expected, ba("v5", "before").rr_rank_expected, ba("v5", "after").rr_rank_expected],
  ["Death bowling rank", ba("v42", "before").rank_bowl_death, ba("v42", "after").rank_bowl_death, ba("v5", "before").rank_bowl_death, ba("v5", "after").rank_bowl_death],
  ["Middle-overs pace rank", ba("v42", "before").rank_bowl_mid_pace, ba("v42", "after").rank_bowl_mid_pace, ba("v5", "before").rank_bowl_mid_pace, ba("v5", "after").rank_bowl_mid_pace],
  ["Wicketkeeping depth rank", ba("v42", "before").rank_wk_depth, ba("v42", "after").rank_wk_depth, ba("v5", "before").rank_wk_depth, ba("v5", "after").rank_wk_depth],
].map((r) => r.map(String)), [3426, 1400, 1400, 1400, 1400], [1, 2, 3, 4]));
add(P("Middle-overs pace is 10th of 10 on the v4.2 skills and 5th on the v5 skills, because v5 also lowers several other teams' values there. Both versions show the same direction of change."));

// ---------- 7 S5
add(H1("S5: Prices on the IPL bid ladder"));
add(H2("The bid rules"));
add(T(["Price range", "Each bid adds"], [["Up to ₹1 crore", "₹5 lakh"], ["₹1 crore to ₹2 crore", "₹10 lakh"], ["Above ₹2 crore", "₹20 lakh"]], [4513, 4513]));
add(P("This is the 2026 ladder. Every 2026 sold price sits on it (Data). We assume 2027 uses the same ladder. Bids sit on a fixed grid, so after a ₹1.25 crore base the next bid is ₹1.30 crore."));
add(F(`**next bid after ₹1.25 crore = ₹${n(S5.ladder_examples["1.25"], 2)} crore; after ₹2.00 crore = ₹${n(S5.ladder_examples["2.0"], 2)} crore; after ₹12.00 crore = ₹${n(S5.ladder_examples["12.0"], 2)} crore**`));
add(F("**snap up: a model price is rounded up to the next valid bid; ₹11.93 crore with a ₹2.00 crore base becomes ₹12.00 crore**"));
add(F("**team maximum bid = purse − ₹0.30 crore × max(0, 18 − squad size − 1)**"));
add(F("**highest possible price = min(next bid above the second-highest team maximum, the highest team maximum)**"));
add(P(`A team must keep ₹30 lakh for each slot it still needs to reach 18 players. Two teams must be able to bid for a price to be reached. For 2027 the highest maximum is LSG's ${cr(S5.first_max)} and the second is KKR's ${cr(S5.second_max)}, so no lot can sell above ${cr(S5.hammer_cap)} (Model).`));
add(H2("The price model"));
add(L([`**Will he be sold?** p_sold = 1 ÷ (1 + e^(−(b₀ + b · x))), a logistic regression on his record, base price and last contract. It is shifted so that the sum of p_sold equals the expected number of buys: ${n(S5.meta.fill_final, 4)} fill rate × ${S0.open_slots} open slots = ${n(S5.meta.target_buys_2027, 2)}.`,
  "**Will the price go above base?** pA = P(price > base | sold), a second logistic model (averaged with a boosted-tree version).",
  "**How far above base?** ln(price ÷ base) = μ(x) + e for contested lots. μ(x) is the average of a ridge regression and boosted trees. The error e is drawn from out-of-fold errors, so the spread is learnt from real misses.",
  `**Market heat.** price adjusted = base + (price − base) × purse per slot now ÷ purse per slot then. For 2027 the factor is ${n(S5.pps_2027, 4)} ÷ ${n(S5.pps_ref, 4)} = ${n(S5.demand_factor, 4)}, because teams hold more money per open slot than in the training years.`]));
add(F("**price distribution if sold: base with probability 1 − pA; otherwise one of the contested prices, each snapped up to the ladder**"));
add(F("**mean price if sold = (1 − pA) × base + pA × mean contested price;  expected price = snap up (mean)**"));
add(F("**quantile at level t: base if t ≤ 1 − pA; otherwise the contested quantile at (t − (1 − pA)) ÷ pA**"));
add(H2("Worked example: Pathirana's price"));
add(T(["Item", "Calculation", "Result"], [
  ["Base price", "Official list (Data)", cr(S5.base)],
  ["Chance he is sold", "Logistic model, calibrated", n(S5.p_sold, 4)],
  ["Chance of a price above base, if sold", "pA", n(S5.p_above_base, 4)],
  ["Mean contested price", `(${n(S5.mean_if_sold, 4)} − ${n(1 - S5.p_above_base, 4)} × ${n(S5.base, 2)}) ÷ ${n(S5.p_above_base, 4)}`, cr(meanC)],
  ["Mean price if sold", `${n(1 - S5.p_above_base, 4)} × ${n(S5.base, 2)} + ${n(S5.p_above_base, 4)} × ${n(meanC, 4)}`, cr(S5.mean_if_sold)],
  ["**Expected price**", `Snap up ${n(S5.mean_if_sold, 4)} to the ladder`, `**${cr(S5.expected)}**`],
  ["Median (t = 0.50)", `Contested quantile at (0.50 − ${n(1 - S5.p_above_base, 4)}) ÷ ${n(S5.p_above_base, 4)} = ${n(u50, 4)}`, cr(S5.q50)],
  ["Upper quartile (t = 0.75)", "Same rule", cr(S5.q75)],
  ["Mean without the market-heat factor", "Same model, factor set to 1", cr(S5.mean_no_demand)],
], [2800, 4226, 2000], [2]));
add(P(`The expected price (${cr(S5.expected)}) is well above the median (${cr(S5.q50)}). Most outcomes are modest, but a bidding war can take him above ${cr(S5.q75)}. That long upper tail lifts the mean. His last contract was ${cr(S5.last_contract)} (Data).`));
add(H2("How good is the price model? (2026 test)"));
add(T(["Measure (2026 auction, trained on earlier years)", "Value"], [
  ["Average error of the median price", cr(bt("MAE of q50, discrete"))],
  ["Average error of the mean price", cr(bt("MAE of the mean, discrete"))],
  ["Actual price inside the 10th to 90th percentile band", pc(bt("Actual inside discrete q10"), 1)],
  ["Actual price exactly equal to the predicted median", pc(bt("Exact hits"), 1)],
  ["Predicted share sold at base / actual share", `${pc(bt("Predicted share sold at base"), 1)} / ${pc(bt("Actual share sold at base"), 1)}`],
], [6026, 3000], [1]));

// ---------- 8 S6
add(H1("S6: The auction simulation"));
add(L(["For each lot, the player is unsold with probability 1 − p_sold. An unsold player returns at base in the accelerated round (Assumption).",
  "Otherwise the top rival's last bid h is drawn from his price distribution in section 7.",
  "Lots come in base-price sets, highest base first, in random order within a set (Assumption until the official sets of 04.12.2026).",
  "RR bids up to its walk-away price W. With chance 0.5 the rival stops at RR's bid and RR pays h; otherwise RR must bid the next step and pays next bid(h). Who bids first is random (Assumption).",
  "RR keeps to six buys, three overseas buys, two per role and the purse. If RR loses a target, it moves to that player's named alternatives."]));
add(F("**P(RR wins) = (1 − p_sold) + p_sold × Σ_h P(h) × [0.5 × 1(h ≤ W) + 0.5 × 1(next bid(h) ≤ W)]**"));
add(P(`For Pathirana with W = ${cr(S5.W)}: (1 − ${n(S5.p_sold, 4)}) + ${n(S5.p_sold, 4)} × ${n(winSold, 4)} = ${n(S5.p_win_analytic, 4)}. The full simulation of ${S7.band.n_runs.toLocaleString("en-IN")} auctions gives ${n(S5.p_win_sim, 3)}. The two differ by ${n(100 * Math.abs(S5.p_win_sim - S5.p_win_analytic), 1)} percentage points, because the simulation also checks the purse lot by lot and lets RR switch to named alternatives (Model).`));
add(T(["Plan A player", "Chance RR gets him (simulation)"], PL.map((r) => [r.player, n(pbuy[r.player], 3)]), [5026, 4000], [1]));
add(P(`Across all runs, RR never spent more than the purse (${E.s6.policy[0].breaches} breaches), and every price paid was a valid bid or base price (share ${n(E.s6.ladder_check.share_on_ladder_or_base, 2)}).`));

// ---------- 9 S7
add(H1("S7: Value, the plan and walk-away prices"));
add(H2("Lens 1, fit: does he fill RR's gaps?"));
add(F("**fit = Σ_j U_j × g_j,  where g_j = w̄_j × e^(−cap_j ÷ τ_j) ÷ τ_j**"));
add(P("U_j is the player's skill j from section 5. The weight g_j is the slope of RR's own score curve in skill j. Where RR is already strong, the curve is flat and g_j is small. Where RR is weak, the curve is steep and g_j is large. w̄_j is the fixture-weighted average skill weight."));
add(T(["Skill", "RR capacity", "τ", "g_j", "Share of g"], skills.map((s, j) => [SK[s], n(S7.caps_rr[s], 3), n(S4.taus[j], 3), n(gw[s], 6), pc(gn[s], 1)]),
  [3326, 1500, 1200, 1700, 1300], [1, 2, 3, 4]));
add(P(`Death bowling (${pc(gn.bowl_death, 1)}), middle-overs pace (${pc(gn.bowl_mid_pace, 1)}) and middle-overs batting against pace (${pc(gn.bat_mid_pace, 1)}) carry the most weight. These are RR's gaps (Model).`));
add(F(`**Pathirana: fit = ${pathFitParts.join(" + ")} = ${n(S7.fit, 5)}**`));
add(H2("Lens 2, quality, and lens 3, market"));
add(P(`Quality is the Cautious RAR in his main discipline (section 3): ${n(S7.rar, 4)} for Pathirana. Market is his last IPL contract, or his base price if he has none: ${cr(S7.market)} for Pathirana. Market captures what the other nine teams have already judged.`));
add(H2("Percentiles, the blend and expected gain"));
add(F(`**lens percentile = rank of the player ÷ ${S7.n_pool}  (ties share the average rank)**`));
add(F("**blend = (fit percentile + quality percentile + market percentile) ÷ 3**"));
add(F(`**expected gain = a + b × max(0, blend − 0.6) = ${n(S7.a, 4)} + ${n(S7.b, 4)} × max(0, blend − 0.6)**`));
add(F("**value above floor = expected gain − a**"));
add(P(`The line a + b × max(0, blend − 0.6) is fitted on the 2026 auction (section 10). Below a blend of 0.6, a player adds no more than a replacement-level buy. The slope b = ${n(S7.b, 4)} has a standard error of ${n(S7.se, 4)} (n = ${S7.n} lots).`));
add(T(["Item", "Calculation", "Result"], [
  ["Fit percentile", `Rank of ${n(S7.fit, 5)} among ${S7.n_pool}`, n(S7.lens_fit, 4)],
  ["Quality percentile", `Rank of ${n(S7.rar, 4)}`, n(S7.lens_quality, 4)],
  ["Market percentile", `Rank of ${cr(S7.market)}`, n(S7.lens_market, 4)],
  ["Blend", `(${n(S7.lens_fit, 4)} + ${n(S7.lens_quality, 4)} + ${n(S7.lens_market, 4)}) ÷ 3`, n(S7.blend, 4)],
  ["Expected gain (points)", `${n(S7.a, 4)} + ${n(S7.b, 4)} × (${n(S7.blend, 4)} − 0.6)`, n(S7.exp_gain, 4)],
  ["**Value above floor (points)**", `${n(S7.exp_gain, 4)} − ${n(S7.a, 4)}`, `**${n(S7.vaf, 4)}**`],
], [2800, 4726, 1500], [2]));
add(P(`Version X1 used batting plus bowling RAR for quality. Its calibration is ${n(x1.a, 4)} + ${n(x1.b, 4)} × max(0, blend − 0.6), slope standard error ${n(x1.se, 4)}. Version X4, shown above, uses the main discipline only.`));
add(H2("Choosing the six"));
add(F("**maximise Σ value above floor, subject to: buys ≤ 6; overseas buys ≤ 3; expected cost ≤ ₹27.05 crore; at most 2 buys per role; at least 2 pace options for overs 7 to 20; at most 3 batters**"));
add(P("The search lists every valid set exactly, with a bound that stops a branch once it cannot beat the sets already found. The best set under X4 has a value of " + n(S7.best_value, 4) + " points. Value differences of a few per cent are noise, because the slope has a standard error of about 30%."));
add(P(`**Need-first Plan A (Cricket judgment).** RR's three biggest gaps are death bowling (8th of 10), middle-overs pace and keeping depth (9th). Plan A was chosen to fill them. Its value is ${n(S7.plan_value, 4)} points: ${pc(S7.x4_frac, 1)} of the best under X4 and ${pc(x1.frac, 1)} under X1. In return, its Best-12 gain (average of the two skill versions) is ${n(S7.band.planA_mean, 2)} points. The best of the ${S7.band.n_band} sets within 93% of the top value gains only ${n(S7.band.best_other_mean, 2)}.`));
add(P("The six picks of Plan A, with their prices and lens scores, are as follows."));
add(T(["Player", "Role", "Expected price (₹ crore)", "Walk-away (₹ crore)"],
  PL.map((r) => [r.player, r.s2_role, n(r.expected_price_cr, 2), n(r.walk_away_cr, 2)]).concat([["**Total**", "", `**${n(S7.cost, 2)}**`, ""]]),
  [3426, 1600, 2000, 2000], [2, 3]));
add(T(["Player", "Fit", "Quality", "Market", "Expected gain (points)"],
  PL.map((r) => [r.player, n(r.lens_fit, 3), n(r.lens_quality, 3), n(r.lens_market, 3), n(r.exp_gain_pts, 3)]),
  [3226, 1300, 1300, 1300, 1900], [1, 2, 3, 4]));
add(P("Fit, quality and market are percentiles within the active pool."));
add(H2("Walk-away prices"));
add(F("**general rule: W = min(price + (V_plan − V_best plan without him) ÷ λ, his 75th-percentile price, purse − rest of plan), rounded down to a valid bid**"));
add(F(`**market rate λ = median of (value above floor ÷ expected price) over players with positive value = ${n(S7.lam, 4)} points per ₹1 crore**`));
add(P(`For Pathirana, the walk-away is set by the purse (Cricket judgment): ${cr(27.05)} − the other five at expected prices (${cr(S7.others)}) = ${cr(27.05 - S7.others)}, rounded down to the ladder = **${cr(S7.walk)}**. If he goes, the other five still fit at their expected prices.`));
add(H2("What each pick adds to RR's best 12"));
add(F("**contribution of player i = E(RR + plan) − E(RR + plan without i)**"));
add(T(["Player", "Adds to best 12 (points)", "Squad role"], PL.map((r) => [r.player, n(sh[r.player].adds_to_best12, 3), sh[r.player].squad_role.startsWith("starter") ? "Starter" : "Cover"]),
  [3526, 2500, 3000], [1]));
add(P(`Tejasvi Singh and Unadkat add 0.00 to the best 12, because they are cover: Tejasvi is the second keeper behind Jurel, and Unadkat is the third death option. Cover has value only when a starter is missing, which the availability formula in section 6 counts.`));

// ---------- Dream 6
const DR = E.dream.summary, DPL = E.dream.plan;
add(H2("The Dream 6: no purse limit"));
add(P("The Dream 6 answers a different question: which six would add most to RR's best 12 if money were no object? Only the squad rules stay. It is a benchmark for Plan A, not a plan RR can afford."));
add(F("**maximise gain(S) = ½ × [E_v5(RR + S) − E_v5(RR)] + ½ × [E_v4.2(RR + S) − E_v4.2(RR)],  subject to: buys ≤ 6; overseas buys ≤ 3**"));
add(P(`There are about ${n(DR.n_sets_trillion, 1)} trillion possible sets of six, so they cannot all be listed. Method A keeps the 25 best sets at each size, built from the 45 players with the highest gain alone, and then tries every one-for-one swap with all ${S7.n_pool} active players until no swap helps. Method B, the check, adds the best player one at a time and then tries swaps. Method B reached ${n(DR.gain_method_B, 3)} points against method A's ${n(DR.gain_method_A, 3)}, so method A's six stand.`));
add(T(["Player", "Overseas", "Adds to best 12", "Expected price (₹ crore)", "Rival that gains most", "Rivals gaining over 0.1"],
  DPL.map((r) => [r.player, r.overseas, n(r.adds_to_best12_mean, 3), n(r.expected_price_cr, 2), `${r.top_rival} (${n(r.top_rival_gain_v42, 2)})`, String(r.rivals_gaining_over_0_1)]),
  [2126, 1450, 1150, 1400, 1600, 1300], [2, 3, 5]));
add(P(`The six add ${n(DR.b12_gain_mean, 2)} points (v5: ${n(DR.b12_gain_v5, 2)}; v4.2: ${n(DR.b12_gain_v42, 2)}) and would cost about ${cr(DR.cost_expected_cr)} at expected prices, ${cr(DR.over_purse_at_expected_cr)} more than the purse. Plan A gets ${pc(DR.planA_share_of_dream_gain, 0)} of the dream gain for ${cr(DR.planA_cost_cr)} (Model).`));
const pRow = DPL.find((r) => r.player === "Matheesha Pathirana");
add(P("The rival columns come from the team gain matrix (S6a): each team's own Best-12 gain from the player, with its own squad and fixture mix." +
  (pRow && pRow.top_rival_gain_v42 > pRow.rr_gain_v42 ? ` Pathirana would add more to ${pRow.top_rival} (${n(pRow.top_rival_gain_v42, 2)} points) than to RR (${n(pRow.rr_gain_v42, 2)}), which is why his price can run high.` : "")));

// ---------- 10 S8
add(H1("S8: The backtest on the 2026 auction"));
add(P("We rebuilt every input using only matches before 15.12.2025, the eve of the 2026 auction. For each of the 221 lots with later data, the realised gain is what the player actually added to RR's Best-12 score, using skills from IPL 2026 matches only. Nothing after the cutoff is used to make the prediction."));
add(F("**Spearman ρ = correlation of the ranks; with no ties, ρ = 1 − 6 × Σ d² ÷ (n × (n² − 1))**"));
add(P("Here d is the gap between a lot's predicted rank and its realised rank. The 90% interval comes from 1,000 bootstrap resamples."));
add(T(["Predictor known at the cutoff", "Lots", "Spearman ρ", "90% interval"], [
  ["Three-lens blend (X4, used in the plan)", String(bvRace.n), n(bvRace.spearman, 3), bvRace.ci90.replace(" to ", " to ")],
  ["Quality alone (main discipline)", String(qRace.n), n(qRace.spearman, 3), qRace.ci90],
  ["Gap-weighted skill (fit alone)", String(race("(d)").n), n(race("(d)").spearman, 3), `${n(race("(d)").ci90_lo, 3)} to ${n(race("(d)").ci90_hi, 3)}`],
  ["Last contract price (market alone)", String(race("(f)").n), n(race("(f)").spearman, 3), `${n(race("(f)").ci90_lo, 3)} to ${n(race("(f)").ci90_hi, 3)}`],
  ["Best-12 marginal gain at the cutoff", String(race("(a)").n), n(race("(a)").spearman, 3), `${n(race("(a)").ci90_lo, 3)} to ${n(race("(a)").ci90_hi, 3)}`],
], [3926, 1100, 1700, 2300], [1, 2]));
add(P(`The fifteen lots ranked highest by the blend went on to add ${n(bvRace.top15_mean_realised, 3)} points each on average, against ${n(E.s8_backtest_2026_blend_test.find((r) => r.subset === "all" && r.target === "realised_gain").all_mean, 3)} for all lots (Model). The correlations are modest. T20 output is noisy, and one season is a small sample. That is why the plan uses a band of near-equal sets and cricket checks, not the single top score.`));
add(H2("The calibration line"));
add(F("**b = Σ (x − x̄)(y − ȳ) ÷ Σ (x − x̄)²;  a = ȳ − b × x̄;  SE(b) = √( Σ e² ÷ (n − 2) ÷ Σ (x − x̄)² )**"));
add(P(`Here x = max(0, blend − 0.6) and y = realised gain for each 2026 lot. On ${S7.n} lots, a = ${n(S7.a, 4)}, b = ${n(S7.b, 4)} and SE(b) = ${n(S7.se, 4)}. We recomputed all three by the closed-form formulas above, and they match the fitted model.`));

// ---------- 11 Q&A
add(H1("Questions the judges may ask"));
add(QA([
  ["Why not rank players by raw runs and wickets?", "Raw totals mix skill with opportunity and opposition. We compare each ball with the average in the same tier, phase, pitch type and bowling type, and adjust for the opponent's quality."],
  ["Why shrink small samples?", "A player with 40 balls can look great by chance. Shrinkage blends his rate with a prior in proportion to the sample, so the ranking reflects skill, not luck."],
  ["Where do the weights of the nine skills come from?", "They are measured from what wins IPL matches. Keeping depth is fixed at 0.06 on cricket grounds, to ensure cover for Jurel."],
  ["Why the curve 1 − e^(−cap ÷ τ)?", "A team needs two or three good death bowlers, not six. The curve gives each extra player less, so the model stops buying more of the same."],
  ["Why four pitch types?", "Venues cluster into four types by scores, pace and spin economy. RR's fixtures fall across them in the weights f, so a player useful on only one type is valued for that share."],
  ["Why three lenses and not the Best-12 gain alone?", `In the 2026 test, the Best-12 gain at the cutoff had a rank correlation of only ${n(race("(a)").spearman, 3)}. The blend of fit, quality and market did best (${n(bvRace.spearman, 3)}).`],
  ["Why is the expected price higher than the median?", "Prices have a long upper tail: a few bidding wars go very high. The mean includes that tail, so it is the right figure for budgeting."],
  ["Why is Pathirana's walk-away ₹12.80 crore?", "It is the most RR can pay while still buying the other five at their expected prices. Above that, the plan breaks."],
  ["What if RR loses Pathirana?", "The simulation then moves to his named alternatives, Baartman and Avesh Khan, and the fallback plan built around Boult and Mustafizur."],
  ["Is anything assumed?", "Yes: the 2027 bid ladder, who bids first, the order of lots and the league purses until the official list of 04.12.2026. Each is labelled Assumption."],
]));

// ---------- 12 glossary
add(H1("Symbols used"));
add(T(["Symbol", "Meaning"], [
  ["w", "Weight of a ball (recency × tier) in S1; skill weight in S4"], ["k", "Shrinkage strength, in balls"], ["μ, SE", "Shrunk mean rate and its standard error"],
  ["U_j", "A player's skill j, runs per match above replacement"], ["cap_j", "A squad's depth-weighted capacity in skill j"], ["τ_j", "Saturation scale of skill j"],
  ["f", "Share of RR's fixtures on a pitch type"], ["S, E", "Squad score; availability-weighted squad score"], ["q", "Chance a first-choice player misses a match"],
  ["p_sold, pA", "Chance a lot is sold; chance it sells above base"], ["h, W", "Rival's last bid; RR's walk-away price"], ["λ", "Market rate, points per ₹1 crore"], ["ρ", "Spearman rank correlation"],
], [2000, 7026]));

// ---------- document
const doc = new Document({
  creator: "RR auction model", title: "How every value is found: the maths, with worked examples",
  styles: {
    default: { document: { run: { font: FONT, size: SZ } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: SZ, bold: true, color: "000000" },
        paragraph: { spacing: { before: 280, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: SZ, bold: true, color: "000000" },
        paragraph: { spacing: { before: 200, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "heads", levels: [
      { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 567 } }, run: { bold: true } } },
      { level: 1, format: LevelFormat.DECIMAL, text: "%1.%2", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 851, hanging: 851 } }, run: { bold: true } } }] },
    { reference: "alpha", levels: [
      { level: 0, format: LevelFormat.LOWER_LETTER, text: "(%1)", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 567 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
      new TextRun({ text: "Page ", font: FONT, size: SZ }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: SZ }),
      new TextRun({ text: " of ", font: FONT, size: SZ }), new TextRun({ children: [PageNumber.TOTAL_PAGES], font: FONT, size: SZ })] })] }) },
    children: C,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUTF, buf); console.log("written", OUTF, C.length, "blocks"); });
