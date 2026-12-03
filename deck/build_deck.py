"""Deck (.pptx and PDF) for one run of squad mode, in the Round 2 design.

    python deck/build_deck.py runs/<run folder>

Every word that carries a figure is filled from the files of the run; nothing is worked out here except sums used to check a slide.
Player photos: put <player name>.jpg or .png in deck/photos/ (or in input/photos/ of the run) and they fill the frames."""
from __future__ import annotations

import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "lib") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib"))
import office_com  # noqa: E402

NAVY, PINK, BLUE, GREY, LIGHT, TINT, TEXT, MUTED, TAG, BAR, PALE_BLUE, FRAME, WHITE, SOFT = (
    "0A1F44", "E5157A", "1E439B", "8D97AB", "F4F6FA", "FCE8F1", "1B2540", "6D737C", "8A919C", "C9D0DC", "E6ECF7", "EEF1F5", "FFFFFF", "C9D3E6")
HEAD, BODY = "Georgia", "Calibri"
W, H, L, RIGHT = 960, 540, 43, 917
NUM = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"]
CODES = re.compile(r"\b(PACE|BAT|SPIN)-[A-E]\b|\bX[1-4]\b|FINAL\d|\bv4\.2\b|\bv42\b|\bv5\b|\blens_\w+|\bS\d(\.\d+)?\b|\bnan\b|\bNone\b|_cr\b")
SHORT = {"bat_pp": "Powerplay batting", "bat_mid_pace": "Middle overs, batting v pace", "bat_mid_spin": "Middle overs, batting v spin", "bat_death": "Death-overs batting",
         "bowl_pp_pace": "Powerplay pace bowling", "bowl_mid_pace": "Middle-overs pace bowling", "bowl_mid_spin": "Middle-overs spin bowling", "bowl_death": "Death-overs bowling",
         "wk_depth": "Wicket-keeping depth"}
ORDER = list(SHORT)
LONG = {**SHORT, "bat_mid_pace": "Middle-overs batting against pace", "bat_mid_spin": "Middle-overs batting against spin"}


def nth(n):
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def word(n):
    return NUM[n] if 0 <= n < len(NUM) else str(n)


def money(x):
    x = float(x)
    return f"₹{x:.2f} crore" if x >= 1 else f"₹{round(x * 100):d} lakh"


def indian(n):
    s = str(int(n))
    if len(s) <= 3:
        return s
    h, t = s[:-3], s[-3:]
    return ",".join([h[max(0, i - 2):i] for i in range(len(h), 0, -2)][::-1]) + "," + t


def join(xs):
    xs = list(map(str, xs))
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1] if xs else ""


def role(r):
    return str(r).split(" (")[0]


# ---------------------------------------------------------------- text that always fits its box
@lru_cache(maxsize=None)
def _font(name, size, bold):
    f = {("Georgia", 0): "georgia.ttf", ("Georgia", 1): "georgiab.ttf", ("Calibri", 0): "calibri.ttf", ("Calibri", 1): "calibrib.ttf"}[(name, int(bold))]
    for p in (Path("C:/Windows/Fonts") / f, Path("/usr/share/fonts/truetype") / f):
        if p.exists():
            return ImageFont.truetype(str(p), int(size * 10))
    return None


def width(text, name, size, bold=False):
    f = _font(name, size, bold)
    return f.getlength(text) / 10 if f else len(text) * size * 0.5


def lines(text, name, size, bold, w):
    n = 0
    for para in str(text).split("\n"):
        cur, n = "", n + 1
        for wd in para.split(" "):
            t = (cur + " " + wd).strip()
            if width(t, name, size, bold) > w and cur:
                n, cur = n + 1, wd
            else:
                cur = t
    return n


def fit(text, name, size, bold, w, h, low=8.0):
    while size > low and lines(text, name, size, bold, w * 0.985) * size * 1.2 > h + 0.5:
        size -= 0.5
    return size


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = Pt(W), Pt(H)
        self.n = 0
        self.small = []  # places where text had to shrink to the smallest size

    def new(self, dark=False):
        s = self.s = self.p.slides.add_slide(self.p.slide_layouts[6])
        self.n += 1
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = RGBColor.from_string(NAVY if dark else WHITE)
        return s

    def text(self, x, y, w, h, t, size=14, color=TEXT, bold=False, font=BODY, align="l", anchor="t", space=0, shrink=True, low=8.0):
        """t is a string, or a list of (text, {bold, color, size, font}) runs."""
        runs = [(t, {})] if isinstance(t, str) else t
        whole = "".join(str(r[0]) for r in runs)
        if shrink and not space:
            k = fit(whole, font, size, bold or any(r[1].get("bold") for r in runs[:1]), w, h, low)
            if k <= low and lines(whole, font, k, bold, w * 0.985) * k * 1.2 > h + 2:
                self.small.append((self.n, whole[:60]))
            scale = k / size
        else:
            scale = 1
        b = self.s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
        tf = b.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        par = tf.paragraphs[0]
        par.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        for s, o in runs:
            r = par.add_run()
            r.text = str(s)
            f = r.font
            f.name, f.size, f.bold = o.get("font", font), Pt(round(o.get("size", size) * scale, 1)), o.get("bold", bold)
            f.color.rgb = RGBColor.from_string(o.get("color", color))
            if space or o.get("space"):
                r._r.get_or_add_rPr().set("spc", str(int((space or o["space"]) * 100)))
        return b

    def box(self, x, y, w, h, fill=LIGHT, line=None, width_=1.0):
        r = self.s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
        r.shadow.inherit = False
        if fill:
            r.fill.solid()
            r.fill.fore_color.rgb = RGBColor.from_string(fill)
        else:
            r.fill.background()
        if line:
            r.line.color.rgb, r.line.width = RGBColor.from_string(line), Pt(width_)
        else:
            r.line.fill.background()
        return r

    def rule(self, x, y, w, color="E3E6EC"):
        self.box(x, y, w, 0.8, color)

    def arrow(self, x1, y1, x2, y2, color=NAVY):
        c = self.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x1), Pt(y1), Pt(x2), Pt(y2))
        c.line.color.rgb, c.line.width = RGBColor.from_string(color), Pt(1.5)
        c.line._get_or_add_ln().append(c.line._get_or_add_ln().makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))

    def chip(self, x, y, label, fill, size=16, font=9, color=WHITE):
        self.box(x, y, size, size, fill)
        self.text(x, y, size, size, str(label), font, color, True, align="c", anchor="m", shrink=False)

    def caps(self, x, y, t, color=NAVY, size=9.5, w=300):
        self.text(x, y, w, 14, t.upper(), size, color, True, space=1.6)

    def tag(self, x, y, t, w=160, align="r"):
        self.text(x, y, w, 12, t.upper(), 8, TAG, True, align=align, space=1.6)

    def head(self, crumb, title, source=None):
        self.new()
        self.caps(L, 34, crumb.replace(" - ", "  ·  "), PINK, 10, 860)
        k = 26 if lines(title, HEAD, 26, False, 866) <= 2 else 22
        self.text(L, 50, 874, 66, title, k, NAVY, font=HEAD)
        if source:
            self.text(L, 492, 840, 24, "Source: " + source, 9, TAG)
        self.text(880, 508, 37, 12, str(self.n), 9, TAG, align="r", shrink=False)

    def section(self, num, title, sub):
        self.new(dark=True)
        self.text(72, 140, 300, 40, num, 28, PINK, font=HEAD)
        self.text(72, 180, 760, 100, title, 38, WHITE, font=HEAD)
        self.text(72, 312, 720, 60, sub, 17, SOFT)
        self.text(880, 508, 37, 12, str(self.n), 9, TAG, align="r", shrink=False)

    def callout(self, x, y, w, h, lead, t, size=14):
        self.box(x, y, w, h, TINT)
        self.text(x + 13, y, w - 26, h, [(lead + " ", {"bold": True, "color": PINK}), (t, {})], size, anchor="m")

    def bars(self, x, y, w, h, cats, vals, hi, fmt="0.00", gap=45, size=12, horizontal=True, colors=None):
        cd = CategoryChartData()
        order = list(range(len(cats)))[::-1] if horizontal else list(range(len(cats)))
        cd.categories = [cats[i] for i in order]
        cd.add_series("Value", [vals[i] for i in order])
        g = self.s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED, Pt(x), Pt(y), Pt(w), Pt(h), cd)
        c = g.chart
        c.has_legend = c.has_title = False
        c.font.name, c.font.size = BODY, Pt(size)
        c.font.color.rgb = RGBColor.from_string(TEXT)
        c.value_axis.visible = c.value_axis.has_major_gridlines = False
        c.value_axis.minimum_scale = 0
        c.value_axis.maximum_scale = max(vals) * 1.12 if max(vals) > 0 else 1
        c.category_axis.format.line.color.rgb = RGBColor.from_string("D5DAE3")
        c.category_axis.has_major_gridlines = False
        c.category_axis.major_tick_mark = XL_TICK_MARK.NONE
        pl = c.plots[0]
        pl.gap_width, pl.vary_by_categories, pl.has_data_labels = gap, False, True
        dl = pl.data_labels
        dl.number_format, dl.number_format_is_linked, dl.position = fmt, False, XL_LABEL_POSITION.OUTSIDE_END
        dl.font.size, dl.font.name = Pt(size), BODY
        ser = pl.series[0]
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = RGBColor.from_string(BAR)
        for k, i in enumerate(order):
            if i in hi:
                pt = ser.points[k]
                pt.format.fill.solid()
                pt.format.fill.fore_color.rgb = RGBColor.from_string(PINK)
        return c


# ---------------------------------------------------------------- the run's files
class Files:
    def __init__(self, run):
        self.run = Path(run)
        J = lambda f: json.load(open(self.run / f, encoding="utf8"))  # noqa: E731
        C = lambda f: pd.read_csv(self.run / f)  # noqa: E731
        self.facts, self.squad, self.teams, self.dep, self.heat = J("2_diagnosis/out/facts.json"), C("2_diagnosis/out/squad_ratings.csv"), C("2_diagnosis/out/team_scores.csv"), C("2_diagnosis/out/departments.csv"), C("2_diagnosis/out/department_heatmap.csv")
        self.values, self.slide = J("3_values/out/values.json"), J("4_plans/out/slide_facts.json")
        self.ranks, self.pool = C("4_plans/out/department_ranks.csv"), C("4_plans/out/pool_players.csv").set_index("pid")
        self.plan, self.sum = {}, {}
        for k in "ABCD":
            if (self.run / f"4_plans/out/plan_{k}.json").exists():
                self.plan[k], self.sum[k] = C(f"4_plans/out/plan_{k}.csv"), J(f"4_plans/out/plan_{k}.json")
        f = self.run / "5_auction/out/chance_of_winning.csv"
        self.sim = pd.read_csv(f) if f.exists() else None
        self.simsum = pd.read_csv(self.run / "5_auction/out/summary.csv").set_index("plan") if f.exists() else None
        self.simchk = J("5_auction/out/checks.json") if f.exists() else None
        self.val = C("6_report/out/validation.csv")
        self.name = "Rajasthan Royals" if self.facts["label"] == "RR" else self.facts["label"]
        self.N = self.facts["teams_ranked"]
        self.need = self.sum["A"].get("engine") == "teams_bid_by_need"  # figures come from simulated auctions in which each team bids by its own need and purse
        self.official = bool(self.values["pool"].get("official"))  # the run used the official auction list
        self.fits = self.need and "ceiling_cr" in self.plan["A"].columns  # the walk-away prices fit the purse together, and saved money moves on
        self.claim = self.need and bool(self.simchk and self.simchk.get("coherent"))  # said on a slide only if the plan search and the simulator agree in every test

    def gain(self, k):
        return self.sum[k]["expected_gain_v5"] if self.need and k != "D" else self.sum[k]["gain_v5"]

    def spend(self, k):
        return self.sum[k]["expected_spend_cr"] if self.need and k != "D" else self.sum[k]["cost_cr"]

    def score(self, k):
        return self.sum[k]["expected_score_after"] if self.need and k != "D" else self.sum[k]["score_after"]

    def pay(self, r):
        """What we are likely to pay: the mean price in the auctions we win, or the expected price where there are no such auctions."""
        v = getattr(r, "price_paid_mean_cr", None)
        return float(v) if self.need and v is not None and not pd.isna(v) else float(r.expected_price_cr)

    def alts(self, r):
        out = []
        for k in ("alt_1", "alt_2"):
            a, w = getattr(r, k), getattr(r, k + "_walk_away_cr", None)
            if isinstance(a, str) and a:
                out.append(f"{a} (up to {money(w)})" if self.need and w is not None and not pd.isna(w) else f"{a} ({money(getattr(r, k + '_price_cr'))})")
        return out

    def chance(self, k, pid, formula):
        """Share of simulated auctions in which we buy him; the formula where the run has no simulation."""
        if self.sim is not None:
            x = self.sim[(self.sim.plan == k) & (self.sim.pid == pid) & (self.sim.kind == "Target")]
            if len(x):
                return float(x.chance_simulated.iloc[0])
        return float(formula)

    def photo(self, player):
        key = re.sub(r"[^a-z]", "", player.lower())
        for d in (self.run / "input/photos", HERE / "photos"):
            if d.exists():
                for f in d.iterdir():
                    if f.suffix.lower() in (".jpg", ".jpeg", ".png") and re.sub(r"[^a-z]", "", f.stem.lower()) == key:
                        return f
        return None


def rank_color(r, N):
    return BLUE if r <= 3 else PINK if r >= math.ceil(0.7 * N) else GREY


# ---------------------------------------------------------------- slides
def build(run, log=print, pdf=True):
    F, D = Files(run), Deck()
    f, N, nm = F.facts, F.N, F.name
    A, SA = F.plan["A"], F.sum["A"]
    n = len(A)
    squads = "squads"
    simtxt = f"{indian(F.simchk['runs_per_plan'])} simulated auctions" if F.simchk else "the chance formula"
    src_rank = f"squad-building search and squad audit, on current department ratings; rank of {N} against the IPL 2027 squads as they stand today."
    need, bids = F.need, "each team bids by its own need and purse" if F.claim else "nine rivals bid with their own purses and slots"
    if need:
        src_rank = f"plan search and {simtxt}, on current department ratings; ranks of {N} count what the rivals buy ({indian(SA['rank_counted_on_auctions'])} auctions)."

    # title
    D.new(dark=True)
    D.text(72, 212, 800, 60, f"{word(n)} to close the gap{'s' if n != 1 else ''}", 46, WHITE, font=HEAD)
    D.text(72, 290, 800, 34, f"{nm} at the IPL 2027 auction", 20, SOFT, font=HEAD)

    # 01 diagnosis
    low = F.dep.head(3)
    D.section("01", f"Where {nm} stand{'s' if nm != 'Rajasthan Royals' else ''} today", f"{nth(f['rank']['v5'])} of {N} on squad strength. Weakest in {join([r.name_l for r in low.assign(name_l=low.name.str.lower()).itertuples()])}.")
    D.head("01 - Squad diagnosis", f"{f['held']} players held and {money(f['purse_cr'])} for up to {word(f['open_slots']).lower()} buy{'s' if f['open_slots'] != 1 else ''}",
           "the squad, purse and slots as given. Groups use the playing roles found from the data.")
    q = F.squad
    code = q.role_code.fillna("").astype(str)
    groups = [("Top order", q[code.isin(["BAT-A", "BAT-B"])]), ("Middle order", q[code.isin(["BAT-C", "BAT-D", "BAT-E"])]), ("Pace bowlers", q[code.str.startswith("PACE")]),
              ("Spin bowlers", q[code.str.startswith("SPIN")]), ("No settled role", q[code == ""])]
    groups = [g for g in groups if len(g[1])]
    cw = 580 / len(groups)
    rh = min(30, 290 / max(len(g[1]) for g in groups))
    for i, (t, g) in enumerate(groups):
        x = L + i * cw
        D.caps(x, 143, t, w=cw - 8)
        D.rule(x, 160, cw - 14)
        for k, r in enumerate(g.itertuples()):
            y = 168 + k * rh
            if r.overseas:
                D.box(x, y + rh / 2 - 4, 8, 8, PINK)
            D.text(x + 14, y, cw - 22, rh, [(r.player, {}), ("  keeper" if r.keeper else "", {"color": MUTED, "size": 9.5})], 13, anchor="m")
    D.box(L, 468, 8, 8, PINK)
    D.text(L + 14, 464, 200, 14, "Overseas player", 10.5, MUTED)
    D.text(660, 143, 257, 46, money(f["purse_cr"]), 34, PINK, font=HEAD)
    D.text(660, 190, 257, 18, "left to spend", 13, MUTED)
    D.text(660, 250, 257, 40, f"{word(f['open_slots'])} place{'s' if f['open_slots'] != 1 else ''}", 30, NAVY, font=HEAD)
    ot = f"to fill, at most {word(f['overseas_slots']).lower()} of them overseas" + (f"; at least {word(f['minimum_buys']).lower()} compulsory" if f["minimum_buys"] else "")
    D.text(660, 290, 257, 34, ot, 13, MUTED)
    for k in range(f["open_slots"]):
        D.box(660 + (k % 8) * 31, 332 + (k // 8) * 31, 23, 23, None, PINK if k < f["overseas_slots"] else NAVY, 1.3)
    D.text(660, 398, 257, 16, "Pink outline: can be overseas", 10.5, MUTED)
    D.tag(660, 420, "Data", align="l")

    t5 = F.teams[F.teams.ratings == "Current ratings"].sort_values("expected", ascending=False)
    D.head("01 - Squad diagnosis", f"The squad strength score is {f['score']['v5']:.2f} out of 100, {nth(f['rank']['v5'])} of {N} {squads}",
           f"squad audit of the IPL 2027 squads as retained, on current department ratings, with the allowance for missed matches. {f['fixture_note']}.")
    D.bars(L, 130, 560, 345, t5.team.tolist(), [round(float(x), 2) for x in t5.expected], [i for i, g in enumerate(t5.given) if g])
    D.caps(630, 144, "What the score measures")
    m = F.slide["method"]
    for k, (t, tg) in enumerate([("How well a team's best 12 cover the nine jobs in a match, from 0 to 100.", "Model"), ("Each job counts by how much it decides IPL matches.", "Model"),
                                 (f"It allows for missed matches: Indian players missed {m['absence_indian']:.0%} and overseas players {m['absence_overseas']:.0%} of IPL matches in 2024 to 2026.", "Data")]):
        D.text(630, 174 + k * 84, 287, 54, t, 14)
        D.tag(630, 228 + k * 84, tg, align="l")
    if f["moved"]:
        D.text(630, 430, 287, 40, "Players of this squad who sit on a real IPL 2027 squad are taken off that squad here (Assumption).", 11, MUTED)

    now = F.ranks[F.ranks.ratings == "Current ratings"].set_index("code")
    old = F.ranks[F.ranks.ratings == "Checkpoint ratings"].set_index("code")
    bad = [c for c in ORDER if now.Now[c] >= math.ceil(0.7 * N)]
    top = [c for c in ORDER if now.Now[c] <= 3]
    if bad:
        ttl = f"{word(len(bad))} of nine departments rank{'s' if len(bad) == 1 else ''} {nth(math.ceil(0.7 * N))} or lower" + (f"; {word(len(top)).lower()} rank{'s' if len(top) == 1 else ''} in the top three" if top else "; none ranks in the top three")
    else:
        ttl = f"No department ranks {nth(math.ceil(0.7 * N))} or lower; {word(len(top)).lower()} of nine rank in the top three"
    D.head("01 - Squad diagnosis", ttl, f"department ratings from ball-by-ball data; {N} squads as retained. Powerplay: overs 1 to 6; middle: 7 to 15; death: 16 to 20.")
    for k, (t, c) in enumerate([("Top three", BLUE), (f"4th to {nth(math.ceil(0.7 * N) - 1)}", GREY), (f"{nth(math.ceil(0.7 * N))} to {nth(N)}", PINK)]):
        D.box(L + k * 97, 130, 11, 11, c)
        D.text(L + 16 + k * 97, 127, 80, 16, t, 11)
    D.box(L + 292, 130, 11, 11, WHITE, NAVY, 1)
    D.text(L + 308, 127, 180, 16, "Earlier ratings, where they differ", 11)
    D.tag(530, 130, "Model")
    step = min(28.8, 290 / N)
    for r in range(1, N + 1):
        D.text(307 + (r - 1) * step, 155, step, 12, str(r), 10, MUTED, align="c", shrink=False)
    D.text(L, 155, 120, 12, "1 = best", 10, MUTED)
    y = 172
    for t, cs in (("Batting", ORDER[:4]), ("Bowling", ORDER[4:8]), ("Keeping", ORDER[8:])):
        D.caps(L, y + 2, t)
        y += 17
        for c in cs:
            r, o = int(now.Now[c]), int(old.Now[c])
            D.text(L, y, 255, 22, SHORT[c], 14, anchor="m")
            for k in range(1, N + 1):
                D.box(307 + (k - 1) * step + step / 2 - 9, y + 2, 18, 18, PALE_BLUE if k <= 3 else TINT if k >= math.ceil(0.7 * N) else "F0F1F4")
            if o != r:
                D.box(307 + (o - 1) * step + step / 2 - 9, y + 2, 18, 18, WHITE, NAVY, 1)
            D.chip(307 + (r - 1) * step + step / 2 - 9, y + 2, r, rank_color(r, N), 18, 10)
            D.text(612, y, 90, 22, [(nth(r), {"bold": True, "color": rank_color(r, N)}), (f" of {N}", {"color": MUTED})], 14, anchor="m")
            y += 25.5
    must = [x["label"] for x in F.values["need_rule"]]
    D.box(727, 178, 190, 150, TINT)
    D.text(740, 178, 164, 150, [("What this means: ", {"bold": True, "color": PINK}), ("the plan must cover " + join([x[0].lower() + x[1:] for x in must]) + "." if must else "no single department forces a buy, so the plan can chase the largest gain.", {})], 15, anchor="m")
    diff = [LONG[c] for c in ORDER if abs(int(now.Now[c]) - int(old.Now[c])) >= 3]
    if diff:
        D.text(727, 345, 190, 74, f"The two rating sets disagree by three places or more on {join([x[0].lower() + x[1:] for x in diff])}. Both are shown.", 12, MUTED)
    D.tag(727, 430, "Assumption", align="l")

    D.head("01 - Squad diagnosis", "Each gap costs something on the field" if int(F.dep.rank_v5.head(2).min()) > N / 2 else "Where the squad is thinnest", "department ratings: runs a match above a replacement player, added over the best few players in each job; keeper record from match data.")
    cards = []
    for r in F.dep.head(3).itertuples():
        col = q.sort_values(F.dep.loc[r.Index, "name"], ascending=False)
        b = col.iloc[0]
        title = F.dep.loc[r.Index, "name"]
        cards.append((title, nth(r.rank_v5), f"of {N}. The squad's rating is {r.rating:.2f} against {r.league_average:.2f} for the average team and {r.league_best:.2f} for the best. The best man now is {b.player} ({b[title]:.2f}).", "Model"))
    kp = f["keepers"]
    cards.append(("Keepers and overseas places", str(len(kp)), f"keeper{'s' if len(kp) != 1 else ''} held" + (f" ({join(kp)})" if kp else "") + f". The best 12 uses {min(f['overseas_in_best12'])}"
                  + (f" to {max(f['overseas_in_best12'])}" if min(f["overseas_in_best12"]) != max(f["overseas_in_best12"]) else "") + " overseas players of the four allowed.", "Data - Model"))
    for k, (t, big, d, tg) in enumerate(cards):
        x, y = L + (k % 2) * 444, 140 + (k // 2) * 176
        D.box(x, y, 430, 158)
        D.text(x + 18, y + 14, 300, 26, t, 18, NAVY, font=HEAD)
        D.tag(x + 258, y + 20, tg.replace(" - ", "  ·  "))
        D.text(x + 18, y + 58, 110, 60, big, 34, PINK, font=HEAD)
        D.text(x + 140, y + 58, 274, 88, d, 14)

    # 02 method
    D.section("02", "How we got from ball-by-ball data to the plan", "Every ball is valued, every player is rated in nine jobs, and every plan is priced, simulated and checked against a second method.")
    D.head("02 - Method", f"Nine steps turn {indian(m['deliveries'])} deliveries from {indian(m['matches_with_ball_data'])} matches into {word(n).lower()} name{'s' if n != 1 else ''}",
           f"competition data pack, {m['first_match'][8:10]}.{m['first_match'][5:7]}.{m['first_match'][:4]} to {m['last_match'][8:10]}.{m['last_match'][5:7]}.{m['last_match'][:4]}; {'official auction list of 3 December 2026; purses on iplt20.com on 04.12.2026' if F.official else 'auction lists and purses held on 02.12.2026'}.")
    steps = [("Auction pool", f"{m['pool_screened']} players screened, {m['pool_available']} active, eligible and available to this squad"), ("Player statistics", "60+ measures per player, each ball judged against the same situation"),
             ("Playing roles", f"{m['roles']} roles found in the data, with look-alike back-ups"), ("Department ratings", "Runs a match above a replacement player, in nine jobs"), ("Squad audit", "This squad against the IPL 2027 squads, job by job"),
             ("Price model", "Expected price on the IPL bid ladder"), ("Squad-building search", f"Proposes the best buys for the {f['open_slots']} open slots and the squad rules" if need else f"The best buys inside the purse, the {f['open_slots']} open slots and the squad rules"),
             ("Auction simulation", (f"{indian(F.simchk['runs_per_plan'])} auctions: {bids}. Steps 7 and 8 repeat until the plan settles" if need else f"{simtxt[0].upper() + simtxt[1:]} against nine rival bidders") if F.simchk else "Run the full version for simulated auctions"),
             ("Test on the 2026 auction", "Same recipe, with data from before that auction only"), (f"{word(n)} name{'s' if n != 1 else ''}", "Plan A, with walk-away prices and back-ups")]
    for k, (t, d) in enumerate(steps):
        x, y = L + (k % 5) * 176, 134 + (k // 5) * 164
        last = k == 9
        D.box(x, y, 168, 146, TINT if last else LIGHT)
        if not last:
            D.chip(x + 14, y + 14, k + 1, NAVY, 22, 11)
        D.text(x + 14, y + 46, 142, 34, t, 14, PINK if last else NAVY, True)
        D.text(x + 14, y + 82, 142, 58, d, 11.5, MUTED)
    D.text(L, 466, 600, 16, "Counts are Data. Ratings, prices and plans are Model.", 11, MUTED)

    star = A.iloc[0]
    sp = F.pool.loc[star.pid]
    D.head("02 - Method - How a player is valued", "Each player is judged three ways: does he fit, is he good, and what do other teams think he is worth",
           "three-lens values for the active pool; the line from average to expected gain is fitted on the 2026 auction.")
    for k, (t, s1, d) in enumerate([("Fit", "Does he fill our gaps?", "Runs he adds in each job, weighted more where this squad is weak."), ("Quality", "Is he good?", "Runs above a replacement player per match, in his main discipline, with a caution deduction for small samples."),
                                    ("Market", "What do teams think?", "His last IPL contract, or his base price if he has none.")]):
        x = L + k * 297
        D.box(x, 134, 280, 162)
        D.text(x + 20, 148, 240, 30, t, 22, NAVY, font=HEAD)
        D.text(x + 20, 184, 240, 18, s1, 13.5, PINK, True)
        D.text(x + 20, 208, 240, 76, d, 14)
    D.caps(L, 318, f"Worked example: {star.player}", w=600)
    D.tag(757, 320, "Model")
    D.rule(L, 336, 874)
    for k, (v, t, c) in enumerate([(sp.fit, "Fit percentile", NAVY), (sp.quality, "Quality percentile", NAVY), (sp.market, "Market percentile", NAVY), (sp.value, "Average of the three", PINK), (f"{sp.expected_gain_points:.2f} points", "Expected gain in squad strength", PINK)]):
        D.text(L + k * 178, 350, 172, 44, v if isinstance(v, str) else f"{v:.2f}", 28, c, font=HEAD)
        D.text(L + k * 178, 396, 172, 18, t, 12, MUTED)
    D.text(L, 450, 874, 18, f"Percentiles rank each player among the {m['pool_available']} available players; 1.00 is the best.", 12, MUTED)

    e = F.slide["score_example"]
    D.head("02 - Method - How the squad strength score works", f"The score rewards the first good man in a weak job most: {e['player']} lifts cover in {e['department'][0].lower() + e['department'][1:]} from {e['cover_now']:.0%} to {e['cover_with_him']:.0%}",
           f"department ratings and the squad score for the best 12 on the most common pitch type for this squad ({e['pitch'].lower()}).")
    for k, (t, hs, tot, c) in enumerate([("Now", e["now"], e["total_now"], NAVY), (f"With {e['player']}", e["with_him"], e["total_with_him"], PINK)]):
        x = L + k * 300
        D.caps(x, 138, t, c, w=270)
        D.text(x + 150, 154, 120, 14, "Runs a match", 10, MUTED, align="r")
        for i, h in enumerate(hs):
            y = 174 + i * 32
            D.text(x, y, 205, 28, [(h["player"], {"bold": h["player"] == e["player"]}), (f"   counts {h['counts']:.2f}", {"size": 10, "color": MUTED})], 14, anchor="m")
            D.text(x + 190, y, 80, 28, f"{h['rating']:.3f}", 15, NAVY, font=HEAD, align="r", anchor="m")
            D.rule(x, y + 30, 270)
        y = 180 + len(hs) * 32
        D.text(x, y, 180, 28, "Weighted total", 14, NAVY, True, anchor="m")
        D.text(x + 170, y, 100, 28, f"{tot:.2f}", 20, c, font=HEAD, align="r", anchor="m")
    D.caps(650, 138, "Cover in this job", w=260)
    for k, (t, v, c) in enumerate([("Now", e["cover_now"], NAVY), (f"With {e['player']}", e["cover_with_him"], PINK)]):
        y = 168 + k * 62
        D.text(650, y, 200, 18, t, 12, MUTED)
        D.text(827, y - 4, 90, 22, f"{v:.0%}", 17, c, font=HEAD, align="r")
        D.box(650, y + 22, 267, 18, "ECEFF4")
        D.box(650, y + 22, max(2, 267 * v), 18, c)
    D.text(650, 302, 267, 36, f"+{e['points']:.2f} points", 24, PINK, font=HEAD)
    D.text(650, 338, 267, 18, "on this pitch type, from this one change", 12, MUTED)
    D.callout(L, 396, 874, 62, "In short:", "the score adds up how well the squad's best players cover each of the nine jobs, with less credit for each extra player in the same job.")

    pe = F.slide["price_example"]
    D.head("02 - Method - Prices and the auction simulation", f"Prices follow the IPL bid ladder, and {simtxt} {'give' if F.simchk else 'gives'} our chance of winning each player", f"price model and price ranges for 2027; auction simulation with walk-away prices; league purses as held on {'04.12.2026' if F.official else '02.12.2026'}.")
    big = [(money(star.q50_cr), "median price", NAVY), (money(star.expected_price_cr), "expected price", NAVY), (money(star.walk_away_cr), "our walk-away", PINK), (f"{F.chance('A', star.pid, star.chance_of_winning):.0%}", "chance we win him", PINK)]
    if need:
        big = [(money(star.expected_price_cr), "average if he is sold", NAVY), (money(F.pay(star)), "we are likely to pay", NAVY)] + big[2:]
        if F.fits:
            big[0] = (money(star.sale_price_p50_cr), "median price to beat", NAVY)
    D.caps(L, 134, f"{pe['player']}: chance of each price, if he is sold", w=500)
    D.bars(L - 6, 150, 530, 200, [b["band"] for b in pe["bands"]], [round(b["share"], 4) for b in pe["bands"]], [], "0%", 40, 10.5, horizontal=False)
    for k, (v, t, c) in enumerate(big):
        D.text(L + k * 132, 372, 128, 32, v, 19, c, font=HEAD)
        D.text(L + k * 132, 404, 128, 16, t, 11.5, MUTED)
    D.tag(L, 440, "Model", align="l")
    D.caps(575, 134, "How rival demand is built in")
    room = ("Nine named rivals bid with their own purses and slots. What one of them buys comes off his purse.", "Model") if f["room"] == "rivals" else ("The top rival's last bid is a market price with no named owner.", "Assumption")
    last = ("Limit: a rival's last bid is drawn from the market price range. It does not follow from that rival's own need.", "Assumption")
    if need:
        w = F.simchk["setting"]["w"]
        room = (f"Nine named rivals bid with their own squads, purses and slots. After each sale the buyer's squad, purse and needs are worked out again.", "Model")
        last = (f"A rival's bid is {w:.0%} its own need and {1 - w:.0%} the market price. The share was set on the 2024 auction and tested on 2026.", "Model")
        if F.fits:
            sh = F.simchk["calibration_test_2026"]["share_of_money_spent"]
            last = (f"Teams with money left bid up the players still to come. In the 2026 test the simulated teams spent {sh['2026']['simulated']:.0%} of their purses; the real ones spent {sh['2026']['real']:.0%}.", "Model")
    for k, (t, tg) in enumerate([(f"Prices learn from what teams actually paid, scaled up {m['price_scale_for_2027_money']:.2f} times for 2027 because teams hold more money per open slot.", "Model"),
                                 (f"Each team's highest bid is limited by its purse and open slots, so no player can sell above {money(m['hammer_cap_cr'])}.", "Model"), room, last]):
        y = 160 + k * 78
        D.chip(575, y, k + 1, GREY if k == 3 and not need else NAVY, 24, 11)
        D.text(611, y - 2, 306, 52, t, 13.5)
        D.tag(611, y + 50, tg, align="l")
    if need:
        flow_slide(D, F, simtxt, bids)

    te = m["test"]
    D.head("02 - Method - Test on the 2026 auction", "Tested on the 2026 auction with only earlier data, our three-lens blend ranked players best, but the edge is modest", "leak-free test on the 2026 auction; gains measured on IPL 2026 matches. The test was run for Rajasthan Royals' squad in Round 2.")
    D.caps(L, 134, "Rank correlation with what players added in IPL 2026", w=500)
    D.bars(L, 152, 530, 270, [x["measure"] for x in te], [x["rank_correlation"] for x in te], [0], "0.000", 45, 12)
    iv = m["test_interval"]
    D.text(L, 430, 530, 34, f"0 = no better than chance. 90% range for the blend: {iv}, on {m['test_lots']} players. Market alone uses the {te[2]['n']} with a past contract.", 11.5, MUTED)
    D.text(620, 150, 297, 50, f"{te[0]['rank_correlation']:.3f}", 40, PINK, font=HEAD)
    D.text(620, 204, 297, 36, "rank correlation of the blend we use with what each player went on to add", 13, MUTED)
    D.tag(620, 244, "Model", align="l")
    D.callout(620, 280, 297, 110, "What this means:", "the blend points the right way, but not by much. We treat close calls as ties and add cricket checks.")

    # 03 options
    SD = F.sum["D"]
    inside = SD["cost_cr"] <= f["purse_cr"] + 1e-9
    D.section("03", "What money could buy, and what the purse can afford", f"The purse of {money(f['purse_cr'])} covers even the best buys with no purse limit ({money(SD['cost_cr'])})." if inside else f"The best buys with no purse limit would cost {money(SD['cost_cr'])} at expected prices. Plan A gets {F.gain('A') / SD['gain_v5']:.0%} of that gain on average and spends {money(F.spend('A'))}." if need
              else f"The best buys with no purse limit would cost {money(SD['cost_cr'])}. Plan A gets {SA['gain'] / SD['gain']:.0%} of that gain for {money(SA['cost_cr'])}.")
    T = F.plan["D"]
    over = SD["cost_cr"] - f["purse_cr"]
    D.head("03 - Dream (no purse limit)", f"With no purse limit, the best {word(len(T)).lower()} buys would add {SD['gain_v5']:.2f} points and cost {money(SD['cost_cr'])}" + (f", {money(over)} over the purse" if over > 0 else ", inside the purse"),
           "search over the active pool under the squad rules only; points on current department ratings; rival gains from scoring every player for every squad.")
    cols = 3 if len(T) <= 6 else 4
    rows_ = math.ceil(len(T) / cols)
    cwid, chei = (874 - 16 * (cols - 1)) / cols, min(128, (280 - 10 * (rows_ - 1)) / rows_)
    inA = set(A.pid)
    for k, r in enumerate(T.itertuples()):
        x, y = L + (k % cols) * (cwid + 16), 130 + (k // cols) * (chei + 10)
        both = r.pid in inA
        D.box(x, y, cwid, chei, TINT if both else LIGHT)
        z = chei / 128
        D.text(x + 14, y + 10 * z, cwid - 28, 24 * z, r.player, 17 * max(z, .78), NAVY, font=HEAD)
        D.text(x + 14, y + 36 * z, cwid - 28, 16 * z, [(role(r.role) + (", overseas" if r.overseas else ""), {}), (("  ·  also in Plan A" if cols == 3 else "  ·  in Plan A") if both else "", {"bold": True, "color": PINK})], 11 * max(z, .85), MUTED)
        D.text(x + 14, y + 62 * z, cwid * 0.46, 32 * z, [(f"+{r.adds_v5:.2f}", {"font": HEAD, "color": PINK}), (" points", {"size": 10, "color": MUTED})], 20 * max(z, .75), font=HEAD)
        D.text(x + cwid * 0.47, y + 62 * z, cwid * 0.48, 32 * z, money(r.expected_price_cr), 17 * max(z, .75), NAVY, font=HEAD)
        D.text(x + 14, y + 100 * z, cwid - 28, 16 * z, (f"Most wanted by {r.top_rival}  ·  {r.rivals_wanting_him} rivals gain" if isinstance(r.top_rival, str) and r.top_rival else "No rival gains much from him"), 10.5 * max(z, .85), MUTED)
    mx = max(SD["cost_cr"], F.spend("A"), f["purse_cr"])
    D.text(L, 426, 112, 30, "Dream at expected prices; Plan A on average" if need else "Cost at expected prices", 10 if need else 11, MUTED, anchor="m")
    for k, (t, v, c) in enumerate((("Plan A", F.spend("A"), NAVY), ("Dream", SD["cost_cr"], BAR))):
        D.box(160, 426 + k * 17, 560 * v / mx, 14, c)
        D.text(742, 426 + k * 17, 175, 14, f"{t}: {money(v)}", 11, NAVY, True, anchor="m")
    px = 160 + 560 * f["purse_cr"] / mx
    D.box(px, 421, 1.6, 42, PINK)
    D.text(px - 70, 464, 140, 14, f"Purse {money(f['purse_cr'])}", 10.5, PINK, align="c")

    for k, crumb, lead in (("A", "Plan A (recommended)", "Plan A, need-first"), ("B", "Plan B (value-first)", "Plan B, value-first"), ("C", "Plan C (holds on both quality measures)", "Plan C, good value on both quality measures")):
        if k not in F.plan:
            continue
        P, S = F.plan[k], F.sum[k]
        move = f"lift the squad from {nth(S['rank_before'])} to {nth(S['rank_after'])}" if S["rank_after"] != S["rank_before"] else f"keep the squad {nth(S['rank_after'])}"
        big = [(money(S["cost_cr"]), f"expected spend; {money(S['purse_left_cr'])} spare"), (f"+{S['gain_v5']:.2f}", f"points: {S['score_before']:.2f} to {S['score_after']:.2f}"),
               (f"{nth(S['rank_before'])} to {nth(S['rank_after'])}", f"overall rank of {N}, against today's squads")]
        ttl = f"{lead}: {word(len(P)).lower()} buys for {money(S['cost_cr'])} {move} on squad strength"
        if need:
            big = [(money(F.spend(k)), f"average spend of {money(f['purse_cr'])}"), (f"+{F.gain(k):.2f}", f"points on average: {S['score_before']:.2f} to {F.score(k):.2f}"), (f"{S['first_after_auction']:.0%}", f"chance to rank 1st of {N} after the auction")]
            ttl = f"{lead}: {word(len(P)).lower()} target{'s' if len(P) != 1 else ''}, {F.gain(k):.2f} points gained and {money(F.spend(k))} spent on average over {simtxt}"
        D.head(f"03 - Feasible options - {crumb}", ttl, src_rank)
        for j, (v, t) in enumerate(big):
            D.text(L + j * 180, 130, 176, 40, v, 27, NAVY if j == 0 else PINK, font=HEAD)
            D.text(L + j * 180, 172, 172, 16, t, 11.5, MUTED)
        D.tag(L, 198, "Model" if k != "A" else "Model  ·  Assumption", align="l")
        xs = [(L, 160, "Player", "l"), (206, 170, "Role", "l"), (374, 72, "Likely price" if need else "Expected", "r"), (450, 72, "Walk-away", "r"), (526, 46, "Chance", "r")]
        for x, w_, t, al in xs:
            D.text(x, 220, w_, 14, t, 10.5, MUTED, align=al)
        D.rule(L, 238, 530)
        h = min(31, 210 / len(P))
        sz = 13 if h >= 24 else 11.5
        for i, r in enumerate(P.itertuples()):
            y = 241 + i * h
            D.text(L, y, 162, h, r.player + ("  ·  OS" if r.overseas else ""), sz, NAVY, True, anchor="m")
            D.text(206, y, 168, h, role(r.role), sz - 1, MUTED, anchor="m")
            hi = need or r.walk_away_cr > r.expected_price_cr
            D.text(374, y, 72, h, money(F.pay(r)), sz, anchor="m", align="r")
            D.text(450, y, 72, h, money(r.walk_away_cr), sz, PINK if hi else TEXT, hi, anchor="m", align="r")
            D.text(526, y, 46, h, f"{F.chance(k, r.pid, r.chance_of_winning):.0%}", sz, anchor="m", align="r")
            D.rule(L, y + h - 1, 530)
        D.text(L, 462, 540, 26, ("Likely price: the average when we win him; his usual price is higher. " if F.fits else "Likely price: what we pay on average when we win him. " if need else "") + (f"Chance: share of {simtxt} in which we buy him." if F.simchk else "Chance: from the price model, at his walk-away price.") + (f" The walk-away prices add up to {money(P.walk_away_cr.sum())}, inside the purse. Money saved on one player moves to the next. OS: overseas." if F.fits else " OS: overseas." if need else " OS: overseas. Pink walk-away: above the expected price."), 10.5, MUTED)
        col = {"A": "Plan A (need-first)", "B": "Plan B (value-first)", "C": "Plan C (holds on both quality measures)"}[k]
        D.caps(640, 134, f"Rank of {N}", w=150)
        D.text(820, 150, 40, 14, "Now", 10, MUTED, align="c")
        D.text(870, 150, 40, 14, "After", 10, MUTED, align="c")
        for i, c in enumerate(ORDER):
            a, b = int(now.Now[c]), int(now[col][c])
            y = 168 + i * 31
            D.text(640, y, 180, 24, SHORT[c], 13, TEXT, b < a, anchor="m")
            D.chip(831, y + 3, a, rank_color(a, N), 18, 10)
            D.chip(881, y + 3, b, rank_color(b, N), 18, 10)
            D.rule(640, y + 27, 277)
        D.text(640, 456, 277, 16, "After: if every target is won. Bold: it improves." if need else "Bold: the rank improves. Current ratings.", 10.5, MUTED)

    D.head("03 - Feasible options - Side by side", f"On average Plan A gains {F.gain('A') / SD['gain_v5']:.0%} of the dream gain and spends {money(F.spend('A'))} of {money(f['purse_cr'])}" if need
           else f"The purse covers the dream, so Plan A reaches {SA['gain'] / SD['gain']:.0%} of its gain and adds cover" if inside else f"Plan A gets {SA['gain'] / SD['gain']:.0%} of the dream gain at {SA['cost_cr'] / SD['cost_cr']:.0%} of its cost", src_rank + (" Dream: cost at expected prices. Department ranks: if every target is won." if need else ""))
    opts = [("Now", None)] + [(t, k) for t, k in (("Plan A", "A"), ("Plan B", "B"), ("Plan C", "C"), ("Dream", "D")) if k in F.plan]
    xw = 690 / len(opts)
    D.box(228 + xw, 122, xw - 8, 362, TINT)
    colname = {"A": "Plan A (need-first)", "B": "Plan B (value-first)", "C": "Plan C (holds on both quality measures)", "D": "Dream (no purse limit)"}
    for i, (t, k) in enumerate(opts):
        x = 228 + i * xw
        D.text(x, 128, xw - 8, 22, t, 16, PINK if k == "A" else NAVY, font=HEAD, align="c")
        who = f"{f['held']} held" if k is None else ", ".join(p.split()[-1] if len(p.split()[-1]) > 2 else p for p in F.sum[k]["players"])
        D.text(x + 6, 150, xw - 20, 44, who, 9, MUTED, align="c", low=6.5)
        if k:
            s = F.sum[k]
        vals = [("" if k is None else money(s["cost_cr"])), f"{f['score']['v5']:.2f}" if k is None else f"{s['score_after']:.2f}", nth(f["rank"]["v5"]) if k is None else nth(s["rank_after"])]
        if need:
            vals = ["" if k is None else money(F.spend(k)), f"{f['score']['v5']:.2f}" if k is None else f"{F.score(k):.2f}", f"{nth(f['rank']['v5'])} today" if k is None else "not played" if k == "D" else f"{s['first_after_auction']:.0%}"]
        for j, v in enumerate(vals):
            D.text(x, 200 + j * 22, xw - 8, 20, v, 12.5, PINK if k == "A" else TEXT, k == "A", align="c", anchor="m")
        for j, c in enumerate(ORDER):
            r = int(now.Now[c] if k is None else now[colname[k]][c])
            D.chip(x + xw / 2 - 13, 270 + j * 23.6, r, rank_color(r, N), 18, 10)
    for j, t in enumerate(["Average spend", "Average squad strength", "Chance to rank 1st"] if need else ["Expected cost", "Squad strength score", f"Overall rank of {N}"]):
        D.text(L, 200 + j * 22, 180, 20, t, 12.5, NAVY, True, anchor="m")
        D.rule(L, 221 + j * 22, 874)
    for j, c in enumerate(ORDER):
        D.text(L, 268 + j * 23.6, 185, 22, SHORT[c], 12.5, anchor="m")

    lift = sorted(ORDER, key=lambda c: int(now[colname["A"]][c]) - int(now.Now[c]))[0]
    D.head("03 - Feasible options - Why Plan A", "We choose Plan A: it gains the most inside the purse and covers the weakest departments", ("plan search, simulated auctions" if need else "squad-building search") + " and squad audit on current department ratings; 2026 auction test for the value score.")
    up = int(now.Now[lift]) - int(now[colname["A"]][lift])
    why = [("Closes a gap" if up > 0 else "Deepens the squad", f"{LONG[lift]} moves from {nth(now.Now[lift])} to {nth(now[colname['A']][lift])} of {N}." if up > 0 else "No department changes rank, but the best 12 gets stronger.", "Model"),
           ("Gains the most", f"+{SA['gain_v5']:.2f} points" + (", against " + join([f"+{F.sum[k]['gain_v5']:.2f} for Plan {k}" for k in "BC" if k in F.sum]) if len(F.sum) > 2 else "") + ".", "Model"),
           ("Stays inside every limit", f"{money(SA['purse_left_cr'])} spare at expected prices; {SA['overseas_buys']} overseas buy{'s' if SA['overseas_buys'] != 1 else ''} of {f['overseas_slots']} allowed; squad of {f['held'] + n}.", "Model")]
    if need:
        why[1] = ("Gains the most", f"+{F.gain('A'):.2f} points on average" + (", against " + join([f"+{F.gain(k):.2f} for Plan {k}" for k in "BC" if k in F.sum]) if len(F.sum) > 2 else "") + ".", "Model")
        why[2] = ("Stays inside every limit", f"{F.simchk['breaches']} breaches of purse, slots or overseas places by any team in {simtxt}. We spend {money(F.spend('A'))} of {money(f['purse_cr'])} on average.", "Model")
    for k, (t, d, tg) in enumerate(why):
        y = 140 + k * 92
        D.chip(L, y, k + 1, BLUE, 30, 14)
        D.text(L + 50, y - 4, 400, 28, t, 20, NAVY, font=HEAD)
        D.tag(L + 366, y + 4, tg)
        D.text(L + 50, y + 28, 480, 44, d, 14)
    D.box(612, 134, 305, 166)
    D.caps(630, 150, "What we give up")
    D.text(630, 174, 270, 96, f"We win every target in only {SA['all_targets_won']:.0%} of the auctions, so the back-ups matter. The value score alone is a weak guide ({te[0]['rank_correlation']:.3f} in the 2026 test), so we put need first." if need else f"On our three lenses, Plan A scores {SA['value_share_main']:.0%} of the best value-first plan. The value score alone is a weak guide ({te[0]['rank_correlation']:.3f} in the 2026 test), so we put need first.", 14)
    D.tag(630, 278, "Model" if need else "Assumption", align="l")
    D.callout(612, 316, 305, 110, "Watch:", f"{star.player} carries {star.adds_v5:.2f} of the {SA['gain_v5']:.2f} points" + (" we gain if every target is won." if need else ".") + (f" His walk-away price takes {star.walk_away_cr / f['purse_cr']:.0%} of the purse." if F.fits else " His walk-away price decides the plan."))

    # 04 players
    starters = A if n <= 7 else A[A.squad_role == "Starter"].head(8)
    rest = A[~A.pid.isin(starters.pid)]
    count = {}
    for k in "BCD":
        for p in F.plan.get(k, pd.DataFrame({"pid": []})).pid:
            count.setdefault(int(p), []).append("Dream" if k == "D" else f"Plan {k}")
    backs = [p for p in sorted(count, key=lambda p: (-len(count[p]), -F.pool.gain_alone[p])) if p not in inA and len(count[p]) >= 2 and F.pool.gain_alone[p] >= 0.05][:3]
    D.section("04", "The players", f"{word(len(starters))} target{'s' if len(starters) != 1 else ''} in Plan A" + (f", then {word(len(backs)).lower()} back-up{'s' if len(backs) != 1 else ''} who appear{'s' if len(backs) == 1 else ''} in at least two of the other options." if backs else "."))
    for r in starters.itertuples():
        player_slide(D, F, r, "Plan A", r.adds_v5, r.walk_away_cr, F.chance("A", r.pid, r.chance_of_winning), F.alts(r), m["pool_available"], SA)
    if len(rest):
        cover_slide(D, F, rest, m["pool_available"])
    for p in backs:
        k = next(k for k in "CBD" if k in F.plan and p in set(F.plan[k].pid))
        r = F.plan[k][F.plan[k].pid == p].iloc[0]
        player_slide(D, F, r, "Back-up (" + join(count[p]) + ")", r.adds_v5, r.walk_away_cr, F.chance(k, p, r.chance_of_winning), F.alts(r), m["pool_available"], F.sum[k], k)

    # 05 answer
    D.section("05", "The answer", f"{word(n)} target{'s' if n != 1 else ''}, about {money(F.spend('A'))} on average, and 1st of {N} after the auction in {SA['first_after_auction']:.0%} of the simulated auctions." if need else f"{word(n)} player{'s' if n != 1 else ''}, {money(SA['cost_cr'])}, and a squad that ranks {nth(SA['rank_after'])} of {N} against today's squads.")
    D.head("05 - The answer", f"Go for {'these ' + word(n).lower() if n > 1 else A.player.iloc[0]}: on average we gain {F.gain('A'):.2f} points for {money(F.spend('A'))}, and rank 1st after the auction in {SA['first_after_auction']:.0%} of cases" if need
           else f"Buy {'these ' + word(n).lower() if n > 1 else A.player.iloc[0]} for about {money(SA['cost_cr'])}, and the squad moves from {nth(SA['rank_before'])} to {nth(SA['rank_after'])} on squad strength" if SA["rank_after"] != SA["rank_before"]
           else f"Buy {'these ' + word(n).lower() if n > 1 else A.player.iloc[0]} for about {money(SA['cost_cr'])}, and squad strength rises by {SA['gain_v5']:.2f} points", src_rank)
    per = min(6, n)
    nr = math.ceil(n / per)
    bw, bh = (874 - 10 * (per - 1)) / per, 116 if nr == 1 else 82
    for k, r in enumerate(A.itertuples()):
        x, y = L + (k % per) * (bw + 10), 130 + (k // per) * (bh + 8)
        D.box(x, y, bw, bh, TINT if k == 0 else LIGHT)
        D.text(x + 12, y + 8, bw - 20, bh * .4, r.player, 15 if nr == 1 else 13, NAVY, font=HEAD)
        D.text(x + 12, y + bh * .46, bw - 20, bh * .28, role(r.role), 10.5, MUTED)
        D.text(x + 12, y + bh * .75, bw - 20, bh * .22, (f"Likely {money(F.pay(r))}\nStop at {money(r.walk_away_cr)}" if need else money(r.expected_price_cr)), 10.5 if need else 13, PINK if k == 0 else NAVY, True)
    y = 130 + nr * (bh + 8) + 12
    big = [(money(SA["cost_cr"]), "", NAVY), ("", "", PINK), ("", "", PINK)]
    if need:
        big = [(money(F.spend("A")), f"spent on average; the purse is {money(f['purse_cr'])}", NAVY), (f"{SA['score_before']:.2f} to {F.score('A'):.2f}", "squad strength score, on average", PINK),
               (f"{SA['first_after_auction']:.0%}", f"chance to rank 1st of {N} after the auction; {nth(SA['rank_before'])} today", PINK)]
    else:
        big = [(money(SA["cost_cr"]), f"expected spend; {money(SA['purse_left_cr'])} of the purse left", NAVY), (f"{SA['score_before']:.2f} to {SA['score_after']:.2f}", "squad strength score", PINK),
               (f"{nth(SA['rank_before'])} to {nth(SA['rank_after'])}", f"rank of {N} against today's squads", PINK)]
    for k, (v, t, c) in enumerate([*big, (f"{nth(now.Now[lift])} to {nth(now[colname['A']][lift])}", LONG[lift].lower() + (", the biggest gap closed" if up > 0 else ""), PINK)]):
        D.text(L + k * 222, y, 214, 40, v, 26, c, font=HEAD)
        D.text(L + k * 222, y + 42, 206, 32, t, 12, MUTED)
    D.callout(L, 420, 874, 54, "The firm claim:", f"the squad's own strength rises by {F.gain('A'):.2f} points on average, and by {SA['hot_room_gain_v5']:.2f} even if market prices are {SA['hot_room_factor']:.2f} times as high." if need else f"the squad's own strength rises by {SA['gain_v5']:.2f} points. The rank is against today's squads, and rivals will buy too.")

    D.head("05 - The answer - Auction-day plan", f"On auction day: push hardest for {star.player}, keep the money for the players still to come, and switch to the named back-up" if F.fits else f"On auction day: push hardest for {star.player}, never pass a walk-away price, and switch to the named back-up", "Plan A prices and walk-away prices; auction simulation; back-ups chosen by the squad strength they leave.")
    xs = [(76, 170, "Player", "l"), (250, 44, "Adds", "r"), (304, 90, "Walk-away", "r"), (404, 50, "Chance", "r"), (474, 300, "If we lose him", "l")]
    if F.fits:
        xs = [(76, 146, "Player", "l"), (222, 34, "Set", "r"), (262, 78, "Walk-away", "r"), (346, 92, "With savings, to", "r"), (444, 44, "Chance", "r"), (502, 276, "If we lose him", "l")]
    for x, w_, t, al in xs:
        D.text(x, 130, w_, 14, t, 10.5, MUTED, align=al)
    D.rule(L, 148, 735)
    h = min(38, 262 / n)
    sz = 13.5 if h >= 28 else 11.5
    for i, r in enumerate(A.itertuples()):
        y = 151 + i * h
        D.chip(L, y + h / 2 - min(10, h / 2 - 2), i + 1, BLUE if r.squad_role == "Starter" else GREY, min(20, h - 4), 10)
        if F.fits:
            D.text(76, y, 146, h, r.player, sz - .5, NAVY, True, anchor="m")
            D.text(222, y, 34, h, str(int(r.set_no)) if pd.notna(r.set_no) else "", sz, anchor="m", align="r")
            D.text(262, y, 78, h, money(r.walk_away_cr), sz, PINK, True, anchor="m", align="r")
            D.text(346, y, 92, h, money(r.ceiling_cr), sz - 1, MUTED, anchor="m", align="r")
            D.text(444, y, 44, h, f"{F.chance('A', r.pid, r.chance_of_winning):.0%}", sz, anchor="m", align="r")
            D.text(502, y, 276, h, "; ".join(F.alts(r)) or "No replacement in the pool", sz - 2, MUTED, anchor="m")
            D.rule(L, y + h - 1, 735)
            continue
        D.text(76, y, 172, h, r.player, sz, NAVY, True, anchor="m")
        D.text(250, y, 44, h, f"+{r.adds_v5:.2f}" if r.squad_role == "Starter" else "cover", sz, anchor="m", align="r")
        D.text(304, y, 90, h, money(r.walk_away_cr), sz, PINK, True, anchor="m", align="r")
        D.text(404, y, 50, h, f"{F.chance('A', r.pid, r.chance_of_winning):.0%}", sz, anchor="m", align="r")
        D.text(474, y, 304, h, "; ".join(F.alts(r)) or "No replacement in the pool", sz - 1.5, MUTED, anchor="m")
        D.rule(L, y + h - 1, 735)
    D.text(L, 418, 735, 16, "With savings, to: the most he is worth to us. Use it only with money already saved, and keep the walk-away prices of the players still to come." if F.fits else
           "Adds: points each player adds to the best 12 within Plan A. Cover players add only when a starter is missing.", 10.5, MUTED)
    D.callout(L, 440, 735, 42, "Discipline:", f"the walk-away prices add up to {money(A.walk_away_cr.sum())}, {'all of the purse' if f['purse_cr'] - A.walk_away_cr.sum() < 0.1 else 'inside the purse of ' + money(f['purse_cr']) + '. The rest goes to the first one who needs more'}. If a player costs less or is lost, the money saved moves on to the next." if F.fits else f"above {money(star.break_even_cr)} {star.player} is worth less to us than his replacement with the money saved. The walk-away stops earlier, where a higher limit adds almost nothing." if need else f"with {star.player} at his walk-away price and the others at expected prices, the plan costs {money(SA['worst_case_one_walk_away_cr'])}, inside the {money(f['purse_cr'])} purse.", 13)
    for k, (t, d, tg, c) in enumerate([("Order", f"The targets come up in set{'s' if A.set_no.nunique() > 1 else ''} {join([str(int(x)) for x in sorted(A.set_no.unique())])}, in that order.", "Data", LIGHT) if F.official else
                                       ("Order", "Lots come in base-price sets. The official order decides who comes first.", "Assumption", LIGHT), ("Stop", "Pass a walk-away price only with money already saved." if F.fits else "Never pass a walk-away price.", "Model", LIGHT),
                                       ("Switch", "Work the plan out again after every sale. The app does it from the present state." if need else f"Lose {star.player}: go to {join([a for a in (star.alt_1, star.alt_2) if isinstance(a, str) and a]) or 'the next plan'}.", "Model", TINT)]):
        y = 130 + k * 119
        D.box(795, y, 122, 110, c)
        D.text(807, y + 10, 100, 22, t, 16, PINK if c == TINT else NAVY, font=HEAD)
        D.text(807, y + 34, 100, 54, d, 11)
        D.tag(807, y + 92, tg, 100, "l")

    risks(D, F, A, SA, star, te)

    # appendix
    D.section("A", "Appendix", "How the scores are built, the checks on this run, what we assumed and a glossary.")
    D.head("Appendix - Formulas", "How department ratings, values and walk-away prices are built", "model maths guide (each worked figure recomputed by a second route) and the model files.")
    D.caps(L, 130, "Formula", MUTED)
    D.caps(450, 130, "In plain words", MUTED)
    rows = [("rating = max(cautious rate - replacement rate, 0) × balls a match", "Runs a match above a replacement player in that job."), ("cover = 1 - e^(-weighted total ÷ scale)", "Each extra good player in the same job counts for less."),
            ("score = 100 × Σ job weight × cover", "Cover in each job, weighted by how much the job decides IPL matches, averaged over four pitch types."), ("score with allowance = S - Σ q × (S - S without the player)", f"q is the share of matches missed: {m['absence_indian']:.2%} for Indian and {m['absence_overseas']:.2%} for overseas players."),
            ("value = average of three percentiles: fit, quality, market", "Equal weights, set before the 2026 test was run."), ("Plan A = largest gain with cost ≤ purse and every rule met", "Beam search and swaps, checked against a greedy search and, on a small case, every possible plan."),
            ("walk-away (first pick) = purse - the others at expected prices", "Rounded down to a valid IPL bid. The other picks stop at their expected price.")]
    if need:
        w = F.simchk["setting"]["w"]
        rows[5:] = [(f"a rival's bid = {w:.0%} need + {1 - w:.0%} market price", "Need: the gain to that team's own squad at that moment, in its own rupees per point. Never above its purse less the money it must keep back."),
                    ("Plan A = largest average gain over the simulated auctions", "The search proposes, the simulator plays, and the prices and chances go back to the search until the plan stays the same."),
                    ("walk-away = lowest limit that gives up almost nothing", "At most 0.01 points. Never above the price at which the replacement, with the money saved, is the better buy.")]
        if F.fits:
            rows[5] = (f"a rival's bid = {w:.0%} need + {1 - w:.0%} market price × room", "Room: the money of the teams that can still buy, divided by the market value of the players still to come. Never above its purse less the money it must keep.")
            rows[7] = ("Σ walk-away prices ≤ purse", "The split of the purse that leaves the strongest squad on average. Money saved on one player moves to the next, up to the most he is worth to us.")
    gap = 46 if len(rows) <= 7 else 41
    for i, (a, b) in enumerate(rows):
        y = 150 + i * gap
        D.rule(L, y, 874)
        D.text(L, y + 4, 390, gap - 8, a, 13, NAVY, font=HEAD, anchor="m")
        D.text(450, y + 4, 467, gap - 8, b, 13, anchor="m")
    v = F.val
    run_v = v[~v.standing_limit.astype(bool)]
    bad_n, warn_n, pass_n = (int((run_v.status == s).sum()) for s in ("FAIL", "WARN", "PASS"))
    D.head("Appendix - Validation", f"{word(bad_n) if bad_n else 'Nothing'} failed: {pass_n} checks passed by a second method and {warn_n} need{'s' if warn_n == 1 else ''} reading" if warn_n else f"{word(bad_n) if bad_n else 'Nothing'} failed: all {pass_n} checks passed by a second method", "validation report of this run.")
    g = run_v.groupby("area", sort=False).status.value_counts().unstack(fill_value=0)
    D.caps(L, 130, "Check set", MUTED)
    for j, s in enumerate(["PASS", "WARN", "FAIL"]):
        D.text(330 + j * 56, 130, 50, 14, s.title(), 10.5, MUTED, align="c")
    h = min(30, 330 / len(g))
    for i, a in enumerate(g.index):
        y = 148 + i * h
        D.text(L, y, 290, h, a, 13, anchor="m")
        for j, s in enumerate(["PASS", "WARN", "FAIL"]):
            c = int(g[s][a]) if s in g.columns else 0
            D.text(330 + j * 56, y, 50, h, str(c), 13, {"PASS": NAVY, "WARN": PINK if c else MUTED, "FAIL": PINK if c else MUTED}[s], c > 0, align="c", anchor="m")
        D.rule(L, y + h - 1, 455)
    D.caps(540, 130, "To read before using the plan", MUTED, w=370)
    w_ = run_v[run_v.status != "PASS"].head(9)
    hh = min(60, 336 / max(1, len(w_)))
    for i, r in enumerate(w_.itertuples()):
        D.text(540, 150 + i * hh, 377, hh - 4, [(f"{r.area.split(' (')[0]}. {r.check}: ", {"bold": True}), (str(r.result), {})], 11.5, low=8)
    if not len(w_):
        D.text(540, 150, 377, 40, "Nothing on this run needs reading.", 13)

    D.head("Appendix - Data notes", "What the data covers, what we assumed and what can still change", "data pack, auction files and the squad as given.")
    blocks = [("Data", [f"Ball-by-ball T20 data: {indian(m['deliveries'])} deliveries, {m['matches_with_ball_data']:,} matches, 2022 to 2026.", f"{'Official auction list of 3 December 2026' if F.official else 'Auction pool'}: {m['pool_screened']} players{'' if F.official else ' screened'}; {m['pool_available']} active, eligible and not in this squad.", "Past IPL auction prices: 2022 to 2026."]),
              ("Assumption", [f["fixture_note"].replace(" (Assumption)", "").replace(" (Data)", "") + ".", "The IPL 2027 squads are compared as retained, with " + ("the purses on iplt20.com on 04.12.2026." if F.official else "league purses known on 02.12.2026."), "The 2027 bid ladder is the 2026 ladder; " + ("lots come in the official sets, in random order within a set." if F.official else "lots come in base-price sets, in random order within a set." if need and "Assumption" in F.simchk["lot_order"] else "lots are independent." if not need else "lots come in the official sets.")] + ([f"Scored at replacement level, for want of data: {join(f['unrated'])}."] if f["unrated"] else [])),
              ("Can change", ["Late withdrawals from the official list." if F.official else "The official auction list, sets and base prices.", "Squads and purses: trades are open until 09.12.2026." if F.official else "Team purses and late withdrawals.", "Fitness and availability close to the season."])]
    for k, (t, ls) in enumerate(blocks):
        x = L + k * 297
        D.box(x, 130, 280, 330, TINT if k == 2 else LIGHT)
        D.caps(x + 18, 148, t, PINK if k == 2 else NAVY)
        for i, s in enumerate(ls):
            D.text(x + 18, 174 + i * 68, 246, 62, s, 13.5)
    D.head("Appendix - Glossary", "Terms used in this deck", None)
    gl = [("Squad strength score", "0 to 100: how well a team's best 12 cover the nine jobs in a match, allowing for missed matches."), ("Department rating", "Runs a match above a replacement player in one job, for example death-overs bowling."),
          ("Replacement player", "The level of player any team can find at the minimum price. He scores zero in every job."), ("Expected price", "The average of the prices he could go for, if he is sold."), ("Walk-away price", "The most we will bid for him."),
          ("Chance", "How often we buy him at his walk-away price."), ("Plan A", "The largest gain in squad strength inside the purse, with the weakest departments covered."), ("Plan B", "The best value on fit, quality and market."),
          ("Plan C", "At least 93% of the best value on both ways of measuring quality, and the largest gain among those."), ("Dream", "The best buys with no purse limit, under the squad rules. A benchmark, not a plan."),
          ("Current and earlier ratings", "Two versions of the department ratings. Both are shown where they disagree.")]
    if need:
        gl[4:7] = [("Walk-away price", "The most we will bid for him: the lowest limit that gives up almost nothing in squad strength."), ("Chance", "Share of the simulated auctions in which we win him."),
                   ("Plan A", "The largest average gain in squad strength over the simulated auctions, with the weakest departments covered.")]
        if F.fits:
            gl[4] = ("Walk-away price", "His share of the purse. The walk-away prices of all targets fit the purse together. Money saved on one moves to the next.")
        gl.insert(4, ("Likely price", "What we pay on average in the simulated auctions in which we win him."))
    for i, (a, b) in enumerate(gl):
        x, y = L + (i % 2) * 445, 124 + (i // 2) * 60
        D.text(x, y, 420, 18, a, 13.5, NAVY, True)
        D.text(x, y + 18, 420, 36, b, 12.5, MUTED)

    out = Path(run) / "7_deck" / "out"
    out.mkdir(parents=True, exist_ok=True)
    base = re.sub(r"[^A-Za-z0-9 ]+", "", nm).strip() + " IPL 2027 auction deck"
    pptx = out / f"{base}.pptx"
    D.p.core_properties.title, D.p.core_properties.author = f"{nm} at the IPL 2027 auction", ""
    D.p.save(str(pptx))
    log(f"   {D.n} slides written")
    checks = check(pptx, F, D)
    res = {"file": str(pptx), "pdf": None, "slides": D.n, "checks": checks}
    if pdf:
        ok, why = office_com.call("pdf", pptx, out / f"{base}.pdf")
        checks.append({"check": "PDF saved from the deck", "result": "saved by PowerPoint" if ok else why, "ok": ok, "warn": True})
        res["pdf"] = str(out / f"{base}.pdf") if ok else None
    return res


def draw_flow(D, plays, settled, result):
    """The flow diagram: what both sides share, the two halves of the engine, and the plan. Native shapes, so it can be edited in PowerPoint."""
    D.box(L, 130, 230, 250, LIGHT)
    D.caps(L + 16, 144, "Shared by both", w=200)
    for k, (a, b) in enumerate([("Player values", "what each man adds to each team"), ("Price ranges", "from what teams really paid"), ("IPL rules", "bid ladder, slots, overseas places"), ("Ten teams", "squads, purses and open slots")]):
        D.text(L + 16, 166 + k * 52, 200, 20, a, 15, NAVY, font=HEAD)
        D.text(L + 16, 187 + k * 52, 204, 18, b, 11.5, MUTED)
    D.box(345, 130, 250, 112, TINT)
    D.text(361, 142, 220, 24, "Plan search", 18, PINK, font=HEAD)
    D.text(361, 170, 220, 62, "Proposes the best plans, with a back-up for every target.", 13)
    D.box(345, 268, 250, 112, TINT)
    D.text(361, 280, 220, 24, "Auction simulator", 18, PINK, font=HEAD)
    D.text(361, 308, 220, 62, plays, 13)
    for y in (186, 324):
        D.arrow(L + 230, y, 345, y)
    D.arrow(400, 242, 400, 268)
    D.arrow(540, 268, 540, 242)
    D.text(408, 247, 70, 16, "plans", 10.5, MUTED)
    D.text(430, 247, 104, 16, "prices, chances", 10.5, MUTED, align="r")
    D.arrow(595, 255, 667, 255)
    D.text(597, 222, 70, 28, settled, 10, MUTED, align="c")
    D.box(667, 130, 250, 250, NAVY)
    D.text(683, 144, 220, 24, "Plan A", 18, WHITE, font=HEAD)
    for k, (v, d) in enumerate(result):
        D.text(683, 176 + k * 50, 224, 26, v, 19, WHITE, font=HEAD)
        D.text(683, 200 + k * 50, 224, 16, d, 11, SOFT)


def flow_slide(D, F, simtxt, bids):
    """How the plan search and the simulator fit together: one picture."""
    c, SA = F.simchk, F.sum["A"]
    t = c["calibration_test_2026"]
    D.head("02 - Method - One engine", f"The plan search and the simulator are one engine: {bids}, and the plan settled after {word(c['repeats']).lower()} rounds" if F.claim else "The plan search and the simulator share the same values, prices, rules and squads",
           "this run's simulated auctions and tests; rival model set on the 2024 auction and tested on 2026.")
    draw_flow(D, f"Plays each plan {indian(c['runs_per_plan'])} times. {bids[0].upper() + bids[1:]}.", f"settled after {word(c['repeats']).lower()} rounds",
              [(f"+{F.gain('A'):.2f}", "points of squad strength, on average"), (money(SA["expected_spend_cr"]), "spent on average"), (f"{SA['first_after_auction']:.0%}", "chance to rank 1st after the auction"),
               (f"+{SA['hot_room_gain_v5']:.2f}", f"points if rivals bid {SA['hot_room_factor']:.2f} times as high")])
    D.caps(L, 396, "Why we trust it", w=300)
    D.tag(757, 398, "Model")
    D.rule(L, 412, 874)
    for k, (a, b) in enumerate([("Same answer twice", "With the rivals switched off, the simulator gives the plan search's own squad and score exactly."), ("No rule broken", f"{c['breaches']} breaches of purse, slots or overseas places by any team."),
                                ("Tested on 2026", f"Price error ₹{t['price_error_cr']:.2f} crore against ₹{t['price_error_price_model_cr']:.2f} crore for the price model alone; level on who is sold.")]):
        if k == 0 and not F.claim:
            a, b = "A test failed", "The plan search and the simulator did not agree in every test of this run. See the validation report."
        D.text(L + k * 297, 418, 280, 20, a, 14, NAVY, True)
        D.text(L + k * 297, 438, 280, 46, b, 12, MUTED)


def numbers_for(r, F):
    p = F.pool.loc[r.pid]
    if p.main_job == "bowling":
        return [(f"{int(p.wickets)}", f"wickets in {int(p.bowl_innings)} innings"), (f"{p.economy:.2f}", "runs an over"), (f"{p.wickets_per_four_overs:.2f}", "wickets per four overs")]
    if pd.isna(p.runs):
        return []
    return [(indian(p.runs), f"runs in {int(p.bat_innings)} innings"), (f"{p.strike_rate:.1f}", "strike rate"), (f"{p.runs_above_expected_per_100:+.1f}", "runs above expected per 100 balls")]


def jobs(p, k=2):
    d = sorted((int(p[f"rank_{c}"]), -float(p[f"rating_{c}"]), c) for c in ORDER if float(p[f"rating_{c}"]) > 0)
    return [(SHORT[c], -v, r, LONG[c][0].lower() + LONG[c][1:]) for r, v, c in d[:k]]


def player_slide(D, F, r, crumb, adds, walk, chance, alts, npool, S, plan="A"):
    p = F.pool.loc[r.pid]
    js = jobs(p)
    best = js[0] if js else None
    title = f"{r.player}: {nth(best[2])} of {npool} in the pool for {best[3]}" if best else f"{r.player}: {role(p.role).lower()}"
    D.head(f"04 - Players - {crumb}", title, "ball-by-ball data, 2022 to 2026; department ratings, price model and auction simulation.")
    ph = F.photo(r.player)
    D.box(L, 140, 188, 240, FRAME, "D9DEE6", 0.8)
    if ph:
        im = Image.open(ph)
        w, h = im.size
        want = 188 / 240
        pic = D.s.shapes.add_picture(str(ph), Pt(L), Pt(140), Pt(188), Pt(240))
        if w / h > want:
            pic.crop_left = pic.crop_right = (1 - want * h / w) / 2
        else:
            pic.crop_top, pic.crop_bottom = 0.0, 1 - (w / want) / h
    else:
        D.text(L, 250, 188, 16, f"Photo: {r.player}", 11, TAG, align="c")
    D.text(L, 388, 188, 32, (p.country if isinstance(p.country, str) else "") + (", overseas" if p.overseas else "") + (f"\nAge {int(p.age)} on auction day" if pd.notna(p.age) else ""), 11, MUTED)
    D.caps(259, 141, "Role")
    D.tag(441, 144, "Model")
    D.text(259, 157, 342, 36, p.role, 14)
    D.caps(259, 206, "His numbers, 2022 to 2026")
    D.tag(441, 209, "Data")
    for k, (v, t) in enumerate(numbers_for(r, F)):
        D.text(259 + k * 115, 222, 112, 36, v, 24, NAVY, font=HEAD)
        D.text(259 + k * 115, 260, 108, 30, t, 11, MUTED)
    D.caps(259, 314, "Where he shines")
    D.tag(441, 317, "Model")
    D.rule(259, 332, 342)
    for k, (t, v, rk, _) in enumerate(js):
        y = 336 + k * 31
        D.text(259, y, 185, 28, t, 13.5, anchor="m")
        D.text(430, y, 100, 28, [(f"{v:.2f}", {"bold": True}), (" runs a match", {"color": MUTED})], 12, align="r", anchor="m")
        D.text(531, y, 70, 28, [(nth(rk), {"bold": True, "color": PINK}), (f" of {npool}", {"color": MUTED})], 12, align="r", anchor="m")
        D.rule(259, y + 29, 342)
    if not js:
        D.text(259, 338, 342, 28, "No department rating above a replacement player.", 13)
    D.text(259, 402, 342, 16, "Runs a match above a replacement player in that job; rank among the available pool.", 10, MUTED)
    D.box(630, 140, 287, 284)
    D.caps(648, 152, "At the auction")
    D.tag(738, 155, "Model")
    for k, (t, v, c) in enumerate([("Likely price" if F.need and plan != "D" else "Expected price", money(F.pay(r)), NAVY), ("Walk-away", money(walk), PINK), ("Chance we win him", f"{chance:.0%}", NAVY)]):
        y = 172 + k * 32
        D.text(648, y, 130, 30, t, 12.5, MUTED, anchor="m")
        D.text(770, y, 129, 30, v, 18, c, font=HEAD, align="r", anchor="m")
        D.rule(648, y + 30, 251)
    D.text(648, 278, 251, 46, [("If we lose him: ", {"bold": True}), (" or ".join(alts) if alts else "no replacement in the pool", {})], 12.5)
    D.text(648, 330, 251, 84, [("Risk: ", {"bold": True, "color": PINK}), (risk_of(r, p, adds), {})], 12.5)
    fills = f" He counts towards the need for {r.fills[0].lower() + r.fills[1:]}." if isinstance(r.fills, str) and r.fills and ";" not in r.fills else ""
    t = (f"+{adds:.2f} of the {S['gain_v5']:.2f} points in {'Plan ' + plan if plan != 'D' else 'the dream side'}{' if every target is won' if F.need and plan != 'D' else ''}." if adds >= 0.05 else "cover: he adds almost nothing while the starters are fit.") + fills
    D.callout(L, 438, 874, 42, "What he adds:", t, 13.5)


def has_room_prices(r):
    return hasattr(r, "sale_price_p75_cr")


def risk_of(r, p, adds):
    out = []
    if not bool(p.registration_confirmed):
        out.append("his 2027 registration is not confirmed; check the official list.")
    if int(p.ipl_matches) == 0:
        out.append("he has no IPL match in our data, so his rating comes from other T20 cricket.")
    balls = p.balls_bowled if p.main_job == "bowling" else p.balls_faced
    if pd.notna(balls) and balls < 300:
        out.append(f"a small sample, {int(balls)} balls.")
    b = getattr(r, "beaten_most_by", None)
    if isinstance(b, str) and b and pd.notna(p.q75_cr):
        q75 = float(getattr(r, "sale_price_p75_cr", p.q75_cr))  # with the money in the room, where the run has it
        top = q75 > max(1.0, float(p.base_cr))
        out.append(f"we lose him most often to {b} ({r.beaten_most_by_share:.0%} of auctions; {r.lost_share:.0%} to all rivals)." + (f" In one auction of four he costs {money(q75)} or more." if top and has_room_prices(r) else f" One sale in four could reach {money(p.q75_cr)} or more." if top else ""))
    elif int(p.rivals_wanting_him) >= 5 and isinstance(r.top_rival, str) and r.top_rival and pd.notna(p.q75_cr) and float(p.q75_cr) > max(1.0, float(p.base_cr)):
        out.append(f"a bidding war. {r.rivals_wanting_him} rivals gain from him, {r.top_rival} most. One sale in four could reach {money(p.q75_cr)} or more.")
    if pd.notna(p.age) and p.age >= 34:
        out.append(f"he will be {int(p.age)} on auction day.")
    if p.overseas:
        out.append("he takes an overseas place.")
    if adds < 0.05 and len(out) < 2:
        out.append("he adds little to the best 12 while the starters are fit.")
    if not out:
        out.append("no special one; hold the walk-away price.")
    s = " ".join(x[0].upper() + x[1:] for x in out[:2])
    return s[0].lower() + s[1:]


def cover_slide(D, F, rest, npool):
    D.head("04 - Players - Plan A", f"{word(len(rest))} more buy{'s' if len(rest) != 1 else ''} complete{'s' if len(rest) == 1 else ''} the squad", "ball-by-ball data, 2022 to 2026; department ratings and price model.")
    for x, w_, t, al in [(L, 180, "Player", "l"), (230, 190, "Role", "l"), (430, 260, "Best job in the pool", "l"), (700, 90, "Likely price" if F.need else "Expected", "r"), (800, 117, "Adds", "r")]:
        D.text(x, 130, w_, 14, t, 10.5, MUTED, align=al)
    h = min(42, 320 / len(rest))
    for i, r in enumerate(rest.itertuples()):
        p = F.pool.loc[r.pid]
        j = jobs(p, 1)
        y = 148 + i * h
        D.rule(L, y, 874)
        D.text(L, y, 180, h, r.player + ("  ·  OS" if r.overseas else ""), 14, NAVY, True, anchor="m")
        D.text(230, y, 195, h, role(p.role), 12.5, MUTED, anchor="m")
        D.text(430, y, 262, h, f"{j[0][0]}, {nth(j[0][2])} of {npool}" if j else "No rating above replacement", 12.5, anchor="m")
        D.text(700, y, 90, h, money(F.pay(r)), 14, anchor="m", align="r")
        D.text(800, y, 117, h, f"+{r.adds_v5:.2f}" if r.squad_role == "Starter" else "cover", 14, anchor="m", align="r")


def risks(D, F, A, SA, star, te):
    f = F.facts
    t5 = F.teams[(F.teams.ratings == "Current ratings") & ~F.teams.given.astype(bool)].sort_values("expected", ascending=False)
    lead = SA["score_after"] - float(t5.expected.iloc[0])
    near = (f"{lead:.2f} points ahead of {t5.team.iloc[0]}, against today's squads." if lead > 0 else f"{-lead:.2f} points behind {t5.team.iloc[0]}, the strongest squad today.")
    new = A[(A.ipl_matches == 0) | A.thin_record.astype(bool)].player.tolist()
    un = A[~A.registration_confirmed.astype(bool)].player.tolist()
    R = [("Rivals will buy too", near, "The claim is our own gain; the rank will move.", "Model"),
         ("One player carries the plan", f"{star.player} gives {star.adds_v5:.2f} of {SA['gain_v5']:.2f} points; we win him {F.chance('A', star.pid, star.chance_of_winning):.0%} of the time.", "Named back-ups and a fixed walk-away price.", "Model"),
         ("Prices can run hot", f"At random market prices the plan fits the purse in {SA['chance_within_purse']:.0%} of draws.", "Walk-away prices cap every bid.", "Model"),
         ("The edge of the model is modest", f"Rank correlation {te[0]['rank_correlation']:.3f} on the 2026 auction.", "Need comes first, then cricket checks.", "Model")]
    if F.need:
        c = F.simchk["calibration_test_2026"]
        R[0] = ("Rivals will buy too", f"With their buys counted we rank 1st in {SA['first_after_auction']:.0%} and in the top three in {SA['top_three_after_auction']:.0%} of auctions.", "Named back-ups, and a new plan after every sale.", "Model")
        R[1] = ("One player carries the plan", R[1][1].replace("; we win", " if every target is won; we win"), R[1][2], R[1][3])
        R[2] = ("Prices can run hot", f"With market prices {SA['hot_room_factor']:.2f} times as high the gain is {SA['hot_room_gain_v5']:.2f}, not {F.gain('A'):.2f}.", "The walk-away prices fit the purse together." if F.fits else "Walk-away prices cap every bid.", "Model")
        R[3] = ("The model is a modest guide", f"Rank correlation {te[0]['rank_correlation']:.3f} on 2026. The true buyer got a {c['chance_given_to_the_true_buyer']:.0%} chance; an even chance is {c['even_chance']:.0%}.", "Need comes first, then cricket checks.", "Model")
    if new:
        R.append(("Some records are thin", f"No IPL match, or under 120 balls: {join(new)}.", "The scouts confirm before we bid.", "Data"))
    R.append(("Facts can change", (f"Registration is not confirmed for {join(un)}. " if un else "") + ("Players can still withdraw, and trades stay open until 09.12.2026." if F.official else "The official list can change names, base prices and purses."), "Run the model again when a squad or the list changes." if F.official else "Run the model again on the official list.", "Data" if F.official else "Assumption"))
    D.head("05 - The answer - Main risks", f"{word(len(R))} risks, and how the plan handles each", "Plan A summary, squad audit and simulation; 2026 auction test.")
    for x, t in ((86, "Risk"), (350, "What we know"), (655, "What we do")):
        D.caps(x, 130, t, MUTED)
    h = 336 / len(R)
    for i, (a, b, c, tg) in enumerate(R):
        y = 148 + i * h
        D.rule(L, y, 874)
        D.chip(L, y + 12, i + 1, BLUE if i < 3 else GREY, 24, 11)
        D.text(86, y + 8, 250, 24, a, 16, NAVY, font=HEAD)
        D.tag(86, y + h - 18, tg, align="l")
        D.text(350, y, 285, h, b, 12.5, anchor="m")
        D.text(655, y, 262, h, c, 12.5, PINK, True, anchor="m")


# ---------------------------------------------------------------- the finished file, read back
def check(pptx, F, D):
    P = Presentation(str(pptx))
    texts = {}
    for i, s in enumerate(P.slides, 1):
        t = []
        for sh in s.shapes:
            if sh.has_text_frame:
                t.append(sh.text_frame.text)
            if sh.has_chart:
                t += [str(c) for c in sh.chart.plots[0].categories]
        texts[i] = "\n".join(t)
    out = []
    hits = [(i, m.group(0)) for i, t in texts.items() for m in CODES.finditer(t)]
    out.append({"check": "No internal code or empty value on any slide", "result": f"{len(texts)} slides read back; {len(hits)} found" + (f": {hits[:5]}" if hits else ""), "ok": not hits})
    whole = "\n".join(texts.values())
    miss = []
    for k, S in F.sum.items():
        want = [money(F.spend(k))] + ([f"{F.score(k):.2f}"]) + [money(F.pay(x)) for x in (F.plan[k].itertuples() if k != "D" else [])] + ([money(x) for x in F.plan[k].walk_away_cr] if k != "D" else []) + F.plan[k].player.tolist()
        miss += [f"{k}: {w}" for w in want if w not in whole]
    out.append({"check": "Every plan's players, prices, walk-away prices, cost and score are on the slides as in the files", "result": "all found" if not miss else "missing " + ", ".join(miss[:6]), "ok": not miss})
    bad = [w for w in ("—", "–", "n't ", "Rs.", "Rs ") if w in whole]
    out.append({"check": "House style: no long dashes, no contractions, money in ₹", "result": "clean" if not bad else str(bad), "ok": not bad})
    if F.need:
        said = "each team bids by its own need and purse" in whole.lower()
        out.append({"check": "'Each team bids by its own need and purse' is said only if the plan search and the simulator agree in every test", "result": ("said" if said else "not said") + (", and every test passed" if F.claim else ", because a test failed"), "ok": said == F.claim})
    out.append({"check": "Text fits its box", "result": "every box" if not D.small else "tight on " + "; ".join(f"slide {a} ({b})" for a, b in D.small[:5]), "ok": not D.small, "warn": True})
    return out


if __name__ == "__main__":
    r = build(Path(sys.argv[1]), pdf="--no-pdf" not in sys.argv)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    sys.exit(0 if all(c["ok"] or c.get("warn") for c in r["checks"]) else 1)
