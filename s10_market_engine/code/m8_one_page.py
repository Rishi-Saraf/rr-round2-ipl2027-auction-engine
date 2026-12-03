"""One page on how the model and the simulator fit together, with a flow diagram for the deck.

Writes to docs/:  How the model and the simulator fit together.docx   one page
                  Flow diagram of the engine.pptx                     one slide in native shapes, to copy into any deck
Every figure comes from the files in s10_market_engine/out.

    .venv/Scripts/python -X utf8 s10_market_engine/code/m8_one_page.py"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "lib"), str(ROOT / "deck")]

import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import build_deck as B  # noqa: E402
import office_com  # noqa: E402
from docx_write import Writer  # noqa: E402

OUT, DOCS = ROOT / "s10_market_engine" / "out", ROOT / "docs"
SLIDE, PAGE = DOCS / "Flow diagram of the engine.pptx", DOCS / "How the model and the simulator fit together.docx"


def main():
    K = json.load(open(OUT / "calibration.json", encoding="utf8"))
    C = pd.read_csv(OUT / "calibration_comparison.csv")
    H = pd.read_csv(OUT / "coherence.csv")
    c = C[C.auction == 2026].set_index("model")
    new, pm = c.loc["Named rivals by need, set on 2024"], c.loc["Price model alone"]
    w, squads = K["for_2027"]["w"], H.squad.nunique()
    SE = pd.read_csv(OUT / "sensitivity.csv")
    all_ok = bool(H.passed.all())
    assert all_ok, "a coherence test fails: the page would say that the two sides are one engine"

    D = B.Deck()
    D.head("One engine", "The plan search and the auction simulator work as one engine", "lib/market.py holds the values, prices, rules and teams that both sides read.")
    B.draw_flow(D, "Plays each plan 2,000 times. Each team bids by its own need and purse.", "until the plan stays the same",
                [("Targets", "who to go for, and in what order"), ("Walk-away prices", "they fit the purse together"), ("Chances", "how often we win each man"), ("Back-ups", "who to turn to when one is lost")])
    D.p.save(str(SLIDE))
    with tempfile.TemporaryDirectory() as tmp:
        good, why = office_com.call("png", SLIDE, tmp)
        assert good, why
        im = Image.open(Path(tmp) / "slide_01.png").convert("RGB")
        z = im.width / 960
        im.crop((int(36 * z), int(124 * z), int(924 * z), int(386 * z))).save(OUT / "flow_diagram.png")

        W = Writer(ROOT / "submission" / "RR IPL 2027 model maths guide.docx")
        W.size = 20
        W.num = W.num.replace('w:val="26"', 'w:val="20"')  # the letters of the lists in the size of the text
        p = lambda t, **k: W.p(t, after=k.pop("after", 70), line=252, **k)  # noqa: E731
        h = lambda t: W.p(t, align="left", after=40, bold=True, size=22, line=252, color="0A1F44", before=130)  # noqa: E731
        l = lambda x: W.l(x, after=26, size=20, line=248)  # noqa: E731,E741
        X = [W.p("How the model and the simulator fit together", align="left", after=60, bold=True, size=30, color="0A1F44"),
             p("The plan search and the auction simulator are **one engine**. They read the same player values, price ranges, IPL rules and ten teams. The search proposes plans. The simulator plays each plan in 2,000 auctions against nine rivals, who each bid by their own need and purse. "
               "What we paid and how often we won go back to the search, until the plan stays the same (Model)."),
             W.pic(OUT / "flow_diagram.png", 451, 451 * 262 / 888, "Flow: player values, price ranges, IPL rules and ten teams feed both the plan search and the auction simulator. Plans go to the simulator. Prices and chances come back. The result is Plan A."),
             h("What happens in one simulated auction"),
             l(["A player comes up. Each rival's highest bid is worked out from its squad, purse and open slots at that moment.", f"{w:.0%} of the bid is need: what the player adds to that rival's own squad. {1 - w:.0%} is the market price of the day. That price rises when the teams have much money left for the players still to come, and falls when they have little.",
                "A rival never bids money it must keep for its compulsory slots, and never bids without a slot or an overseas place.", "The highest bidder pays one step above the second-highest bid, or the base price if he is alone.",
                "The buyer's squad, purse and needs are worked out again. Then the next player comes up. Unsold players come back at the end."]),
             h("What comes out"),
             l(["**Expected gain**: how much stronger our squad is after the auction, on average, with the lost targets replaced.", "**Walk-away price**: the player's share of the purse. The walk-away prices of all targets fit the purse together, and money saved on one moves to the next.",
                "**Chance of winning**: the share of auctions in which we win the player, and the rival who beats us most often."]),
             h("Why we trust it"),
             l([f"With the rivals switched off, or with every price fixed, the simulator gives the plan search's own cost and score exactly. All {len(H)} tests pass on {squads} squads.",
                f"On the 2026 auction, with the setting chosen on 2024, the error of the expected price was ₹{new.price_error_mean:.2f} crore, against ₹{pm.price_error_mean:.2f} crore for the price model alone. The simulated teams spent {K['share_of_money_spent']['2026']['simulated']:.0%} of their money there; the real ones spent {K['share_of_money_spent']['2026']['real']:.0%}."]),
             h("What it cannot tell us"),
             l([f"How much of a bid is need. The two past auctions disagree. With other shares, Rajasthan Royals' plan gives up at most {-SE.gap_of_the_used_plan.min():.2f} points, but {SE.star.iloc[0]}'s likely price moves between ₹{SE.star_price_here_cr.min():.2f} crore and ₹{SE.star_price_here_cr.max():.2f} crore.",
                f"Which rival will buy a player. The true buyer got a {new.team_mean_chance:.0%} chance on average, and an even chance is 10%.",
                f"How hot the room will be. Real teams have spent more than simulated ones, so each plan is also played with market prices {K['hot_room_factor']:.2f} times as high.", "The order of the players within a set (Assumption)."])]
        W.body("".join(X), (1000, 1440, 900, 1440))
        W.title("How the model and the simulator fit together")
        W.save(PAGE)
        pdf = Path(tmp) / "page.pdf"
        good, why = office_com.call("word", PAGE, pdf)
        pages = int((Path(tmp) / "page.pdf.pages").read_text()) if good else None
        if good:
            shutil.copy(pdf, OUT / "one_page.pdf")
    print("slide and page written;", f"{pages} page(s)" if good else why)
    assert pages in (1, None), "the page must fit on one page"


if __name__ == "__main__":
    main()
