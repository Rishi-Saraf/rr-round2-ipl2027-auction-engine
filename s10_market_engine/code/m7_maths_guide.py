"""The maths guide, second edition: the submitted guide with one more section, on the engine in which each team bids by its own need and purse.

The submitted file in submission/ is only read. Every figure comes from the files in s10_market_engine/out (m3 to m6 and tests/record_coherence.py).
Writes out/RR IPL 2027 model maths guide, second edition.docx.

    .venv/Scripts/python -X utf8 s10_market_engine/code/m7_maths_guide.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))

import pandas as pd  # noqa: E402

import office_com  # noqa: E402
from docx_write import Writer, text_of  # noqa: E402

OUT = ROOT / "s10_market_engine" / "out"
SRC = ROOT / "submission" / "RR IPL 2027 model maths guide.docx"
NEW = OUT / "RR IPL 2027 model maths guide, second edition.docx"
N_SECTION = 11

n = lambda x, k=2: f"{x:.{k}f}".replace("-", "−")  # noqa: E731
cr = lambda x: f"₹{x:.2f} crore"  # noqa: E731
pc = lambda x, k=0: f"{100 * x:.{k}f}%"  # noqa: E731


def join(x):
    x = list(x)
    return x[0] if len(x) == 1 else ", ".join(x[:-1]) + " and " + x[-1]


def main():
    J = json.load(open(OUT / "maths_joined_engine.json", encoding="utf8"))
    K = json.load(open(OUT / "calibration.json", encoding="utf8"))
    C = pd.read_csv(OUT / "calibration_comparison.csv")
    BG = pd.read_csv(OUT / "bargains_summary.csv")
    GR = pd.read_csv(OUT / "calibration_grid.csv")
    GR["both"] = GR.price_and_sale_error_2024 + GR.price_and_sale_error_2026
    GR = GR.groupby("w")[["price_and_sale_error_2024", "price_and_sale_error_2026", "both"]].min()
    SE = pd.read_csv(OUT / "sensitivity.csv")
    R = pd.read_csv(OUT / "rr_plans_old_and_new.csv")
    H = pd.read_csv(OUT / "coherence.csv")
    assert all(x["passed"] for x in J["checks"]), "a worked figure failed its second check"
    s, lot, lim, ch = J["setting"], J["lot"], J["limit"], J["chance"]
    W = Writer(SRC)
    p, f, h, l, t = W.p, W.f, W.h, W.l, W.t
    b = {x["team"]: x for x in lot["bids"]}
    top, sec = lot["bids"][0], lot["bids"][1]
    X = []
    X.append(h("The joined engine: each team bids by its own need and purse"))
    X.append(p(f"Sections 8 and 9 describe the method of the Round 2 entry. There the plan is chosen at expected prices first and simulated afterwards. In the joined engine the plan search and the simulator work together. They read the same player values, price ranges, IPL rules and ten teams from one file. With the rivals and the randomness switched off, they give the same answer to the last digit (Model)."))

    X.append(h("A rival's highest bid", 2))
    X.append(p("When a player comes up, each team's highest bid is worked out from its squad, its purse and its open slots at that moment."))
    X.append(f("need part = k × (its purse ÷ its open slots) × the rise in its own squad strength from this player"))
    X.append(f("market part = m × h × e^(σ × (z − c))"))
    X.append(f("h = money of the rivals who can still buy × scale ÷ market value of the players still to come"))
    X.append(f("bid = w × need part + (1 − w) × market part"))
    X.append(l([f"The share of need is w = {s['w']:g}. The rupees for one strength point are k = {s['k']:g} times the team's own money per open slot. The spread of opinions is σ = {s['sigma']:g}. Section 11.4 shows how they were set.",
                "m is one draw from the player's price range in section 7. It is the same for all teams in that auction. It is zero with the chance that he goes unsold, and then no rival bids.",
                f"h is the room factor, between 0.25 and 4. The market value of a player is his chance of a sale times his mean price. The scale ({n(lot['room_scale'], 3)} here) allows for our own purse and for the few players the simulator cannot bring up. h moves only the price of a contested player. Money left at the end is lost, so teams that have saved bid up the next man. The factor has no number to fit.",
                "z is the team's own opinion, a standard normal draw. c is the expected second-largest of as many draws as there are teams that can bid. It keeps the price centred on the price model.",
                "A team whose market part reaches the base price bids at least the base price.",
                "A bid is never above the purse less ₹0.30 crore for each compulsory slot still empty. It is rounded down to a valid bid. A team with no open slot, or no overseas slot for an overseas player, does not bid."]))
    X.append(p("The highest bidder wins. He pays the next valid bid above the second-highest bid, or the base price if nobody else bids. Our own team follows its plan: section 11.6."))

    X.append(h("Worked example: one lot", 2))
    X.append(p(f"This is simulated auction number {lot['auction_number']}. {lot['player']} comes up first, so every rival still has its starting squad and purse. The draw from his price range is m = {cr(lot['market_price_cr'])}. The rivals hold {cr(lot['rivals_money_cr'])} and the players are worth {cr(lot['market_value_cr'])} at market prices, so h = {n(lot['rivals_money_cr'])} × {n(lot['room_scale'], 3)} ÷ {n(lot['market_value_cr'])} = {n(lot['room_factor'], 3)}. {lot['teams_that_can_bid']} teams can bid, us included, so c = {n(lot['expected_second_of_n'], 3)}."))
    rows = [[x["team"], n(x["gain_points"]), n(x["rupees_per_point_cr"]), n(x["need_part_cr"]), n(x["market_part_cr"]), n(x["blend_cr"]), n(x["bid_cr"]) if x["bid_cr"] else "none"] for x in lot["bids"] if x["can_bid"]]
    X.append(t(["Rival", "Gain from him (points)", "₹ crore for a point", "Need part", "Market part", "Blend", "Highest bid"], rows, [1026, 1400, 1400, 1300, 1300, 1300, 1300], range(1, 7), 22))
    a = top
    X.append(p(f"For {a['team']}: rupees for a point = {s['k']:g} × {n(a['purse_cr'])} ÷ {a['slots']} = {n(a['rupees_per_point_cr'], 3)}. Need part = {n(a['rupees_per_point_cr'], 3)} × {n(a['gain_points'], 3)} = {n(a['need_part_cr'], 3)}. Market part = {n(lot['market_price_cr'])} × {n(lot['room_factor'], 3)} × {n(a['opinion'], 4)} = {n(a['market_part_cr'], 3)}. "
               f"Bid = {s['w']:g} × {n(a['need_part_cr'], 3)} + {1 - s['w']:g} × {n(a['market_part_cr'], 3)} = {n(a['blend_cr'], 3)}, which is {cr(a['bid_cr'])} on the bid ladder."))
    X.append(p(f"The second-highest bid is {cr(sec['bid_cr'])}, from {sec['team']}. Without us, {lot['buyer']} would buy him at the next bid, {cr(lot['price_cr'])}. To beat {top['team']} we would have to bid {cr(lot['we_would_pay_cr'])}. The compiled simulator gives the same bid, price and buyer."))
    X.append(h("After each sale", 2))
    X.append(p("The buyer's squad, purse and slots change. Only that team's gains are worked out again, from its new squad. So a team that has just bought a death bowler needs the next one less. A player nobody bids for comes back in the accelerated round at his base price. Lots come in the set order of the official list (Data), in random order within a set (Assumption)."))

    X.append(h("How w, k and σ were set", 2))
    c = C[C.auction == 2026].set_index("model")
    pm, ts, nd, br = (c.loc[x] for x in ("Price model alone", "Today's simulator (price model, buyer by first gains)", "Named rivals by need, set on 2024", "Same setting, without the money in the room"))
    X.append(p("The 2024 and 2026 auctions were played again with the real squads, purses, slots and lots of those days. Ratings and prices used only data from before each auction. The setting was chosen on 2024 alone. Among settings no worse than a need share of zero on price and sale, it is the one that gives the true buyer the best chance. It was then tested on 2026. An early look at a few coarse settings, made to find faults, had shown both auctions; the form of the bid and the setting were then chosen on the 2024 figures alone."))
    X.append(t(["Measure on the 2026 auction", "Price model alone", "Round 2 simulator", "Each team by its own need (used)", "The same without the room factor h"], [
        ["Share of the purses spent (the real teams spent " + pc(nd.actual_share_of_money_spent) + ")"] + [pc(x.share_of_money_spent) for x in (pm, ts, nd, br)],
        ["Price and sale error per lot (₹ crore; lower is better)"] + [n(x.price_and_sale_error, 3) for x in (pm, ts, nd, br)], ["Error of the expected price, sold lots (₹ crore; lower)"] + [n(x.price_error_mean) for x in (pm, ts, nd, br)],
        ["Error of the median price, sold lots (₹ crore; lower)"] + [n(x.price_error_median) for x in (pm, ts, nd, br)], ["Rank correlation with the price paid (higher)"] + [n(x.rank_correlation, 3) for x in (pm, ts, nd, br)],
        ["Error of the chance of a sale (lower)"] + [n(x.sold_brier, 3) for x in (pm, ts, nd, br)], ["Chance given to the true buyer (an even chance is 0.100)"] + ["not given"] + [n(x.team_mean_chance, 3) for x in (ts, nd, br)]],
        [3426, 1400, 1400, 1400, 1400], range(1, 5), 22))
    g = BG[BG.group.str.contains("strongest")].set_index("auction")
    X.append(l([f"The rival model is within 1% of the price model on the first measure of accuracy, its expected price is closer ({n(nd.price_error_mean)} against {n(pm.price_error_mean)}), and it follows purses and squads. So it is kept.",
                f"The room factor was added on 4th December, 2026. Without it the simulated teams spent {pc(K['share_of_money_spent']['2024']['without_the_room_factor'])} of their money in 2024 and {pc(K['share_of_money_spent']['2026']['without_the_room_factor'])} in 2026. With it they spend {pc(K['share_of_money_spent']['2024']['simulated'])} and {pc(K['share_of_money_spent']['2026']['simulated'])}. The real teams spent {pc(K['share_of_money_spent']['2024']['real'])} and {pc(K['share_of_money_spent']['2026']['real'])}. "
                f"It costs a little accuracy: the price and sale error rises from {n(br.price_and_sale_error, 4)} to {n(nd.price_and_sale_error, 4)} on 2026. The other numbers of the setting were not changed.",
                f"The past auctions do not settle the share of need. 2024 fits best with {pc(GR.price_and_sale_error_2024.idxmin())} and 2026 with {pc(GR.price_and_sale_error_2026.idxmin())}. Over both together the shares from {pc(GR.index.min())} to {pc(GR.index.max())} lie within {pc(GR.both.max() / GR.both.min() - 1, 1)} of each other. The rule set beforehand chose {pc(s['w'])}, and it is kept.",
                f"So the engine was run again for RR with other shares. Every plan chosen keeps at least {int(SE.same_players_as_used.min())} of our six targets. Our plan gives up at most {n(-SE.gap_of_the_used_plan.min())} points against the best plan for each setting. The likely price of {SE.star.iloc[0]} moves between {cr(SE.star_price_here_cr.min())} and {cr(SE.star_price_here_cr.max())}.",
                f"The true buyer gets a {pc(nd.team_mean_chance, 1)} chance on average. An even chance is 10%. So the rival named as the one who beats us most often is a weak forecast.",
                f"Real teams spent {n(K['past_spend_over_simulated_spend']['2024'])} times as much as simulated ones in 2024 and {n(K['past_spend_over_simulated_spend']['2026'])} times in 2026. The {int(g.lots.iloc[0])} strongest players cost {n(g.price_factor[2024])} and {n(g.price_factor[2026])} times the simulated price. "
                f"So every plan is also played in a hot room, with market prices {n(K['hot_room_factor'])} times as high (Assumption)."]))

    X.append(h("How the plan is settled", 2))
    X.append(l(["The plan search proposes plans at expected prices.", "For each plan the simulator names the replacements, shares out the purse and plays the auction 2,000 times. The score of a plan is the average rise in our squad strength after the auction.",
                "What we paid when we won, and how often we won, go back to the plan search. It proposes plans again.", "This repeats until the best plan stays the same, at most five times."]))
    X.append(t(["Round", "Best plan so far", "Average gain", "Average spend"], [[str(x["repeat"]), x["players"], f"{n(x['mean_gain'])} (error {n(x['standard_error'])})", cr(x["mean_spend_cr"])] for x in J["rounds"]], [900, 4726, 1700, 1700], (2, 3), 22))
    q = J["summary"]
    new = R[R.plan == "New engine"].iloc[0]
    X.append(p(f"The plan would cost {cr(new.cost_at_expected_prices_cr)} if every target were sold at his average price. On average we spend {cr(q['spend'])}. Three things explain the gap. Many targets go unsold or at base in some auctions. We pay only what beats the second-highest bid. When a target goes above our limit, we do not pay at all and turn to his replacement."))

    X.append(h("Walk-away prices that fit the purse: worked example", 2))
    X.append(p("Each target has a walk-away price, which is his share of the purse. The walk-away prices of all targets never add up to more than the purse. Each one covers what we are likely to pay for him."))
    X.append(f("what we may bid = the smaller of his ceiling and (purse left − walk-away prices of the targets still to come)"))
    sp = J["split"]
    names = list(sp[0]["shares_cr"])
    X.append(t(["Walk-away prices (₹ crore)"] + [x["split"] for x in sp[:2]], [[k] + [n(x["shares_cr"][k]) for x in sp[:2]] for k in names] + [["Together"] + [n(x["total_cr"]) for x in sp[:2]], ["Average rise in squad strength"] + [n(x["mean_gain"], 3) for x in sp[:2]]], [3826, 2600, 2600], (1, 2), 22))
    X.append(p(f"The purse is {cr(J['purse_cr'])}. The engine starts from the same chance for every target. Then it moves money from one target to another, in smaller and smaller steps, as long as the replayed auctions gain from it. If saved money did not move on to the next target, the same walk-away prices would give {n(sp[2]['mean_gain'], 3)} and not {n(sp[0]['mean_gain'], 3)}."))
    X.append(h("Ceiling and break-even price: worked example", 2))
    X.append(p(f"The break-even price is the price above which buying the player leaves a weaker squad, on average, than losing him and going to the best men left. For {lim['player']} the replacements are {join(lim['replacements'])}. All 2,000 auctions are replayed with him bought at a given price, and once with him lost."))
    X.append(t(["If we have him at", "Average rise in squad strength", "Against losing him"], [[cr(x["price_cr"]), n(x["strength_if_we_have_him"], 3), n(x["strength_if_we_have_him"] - lim["strength_if_lost"], 3)] for x in lim["at_price"]] + [["we lose him", n(lim["strength_if_lost"], 3), n(0, 3)]], [3026, 3000, 3000], (0, 1, 2), 22))
    X.append(p(f"The break-even price is {cr(lim['break_even_cr'])}. Bidding that high adds almost nothing, because few auctions reach it. So the ceiling is the lowest limit that gives up at most 0.01 points. It is {cr(lim['ceiling_cr'])}. We go above his walk-away price of {cr(lim['walk_away_cr'])} only with money already saved, and never above the ceiling. The prices were set on the first 600 auctions; the table uses all 2,000."))
    X.append(t(["Ceiling", "Auctions in which the rivals stop below it", "Average rise in squad strength", "Average spend"], [[cr(x["limit_cr"]), pc(x["chance"], 1), n(x["mean_gain"], 3), cr(x["mean_spend_cr"])] for x in lim["limits"]], [2226, 2600, 2300, 1900], (0, 1, 2, 3), 22))

    X.append(h("One chance of winning", 2))
    X.append(f(f"chance from the rivals' bids = auctions with a price within his walk-away price ÷ auctions = {ch['auctions_within_limit']:,} ÷ {ch['auctions']:,} = {n(ch['chance_from_rival_bids'], 4)}"))
    X.append(p(f"The figure we quote for {lim['player']} is the one from the full simulation, {n(ch['chance_full_simulation'], 4)}. There, saved money may be used for him, the rivals react to what we buy, and our own purse and slots can run out."))

    X.append(h("Is it one engine? The tests", 2))
    ok = H.groupby("test", sort=False).passed.agg(["sum", "count"])
    words = {"1. Rivals off, no randomness": "Rivals off and no randomness: we buy the plan at base prices, and the squad strength equals the plan search's exactly", "2. Prices fixed at expected values": "Every price fixed at its expected value: the simulator gives the plan search's cost and gain exactly",
             "3. First-bid gains against the team gain table": "The gains behind each rival's first bid equal the team gain table, value for value", "4. No limit broken by any team": None, "Fast replay against full simulation": "The fast replay that sets the walk-away prices agrees with the full simulation",
             "5a. The same seed gives the same auctions": "The same seed gives the same auctions, sale by sale", "5b. 2,000 and 4,000 runs agree": "2,000 and 4,000 auctions agree within the simulation's own error",
             "4. No limit broken in any auction of the run": "No team breaks its purse, squad size, overseas places or slots in any auction", "6. Every check of the full run": "Every other check of the run passes"}
    X.append(t(["Test", "Squads that pass"], [[words.get(k, k), f"{int(r['sum'])} of {int(r['count'])}"] for k, r in ok.iterrows() if words.get(k, k)], [7226, 1800], (1,), 22))
    X.append(p("The six squads are Rajasthan Royals, Gujarat Titans, Punjab Kings, Delhi Capitals, a made-up squad with compulsory buys, and a squad with doubtful names. The details are in s10_market_engine/out/COHERENCE.md."))

    X.append(h("What changes for Rajasthan Royals", 2))
    nm = {"Submitted Round 2 plan, its own walk-away prices": "Submitted plan, its own walk-away prices", "Submitted Round 2 plan, walk-away prices set again": "Submitted plan, walk-away prices set again", "Round 2 method in squad mode": "Plan of the Round 2 method in squad mode", "New engine": "Plan of the joined engine"}
    X.append(t(["Plan, played in the joined engine", "Players", "Average gain", "Worst tenth", "Average spend"], [[nm[r.plan], r.players, n(r.new_gain), n(r.new_gain_worst_tenth), cr(r.new_spend_cr)] for r in R.itertuples()], [2226, 3300, 1100, 1100, 1300], (2, 3, 4), 20))
    X.append(p("The submitted Round 2 entry is not changed by this section."))
    X.append(h("Limits of the joined engine", 2))
    X.append(l(["The rival model rests on two past auctions, and they disagree on how much of a bid is need.", "The lot order within a set is an Assumption until the official sets are out.", "A rival's need is its rise in best-12 strength on our own ratings. Real teams use other views and other budgets.",
                "The rank after the auction uses our own ratings, which the plan was chosen to raise. It shows the size of the gain against the other squads. It is not a forecast of the league table."]))
    W.before_heading("Questions the judges may ask", "".join(X))
    W.after_text("SupeRR Selector Season 2, Round 2. As on 3rd December, 2026.", p(f"Second edition. Section {N_SECTION} is new and describes the joined engine, in which each team bids by its own need and purse. The other sections are as submitted in Round 2, apart from a pointer in section 8 and three new rows in each table at the end.", "center", 240))
    W.after_text("Across all runs, RR never spent more than the purse", p(f"Section {N_SECTION} describes the later engine, in which each named rival bids by its own need and purse."))
    W.add_rows("Questions the judges may ask", [
        ["Does each rival bid by its own need?", f"In the joined engine, yes. Need is {pc(s['w'])} of a bid and the market price is {pc(1 - s['w'])}. The share was set on the 2024 auction and tested on 2026. The past auctions do not settle the share, so the plan was also tested with other shares. It gives up at most {n(-SE.gap_of_the_used_plan.min())} points."],
        ["How do you know that the simulator and the plan search agree?", "We switch the rivals off and fix the prices. The simulator must then give the plan search's own cost and score exactly. It does, for all six test squads."],
        ["Why is the average spend so far below the cost at expected prices?", "The expected price is an average over sales. In many auctions a target goes unsold or at base. In others he goes above our limit, and we do not pay at all."]])
    W.add_rows("Symbols used", [["h", "Room factor: the rivals' money against the market value of the players still to come"], ["w, k, σ", "Share of need in a bid, rupees for a strength point as a multiple of money per open slot, and spread of the teams' opinions"], ["m, z, c", "Market price drawn in one auction, one team's opinion, and the expected second-largest opinion"], ["Break-even price", "The price above which the replacement, with the money saved, leaves the stronger squad"]])
    W.title("RR IPL 2027 model maths guide, second edition")
    W.save(NEW)
    txt = "\n".join(text_of(NEW))
    bad = [x for x in ("—", "–", "n't ", "None", "nan") if x in txt[txt.index("The joined engine"):]]
    good, why = office_com.call("word", NEW, NEW.with_suffix(".pdf"))
    pages = NEW.with_suffix(".pdf").with_name(NEW.stem + ".pdf.pages")
    print("written", NEW.name, "| pages", pages.read_text() if good else why, "| house style:", bad or "clean", "| text of the submitted guide kept:", all(x in txt for x in text_of(SRC) if len(x) > 20))
    pages.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
