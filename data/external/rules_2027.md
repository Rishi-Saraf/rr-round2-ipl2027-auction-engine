# IPL 2027 auction rules: two-source check

Checked on 2 December 2026 (night, IST). All amounts are in ₹ crore unless stated in ₹ lakh.

Status key: **PASS** = two independent sources agree. **WARN** = one source only, or sources are not specific to 2027. **FAIL** = sources conflict.

## Summary

| # | Rule | Value used | Status |
|---|---|---|---|
| a | Impact Player rule in IPL 2027 | Applies. The official 2025-27 regulations keep it for the whole 2025 to 2027 cycle | PASS |
| b | Overseas fee cap at the 2027 mini auction | ₹18 crore. A higher bid is taken in full from the buying team's purse; the player gets ₹18 crore and the excess goes to the BCCI player welfare fund | PASS (media only; BCCI text not seen) |
| c | Bid-increment ladder | ₹5 lakh up to ₹1 crore; ₹10 lakh from ₹1 crore to ₹2 crore; ₹20 lakh above ₹2 crore. Above ₹3 crore the step is at the auctioneer's discretion and never below ₹20 lakh | WARN |
| d | Overseas players in a playing XI | Maximum 4, Impact Player included | PASS |
| e | Squad size and overseas limit | Minimum 18, maximum 25, maximum 8 overseas | PASS |
| f | Auction date and venue | Wednesday 16 December 2026, ITC Grand Goa | PASS (start time: WARN) |

## (a) Impact Player rule: PASS

- Official: IPL Governing Council media advisory, 28 September 2024, item 8: "The Impact Player Regulation will continue for the 2025 to 2027 cycle." https://www.iplt20.com/news/article/ipl-governing-council-announces-tata-ipl-player-regulations-2025-27
- Media, 21 November 2026: "The Impact Player rule is expected to remain for IPL 2027, completing its approved three-season run in the 2025–27 cycle." https://sports.yahoo.com/articles/ipl-2027-auction-rules-explained-090001718.html
- Media (reports that the league will keep the rule for 2027): https://www.sportskeeda.com/cricket/news-ipl-retain-impact-rule-2027-season-multiple-franchises-raise-auction-planning-concern-reports
- Note: no separate 2027-only BCCI announcement was found. The 2024 regulation covers 2027, so the rule applies unless changed.

## (b) Overseas fee cap: PASS (two media sources; the BCCI regulation text itself was not found)

- Cap = the lower of the top retention slab (₹18 crore) and the highest price at the last mega auction (₹27 crore, Rishabh Pant, 2025). So the cap is ₹18 crore.
- A team may bid above ₹18 crore. The full winning bid comes off its purse. The player receives ₹18 crore. The excess goes to the BCCI player welfare fund.
- Source 1: https://sports.yahoo.com/articles/ipl-2027-auction-rules-explained-090001718.html (Cricket News, 21 Nov 2026)
- Source 2: https://www.ipl.com/cricket/news/ipl-2027-auction-rules-purse-limit-squad-size-amp-player-regulations/ (25 Nov 2026; worked example: bid ₹20 crore, player paid ₹18 crore, ₹20 crore deducted from purse)
- Also stated in: https://sports.yahoo.com/articles/ipl-2027-auction-date-players-124141951.html
- The ₹27 crore Pant price used in the formula is confirmed in `ipl_2025_mega_auction.csv` (iplt20.com and Wikipedia agree).

## (c) Bid-increment ladder: WARN

No 2027-specific source states the ladder. One media source describes it, and the official sale prices of 2025 and 2026 agree with it up to ₹3 crore.

| Price band | Step | Evidence |
|---|---|---|
| Up to ₹1 crore | ₹5 lakh | Firstpost; 0 exceptions in official 2025 and 2026 prices |
| ₹1 crore to ₹2 crore | ₹10 lakh | Firstpost; 0 exceptions |
| ₹2 crore to ₹3 crore | ₹20 lakh | Firstpost; 0 exceptions |
| Above ₹3 crore | ₹20 lakh or more, at the auctioneer's discretion (Firstpost: "usually ₹25 lakh after the ₹10 crore mark") | See data below |

- Media source: Firstpost, IPL 2024 auction rules, 18-19 Dec 2023: https://www.firstpost.com/firstcricket/sports-news/ipl-2024-auction-rules-player-sets-accelerated-round-explained-13513932.html
- Data check (official winning bids from https://www.iplt20.com/auction/2025/sold and https://www.iplt20.com/auction/2026/sold, players sold above base only):
  - 2025 mega auction (105 contested sales): every price up to ₹3 crore fits the 5/10/20 lakh bands. Between ₹3 crore and ₹4.80 crore all prices sit on a ₹20 lakh grid; from ₹5.25 crore upwards they sit on a ₹25 lakh grid (e.g. 5.25, 6.25, 10.75, 26.75). So in 2025 the step changed from ₹20 lakh to ₹25 lakh at about ₹5 crore.
  - 2026 mini auction (27 contested sales): every price up to ₹3 crore fits the 5/10/20 lakh bands. All 15 prices above ₹3 crore sit on a ₹20 lakh grid, including 14.20 and 25.20; none needs a ₹25 lakh step.
- Model advice (Data, not a rule): for the 2027 mini auction, use ₹20 lakh above ₹2 crore as the base case (as in the 2026 mini auction) and ₹25 lakh above ₹5 crore as the alternative case.

## (d) Overseas players in a playing XI: PASS

- Maximum 4 overseas players in a match; the Impact Player counts within the four.
- Source 1: https://sports.yahoo.com/articles/ipl-2027-auction-rules-explained-090001718.html ("Maximum in a match XI: 4 (Impact Player included)")
- Source 2: https://www.ipl.com/cricket/news/ipl-2027-auction-rules-purse-limit-squad-size-amp-player-regulations/ ("Overseas players in playing XI: 4")

## (e) Squad size and overseas limit: PASS

- Minimum 18, maximum 25 players; maximum 8 overseas.
- Source 1: https://sports.yahoo.com/articles/ipl-2027-auction-rules-explained-090001718.html
- Source 2: https://www.ipl.com/cricket/news/ipl-2027-auction-rules-purse-limit-squad-size-amp-player-regulations/
- Official consistency check: the BCCI tables show 184 retained + 66 open slots = 250 = 10 × 25, and 55 overseas retained + 25 overseas slots = 80 = 10 × 8. https://www.iplt20.com/news/article/1-220-players-feature-on-auction-register-for-tata-ipl-2027-player-auction
- No Right to Match cards at this mini auction (Yahoo rules article, ipl.com rules article and Sportstralia all agree).

## (f) Auction date and venue: PASS; start time WARN

- Date and venue: Wednesday 16 December 2026, ITC Grand Goa.
- Official source 1: BCCI retention advisory, 18 Nov 2026: "The TATA IPL Player Auction 2027 will take place on December 16, 2026, at ITC Grand Goa, starting at 11:00 AM IST." https://www.iplt20.com/news/article/tata-ipl-2027-player-retentions-announced
- Official source 2: https://www.iplt20.com/auction/2027 ("16 Dec 2026 11:00 am IST Goa")
- Media: Yahoo/Cricket News and ipl.com agree (date, venue, 11:00 AM IST).
- Conflict on start time: the Wikipedia page infobox says 14:30 IST (https://en.wikipedia.org/wiki/List_of_2027_Indian_Premier_League_personnel_changes). The BCCI advisory says 11:00 AM IST. Use 11:00 AM IST.

## Other facts found that the model depends on

| Item | Finding | Status |
|---|---|---|
| Purse per team | ₹130 crore for 2027; total salary cap ₹157 crore (official 2025-27 regulations item 3; Yahoo agrees) | PASS |
| Combined remaining purse | ₹295.60 crore in the BCCI advisory of 25 Nov 2026, but ₹297.95 crore in the BCCI advisory of 18 Nov 2026. The only team that differs is MI: ₹32.60 crore (18 Nov) against ₹30.25 crore (25 Nov). The iplt20.com auction page shows ₹30.25 crore for MI on its team tile but still carries ₹297.95 crore in its page description. Use the later figure (₹30.25 crore; total ₹295.60 crore), which matches PLAN.md | FAIL between two official releases; latest used |
| PBKS purse after Marco Jansen's IPL retirement (30 Nov 2026) | Reports say PBKS are expected to get his ₹7 crore back (purse ₹25.60 crore) and may get an extra overseas slot if the BCCI accepts. Not confirmed by the BCCI as of 2 Dec 2026. Sources: https://www.cricbuzz.com/cricket-news/141118/ipl-what-marco-jansens-withdrawal-means-for-pbks-purse-and-the-ipls-rulebook and https://sports.yahoo.com/cricket/articles/marco-jansen-retires-ipl-punjab-214800269.html | WARN: run PBKS at both ₹18.60 crore and ₹25.60 crore |
| Final auction list date | BCCI advisory of 25 Nov 2026: "The final Auction List, along with the player sets, will be released on Friday, 4 December 2026." An earlier Yahoo article said 3 December. Use 4 December | FAIL between sources; official used |
| Withdrawal ban | A player who is picked and then withdraws before the season is banned from the tournament and auction for 2 seasons (official regulations item 6). Yahoo reports this keeps Harry Brook and Ben Duckett out of the 2027 auction | PASS |
| Uncapped rule for Indians | Uncapped if no international starting XI appearance in the five calendar years before the season year, and no BCCI central contract (official regulations item 7). MyKhel and Cricket Times list 7 ex-India players registered as uncapped: Ishant Sharma, Nitish Rana, Navdeep Saini, Chetan Sakariya, Sandeep Warrier, Mayank Markande, Mandeep Singh | PASS |
| Register size | 1,220 registered (939 Indian, 281 overseas); 14 capped Indians, 170 capped internationals, 42 Associate, 127 uncapped Indians with IPL history, 798 other uncapped Indians, 69 uncapped overseas; 66 slots including 25 overseas (official 25 Nov advisory) | PASS (official) |
