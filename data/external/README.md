# External data: coverage and checks

Prepared on 2 December 2026 (IST) for the RR IPL 2027 auction entry. All amounts are in ₹ crore. No value was estimated: where no source gave a value, the cell is blank and the notes say why.

## Files

| File | Rows | What it holds |
|---|---|---|
| `ipl_2025_mega_auction.csv` | 182 | Every player sold at the 2025 mega auction (Jeddah, 24-25 Nov 2024) |
| `ipl_2025_retentions.csv` | 46 | Retentions announced on 31 Oct 2024, with salary |
| `ipl_2027_register_check.csv` | 96 | Pool rows checked against the 2027 register reports, plus 2026 team and contract for released players |
| `ipl_2027_released_traded.csv` | 103 | All 89 players released for 2027 (official list) and 14 traded players |
| `rules_2027.md` | 6 rules + 7 related facts | PASS / WARN / FAIL check of the 2027 auction rules |
| `ipl_2022_mega_auction.csv` | 204 | Every player sold at the 2022 mega auction (Bengaluru, 12-13 Feb 2022) |

## 1. IPL 2025 mega auction (182 rows)

- Source 1: official sold list, https://www.iplt20.com/auction/2025/sold (team, role, capped label, base, winning bid).
- Source 2: Wikipedia, List of 2025 IPL personnel changes (180 rows). For the 2 players missing from Wikipedia (Moeen Ali, KKR, ₹2.00 crore; Satyanarayana Raju / Venkata Satyanarayana Penmetsa, MI, ₹0.30 crore) Hindustan Times is source 2.
- Third check on prices: Jagran Josh squad tables and Hindustan Times (in `source_3`).
- Result: **182 of 182 prices agree between two sources.** Totals match published figures: ₹639.15 crore spent, 62 overseas, 8 RTM uses, 97 capped and 85 uncapped buys, team counts as in the Wikipedia summary.
- Third-source typos (two main sources agree, noted only): HT shows Harry Brook ₹6.00 crore, Arshad Khan ₹1.10 crore and Lizaad Williams ₹0.30 crore; Jagran shows Nathan Ellis ₹1.25 crore and Kwena Maphaka ₹0.75 crore.
- Base price conflicts (4): Mahipal Lomror, Nathan Ellis, Lungi Ngidi, Karim Janat. Wikipedia differs; iplt20 and Hindustan Times agree, so the iplt20 value is used.
- `capped` = status at the auction (Wikipedia set or category, and Jagran squad table, agree for all 182). The iplt20 page now labels 7 of these players "Capped" (Naman Dhir, Anshul Kamboj, Yash Thakur, Ashok Sharma, Suryansh Shedge, Manav Suthar, Prince Yadav); this is noted per row and not used.
- `rtm_used`: Wikipedia † marks and Jagran squad table agree for 181. Shamar Joseph (LSG): Jagran does not mark RTM, but the LSG official day-2 report and Rediff confirm RTM; set True.
- `overseas` comes from the country in Wikipedia (HT for the 2 missing players) and agrees with Jagran for all rows.

## 2. IPL 2025 retentions (46 rows)

- Wikipedia retained tables and Jagran Josh retained tables agree on all 46 salaries (total ₹543.25 crore).
- Note: this is the player salary, not the purse deduction. Purse deductions were slab-based, so for some teams they differ from the salary.

## 3. IPL 2027 register check (96 rows)

Scope: the 88 pool rows with `base_price_source == provisional` and (released_2026 or expected_capped or base ≥ ₹0.75 crore), plus the 14 named players (6 of the named were already in the 88; Esakkimuthu A and Tejasvi Singh are in the pool).

The BCCI has **not** published player-level base prices yet. Its media advisory of 25 Nov 2026 says the final Auction List with sets comes out on **Friday 4 December 2026**. So the base prices here are the ones reported by media from the 25 Nov register.

- `found = True` (8 rows) only where at least two media lists (ipl.com, Sportstralia, Yahoo/Cricket News) report the same base price: Avesh Khan 2.00, Deepak Chahar 2.00, Trent Boult 2.00, Matheesha Pathirana 2.00, Wanindu Hasaranga 2.00, William O'Rourke 2.00, Kusal Mendis 1.00, Umran Malik 0.75. Column `base_status` explains the rest: 46 rows are listed with base "TBA", 42 rows are not reported at all.
- **Pool correction (base):** William O'Rourke is reported at ₹2.00 crore by three sources; the pool has ₹1.00 crore.
- **Pool correction (capped):** MyKhel and Cricket Times both list 7 ex-India players who registered as UNCAPPED under the five-year rule. Four are marked capped in the pool: Ishant Sharma, Mayank Markande, Chetan Sakariya, Navdeep Saini. Nitish Rana is also uncapped (the pool already has him uncapped). The official rule text (2025-27 regulations, item 7) supports this.
- Only 14 Indians are capped on the register (BCCI count; names from MyKhel, matching the Indian names in the ipl.com price bands). K.S. Bharat is not among them; his register status is unconfirmed.
- **Pool correction (eligibility):** Ben Duckett is in the pool as a 2026 release, but he is not on the official 2027 release list. He withdrew from IPL 2026 after DC bought him; PTI (ThePrint), Deccan Herald and Yahoo/Cricket News report the two-season ban, and Yahoo says this keeps him (and Harry Brook) out of the 2027 auction. Treat as ineligible.
- 41 overseas "expected_capped" rows (for example Bracewell, Dawson, Atkinson, Jamie Smith, Joshua Little) are not in the ₹1 crore-and-above overseas lists that Yahoo/Cricket News, ipl.com and Sportstralia print. So their base is below ₹1 crore or they are not registered (Yahoo names Taskin Ahmed, Tanzim Hasan Sakib and Shoriful Islam as registered, without a price). The pool value of ₹1.00 crore for 20 of them is not supported. Their `source_1`/`source_2` show the lists checked (evidence of absence).
- Joshua Little and Esakkimuthu A: no register report found.
- Released players: 49 target rows are on the official release list, with `team_2026` and `contract_2026_cr` from the official PDF. Sportskeeda agrees on team and price, and Cricbuzz on team, for all except Blessing Muzarabani (official ₹1.50 crore, Sportskeeda ₹0.75 crore; official kept). Where the player was bought at the 2026 auction, the 2026 winning bid on iplt20.com matches the release salary in every case checked.
- `official_overseas` is taken from the asterisk in the official release PDF, except for RR and RCB, where the PDF marks every name with an asterisk; those are left blank.

## 4. Released and traded players for 2027 (103 rows)

- 89 releases from the official PDF (team assigned by block order and confirmed by Sportskeeda and Cricbuzz membership). 88 of 89 agree on team and price with Sportskeeda; the exception is Muzarabani (above).
- 14 traded players: trade and destination agree between the Wikipedia trade table and the (T) markers in the BCCI retention advisory. The trade salary comes from Wikipedia only (WARN); Sportskeeda gives different trade-out figures for four players (noted).

## 5. Rules (see `rules_2027.md`)

PASS: Impact Player applies in 2027; overseas fee cap ₹18 crore with the full bid charged to the purse; maximum 4 overseas in the XI; squad 18 to 25 with maximum 8 overseas; date and venue (16 Dec 2026, ITC Grand Goa).
WARN: bid-increment ladder (no 2027 source; 2026 mini-auction prices show ₹20 lakh steps all the way above ₹2 crore, while the 2025 mega auction moved to ₹25 lakh steps from about ₹5 crore); start time (BCCI 11:00 AM IST against Wikipedia 14:30 IST); PBKS purse after Marco Jansen's retirement (may rise from ₹18.60 to ₹25.60 crore, not confirmed).
FAIL (resolved by using the later official figure): combined purse ₹297.95 crore (18 Nov advisory) against ₹295.60 crore (25 Nov advisory); the difference is MI, ₹32.60 against ₹30.25 crore.

## 6. IPL 2022 mega auction (204 rows)

- Source 1: https://www.iplt20.com/auction/2022/sold. Source 2: Wikipedia, List of 2022 IPL personnel changes. Third check: Hindustan Times auction page.
- 202 of 204 prices agree between iplt20 and Wikipedia. For the other 2 (Aneeshwar Gautam ₹0.20 crore, Ashok Sharma ₹0.55 crore) Hindustan Times agrees with iplt20, so HT is source 2. **All 204 rows have two agreeing sources.** Totals match published figures: ₹551.70 crore, 67 overseas.
- Base price conflicts between iplt20 and Wikipedia: 11 rows. For Deepak Hooda a News18 report says his base was raised to ₹75 lakh before the auction, so 0.75 is used; for the other 10 the iplt20 value is kept and the conflict is noted.
- No RTM cards were used in the 2022 mega auction, so `rtm_used` is False for all rows.

## Known gaps

1. Official 2027 base prices, sets and final capped status are due on 4 Dec 2026, after this work. Re-run the register check against the final list then.
2. Overseas capped status for 2027 is not stated by any source found; `official_capped` is blank for overseas rows.
3. Trade salaries for 2027 rest on one source.
4. Second-hand media lists for the 2027 register may share one upstream source (ESPNcricinfo/Sky Sports); they were treated as two sources only where the outlets differ.
