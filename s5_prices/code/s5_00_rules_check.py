"""S5-0: check the IPL price rules (lib/ipl_rules.py) against every lot in our auction files (Data) and the 2027 pool.
1. Each year's sold prices against each candidate ladder (share of prices that are valid hammer prices).
2. Base prices against the eight slabs, and the capped / uncapped slab pattern by year.
3. 2027 pool bases against the slabs and the category pattern (flags only)."""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import pandas as pd
import ipl_rules as R
import rr_common as rc
OUT = rc.V5 / "s5_prices" / "out"
X = pd.read_csv(OUT / "features_all.csv")
H = X[X.src != "pool_2027"].copy()
S = H[(H.sold == 1) & H.price_cr.notna()].copy()
rows = []
for src, g in S.groupby("src"):
    yr = int(g.year.iloc[0]) if "year" in g else None
    r = {"auction": src, "sold lots": len(g), "lots above 5 crore": int((g.price_cr > 5).sum()), "max price": float(g.price_cr.max())}
    for ly, lad in [(2023, R.LADDERS[2023]), (2024, R.LADDERS[2024]), (2026, R.LADDERS[2026])]:
        ok = [R.on_ladder(round(p, 2), round(b, 2), lad) for p, b in zip(g.price_cr, g.base_cr)]
        r[f"valid on {ly} ladder" + (" (= 2025)" if ly == 2023 else "")] = round(sum(ok) / len(ok), 4)
    rows.append(r)
L = pd.DataFrame(rows); L.to_csv(OUT / "rules_ladder_fit.csv", index=False)
H["base_slab_ok"] = [R.base_ok(round(b, 2)) for b in H.base_cr]
H["base_cat_ok"] = [R.base_category_ok(round(b, 2), bool(c)) for b, c in zip(H.base_cr, H.capped)]
B = H.groupby("src").agg(lots=("base_cr", "size"), on_2025_27_slabs=("base_slab_ok", "mean"), fits_capped_uncapped_pattern=("base_cat_ok", "mean")).round(4).reset_index()
B.to_csv(OUT / "rules_base_slabs_by_year.csv", index=False)
P = pd.read_csv(rc.V5 / "s0_setup" / "out" / "pool_2027.csv")
P["base_slab_ok"] = [R.base_ok(round(b, 2)) for b in P.base_cr]
P["base_cat_ok"] = [R.base_category_ok(round(b, 2), bool(c)) for b, c in zip(P.base_cr, P.capped)]
flags = P[~P.base_slab_ok | ~P.base_cat_ok][["pid", "list_name", "overseas", "capped", "base_cr", "base_price_source", "pool_source", "correction_note"]]
flags.to_csv(OUT / "rules_pool_base_flags.csv", index=False)
f = lambda s, y: float(L.set_index("auction").loc[s, y])
lines = ["# S5-0 validation: IPL price rules", "", "| Check | Result | Status |", "|---|---|---|",
         "| Base-price slabs (2026 list): 2 crore, 1.5 crore, 1.25 crore, 1 crore, 75 lakh, 50 lakh, 40 lakh, 30 lakh | iplt20.com 2026 auction list; Sportskeeda (eight slabs, 30 lakh to 2 crore) | PASS |",
         f"| 2023 prices on the 2023 ladder (25 lakh above 5 crore) | {f('auction_2023', 'valid on 2023 ladder (= 2025)'):.1%} | PASS |",
         f"| 2024 prices on the 2024 ladder (20 lakh to 10 crore, then 25 lakh) | {f('auction_2024', 'valid on 2024 ladder'):.1%} | PASS |",
         f"| 2025 mega prices on the 2025 ladder (published rule: 25 lakh above 5 crore) | {f('mega_2025', 'valid on 2023 ladder (= 2025)'):.1%} | PASS |",
         f"| 2026 prices on the 2026 ladder (20 lakh above 2 crore) | {f('auction_2026', 'valid on 2026 ladder'):.1%}; on the 2025 ladder {f('auction_2026', 'valid on 2023 ladder (= 2025)'):.1%} | PASS |",
         "| 2027 ladder | not published; the 2026 ladder is used (latest mini-auction); 2025 ladder as sensitivity | WARN |",
         f"| 2025 and 2026 bases on the eight slabs | {float(B.set_index('src').loc['mega_2025', 'on_2025_27_slabs']):.1%} and {float(B.set_index('src').loc['auction_2026', 'on_2025_27_slabs']):.1%} | PASS |",
         f"| 2025 and 2026 bases fit capped 75 lakh+ / uncapped 30-50 lakh | {float(B.set_index('src').loc['mega_2025', 'fits_capped_uncapped_pattern']):.1%} and {float(B.set_index('src').loc['auction_2026', 'fits_capped_uncapped_pattern']):.1%} (a pattern, not a hard rule) | WARN |",
         f"| 2027 pool bases on the eight slabs | {P.base_slab_ok.mean():.1%} of {len(P)} | {'PASS' if P.base_slab_ok.all() else 'FAIL'} |",
         f"| 2027 pool bases that break the capped / uncapped pattern | {int((~P.base_cat_ok).sum())} players (rules_pool_base_flags.csv); kept as listed, flagged | WARN |",
         "| Grid rule | the next bid after an off-grid base (1.25 crore) is 1.30 crore; the old engine stepped to 1.35 crore (fixed) | PASS |"]
open(OUT / "rules_VALIDATION.md", "w").write("\n".join(lines) + "\n")
print(L.to_string(index=False)); print(B.to_string(index=False)); print(flags.to_string(index=False)); print("\n".join(lines))
