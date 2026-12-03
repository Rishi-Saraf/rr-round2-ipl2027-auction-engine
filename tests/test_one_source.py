"""One shared source: the plan search and the simulator must not keep their own copy of a rule, a constant, a price or a value."""
import ast
import re

import numpy as np

import ipl_rules as IR
import market as MK
import rr_common as rc
import squad_config as Q

LIB = rc.V5 / "lib"
ENGINE = sorted(LIB.glob("squad_*.py")) + [LIB / f for f in ("market.py", "market_sim.py", "market_engine.py", "fastscore_jit.py", "ipl_rules.py", "name_match.py")] + [rc.V5 / "run_squad_mode.py"]
PATHS = {"ROOT", "OUT"}  # folders, not rules


def constants(path):
    """Module-level names in capitals that are given a value here. A plain reference to another module's constant is not a second definition."""
    out = {}
    for n in ast.parse(path.read_text(encoding="utf8")).body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                names = [t] if isinstance(t, ast.Name) else [x for x in getattr(t, "elts", []) if isinstance(x, ast.Name)]
                for x in names:
                    if re.fullmatch(r"[A-Z][A-Z0-9_]+", x.id) and x.id not in PATHS and not isinstance(n.value, (ast.Attribute, ast.Name)):
                        out[x.id] = ast.unparse(n.value)
    return out


def test_no_constant_is_defined_twice():
    seen, twice = {}, []
    for f in ENGINE:
        for k in constants(f):
            if k in seen:
                twice.append(f"{k}: {seen[k]} and {f.name}")
            seen.setdefault(k, f.name)
    assert not twice, twice


def test_the_test_itself_finds_a_second_definition(tmp_path):
    f = tmp_path / "copy.py"
    f.write_text("import market as MK\nMIN_SQUAD = 18\nMAX_SQUAD = MK.MAX_SQUAD\n", encoding="utf8")
    assert constants(f) == {"MIN_SQUAD": "18"}


def test_only_the_shared_source_reads_the_rules():
    for f in ENGINE:
        s = f.read_text(encoding="utf8")
        if f.name in ("market.py", "ipl_rules.py"):
            continue
        assert "import ipl_rules" not in s, f.name
        code = chr(10).join(x.split("#")[0] for x in re.sub(r'""".*?"""', "", s, flags=re.S).splitlines() if not x.startswith("KEEPER_SHARE"))
        for lit in re.findall(r"(?<![\w.])0\.30?(?![\w])", code):
            raise AssertionError(f"{f.name} writes the minimum price ({lit}) instead of reading market.MIN_PRICE")
        if f.name in ("squad_search.py", "squad_sim.py", "squad_config.py", "squad_bench.py", "market_engine.py"):
            assert "import market as MK" in s, f.name


def test_both_sides_use_the_same_objects():
    assert Q.DEFAULTS["min_squad"] == MK.MIN_SQUAD == IR.MIN_SQUAD and Q.DEFAULTS["max_squad"] == MK.MAX_SQUAD == rc.MAX_SQUAD
    assert MK.next_bid is IR.next_bid and MK.snap_up is IR.snap_up and MK.snap_down is IR.snap_down
    for purse, held in [(27.05, 19), (8.75, 22), (39.5, 16), (4.0, 12), (45.0, 14)]:
        assert MK.max_bid(purse, MK.MIN_SQUAD, held) == round(IR.team_max_bid(purse, held), 2)


def test_bid_ladder_tables_are_the_ladder():
    up, down = MK.ladder_tables()
    for x in [0.30, 0.35, 0.95, 1.00, 1.25, 1.90, 2.00, 4.60, 12.00, 12.80, 41.8]:
        t = int(MK.to_ticks(x))
        assert MK.to_crore(up[t]) == round(IR.next_bid(x), 2), x
        assert MK.to_crore(down[t]) <= x and IR.on_ladder(float(MK.to_crore(down[t])), 0.0)
    assert np.allclose(MK.to_crore(MK.to_ticks([0.3, 1.25, 27.05])), [0.3, 1.25, 27.05])
