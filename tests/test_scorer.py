"""The compiled scorer must give the same figures as FastScore and as the owner's original scorer."""
import numpy as np
import pandas as pd
import pytest

import rr_common as rc
from fastscore import load_fast
from fastscore_jit import load_jit
from objective import Objective

POOL = pd.read_csv(rc.V5 / "s7_optimiser" / "out" / "X4_main_three_lens_pool.csv")
EO = dict(zip(POOL.pid.astype(int), POOL.overseas.astype(bool)))
ENG = {"v5": rc.V5 / "s3_skills" / "out" / "engine_state_v5.pkl", "v42": rc.INPUTS / "engine" / "engine_state.pkl"}


def random_rosters(n, seed):
    rng = np.random.default_rng(seed)
    ids = POOL.pid.astype(int).to_numpy()
    out = []
    for i in range(n):
        if i % 3 == 0:
            out.append(list(rc.RR_IDS) + list(rng.choice(ids, int(rng.integers(0, 12)), replace=False)))
        elif i % 3 == 1:
            out.append(list(rng.choice(ids, int(rng.integers(13, 26)), replace=False)))
        else:
            out.append(list(rng.choice(ids, int(rng.integers(4, 14)), replace=False)))  # thin squads, sometimes under 12
    return [[int(x) for x in r] for r in out]


@pytest.mark.parametrize("eng", ["v5", "v42"])
def test_matches_fastscore(eng):
    fo, _ = load_fast(ENG[eng], extra_os=EO)
    js, _ = load_jit(ENG[eng], extra_os=EO)
    R = random_rosters(90, 11)
    E, S = js.many(R)
    for r, e, s in zip(R, E, S):
        e0, s0 = fo.expected(r)
        assert abs(e - e0) < 1e-9 and abs(s - s0) < 1e-9
        for p in range(4):  # the two sides may differ only by players who add exactly nothing, so compare the side's score
            side = js.best_k(r, p)[1]
            sub = fo.fs.M[[fo.fs.idx[x] for x in side]][None]
            s_side = float(fo.fs._eval_many(sub, fo.fs.pitch_w[:, p])[0])
            assert abs(s_side - fo.fs.best_k(sorted(set(r)), fo.fs.pitch_w[:, p])[0]) < 1e-9
            assert sum(fo.fs.os_map.get(x, False) for x in side) <= 4 and len(side) == min(12, len(side))


def test_matches_original_scorer():
    js, _ = load_jit(ENG["v5"], extra_os=EO)
    ob = Objective(ENG["v5"], extra_os=EO)
    R = random_rosters(6, 5)
    E, S = js.many(R)
    for r, e, s in zip(R, E, S):
        e0, s0 = ob.expected(r)
        assert abs(e - e0) < 1e-9 and abs(s - s0) < 1e-9


def test_rr_before_scores():
    for eng, e_ref, s_ref in [("v5", 61.676, 65.295), ("v42", 63.226, 67.053)]:
        js, _ = load_jit(ENG[eng], extra_os=EO)
        e, s = js.expected(list(rc.RR_IDS))
        assert round(e, 3) == e_ref and round(s, 3) == s_ref
