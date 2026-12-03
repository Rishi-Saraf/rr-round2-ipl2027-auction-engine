"""Availability-weighted squad objective (Model).

E[S](roster) = S_full - sum_i q_i * (S_full - S_without_i), over every player who is in the Best 12 on any pitch type.
S is the fixture-weighted 4-pitch Best-12 score from the user's engine. q_i is the per-match absence rate of a first-choice
player: 0.1515 Indian, 0.1929 overseas (IPL 2024-26, s4_squad_audit/out/absence_rates.json). First-order approximation:
two starters missing the same match is ignored (Assumption).
"""
from __future__ import annotations
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import rr_common as rc  # noqa: E402

if str(rc.ENGINE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(rc.ENGINE_SCRIPTS))
from rr_role_cluster_pipeline_p2 import FastVenueScorer  # noqa: E402


class Objective:
    def __init__(self, state_path: str | Path | None = None, extra_os: dict | None = None, fixture_mix=None):
        st = pickle.load(open(state_path or rc.INPUTS / "engine" / "engine_state.pkl", "rb"))
        self.U = st["U"]
        self.os_map = dict(st["os_map"])
        if extra_os:
            self.os_map.update({int(k): bool(v) for k, v in extra_os.items()})
        self.sc = FastVenueScorer(self.U, self.os_map, *st["params"])
        if fixture_mix is not None:
            fw = np.asarray(fixture_mix, float)
            self.sc.fw_arr = fw / fw.sum()
        ab = json.load(open(rc.V5 / "s4_squad_audit" / "out" / "absence_rates.json"))
        self.q_os, self.q_ind = ab["overseas"]["absence_rate"], ab["indian"]["absence_rate"]
        self._cache: dict[tuple, tuple[float, float]] = {}

    def full(self, roster) -> float:
        return self.sc.score_14games([int(p) for p in roster])

    def best12_union(self, roster) -> list[int]:
        s = set()
        for p in range(4):
            s |= set(self.sc.best_k_for_weights([int(x) for x in roster], self.sc.pitch_w[:, p])[1])
        return sorted(s)

    def expected(self, roster) -> tuple[float, float]:
        """Returns (expected score with absences, full-strength score)."""
        key = tuple(sorted(set(int(p) for p in roster)))
        if key in self._cache:
            return self._cache[key]
        r = list(key)
        s_full = self.full(r)
        loss = 0.0
        for m in self.best12_union(r):
            q = self.q_os if self.os_map.get(m, False) else self.q_ind
            loss += q * (s_full - self.full([x for x in r if x != m]))
        out = (s_full - loss, s_full)
        self._cache[key] = out
        return out
