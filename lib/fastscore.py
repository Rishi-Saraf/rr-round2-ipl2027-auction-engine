"""Vectorised re-implementation of the user's FastVenueScorer (greedy Best-12 with <= 4 overseas, then first-improvement
1-swap polish, 4 pitch types weighted by fixture mix). Same semantics and tie order; verified equal in s7 tests."""
from __future__ import annotations
import numpy as np
import pandas as pd

MAX_OS = 4


class FastScore:
    def __init__(self, U: pd.DataFrame, os_map: dict, skills, fw_arr, base_w, pitch_w, taus, topk_w):
        self.U = U
        self.skills = list(skills)
        self.idx = {int(p): i for i, p in enumerate(U.index)}
        self.M = U[self.skills].to_numpy(np.float64)
        self.os_map = os_map
        self.fw = np.asarray(fw_arr, np.float64)
        self.pitch_w = np.asarray(pitch_w, np.float64)  # (9, 4)
        self.taus = np.asarray(taus, np.float64)
        K = max(len(w) for w in topk_w)
        self.W = np.zeros((9, K))
        for j, w in enumerate(topk_w):
            self.W[j, :len(w)] = w
        self.K = K
        self._cache: dict = {}

    def _eval_many(self, sub: np.ndarray, w_vec: np.ndarray) -> np.ndarray:
        """sub: (m, s, 9) skill values of m candidate subsets of size s -> (m,) scores."""
        v = -np.sort(-sub, axis=1)
        s = v.shape[1]
        k = min(s, self.K)
        cap = np.einsum("msj,js->mj", v[:, :k, :], self.W[:, :k])
        return 100.0 * ((1.0 - np.exp(-cap / self.taus)) @ w_vec)

    def best_k(self, roster, w_vec, k_size=12):
        uniq = [int(p) for p in dict.fromkeys(roster) if int(p) in self.idx]
        mat = self.M[[self.idx[p] for p in uniq]]
        is_os = np.array([1 if self.os_map.get(p, False) else 0 for p in uniq], int)
        n = len(uniq); target = min(k_size, n)
        chosen: list[int] = []
        used = np.zeros(n, bool); os_cnt = 0
        for _ in range(target):
            ok = (~used) & ~((is_os == 1) & (os_cnt >= MAX_OS))
            cand = np.flatnonzero(ok)
            if len(cand) == 0:
                break
            base = mat[chosen] if chosen else np.zeros((0, 9))
            sub = np.concatenate([np.repeat(base[None], len(cand), 0), mat[cand][:, None, :]], axis=1)
            sc = self._eval_many(sub, w_vec)
            # original: strict '>' keeps the first maximum in index order
            bi = int(cand[int(np.argmax(sc))])
            chosen.append(bi); used[bi] = True; os_cnt += int(is_os[bi])
        cur = float(self._eval_many(mat[chosen][None], w_vec)[0])
        improved = True
        while improved:
            improved = False
            os_cnt = int(is_os[chosen].sum())
            cs = set(chosen)
            for pos, i_out in enumerate(list(chosen)):
                cand = np.array([i for i in range(n) if i not in cs and os_cnt - is_os[i_out] + is_os[i] <= MAX_OS], int)
                if len(cand) == 0:
                    continue
                base = mat[chosen]
                sub = np.repeat(base[None], len(cand), 0)
                sub[:, pos, :] = mat[cand]
                sc = self._eval_many(sub, w_vec)
                hit = np.flatnonzero(sc > cur + 1e-9)
                if len(hit):
                    i_in = int(cand[hit[0]])
                    chosen = chosen[:pos] + [i_in] + chosen[pos + 1:]
                    cur = float(sc[hit[0]]); improved = True
                    break
        return cur, [uniq[i] for i in chosen]

    def score(self, roster) -> float:
        key = tuple(sorted(set(int(p) for p in roster)))
        if key in self._cache:
            return self._cache[key]
        tot = 0.0
        for p in range(4):
            tot += self.fw[p] * self.best_k(list(key), self.pitch_w[:, p])[0]
        self._cache[key] = tot
        return tot

    def best12_union(self, roster):
        s = set()
        for p in range(4):
            s |= set(self.best_k(roster, self.pitch_w[:, p])[1])
        return sorted(s)


class FastObjective:
    """Availability-weighted objective on FastScore (same formula as lib/objective.py)."""

    def __init__(self, fs: FastScore, q_os: float, q_ind: float):
        self.fs, self.q_os, self.q_ind = fs, q_os, q_ind
        self._cache: dict = {}

    def expected(self, roster):
        key = tuple(sorted(set(int(p) for p in roster)))
        if key in self._cache:
            return self._cache[key]
        r = list(key)
        s = self.fs.score(r)
        loss = 0.0
        for m in self.fs.best12_union(r):
            loss += (self.q_os if self.fs.os_map.get(m, False) else self.q_ind) * (s - self.fs.score([x for x in r if x != m]))
        self._cache[key] = (s - loss, s)
        return self._cache[key]


def load_fast(state_path, extra_os=None, fixture_mix=None):
    import json
    import pickle
    st = pickle.load(open(state_path, "rb"))
    om = dict(st["os_map"])
    if extra_os:
        om.update({int(k): bool(v) for k, v in extra_os.items()})
    skills, fw, base_w, pitch_w, taus, topk = st["params"]
    if fixture_mix is not None:
        fw = np.asarray(fixture_mix, float) / np.sum(fixture_mix)
    fs = FastScore(st["U"], om, skills, fw, base_w, pitch_w, taus, topk)
    ab = json.load(open((__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/s4_squad_audit/out/absence_rates.json"))
    return FastObjective(fs, ab["overseas"]["absence_rate"], ab["indian"]["absence_rate"]), st
