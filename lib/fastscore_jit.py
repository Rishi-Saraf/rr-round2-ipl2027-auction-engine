"""Compiled, multi-core version of lib/fastscore.py (Model). Same rules, same tie order, same figures.

Rules kept from FastScore: greedy Best-12 with at most `max_os` overseas, then first-improvement one-for-one swaps; four pitch
types weighted by the fixture mix; availability loss = sum over the Best-12 union of (absence rate x score lost without him).
What is different is only the arithmetic path: a candidate changes the score only through the departments where he enters the
top few, so the other departments are not computed again. tests/test_scorer.py checks it against FastScore and against the
owner's original scorer on random squads."""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import numpy as np
from numba import njit, prange

ROOT = Path(os.environ.get("RR_ROOT") or Path(__file__).resolve().parents[1])
NJ = 9


@njit(cache=True)
def _cap_with(top, m, k, W, y):
    """Weighted sum of the k largest of (sorted top[0:m] plus y)."""
    c = 0.0
    t = 0
    placed = False
    for r in range(k):
        if not placed and (t >= m or y > top[t]):
            v = y
            placed = True
        elif t < m:
            v = top[t]
            t += 1
        else:
            break
        c += v * W[r]
    return c


@njit(cache=True)
def _best(M, isos, idx, n, skip, W, kl, taus, w, maxos, size, chosen, touched):
    """Best `size` of the roster idx[0:n] (position `skip` left out). Fills chosen; returns (score, number chosen)."""
    K = W.shape[1]
    navail = n - (1 if skip >= 0 else 0)
    tgt = min(size, navail)
    used = np.zeros(n, np.bool_)
    srt = np.zeros((NJ, size + 1))
    term = np.zeros(NJ)
    m = 0
    osc = 0
    for _ in range(tgt):
        bi = -1
        bs = -1e300
        for i in range(n):
            if i == skip or used[i] or (isos[idx[i]] == 1 and osc >= maxos):
                continue
            s = 0.0
            for j in range(NJ):
                x = M[idx[i], j]
                k = kl[j]
                if x == 0.0 or (m >= k and x <= srt[j, k - 1]):
                    t = term[j]
                else:
                    t = 1.0 - np.exp(-_cap_with(srt[j], m, k, W[j], x) / taus[j])
                s += t * w[j]
            if s > bs:
                bs = s
                bi = i
        if bi < 0:
            break
        chosen[m] = bi
        used[bi] = True
        touched[bi] = True
        osc += isos[idx[bi]]
        for j in range(NJ):
            x = M[idx[bi], j]
            k = kl[j]
            if not (x == 0.0 or (m >= k and x <= srt[j, k - 1])):
                term[j] = 1.0 - np.exp(-_cap_with(srt[j], m, k, W[j], x) / taus[j])
            p = m
            while p > 0 and srt[j, p - 1] < x:
                srt[j, p] = srt[j, p - 1]
                p -= 1
            srt[j, p] = x
        m += 1
    cur = 0.0
    for j in range(NJ):
        cur += term[j] * w[j]
    cur *= 100.0
    red = np.zeros((NJ, K + 1))
    tred = np.zeros(NJ)
    improved = m > 0
    while improved:
        improved = False
        osc = 0
        for a in range(m):
            osc += isos[idx[chosen[a]]]
        for pos in range(m):
            out = chosen[pos]
            for j in range(NJ):  # the top k without the man going out, and the department score without him
                xo = M[idx[out], j]
                k = kl[j]
                skipped = False
                r = 0
                for a in range(m):
                    if not skipped and srt[j, a] == xo:
                        skipped = True
                        continue
                    if r >= k:
                        break
                    red[j, r] = srt[j, a]
                    r += 1
                c = 0.0
                for a in range(r):
                    c += red[j, a] * W[j, a]
                if xo == 0.0 or (m > k and xo < srt[j, k - 1]):
                    tred[j] = term[j]
                else:
                    tred[j] = 1.0 - np.exp(-c / taus[j])
            for i in range(n):
                if i == skip or used[i] or osc - isos[idx[out]] + isos[idx[i]] > maxos:
                    continue
                s = 0.0
                for j in range(NJ):
                    x = M[idx[i], j]
                    k = kl[j]
                    if x == 0.0 or (m - 1 >= k and x <= red[j, k - 1]):
                        t = tred[j]
                    else:
                        t = 1.0 - np.exp(-_cap_with(red[j], min(m - 1, k), k, W[j], x) / taus[j])
                    s += t * w[j]
                s *= 100.0
                if s > cur + 1e-9:
                    used[out] = False
                    used[i] = True
                    touched[i] = True
                    chosen[pos] = i
                    cur = s
                    for j in range(NJ):
                        for a in range(m):
                            x = M[idx[chosen[a]], j]
                            p = a
                            while p > 0 and srt[j, p - 1] < x:
                                srt[j, p] = srt[j, p - 1]
                                p -= 1
                            srt[j, p] = x
                        c = 0.0
                        for a in range(min(m, kl[j])):
                            c += srt[j, a] * W[j, a]
                        term[j] = 1.0 - np.exp(-c / taus[j])
                    improved = True
                    break
            if improved:
                break
    return cur, m


@njit(cache=True)
def _expected(M, isos, idx, n, W, kl, taus, pw, fw, qo, qi, maxos, size):
    chosen = np.zeros(size, np.int64)
    union = np.zeros(n, np.bool_)
    touched = np.zeros((4, n), np.bool_)
    sp = np.zeros(4)
    s = 0.0
    for p in range(4):
        sp[p], m = _best(M, isos, idx, n, -1, W, kl, taus, pw[p], maxos, size, chosen, touched[p])
        s += fw[p] * sp[p]
        for a in range(m):
            union[chosen[a]] = True
    dummy = np.zeros(n, np.bool_)
    loss = 0.0
    for i in range(n):
        if not union[i]:
            continue
        s2 = 0.0
        for p in range(4):
            if touched[p, i]:
                v, _ = _best(M, isos, idx, n, i, W, kl, taus, pw[p], maxos, size, chosen, dummy)
            else:
                v = sp[p]  # he never entered the side on this pitch, so it is the same side without him
            s2 += fw[p] * v
        loss += (qo if isos[idx[i]] == 1 else qi) * (s - s2)
    return s - loss, s


@njit(parallel=True, cache=True)
def _expected_batch(M, isos, IDX, LEN, W, kl, taus, pw, fw, qo, qi, maxos, size, need_expected):
    B = IDX.shape[0]
    E = np.zeros(B)
    S = np.zeros(B)
    for b in prange(B):
        n = LEN[b]
        if need_expected:
            e, s = _expected(M, isos, IDX[b], n, W, kl, taus, pw, fw, qo, qi, maxos, size)
            E[b] = e
            S[b] = s
        else:
            chosen = np.zeros(size, np.int64)
            t = np.zeros(n, np.bool_)
            tot = 0.0
            for p in range(4):
                v, _ = _best(M, isos, IDX[b], n, -1, W, kl, taus, pw[p], maxos, size, chosen, t)
                tot += fw[p] * v
            S[b] = tot
            E[b] = tot
    return E, S


class JitScore:
    """Squad strength score (0 to 100), full strength and with the availability allowance, for many squads at once."""

    def __init__(self, U, os_map, params, q_os, q_ind, fixture_mix=None, max_os=4, size=12):
        skills, fw, _, pitch_w, taus, topk = params
        self.skills = list(skills)
        self.pids = [int(p) for p in U.index]
        self.row = {p: i for i, p in enumerate(self.pids)}
        self.M = np.ascontiguousarray(U[self.skills].to_numpy(np.float64))
        self.os_map = {int(k): bool(v) for k, v in os_map.items()}
        self.isos = np.array([1 if self.os_map.get(p, False) else 0 for p in self.pids], np.int64)
        K = max(len(t) for t in topk)
        self.W = np.zeros((NJ, K))
        for j, t in enumerate(topk):
            self.W[j, :len(t)] = t
        self.kl = np.array([len(t) for t in topk], np.int64)
        self.topk = [np.asarray(t, float) for t in topk]
        self.taus = np.asarray(taus, np.float64)
        self.pitch_w = np.asarray(pitch_w, np.float64)
        self.pw = np.ascontiguousarray(self.pitch_w.T)
        self.set_mix(fw if fixture_mix is None else np.asarray(fixture_mix, float) / np.sum(fixture_mix))
        self.q_os, self.q_ind, self.max_os, self.size = float(q_os), float(q_ind), int(max_os), int(size)
        self._cache: dict = {}

    def set_mix(self, fw):
        self.fw = np.asarray(fw, np.float64)
        self._cache = {}

    def _pack(self, rosters):
        rows = [[self.row[p] for p in sorted({int(x) for x in r}) if p in self.row] for r in rosters]
        L = np.array([len(r) for r in rows], np.int64)
        I = np.zeros((len(rows), max(1, int(L.max()) if len(L) else 1)), np.int64)
        for b, r in enumerate(rows):
            I[b, :len(r)] = r
        return I, L

    def many(self, rosters, full_only=False):
        """(score with availability allowance, full-strength score) for a list of rosters."""
        if not len(rosters):
            return np.zeros(0), np.zeros(0)
        I, L = self._pack(rosters)
        return _expected_batch(self.M, self.isos, I, L, self.W, self.kl, self.taus, self.pw, self.fw, self.q_os, self.q_ind,
                               self.max_os, self.size, not full_only)

    def expected(self, roster):
        key = tuple(sorted({int(x) for x in roster}))
        if key not in self._cache:
            e, s = self.many([key])
            self._cache[key] = (float(e[0]), float(s[0]))
        return self._cache[key]

    def score(self, roster):
        return float(self.many([roster], full_only=True)[1][0])

    def best_k(self, roster, pitch):
        """(score, player IDs) of the best side on one pitch type."""
        I, L = self._pack([roster])
        ch = np.zeros(self.size, np.int64)
        t = np.zeros(int(L[0]), np.bool_)
        s, m = _best(self.M, self.isos, I[0], int(L[0]), -1, self.W, self.kl, self.taus, self.pw[pitch], self.max_os, self.size, ch, t)
        return float(s), [self.pids[I[0][c]] for c in ch[:m]]

    def capacities(self, roster):
        """Fixture-weighted rating of the roster in each of the nine departments (as in s7_after_benchmark.py)."""
        cap = np.zeros(NJ)
        for p in range(4):
            _, ids = self.best_k(roster, p)
            X = self.M[[self.row[i] for i in ids]]
            for j in range(NJ):
                v = np.sort(X[:, j])[::-1]
                k = min(len(v), len(self.topk[j]))
                cap[j] += self.fw[p] * float(v[:k] @ self.topk[j][:k])
        return cap


def absence_rates(root=ROOT):
    ab = json.load(open(Path(root) / "s4_squad_audit" / "out" / "absence_rates.json", encoding="utf8"))
    return ab["overseas"]["absence_rate"], ab["indian"]["absence_rate"]


def load_jit(state_path, extra_os=None, fixture_mix=None, max_os=4, root=ROOT):
    st = pickle.load(open(state_path, "rb"))
    om = {int(k): bool(v) for k, v in st["os_map"].items()}
    if extra_os:
        om.update({int(k): bool(v) for k, v in extra_os.items()})
    qo, qi = absence_rates(root)
    return JitScore(st["U"], om, st["params"], qo, qi, fixture_mix=fixture_mix, max_os=max_os), st
