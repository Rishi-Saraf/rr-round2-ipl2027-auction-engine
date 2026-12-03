"""S5 step 3: two-stage price model, leak-free backtest on the 2026 auction, final fit, 2027 predictions.

Stage 1  P(sold): logistic regression (L2) vs boosted classifier (chosen by year-grouped CV AUC). Calibrated so
         that the expected number of buys = training fill rate x open slots (slots are known before the auction).
Stage 2  price if sold = TWO-PART (hurdle) model, as requested by the Lead on 02.12.2026:
         Part A  p_above_base = P(price > base | sold)
         Part B  log price of contested lots (above base) = mu(x) + e, e from 5-fold out-of-fold residuals
         Mixture quantile tau: base if tau <= 1 - pA, else the contested quantile at (tau - (1 - pA)) / pA,
         floored at one bid step above base. Mean = (1 - pA) * base + pA * E[contested price].
         Part kinds: 'linear' (logistic + ridge), 'tree' (boosted, monotone), 'avg' (average of both);
         chosen by year-grouped CV (2023 <-> 2024) on mean pinball loss in log price.
         Demand: price_adj = base + (price - base) * pps_ref / pps_year (purse per open slot; Data: mean sold
         price / pps = 0.88, 0.94, 0.91 in 2023, 2024, 2026).
         Base-free variant (rows whose 2027 base is unverified): part A and B without base features; part B
         target log(price_adj / minimum base); the at-base mass sits at the provisional base.
         Earlier single-equation candidates (linear quantile regression, boosted quantile regression and their
         ensemble) are kept in the backtest table for comparison.
Backtest train 2023 + 2024 (+ 2025 mega-auction sold rows for stage 2), test on the 2026 auction.
Final    refit on 2023, 2024, 2026 (+ mega) and predict every 2027 pool row.

Usage: python3 -I s5_03_model.py <rr_v5_root>
"""
import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, QuantileRegressor, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import ipl_rules as IR
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))))
sys.path.insert(0, str(ROOT / "lib"))
import rr_common as rc  # noqa: E402

OUT = ROOT / "s5_prices" / "out"
QS = [0.10, 0.25, 0.50, 0.75, 0.90]
QN = ["q10", "q25", "q50", "q75", "q90"]
SEED = 20261202

BASE_F = ["log_base_rel", "is_min_base"]
ATTR_F = ["overseas", "capped_model", "r_bowl", "r_ar", "r_wk", "age", "young"]
LP_F = ["lp_known", "lp_ratio", "log_lp", "lp_ret", "prev_unsold"]
PERF_F = ["m_ipl", "m_ipl_prev", "m_t20i_full", "m_t20i_assoc", "m_dom", "value_w", "ipl_value", "bat_raa_rate",
          "bowl_rs_rate", "bat_balls_w", "bowl_legal_w", "days_since_last", "in_pack_window"]
FEATS = BASE_F + ATTR_F + LP_F + PERF_F
FEATS_BF = [f for f in FEATS if f not in BASE_F + ["lp_ratio"]]   # base-free
MONO = {"log_base_rel": 1, "lp_ratio": 1, "log_lp": 1, "m_ipl": 1, "m_t20i_full": 1, "value_w": 1, "ipl_value": 1,
        "days_since_last": -1}
LOG1P = ["bat_balls_w", "bowl_legal_w", "m_t20i_full", "m_t20i_assoc", "m_dom", "m_ipl", "m_ipl_prev"]


def prep(X):
    X = X.copy()
    minb = X.groupby("src").base_cr.transform("min")
    X["minbase"] = minb
    X["log_base_rel"] = np.log(X.base_cr / minb)
    X["is_min_base"] = (X.base_cr <= minb + 1e-9).astype(int)
    X["r_bowl"] = (X.role == "Bowler").astype(int)
    X["r_ar"] = (X.role == "All-Rounder").astype(int)
    X["r_wk"] = (X.role == "Wicketkeeper").astype(int)
    X["age"] = X.age.fillna(X.age.median())
    X["young"] = (X.age < 23).astype(int)
    X["lp_known"] = X.lp.notna().astype(int)
    X["lp_ratio"] = np.where(X.lp.notna(), np.log(np.maximum(X.lp, 0.05) / X.base_cr), 0.0)
    X["log_lp"] = np.where(X.lp.notna(), np.log(np.maximum(X.lp, 0.05) / minb), 0.0)
    X["lp_ret"] = X.lp_type.isin(["retention", "trade_contract"]).astype(int)
    X["prev_unsold"] = (X.n_prev_unsold > 0).astype(int)
    X["m_dom"] = X.m_dom_a + X.m_dom_b
    # pedigree flag for pricing: capped now OR capped at an earlier mega auction (five-year-rule uncapped players such
    # as Nitish Rana keep their pedigree; the official uncapped flag is kept in the outputs)
    X["capped_model"] = ((X.capped == 1) | (X.capped_before.fillna(0) == 1)).astype(int)
    return X


def approx_mean(P, base):
    """Approximate mean of the price-if-sold distribution: trapezoid over the quantile function through
    (0, base), (0.1, q10) ... (0.9, q90), (1, q90 + slope(q75->q90) * 0.1)."""
    taus = np.array([0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0])
    top = P[:, 4] + (P[:, 4] - P[:, 3]) / 0.15 * 0.10
    Q = np.column_stack([np.minimum(base, P[:, 0]), P, top])
    return np.trapezoid(Q, taus, axis=1)


def lin_matrix(X, feats, scaler=None):
    Z = X[feats].copy().astype(float)
    if "m_ipl_prev" in Z:
        Z["m_ipl_prev"] = Z.m_ipl_prev.fillna(Z.m_ipl)   # 2023 rows: season before the pack -> persistence
    for c in ["value_w", "ipl_value"]:
        if c in Z:
            Z[c] = np.sign(Z[c]) * np.log1p(np.abs(Z[c]))
    for c in LOG1P:
        if c in Z:
            Z[c] = np.log1p(Z[c])
    if scaler is None:
        scaler = StandardScaler().fit(Z)
    Zs = pd.DataFrame(scaler.transform(Z), columns=Z.columns, index=Z.index).clip(-4, 4)
    return Zs, scaler


def tree_matrix(X, feats):
    T = X[feats].astype(float).copy()
    if "m_ipl_prev" in T:
        T["m_ipl_prev"] = T.m_ipl_prev.fillna(-1.0)
    return T


def adj_price(df, pps_ref):
    return df.base_cr + (df.price_cr - df.base_cr) * pps_ref / df.pps


def unadj(base, p_adj, pps, pps_ref):
    return base + (p_adj - base) * pps / pps_ref


class LinQR:
    def __init__(self, feats=FEATS, alpha=0.02):
        self.feats, self.alpha, self.name = feats, alpha, "linear_qr"

    def fit(self, X, y):
        Z, self.sc = lin_matrix(X, self.feats)
        self.m = {q: QuantileRegressor(quantile=q, alpha=self.alpha, solver="highs").fit(Z, y) for q in QS}
        return self

    def predict(self, X):
        Z, _ = lin_matrix(X, self.feats, self.sc)
        return np.column_stack([self.m[q].predict(Z) for q in QS])


class HGBQ:
    def __init__(self, feats=FEATS):
        self.feats, self.name = feats, "hgb_quantile"
        self.kw = dict(max_depth=2, max_iter=250, learning_rate=0.04, min_samples_leaf=12, l2_regularization=1.0,
                       random_state=SEED)

    def fit(self, X, y):
        T = tree_matrix(X, self.feats)
        mono = [MONO.get(c, 0) for c in T.columns]
        self.m = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, monotonic_cst=mono, **self.kw).fit(T, y)
                  for q in QS}
        return self

    def predict(self, X):
        T = tree_matrix(X, self.feats)
        return np.column_stack([self.m[q].predict(T) for q in QS])


class Hurdle:
    """Part A: P(price > base | sold). Part B: log(price_adj/base) on above-base rows = mu(x) + e, e from 5-fold
    out-of-fold residuals. Quantile tau of the mixture: base if tau <= 1 - pA, else mu + Q_e((tau-(1-pA))/pA),
    floored at one bid step above base."""

    def __init__(self, kind="linear", feats=FEATS):
        self.kind, self.feats, self.name = kind, feats, f"hurdle_{kind}"

    def _A(self):
        if self.kind == "linear":
            return LogisticRegression(C=0.3, max_iter=3000)
        mono = [MONO.get(c, 0) for c in self.feats]
        return HistGradientBoostingClassifier(max_depth=2, max_iter=200, learning_rate=0.04, min_samples_leaf=12,
                                              l2_regularization=1.0, monotonic_cst=mono, random_state=SEED)

    def _B(self):
        if self.kind == "linear":
            return Ridge(alpha=10.0)
        mono = [MONO.get(c, 0) for c in self.feats]
        return HistGradientBoostingRegressor(max_depth=2, max_iter=250, learning_rate=0.04, min_samples_leaf=10,
                                             l2_regularization=1.0, monotonic_cst=mono, random_state=SEED)

    def _M(self, X, fit=False):
        if self.kind == "linear":
            if fit:
                Z, self.sc = lin_matrix(X, self.feats)
            else:
                Z, _ = lin_matrix(X, self.feats, self.sc)
            return Z
        return tree_matrix(X, self.feats)

    def fit(self, X, y):
        above = (y > 1e-9).astype(int)
        Z = self._M(X, fit=True)
        self.A = self._A().fit(Z, above)
        Za, ya = Z[above == 1], y[above == 1]
        self.B = self._B().fit(Za, ya)
        fold = np.random.RandomState(SEED).randint(0, 5, len(Za))
        oof = np.zeros(len(Za))
        for k in range(5):
            tr, te = fold != k, fold == k
            oof[te] = self._B().fit(Za[tr], ya[tr]).predict(Za[te])
        self.res = np.sort(ya - oof)
        return self

    def predict(self, X):
        Z = self._M(X)
        pA = self.A.predict_proba(Z)[:, 1]
        mu = self.B.predict(Z)
        base = X.base_cr.values
        floor = np.log(np.array([(b + rc.bid_step(b)) / b for b in base]))
        Q = np.zeros((len(X), len(QS)))
        for j, t in enumerate(QS):
            u = (t - (1 - pA)) / np.maximum(pA, 1e-9)
            qe = np.quantile(self.res, np.clip(u, 0, 1))
            Q[:, j] = np.where(t <= 1 - pA, 0.0, np.maximum(mu + qe, floor))
        return Q


class Ens:
    """Equal-weight quantile averaging (in log space) of member models."""

    def __init__(self, members, name):
        self.members, self.name = members, name

    def fit(self, X, y):
        for mm in self.members:
            mm.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([finalize_q(mm.predict(X)) for mm in self.members], axis=0)


def finalize_q(Q):
    Q = np.maximum(Q, 0.0)
    return np.maximum.accumulate(Q, axis=1)


def pinball(y, Q):
    return float(np.mean([np.mean(np.maximum(q * (y - Q[:, i]), (q - 1) * (y - Q[:, i]))) for i, q in enumerate(QS)]))


class LogitSold:
    name = "logistic_l2"

    def __init__(self, feats=FEATS):
        self.feats = feats

    def fit(self, X, s):
        Z, self.sc = lin_matrix(X, self.feats)
        self.m = LogisticRegression(C=0.3, max_iter=3000).fit(Z, s)
        return self

    def decision(self, X):
        Z, _ = lin_matrix(X, self.feats, self.sc)
        return self.m.decision_function(Z)


class HGBSold:
    name = "hgb_classifier"

    def __init__(self, feats=FEATS):
        self.feats = feats

    def fit(self, X, s):
        T = tree_matrix(X, self.feats)
        mono = [MONO.get(c, 0) for c in T.columns]
        self.m = HistGradientBoostingClassifier(max_depth=2, max_iter=200, learning_rate=0.04, min_samples_leaf=15,
                                                l2_regularization=1.0, monotonic_cst=mono, random_state=SEED).fit(T, s)
        return self

    def decision(self, X):
        p = np.clip(self.m.predict_proba(tree_matrix(X, self.feats))[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


def calibrate_shift(dec, target):
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(dec + mid)))).sum() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def metrics(actual, P):
    """P: n x 5 quantile matrix (a point forecast is passed as 5 equal columns)."""
    q50 = P[:, 2]
    err = np.abs(q50 - actual)
    sp = spearmanr(q50, actual)[0] if np.std(q50) > 0 else np.nan
    sp75 = spearmanr(P[:, 3], actual)[0] if np.std(P[:, 3]) > 0 else np.nan
    pin = float(np.mean([np.mean(np.maximum(q * (actual - P[:, j]), (q - 1) * (actual - P[:, j])))
                         for j, q in enumerate(QS)]))
    return dict(n=len(actual), MAE_q50_cr=err.mean(), median_abs_pct_err=np.median(err / actual) * 100,
                spearman_q50=sp, spearman_q75=sp75, pinball_cr=pin,
                cover_q10_q90=np.mean((actual >= P[:, 0] - 1e-9) & (actual <= P[:, 4] + 1e-9)) * 100,
                cover_q25_q75=np.mean((actual >= P[:, 1] - 1e-9) & (actual <= P[:, 3] + 1e-9)) * 100,
                sum_q50_cr=q50.sum(), sum_actual_cr=actual.sum())


def to_price(base, Qy, pps, pps_ref, anchor):
    """anchor = base (main model) or minimum base (base-free model)."""
    P = anchor[:, None] * np.exp(Qy)
    P = unadj(base[:, None], np.maximum(P, base[:, None]), pps[:, None], pps_ref)
    return np.maximum.accumulate(np.maximum(P, base[:, None]), axis=1)


def target(df, ref, base_free):
    pa = adj_price(df, ref)
    return np.log(np.maximum(pa, df.base_cr) / (df.minbase if base_free else df.base_cr)).values




def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sig(z):
    return 1 / (1 + np.exp(-z))


class TwoPart:
    """Two-part price-if-sold model working in demand-adjusted price space."""

    def __init__(self, kind="avg", base_free=False):
        self.kind, self.bf = kind, base_free
        self.feats = FEATS_BF if base_free else FEATS
        self.name = f"two_part_{kind}" + ("_basefree" if base_free else "")

    def _A(self, k):
        if k == "linear":
            return LogisticRegression(C=0.3, max_iter=3000)
        mono = [MONO.get(c, 0) for c in self.feats]
        return HistGradientBoostingClassifier(max_depth=2, max_iter=200, learning_rate=0.04, min_samples_leaf=12,
                                              l2_regularization=1.0, monotonic_cst=mono, random_state=SEED)

    def _B(self, k):
        if k == "linear":
            return Ridge(alpha=10.0)
        mono = [MONO.get(c, 0) for c in self.feats]
        return HistGradientBoostingRegressor(max_depth=2, max_iter=250, learning_rate=0.04, min_samples_leaf=10,
                                             l2_regularization=1.0, monotonic_cst=mono, random_state=SEED)

    def _kinds(self):
        return ["linear", "tree"] if self.kind == "avg" else [self.kind]

    def _Z(self, X, k, fit=False):
        if k == "linear":
            if fit:
                Z, self.sc = lin_matrix(X, self.feats)
            else:
                Z, _ = lin_matrix(X, self.feats, self.sc)
            return Z
        return tree_matrix(X, self.feats)

    def anchor(self, X):
        return (X.minbase if self.bf else X.base_cr).values

    def fit(self, X, pa):
        """pa = demand-adjusted price (array aligned with X)."""
        above = (pa > X.base_cr.values + 1e-9).astype(int)
        yb = np.log(pa / self.anchor(X))
        self.A, self.B = {}, {}
        Zs = {k: self._Z(X, k, fit=True) for k in self._kinds()}
        for k in self._kinds():
            self.A[k] = self._A(k).fit(Zs[k], above)
            self.B[k] = self._B(k).fit(Zs[k][above == 1], yb[above == 1])
        idx = np.where(above == 1)[0]
        fold = np.random.RandomState(SEED).randint(0, 5, len(idx))
        oof = np.zeros(len(idx))
        for f in range(5):
            tr, te = idx[fold != f], idx[fold == f]
            oof[fold == f] = np.mean([self._B(k).fit(Zs[k].iloc[tr], yb[tr]).predict(Zs[k].iloc[te])
                                      for k in self._kinds()], axis=0)
        self.res = np.sort(yb[idx] - oof)
        self.share_above_train = float(above.mean())
        # mini-auction calibration of part A (training rows only): the 2025 mega auction has a much higher contested
        # share (Data: 58% vs 34-43% in the mini auctions); shift the logit so that the mean pA over the training
        # mini-auction rows equals their contested share. Targets are mini auctions.
        self.shift = 0.0
        mini = (X.src != "mega_2025").values
        if (~mini).any() and mini.any():
            p0 = self._pA_raw(X[mini])
            tgt = above[mini].mean()
            lo, hi = -5.0, 5.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if np.mean(_sig(_logit(p0) + mid)) > tgt:
                    hi = mid
                else:
                    lo = mid
            self.shift = (lo + hi) / 2
        return self

    def _pA_raw(self, X):
        Zs = {k: self._Z(X, k) for k in self._kinds()}
        return np.mean([self.A[k].predict_proba(Zs[k])[:, 1] for k in self._kinds()], axis=0)

    def parts(self, X):
        Zs = {k: self._Z(X, k) for k in self._kinds()}
        pA = _sig(_logit(self._pA_raw(X)) + self.shift)
        mu = np.mean([self.B[k].predict(Zs[k]) for k in self._kinds()], axis=0)
        return pA, mu

    def dist(self, X):
        """Returns dict with mixture quantiles (n x 5), contested quantiles (n x 5), mean, pA - all in
        demand-adjusted price space."""
        pA, mu = self.parts(X)
        base = X.base_cr.values
        anc = self.anchor(X)
        floor = np.array([b + rc.bid_step(b) for b in base])
        Q = np.zeros((len(X), len(QS)))
        Qc = np.zeros((len(X), len(QS)))
        for j, t in enumerate(QS):
            Qc[:, j] = np.maximum(anc * np.exp(mu + np.quantile(self.res, t)), floor)
            u = (t - (1 - pA)) / np.maximum(pA, 1e-9)
            qc = np.maximum(anc * np.exp(mu + np.quantile(self.res, np.clip(u, 0, 1))), floor)
            Q[:, j] = np.where(t <= 1 - pA, base, qc)
        Q = np.maximum.accumulate(Q, axis=1)
        mean_c = np.mean(np.maximum(anc[:, None] * np.exp(mu[:, None] + self.res[None, :]), floor[:, None]), axis=1)
        mean = (1 - pA) * base + pA * mean_c
        return dict(Q=Q, Qc=Qc, mean=mean, mean_c=mean_c, pA=pA)


def to_actual(base, P_adj, pps, ref):
    """demand-adjusted price -> price in the target year's market (premium scaled by pps / ref)."""
    b = base[:, None] if P_adj.ndim == 2 else base
    p = pps[:, None] if P_adj.ndim == 2 else pps
    return b + (P_adj - b) * p / ref


GRID = np.array(IR.grid())


def price_cap(year):
    """Purse rule (Data: team purses and squads before each auction): a lot cannot sell above the second-highest team's
    maximum bid plus one increment. 2027: BCCI purses of 25.11.2026 (s0_setup/out/teams_2027.csv)."""
    if year == 2027:
        t = pd.read_csv(rc.V5 / "s0_setup" / "out" / "teams_2027.csv")
        mb = [IR.team_max_bid(p_, 25 - o_) for p_, o_ in zip(t.purse_cr, t.open_slots)]
        return IR.hammer_cap(mb, IR.LADDERS[2027])
    t = pd.read_csv(rc.INPUTS / "auctions" / "auction_teams.csv"); t = t[t.year == year]
    mp = 0.30 if year >= 2025 else 0.20
    mb = [IR.team_max_bid(p_, s_, mp) for p_, s_ in zip(t.purse_before_cr, t.squad_before)]
    return IR.hammer_cap(mb, IR.LADDERS[year])


def discrete_dist(mdl, X, pps, ref, cap=None):
    """Exact discrete price distribution on the IPL bid grid (03.12.2026).
    Sold at base with probability 1 - pA; otherwise one of the model's contested prices (one per out-of-fold residual,
    equal weight), each moved to the target-year market (pps / ref) and rounded UP to the next valid bid, because a
    hammer price is always a bid on the ladder. Returns quantiles (n x 5, all ladder values), mean, contested quantiles,
    and the sorted contested ladder prices (n x m) for the probability table."""
    pA, mu = mdl.parts(X)
    base = X.base_cr.values.astype(float)
    anc = mdl.anchor(X)
    floor = np.array([IR.next_bid(b) for b in base])
    c_adj = np.maximum(anc[:, None] * np.exp(mu[:, None] + mdl.res[None, :]), floor[:, None])
    c_act = base[:, None] + (c_adj - base[:, None]) * pps[:, None] / ref
    c_act = np.maximum(c_act, floor[:, None])
    if cap is not None:
        c_act = np.minimum(c_act, cap)
    idx = np.searchsorted(GRID, c_act - 1e-9, side="left")
    C = GRID[np.minimum(idx, len(GRID) - 1)]
    C = np.sort(C, axis=1)
    m = C.shape[1]
    Q = np.zeros((len(X), len(QS))); Qc = np.zeros((len(X), len(QS)))
    for j, t in enumerate(QS):
        Qc[:, j] = C[np.arange(len(X)), np.clip(np.ceil(t * m).astype(int) - 1, 0, m - 1)]
        u = (t - (1 - pA)) / np.maximum(pA, 1e-9)
        k = np.clip(np.ceil(np.clip(u, 0, 1) * m).astype(int) - 1, 0, m - 1)
        Q[:, j] = np.where(t <= 1 - pA + 1e-12, base, C[np.arange(len(X)), k])
    mean_c = C.mean(axis=1)
    mean = (1 - pA) * base + pA * mean_c
    return dict(Q=Q, Qc=Qc, mean=mean, mean_c=mean_c, pA=pA, C=C, base=base)


def logpin(price, P):
    lp, lq = np.log(price), np.log(P)
    return float(np.mean([np.mean(np.maximum(q * (lp - lq[:, j]), (q - 1) * (lp - lq[:, j]))) for j, q in enumerate(QS)]))


def calib_rows(actual, base, P, label):
    """calibration overall and split into contested (sold above base) and sold-at-base lots."""
    out = []
    cont = actual > base + 1e-9
    for nm, msk in [("all sold", np.ones(len(actual), bool)), ("contested (above base)", cont), ("sold at base", ~cont)]:
        a, Pm = actual[msk], P[msk]
        if len(a) == 0:
            continue
        out.append(dict(model=label, lots=nm, n=int(msk.sum()),
                        share_below_q10=np.mean(a < Pm[:, 0] - 1e-9) * 100, share_below_q25=np.mean(a < Pm[:, 1] - 1e-9) * 100,
                        share_below_q50=np.mean(a < Pm[:, 2] - 1e-9) * 100, share_above_q50=np.mean(a > Pm[:, 2] + 1e-9) * 100,
                        share_above_q75=np.mean(a > Pm[:, 3] + 1e-9) * 100, share_above_q90=np.mean(a > Pm[:, 4] + 1e-9) * 100,
                        MAE_q50_cr=np.mean(np.abs(a - Pm[:, 2])), mean_actual_cr=a.mean(), mean_q50_cr=Pm[:, 2].mean()))
    return out


def main():
    X = prep(pd.read_csv(OUT / "features_all.csv"))
    dem = pd.read_csv(OUT / "demand_by_year.csv", index_col=0)
    use_mega = bool((X.src == "mega_2025").any())
    KINDS = ["linear", "tree", "avg"]

    def kappa(srcs):
        return float(np.mean([X[(X.src == s) & (X.sold == 1)].price_cr.mean() / X[X.src == s].pps.iloc[0] for s in srcs]))

    def set_mega_pps(train_srcs):
        # the 2025 purse table is not in the files: give the mega auction the same mean-price / pps ratio as the
        # training mini-auctions (a year effect; training rows only)
        if use_mega:
            X.loc[X.src == "mega_2025", "pps"] = X[X.src == "mega_2025"].price_cr.mean() / kappa(train_srcs)

    def pa_of(df, ref):
        return np.maximum(adj_price(df, ref).values, df.base_cr.values)

    def old_cands(bf):
        f = FEATS_BF if bf else FEATS
        c = {"linear_qr": lambda: LinQR(f), "hgb_quantile": lambda: HGBQ(f)}
        if not bf:
            c["ens_linear_qr+hurdle_linear+hurdle_tree"] = lambda: Ens([LinQR(f), Hurdle("linear", f), Hurdle("tree", f)], "ens3")
        return c

    # ---------- 1. two-part kind selection: year-grouped CV on 2023 <-> 2024 ----------
    cv_rows = []
    for bf in [False, True]:
        for tr_src, te_src in [("auction_2023", "auction_2024"), ("auction_2024", "auction_2023")]:
            tr = X[(X.src == tr_src) & (X.sold == 1)]
            te = X[(X.src == te_src) & (X.sold == 1)]
            ref = tr.pps.mean()
            for k in KINDS:
                mdl = TwoPart(k, bf).fit(tr, pa_of(tr, ref))
                d = mdl.dist(te)
                P = to_actual(te.base_cr.values, d["Q"], te.pps.values, ref)
                mean = to_actual(te.base_cr.values, d["mean"], te.pps.values, ref)
                m = metrics(te.price_cr.values, P)
                cv_rows.append(dict(variant="base_free" if bf else "main", fold=f"{tr_src[-4:]}->{te_src[-4:]}",
                                    model=f"two_part_{k}", pinball_log=logpin(te.price_cr.values, P),
                                    MAE_mean_cr=np.mean(np.abs(mean - te.price_cr.values)), **m))
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(OUT / "price_model_selection_cv.csv", index=False)
    cv_sum = cv.groupby(["variant", "model"])[["pinball_log", "pinball_cr", "MAE_q50_cr", "MAE_mean_cr", "spearman_q50",
                                               "cover_q10_q90"]].mean()
    chosen = {v: cv_sum.loc[v].pinball_log.idxmin().replace("two_part_", "") for v in ["main", "base_free"]}
    cv_sum.to_csv(OUT / "price_model_selection_summary.csv")
    print(cv_sum.round(3).to_string(), "\nchosen kinds:", chosen)

    sold_cv = []
    for bf in [False, True]:
        f = FEATS_BF if bf else FEATS
        for tr_src, te_src in [("auction_2023", "auction_2024"), ("auction_2024", "auction_2023")]:
            tr, te = X[X.src == tr_src], X[X.src == te_src]
            for M in [LogitSold, HGBSold]:
                sold_cv.append(dict(variant="base_free" if bf else "main", fold=f"{tr_src[-4:]}->{te_src[-4:]}",
                                    model=M.name, auc=roc_auc_score(te.sold, M(f).fit(tr, tr.sold.values).decision(te))))
    sold_cv = pd.DataFrame(sold_cv)
    sold_cv.to_csv(OUT / "sold_model_selection_cv.csv", index=False)
    sold_choice = sold_cv[sold_cv.variant == "main"].groupby("model").auc.mean().idxmax()
    sold_cls = {"logistic_l2": LogitSold, "hgb_classifier": HGBSold}[sold_choice]

    # ---------- 2. backtest on 2026 ----------
    train_srcs = ["auction_2023", "auction_2024"]
    set_mega_pps(train_srcs)
    te_all = X[X.src == "auction_2026"].copy()
    te = te_all[te_all.sold == 1].copy()
    ref = X[X.src.isin(train_srcs) & (X.sold == 1)].pps.mean()
    act = te.price_cr.values
    rows, store = [], {}
    for bf in [False, True]:
        for with_mega in ([False, True] if use_mega else [False]):
            tr = X[X.src.isin(train_srcs + (["mega_2025"] if with_mega else [])) & (X.sold == 1)]
            for k in KINDS:
                mdl = TwoPart(k, bf).fit(tr, pa_of(tr, ref))
                d = mdl.dist(te)
                P = to_actual(te.base_cr.values, d["Q"], te.pps.values, ref)
                mean = to_actual(te.base_cr.values, d["mean"], te.pps.values, ref)
                Pc = to_actual(te.base_cr.values, d["Qc"], te.pps.values, ref)
                key = ("base_free" if bf else "main", f"two_part_{k}", with_mega)
                store[key] = dict(P=P, mean=mean, pA=d["pA"], Pc=Pc)
                mm = metrics(act, np.repeat(mean[:, None], 5, axis=1))
                rows.append(dict(variant=key[0], model=key[1], train="2023+2024" + ("+mega2025" if with_mega else ""),
                                 **metrics(act, P), MAE_mean_cr=mm["MAE_q50_cr"], spearman_mean=mm["spearman_q50"],
                                 sum_mean_cr=mean.sum(), pinball_log=logpin(act, P)))
        # single-equation candidates for comparison (with mega, demand-adjusted)
        tr = X[X.src.isin(train_srcs + (["mega_2025"] if use_mega else [])) & (X.sold == 1)]
        for nm, mk in old_cands(bf).items():
            Qy = finalize_q(mk().fit(tr, target(tr, ref, bf)).predict(te))
            P = to_price(te.base_cr.values, Qy, te.pps.values, ref, (te.minbase if bf else te.base_cr).values)
            mean = approx_mean(P, te.base_cr.values)
            store[("base_free" if bf else "main", nm, True)] = dict(P=P, mean=mean)
            mm = metrics(act, np.repeat(mean[:, None], 5, axis=1))
            rows.append(dict(variant=("base_free" if bf else "main") + " (single-equation)", model=nm,
                             train="2023+2024" + ("+mega2025" if use_mega else ""), **metrics(act, P),
                             MAE_mean_cr=mm["MAE_q50_cr"], spearman_mean=mm["spearman_q50"], sum_mean_cr=mean.sum(),
                             pinball_log=logpin(act, P)))
    tr23 = X[X.src.isin(train_srcs) & (X.sold == 1)]
    band = (tr23.price_cr / tr23.base_cr).groupby(tr23.base_cr).median()
    overall = (tr23.price_cr / tr23.base_cr).median()
    base_only = te.base_cr.values
    band_ratio = te.base_cr.values * te.base_cr.map(band).fillna(overall).values
    last_px = np.where(te.lp.notna(), np.maximum(te.lp, te.base_cr), te.base_cr)
    old_combo = np.where(te.lp.notna(), np.maximum(te.lp, te.base_cr), band_ratio)
    for nm, Pp in [("baseline (a): base price", base_only), ("baseline (b): band ratio (old method)", band_ratio),
                   ("baseline (c): last price, else base", last_px),
                   ("baseline (b+c): last price, else band ratio (old system)", old_combo)]:
        Pa = np.repeat(np.asarray(Pp, float)[:, None], 5, axis=1)
        m = metrics(act, Pa)
        rows.append(dict(variant="baseline", model=nm, train="2023+2024", **m, MAE_mean_cr=m["MAE_q50_cr"],
                         spearman_mean=m["spearman_q50"], sum_mean_cr=Pa[:, 2].sum(), pinball_log=logpin(act, Pa)))
    btab = pd.DataFrame(rows)
    btab.to_csv(OUT / "backtest_price_metrics.csv", index=False)
    print(btab.drop(columns=["sum_actual_cr"]).round(3).to_string())
    H = store[("main", f"two_part_{chosen['main']}", use_mega)]
    HB = store[("base_free", f"two_part_{chosen['base_free']}", use_mega)]
    cal = []
    cal += calib_rows(act, te.base_cr.values, H["P"], f"two_part_{chosen['main']} (chosen)")
    cal += calib_rows(act, te.base_cr.values, store[("main", "ens_linear_qr+hurdle_linear+hurdle_tree", True)]["P"],
                      "ens (previous version)")
    cal += calib_rows(act, te.base_cr.values, store[("main", "hgb_quantile", True)]["P"], "hgb_quantile (first version)")
    cal += calib_rows(act, te.base_cr.values, HB["P"], f"two_part_{chosen['base_free']}_basefree")
    cal = pd.DataFrame(cal)
    cal.to_csv(OUT / "backtest_calibration_2026.csv", index=False)
    print(cal.round(1).to_string())

    # P(sold) backtest
    trS = X[X.src.isin(train_srcs)]
    sm = sold_cls(FEATS).fit(trS, trS.sold.values)
    dec = sm.decision(te_all)
    fill = float((trS.groupby("src").sold.sum() / dem.loc[[2023, 2024], "slots"].values).mean())
    shift = calibrate_shift(dec, fill * dem.loc[2026, "slots"])
    p_raw = 1 / (1 + np.exp(-dec))
    p_cal = 1 / (1 + np.exp(-(dec + shift)))
    s_true = te_all.sold.values
    bfS = sold_cls(FEATS_BF).fit(trS, trS.sold.values)
    other = LogitSold if sold_cls is HGBSold else HGBSold
    stab = pd.DataFrame([
        dict(model=f"{sold_choice} (raw)", auc=roc_auc_score(s_true, dec), brier=brier_score_loss(s_true, p_raw),
             sum_p=p_raw.sum(), actual_sold=s_true.sum()),
        dict(model=f"{sold_choice} calibrated to slots (fill {fill:.3f} x {int(dem.loc[2026, 'slots'])})",
             auc=roc_auc_score(s_true, dec), brier=brier_score_loss(s_true, p_cal), sum_p=p_cal.sum(), actual_sold=s_true.sum()),
        dict(model=f"{sold_choice} base-free features", auc=roc_auc_score(s_true, bfS.decision(te_all)), brier=np.nan,
             sum_p=np.nan, actual_sold=s_true.sum()),
        dict(model=f"{other.name} (alternative)", auc=roc_auc_score(s_true, other(FEATS).fit(trS, trS.sold.values).decision(te_all)),
             brier=np.nan, sum_p=np.nan, actual_sold=s_true.sum()),
        dict(model="baseline: rank by base price", auc=roc_auc_score(s_true, te_all.base_cr), brier=np.nan, sum_p=np.nan,
             actual_sold=s_true.sum()),
        dict(model="baseline: last price known", auc=roc_auc_score(s_true, te_all.lp.notna().astype(int)), brier=np.nan,
             sum_p=np.nan, actual_sold=s_true.sum()),
        dict(model="baseline: base price + last price (sum of ranks)",
             auc=roc_auc_score(s_true, te_all.base_cr.rank() + te_all.lp.fillna(0).rank()), brier=np.nan, sum_p=np.nan,
             actual_sold=s_true.sum())])
    stab.to_csv(OUT / "backtest_sold_metrics.csv", index=False)
    print(stab.round(4).to_string())

    # row-level backtest file (sold rows: held-out predictions; unsold rows: same model, price if they had sold)
    te_all["p_sold"] = p_cal
    trP = X[X.src.isin(train_srcs + (["mega_2025"] if use_mega else [])) & (X.sold == 1)]
    mdl_bt = TwoPart(chosen["main"], False).fit(trP, pa_of(trP, ref))
    d_all = mdl_bt.dist(te_all)
    P_all = to_actual(te_all.base_cr.values, d_all["Q"], te_all.pps.values, ref)
    Pc_all = to_actual(te_all.base_cr.values, d_all["Qc"], te_all.pps.values, ref)
    mean_all = to_actual(te_all.base_cr.values, d_all["mean"], te_all.pps.values, ref)
    assert np.allclose(P_all[te_all.sold.values == 1], H["P"]), "row-level file must match the headline backtest"
    for j, qn in enumerate(QN):
        te_all[qn] = P_all[:, j]
    te_all.loc[te.index, [q + "_basefree" for q in QN]] = HB["P"]
    te_all["p_above_base"] = d_all["pA"]
    te_all["price_if_contested_q50"] = Pc_all[:, 2]
    te_all["mean_price_if_sold"] = mean_all
    te_all["expected_price"] = [rc.snap_up(max(m_, b), b) for m_, b in zip(mean_all, te_all.base_cr)]
    te_all["expected_price_q50"] = [rc.snap_up(max(q, b), b) for q, b in zip(te_all.q50, te_all.base_cr)]
    dd = discrete_dist(mdl_bt, te_all, te_all.pps.values, ref, cap=price_cap(2026))
    for j, qn in enumerate(QN):
        te_all[qn + "_ladder"] = dd["Q"][:, j]
    te_all["mean_ladder"] = dd["mean"]
    sold_m = te_all.sold.values == 1
    a_ = te_all.price_cr.values[sold_m]; b_ = te_all.base_cr.values[sold_m]
    disc = pd.DataFrame([
        dict(measure="2026 sold prices that are valid bids on the 2026 ladder (Data)", value=float(np.mean([IR.on_ladder(round(x, 2), round(y, 2)) for x, y in zip(a_, b_)]))),
        dict(measure="Predicted q50 values on the ladder: continuous model", value=float(np.mean([IR.on_ladder(round(x, 2), round(y, 2)) for x, y in zip(te_all.q50.values[sold_m], b_)]))),
        dict(measure="Predicted q50 values on the ladder: discrete model", value=float(np.mean([IR.on_ladder(round(x, 2), round(y, 2)) for x, y in zip(dd["Q"][sold_m, 2], b_)]))),
        dict(measure="MAE of q50, continuous (crore)", value=float(np.mean(np.abs(a_ - te_all.q50.values[sold_m])))),
        dict(measure="MAE of q50, discrete (crore)", value=float(np.mean(np.abs(a_ - dd["Q"][sold_m, 2])))),
        dict(measure="MAE of the mean, continuous (crore)", value=float(np.mean(np.abs(a_ - mean_all[sold_m])))),
        dict(measure="MAE of the mean, discrete (crore)", value=float(np.mean(np.abs(a_ - dd["mean"][sold_m])))),
        dict(measure="Exact hits: actual price equals discrete q50", value=float(np.mean(np.abs(a_ - dd["Q"][sold_m, 2]) < 1e-6))),
        dict(measure="Predicted share sold at base (mean of 1 - pA, sold lots)", value=float(np.mean(1 - dd["pA"][sold_m]))),
        dict(measure="Actual share sold at base (sold lots)", value=float(np.mean(np.abs(a_ - b_) < 1e-6))),
        dict(measure="Actual inside discrete q10 to q90", value=float(np.mean((a_ >= dd["Q"][sold_m, 0] - 1e-9) & (a_ <= dd["Q"][sold_m, 4] + 1e-9)))),
        dict(measure="2026 hammer-price cap from purses (crore)", value=float(price_cap(2026))),
        dict(measure="2026 sold prices above that cap", value=float(np.mean(a_ > price_cap(2026) + 1e-9))),
        dict(measure="Actual inside continuous q10 to q90", value=float(np.mean((a_ >= te_all.q10.values[sold_m] - 1e-9) & (a_ <= te_all.q90.values[sold_m] + 1e-9)))),
    ])
    disc.round(4).to_csv(OUT / "backtest_discrete_2026.csv", index=False)
    print(disc.round(4).to_string(index=False))
    te_all["contested"] = np.where(te_all.sold == 1, (te_all.price_cr > te_all.base_cr + 1e-9).astype(int), np.nan)
    te_all.loc[te.index, "abs_err_q50"] = np.abs(te_all.loc[te.index, "q50"] - te.price_cr)
    te_all.loc[te.index, "abs_err_mean"] = np.abs(te_all.loc[te.index, "mean_price_if_sold"] - te.price_cr)
    te_all.loc[te.index, "in_q10_q90"] = ((te.price_cr >= te_all.loc[te.index, "q10"] - 1e-9) &
                                          (te.price_cr <= te_all.loc[te.index, "q90"] + 1e-9)).astype(int)
    te_all.loc[te.index, "above_q75"] = (te.price_cr > te_all.loc[te.index, "q75"] + 1e-9).astype(int)
    te_all.loc[te.index, "baseline_base"] = base_only
    te_all.loc[te.index, "baseline_band_ratio"] = band_ratio
    te_all.loc[te.index, "baseline_last_price"] = last_px
    keep = ["name", "pid", "overseas", "capped", "role", "base_cr", "sold", "price_cr", "contested", "lp", "lp_src", "p_sold"] + QN + \
        ["expected_price", "expected_price_q50", "mean_price_if_sold", "p_above_base", "price_if_contested_q50"] + \
        [q + "_basefree" for q in QN] + [q + "_ladder" for q in QN] + ["mean_ladder", "abs_err_q50", "abs_err_mean", "in_q10_q90", "above_q75", "baseline_base",
                                          "baseline_band_ratio", "baseline_last_price", "map_method"]
    te_all[keep].round(4).to_csv(OUT / "price_backtest_2026.csv", index=False)

    # ---------- 3. final fit and 2027 ----------
    all_srcs = ["auction_2023", "auction_2024", "auction_2026"]
    set_mega_pps(all_srcs)
    trF = X[X.src.isin(all_srcs + (["mega_2025"] if use_mega else [])) & (X.sold == 1)]
    refF = X[X.src.isin(all_srcs) & (X.sold == 1)].pps.mean()
    mdlF = TwoPart(chosen["main"], False).fit(trF, pa_of(trF, refF))
    mdlB = TwoPart(chosen["base_free"], True).fit(trF, pa_of(trF, refF))
    pool = X[X.src == "pool_2027"].copy()
    unver = pool.base_status.astype(str).str.startswith("unverified").values
    base = pool.base_cr.values
    pps = pool.pps.values
    dM, dB = mdlF.dist(pool), mdlB.dist(pool)

    def pick(key, j=None):
        a, b = dM[key], dB[key]
        return np.where(unver[:, None] if a.ndim == 2 else unver, b, a)
    Q = to_actual(base, pick("Q"), pps, refF)
    Qc = to_actual(base, pick("Qc"), pps, refF)
    mean = to_actual(base, pick("mean"), pps, refF)
    pA = pick("pA")
    ones = np.full(len(pool), refF)
    Q_nd = to_actual(base, pick("Q"), ones, refF)
    mean_nd = to_actual(base, pick("mean"), ones, refF)
    trSF = X[X.src.isin(all_srcs)]
    smF = sold_cls(FEATS).fit(trSF, trSF.sold.values)
    smB = sold_cls(FEATS_BF).fit(trSF, trSF.sold.values)
    decP = np.where(unver, smB.decision(pool), smF.decision(pool))
    elig = pool.eligible.astype(str).eq("True").values
    fillF = float((trSF.groupby("src").sold.sum() / dem.loc[[2023, 2024, 2026], "slots"].values).mean())
    targetF = fillF * dem.loc[2027, "slots"]
    shiftF = calibrate_shift(decP[elig], targetF)
    pool["p_sold"] = np.where(elig, 1 / (1 + np.exp(-(decP + shiftF))), 0.0)
    for j, qn in enumerate(QN):
        pool[qn] = Q[:, j]
    pool["p_above_base"] = pA
    for j, qn in enumerate(QN):
        pool[qn + "_continuous"] = Q[:, j]
    pool["mean_continuous"] = mean
    # discrete prices on the IPL bid grid (03.12.2026): replace the continuous quantiles and mean
    cap27 = price_cap(2027)
    print("2027 hammer-price cap from purses (crore):", cap27)
    ddM, ddB = discrete_dist(mdlF, pool, pps, refF, cap=cap27), discrete_dist(mdlB, pool, pps, refF, cap=cap27)
    pk = lambda key: np.where(unver[:, None] if ddM[key].ndim == 2 else unver, ddB[key], ddM[key])
    Qd, Qcd, meand, Cd = pk("Q"), pk("Qc"), pk("mean"), pk("C")
    for j, qn in enumerate(QN):
        pool[qn] = Qd[:, j]
    pool["price_if_contested_q25"] = Qcd[:, 1]
    pool["price_if_contested_q50"] = Qcd[:, 2]
    pool["price_if_contested_q75"] = Qcd[:, 3]
    pool["mean_price_if_sold"] = meand
    pool["expected_price"] = [rc.snap_up(max(m_, b), b) for m_, b in zip(meand, base)]
    pool["expected_price_q50"] = pool.q50
    pa_pick = pk("pA")
    pm_rows = []
    for i in range(len(pool)):
        vals, cnt = np.unique(Cd[i], return_counts=True)
        pm_rows.append(dict(pid=pool.pool_pid.iloc[i], list_name=pool.name.iloc[i], price_cr=float(base[i]), prob_if_sold=float(1 - pa_pick[i]), at_base=True))
        for v, c in zip(vals, cnt):
            pm_rows.append(dict(pid=pool.pool_pid.iloc[i], list_name=pool.name.iloc[i], price_cr=float(v), prob_if_sold=float(pa_pick[i] * c / Cd.shape[1]), at_base=False))
    PM = pd.DataFrame(pm_rows).groupby(["pid", "list_name", "price_cr"], dropna=False, as_index=False).agg(prob_if_sold=("prob_if_sold", "sum"), at_base=("at_base", "max"))
    PM.round(6).to_csv(OUT / "price_2027_pmf.csv", index=False)
    pool["q50_no_demand_adj"] = Q_nd[:, 2]
    pool["mean_no_demand_adj"] = mean_nd

    groups = {"base price": ["log_base_rel", "is_min_base"], "last contract price": LP_F,
              "overseas / capped": ["overseas", "capped_model"], "IPL matches": ["m_ipl", "m_ipl_prev"],
              "T20I caps (12m)": ["m_t20i_full", "m_t20i_assoc"],
              "recent value (tier-weighted)": ["value_w", "bat_raa_rate", "bowl_rs_rate"],
              "IPL value last season": ["ipl_value"],
              "volume / recency": ["bat_balls_w", "bowl_legal_w", "days_since_last", "m_dom", "in_pack_window"],
              "age": ["age", "young"], "role": ["r_bowl", "r_ar", "r_wk"]}
    med = trF[FEATS].median()
    contrib = {}
    for gname, cols in groups.items():
        Xa = pool.copy()
        for c in cols:
            Xa[c] = med[c]
        mM = to_actual(base, mdlF.dist(Xa)["mean"], pps, refF)
        mB = to_actual(base, mdlB.dist(Xa)["mean"], pps, refF)
        contrib[gname] = np.where(unver, mean - mB, mean - mM)
    C = pd.DataFrame(contrib, index=pool.index)
    C.round(4).assign(list_name=pool.name.values).to_csv(OUT / "price_2027_driver_contributions.csv")

    def drivers(i):
        s = C.loc[i]
        s = s[s.abs() >= 0.05].sort_values(key=np.abs, ascending=False).head(3)
        return "; ".join(f"{k} {v:+.2f}" for k, v in s.items()) if len(s) else "none above ₹0.05 Cr (price at or near base)"
    pool["key_drivers"] = [drivers(i) for i in pool.index]
    pool["method"] = np.where(unver, f"two-part {chosen['base_free']} base-free (base unverified: provisional base used only as the at-base value)",
                              f"two-part {chosen['main']} (base-relative)")
    pool["method"] = pool.method + f"; demand-adjusted pps {dem.loc[2027, 'pps']:.2f} vs ref {refF:.2f}; P(sold) {sold_choice}" + \
        np.where(elig, f" calibrated to {targetF:.1f} buys", " -> 0 (ineligible)")
    pool["list_name"] = pool.name
    pool["last_contract_cr"] = pool.lp
    pool["last_contract_source"] = np.where(pool.lp_type.notna(), pool.lp_src.fillna("") + " (" + pool.lp_type.fillna("") + ")", "")
    pool["pid_s5_features"] = pool.pid
    pool["pid"] = pool.pool_pid
    dup = pool.pid_s5_features.notna() & pool.pid_s5_features.duplicated(keep=False)
    pool["flags"] = ""
    pool.loc[dup, "flags"] = "duplicate pool row for the same player (pid " + pool.loc[dup, "pid_s5_features"].astype("Int64").astype(str) + ")"
    pool.loc[~elig, "flags"] = (pool.loc[~elig, "flags"] + " INELIGIBLE").str.strip()
    outc = ["pid", "list_name", "p_sold", "q10", "q25", "q50", "q75", "q90", "expected_price", "expected_price_q50",
            "mean_price_if_sold", "p_above_base", "price_if_contested_q25", "price_if_contested_q50", "price_if_contested_q75",
            "last_contract_cr", "last_contract_source", "method", "key_drivers", "q50_no_demand_adj", "mean_no_demand_adj",
            "overseas", "capped", "capped_model", "role", "base_cr", "base_status", "eligible", "active_12m", "pool_source",
            "register_note", "flags", "pid_s5_features"] + [qn + "_continuous" for qn in QN] + ["mean_continuous"]
    pool[outc].round(4).to_csv(OUT / "price_2027.csv", index=False)

    rng = np.random.RandomState(SEED)
    imp = []
    for tag, mdl in [("main", mdlF), ("base_free", mdlB)]:
        b0 = logpin(trF.price_cr.values, to_actual(trF.base_cr.values, mdl.dist(trF)["Q"], trF.pps.values, refF))
        for gname, cols in groups.items():
            if tag == "base_free" and set(cols) <= set(BASE_F):
                continue
            vals = []
            for _ in range(5):
                Xp = trF.copy()
                perm = rng.permutation(len(Xp))
                for c in cols:
                    Xp[c] = Xp[c].values[perm]
                vals.append(logpin(trF.price_cr.values, to_actual(trF.base_cr.values, mdl.dist(Xp)["Q"], trF.pps.values, refF)) - b0)
            imp.append(dict(model=tag, feature_group=gname, pinball_increase=float(np.mean(vals))))
    imp = pd.DataFrame(imp).sort_values(["model", "pinball_increase"], ascending=[True, False])
    imp.to_csv(OUT / "feature_importance.csv", index=False)

    meta = dict(chosen_price_model={"main": f"two_part_{chosen['main']}", "base_free": f"two_part_{chosen['base_free']}_basefree"},
                chosen_sold_model=sold_choice, use_mega=use_mega,
                pps_ref_backtest=float(ref), pps_ref_final=float(refF), pps_2027=float(dem.loc[2027, "pps"]),
                pps_2026=float(dem.loc[2026, "pps"]), fill_backtest=fill, fill_final=fillF,
                target_buys_2027=float(targetF), sum_p_2027=float(pool.p_sold.sum()),
                n_train_final_price=int(len(trF)), n_train_final_sold=int(len(trSF)),
                n_unverified_base_rows=int(unver.sum()),
                expected_spend_2027_sum_p_x_mean=float((pool.p_sold * pool.mean_price_if_sold).sum()),
                expected_spend_2027_sum_p_x_q50=float((pool.p_sold * pool.q50).sum()),
                spend_check_kappa_x_pps_x_buys=float(kappa(all_srcs) * dem.loc[2027, "pps"] * targetF),
                kappa_mean_price_over_pps=kappa(all_srcs),
                train_share_contested_final=mdlF.share_above_train,
                partA_mini_shift_final=float(mdlF.shift),
                backtest_2026_sum_psold_x_mean_all_pool=float((te_all.p_sold * te_all.mean_price_if_sold).sum()),
                backtest_2026_actual_spend=float(te.price_cr.sum()),
                mega_pps_final=float(X.loc[X.src == "mega_2025", "pps"].iloc[0]) if use_mega else None,
                bid_ladder_note="IPL bid grid from lib/ipl_rules.py: 2027 = 2026 ladder (5 lakh to 1 crore, 10 lakh to 2 crore, 20 lakh above); prices are discrete on this grid")
    json.dump(meta, open(OUT / "model_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))
    print(imp.to_string())


if __name__ == "__main__":
    main()
