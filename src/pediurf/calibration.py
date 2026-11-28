"""Calibration measures and post hoc recalibration (docs/analysis_plan.md, section 7)."""
from __future__ import annotations

import warnings

import numpy as np
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

EPS = 1e-12


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _logistic(X, y, offset=None, iters=50):
    """Newton–Raphson logistic regression (numerically identical to statsmodels GLM Binomial;
    checked in tests). Used for speed inside the bootstrap."""
    beta = np.zeros(X.shape[1]); off = 0 if offset is None else offset
    for _ in range(iters):
        eta = X @ beta + off
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]); g = X.T @ (y - mu)
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return beta


def slope_citl(yk, pk):
    """OvR calibration slope (logistic regression of yk on logit pk) and calibration-in-the-large
    (intercept with logit pk as offset, slope fixed at 1)."""
    lp = _logit(pk)
    slope = _logistic(np.column_stack([np.ones_like(lp), lp]), yk)[1]
    citl = _logistic(np.ones((len(lp), 1)), yk, offset=lp)[0]
    return float(slope), float(citl)


def slope_citl_statsmodels(yk, pk):
    lp = _logit(pk)
    slope = sm.GLM(yk, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(yk, np.ones((len(yk), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(slope), float(citl)


def ece_quantile(yk, pk, n_bins=10):
    """Equal-frequency bins on sorted pk; records with identical pk are never split across bins."""
    order = np.argsort(pk, kind="stable")
    p, yv = pk[order], yk[order]
    n = len(p)
    targets = np.arange(1, n_bins) * n / n_bins
    uniq, first = np.unique(p, return_index=True)
    # cut at the first index of a unique value that is closest to each target
    cuts = sorted({int(first[np.argmin(np.abs(first - t))]) for t in targets} - {0})
    edges = [0] + cuts + [n]
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            e += (b - a) / n * abs(yv[a:b].mean() - p[a:b].mean())
    return float(e)


def ece_unique(yk, pk):
    """Grouping by unique predicted value (one group per age×sex cell for cell-constant models)."""
    e = 0.0
    for v in np.unique(pk):
        m = pk == v
        e += m.mean() * abs(yk[m].mean() - v)
    return float(e)


def calibration_metrics(y, P, n_bins=10) -> dict:
    out = {}
    for k, c in enumerate(["distal", "midshaft", "proximal"]):
        yk, pk = (y == k).astype(int), P[:, k]
        s, i = slope_citl(yk, pk)
        out.update({f"slope_{c}": s, f"citl_{c}": i, f"ece_q_{c}": ece_quantile(yk, pk, n_bins),
                    f"ece_u_{c}": ece_unique(yk, pk)})
    return out


# ------------------------------------------------------------------ recalibration
class Temperature:
    def fit(self, P, y):
        L = np.log(np.clip(P, EPS, 1))

        def nll(t):
            Z = L / t
            Z -= Z.max(1, keepdims=True)
            return -np.mean(Z[np.arange(len(y)), y] - np.log(np.exp(Z).sum(1)))
        self.T_ = float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)
        return self

    def transform(self, P):
        Z = np.log(np.clip(P, EPS, 1)) / self.T_
        Z -= Z.max(1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(1, keepdims=True)


class Dirichlet:
    """Full Dirichlet (matrix) calibration: softmax(W log p + b), unregularised multinomial MLE."""

    def fit(self, P, y):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Setting penalty=None")
            self.clf_ = LogisticRegression(C=np.inf, max_iter=20000, tol=1e-10).fit(np.log(np.clip(P, EPS, 1)), y)
        return self

    def transform(self, P):
        return self.clf_.predict_proba(np.log(np.clip(P, EPS, 1)))
