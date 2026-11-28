"""Parametric family M0–M4, cell-frequency reference, flexible classifier specifications.

All parametric models are unpenalised multinomial MLE. `fit_sklearn` is used for speed inside CV;
`fit_statsmodels` gives coefficients, SEs, log-likelihood for reporting. Both are tested to agree.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import warnings

import numpy as np
import pandas as pd
from patsy import build_design_matrices, dmatrix
from sklearn.linear_model import LogisticRegression


def spline_knots(age: np.ndarray, df: int) -> tuple[list[float], float, float]:
    """Inner knots at equally spaced quantiles of training age; boundary knots at training min/max.
    patsy cr(..., constraints='center') with df columns uses df+1 knots in total (df-1 inner)."""
    q = np.linspace(0, 1, df + 1)[1:-1]
    inner = [float(v) for v in np.quantile(age, q)]
    if len(set(inner)) != len(inner):
        raise ValueError(f"duplicate inner knots for df={df}: {inner}")
    return inner, float(np.min(age)), float(np.max(age))


@dataclass
class Spec:
    """Model specification. family in {M0..M4}; df for spline families; age column name."""
    family: str
    df: int | None = None
    age: str = "age_cont"
    weighted: bool = False                     # inverse-frequency class weights (decision rule D4)
    drop: str | None = None                    # ablation: "sex" or "age"
    knots: tuple | None = field(default=None, compare=False)

    @property
    def name(self) -> str:
        s = self.family + (f"(df={self.df})" if self.df else "")
        if self.drop:
            s += f" minus {self.drop}"
        return s + (" weighted" if self.weighted else "")

    def formula(self) -> str:
        a = self.age
        sp = None
        if self.family in ("M2", "M3", "M4"):
            inner, lo, hi = self.knots
            sp = (f"cr({a}, knots={inner}, lower_bound={lo}, upper_bound={hi}, "
                  f"constraints='center')")
        f = {"M0": "1",
             "M1": f"{a} + male",
             "M2": f"{sp} + male" if self.family == "M2" else None,
             "M3": f"{sp} + male + {a}:male" if self.family == "M3" else None,
             "M4": f"{sp} * male" if self.family == "M4" else None}[self.family]
        if self.drop == "sex":
            f = a if self.family == "M1" else sp
        elif self.drop == "age":
            f = "male"
        return f


class ParametricModel:
    def __init__(self, spec: Spec):
        self.spec = spec

    def _design(self, d: pd.DataFrame, fit: bool) -> np.ndarray:
        if fit:
            if self.spec.family in ("M2", "M3", "M4"):
                self.spec.knots = spline_knots(d[self.spec.age].values, self.spec.df)
            X = dmatrix(self.spec.formula(), d, return_type="dataframe")
            self.design_info_ = X.design_info
            self.columns_ = list(X.columns)
            return X.values
        return np.asarray(build_design_matrices([self.design_info_], d, return_type="dataframe")[0])

    def fit(self, d: pd.DataFrame):
        X = self._design(d, fit=True)
        y = d["y"].values
        self.rank_ = int(np.linalg.matrix_rank(X))
        self.n_params_ = 2 * self.rank_
        if X.shape[1] == 1:  # M0: class proportions (weighted -> uniform)
            self.p0_ = (np.full(3, 1 / 3) if self.spec.weighted else np.bincount(y, minlength=3) / len(y))
            return self
        self.clf_ = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=20000, tol=1e-10,
                                       class_weight="balanced" if self.spec.weighted else None)
        with warnings.catch_warnings():  # sklearn 1.8: C=inf (unpenalised) emits an informational UserWarning
            warnings.filterwarnings("ignore", message="Setting penalty=None")
            self.clf_.fit(X[:, 1:], y)  # drop patsy intercept column; sklearn fits its own
        return self

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        if hasattr(self, "p0_"):
            return np.tile(self.p0_, (len(d), 1))
        X = self._design(d, fit=False)
        return self.clf_.predict_proba(X[:, 1:])


def fit_statsmodels(spec: Spec, d: pd.DataFrame):
    """Unweighted MLE with statsmodels MNLogit (reference = distal). Returns fitted result + columns."""
    import statsmodels.api as sm
    m = ParametricModel(Spec(**{k: getattr(spec, k) for k in ("family", "df", "age", "drop")}))
    X = m._design(d, fit=True)
    res = sm.MNLogit(d["y"].values, pd.DataFrame(X, columns=m.columns_)).fit(
        method="newton", maxiter=200, disp=0)
    return res, m


# ---------------------------------------------------------------------------------- cell reference
class CellReference:
    """Smoothed age-by-sex cell-frequency reference: (n_ck + alpha*pi_k) / (n_c + alpha)."""

    def __init__(self, alpha: float, key: str = "age_code"):
        self.alpha, self.key = alpha, key

    def _keys(self, d):
        return (d[self.key].astype(str) + "|" + d["sex"]).values

    def fit(self, d: pd.DataFrame):
        y = d["y"].values
        self.pi_ = np.bincount(y, minlength=3) / len(y)
        self.table_ = pd.crosstab(self._keys(d), y).reindex(columns=[0, 1, 2], fill_value=0)
        return self

    def predict_proba(self, d: pd.DataFrame) -> np.ndarray:
        keys = self._keys(d)
        C = self.table_.reindex(keys).fillna(0).values
        self.n_unseen_ = int((~pd.Index(keys).isin(self.table_.index)).sum())
        return (C + self.alpha * self.pi_) / (C.sum(1, keepdims=True) + self.alpha)


def cell_proportions(d_fit: pd.DataFrame, d_pred: pd.DataFrame, alpha: float = 0.0,
                     prior: np.ndarray | None = None) -> np.ndarray:
    """Cell proportions of d_fit applied to d_pred (ceiling: d_fit = d_pred = test, alpha = 0)."""
    ref = CellReference(alpha).fit(d_fit)
    if prior is not None:
        ref.pi_ = prior
    P = ref.predict_proba(d_pred)
    return P


# ---------------------------------------------------------------------------------- flexible classifiers
def ml_spec(name: str, balanced: bool):
    """Hyperparameter grids of the first submitted version, unchanged."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    cw = "balanced" if balanced else None
    if name == "LR":
        return (Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=5000, class_weight=cw))]),
                {"m__C": [0.01, 0.1, 1, 10, 100]})
    if name == "GNB":
        return Pipeline([("m", GaussianNB(priors=[1 / 3] * 3 if balanced else None))]), {"m__var_smoothing": [1e-9, 1e-6, 1e-3]}
    if name == "SVM":
        return (Pipeline([("sc", StandardScaler()), ("m", SVC(kernel="rbf", probability=True, class_weight=cw, random_state=1))]),
                {"m__C": [0.1, 1, 10], "m__gamma": ["scale", 0.1, 1]})
    if name == "RF":
        return (Pipeline([("m", RandomForestClassifier(n_estimators=300, class_weight=cw, random_state=1, n_jobs=1))]),
                {"m__max_depth": [3, 5, None], "m__min_samples_leaf": [1, 10, 50]})
    if name == "GB":
        return (Pipeline([("m", GradientBoostingClassifier(random_state=1))]),
                {"m__n_estimators": [100, 300], "m__learning_rate": [0.03, 0.1], "m__max_depth": [2, 3]})
    raise ValueError(name)


ML_NAMES = ["LR", "GNB", "SVM", "RF", "GB"]


def candidate_specs(df_grid) -> list[Spec]:
    out = [Spec("M0"), Spec("M1")]
    for fam in ("M2", "M3", "M4"):
        out += [Spec(fam, df) for df in df_grid]
    return out
