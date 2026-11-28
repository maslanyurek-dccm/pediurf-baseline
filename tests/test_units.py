import numpy as np
import pandas as pd
import pytest

from pediurf.bootstrap import cluster_indices
from pediurf.calibration import Dirichlet, Temperature, ece_quantile, ece_unique
from pediurf.decision import equal_prior_scores, weighted_labels
from pediurf.io import read_train
from pediurf.metrics import all_metrics, brier, log_loss
from pediurf.models import CellReference, ParametricModel, Spec, candidate_specs, fit_statsmodels
from pediurf.select import one_se_choice


@pytest.fixture(scope="module")
def tr():
    return read_train()


@pytest.mark.parametrize("spec", candidate_specs([3, 4, 5]), ids=lambda s: s.name)
def test_sklearn_matches_statsmodels(tr, spec):
    p_sk = ParametricModel(Spec(spec.family, spec.df)).fit(tr).predict_proba(tr)
    res, m = fit_statsmodels(spec, tr)
    p_sm = np.asarray(res.predict(res.model.exog))
    assert np.abs(p_sk - p_sm).max() < 1e-4


@pytest.mark.parametrize("spec", candidate_specs([3, 4, 5]), ids=lambda s: s.name)
def test_design_full_rank(tr, spec):
    m = ParametricModel(Spec(spec.family, spec.df)).fit(tr)
    assert m.rank_ == len(m.columns_)


def test_equal_prior_rows_sum_to_one(tr):
    P = ParametricModel(Spec("M1")).fit(tr).predict_proba(tr)
    pi = np.bincount(tr.y, minlength=3) / len(tr)
    Q = equal_prior_scores(P, pi)
    assert np.allclose(Q.sum(1), 1)
    # D1 equals weighted argmax with w = 1/pi
    assert (Q.argmax(1) == weighted_labels(P, 1 / pi)).all()


def test_m0_is_prior(tr):
    P = ParametricModel(Spec("M0")).fit(tr).predict_proba(tr.iloc[:5])
    assert np.allclose(P[0], np.bincount(tr.y) / len(tr))


def test_weighted_intercept_only_is_uniform(tr):
    # prior-shift sanity: weighted model without predictors predicts the equal prior
    P = ParametricModel(Spec("M0", weighted=True)).fit(tr).predict_proba(tr.iloc[:3])
    assert np.allclose(P, 1 / 3)


def test_cell_reference_unseen_gets_prior(tr):
    ref = CellReference(1.5).fit(tr)
    d = tr.iloc[:2].copy(); d["age_code"] = "Y99"
    assert np.allclose(ref.predict_proba(d), ref.pi_)


def test_metric_ranges():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300); P = rng.dirichlet([1, 1, 1], 300)
    m = all_metrics(y, P)
    assert 0 <= m["brier"] <= 2 and m["log_loss"] > 0
    assert brier(y, np.eye(3)[y]) == 0 and log_loss(y, np.eye(3)[y]) < 1e-12


def test_ece_zero_when_calibrated():
    p = np.repeat([0.2, 0.5], 100); y = np.r_[np.repeat([1, 0, 0, 0, 0], 20), np.repeat([1, 0], 50)]
    assert ece_unique(y, p) < 1e-12 and ece_quantile(y, p, 10) < 1e-12


def test_recalibration_improves_distorted_probs():
    rng = np.random.default_rng(1)
    P = rng.dirichlet([2, 2, 2], 3000); y = np.array([rng.choice(3, p=p) for p in P])
    Pd = P ** 3; Pd /= Pd.sum(1, keepdims=True)
    for cal in (Temperature(), Dirichlet()):
        assert log_loss(y, cal.fit(Pd, y).transform(Pd)) < log_loss(y, Pd)


def test_cluster_bootstrap_deterministic_and_clustered():
    g = np.repeat(np.arange(50), 2); y = np.tile([0, 1, 2, 0], 25)
    a, _ = cluster_indices(g, y, 5, 42); b, _ = cluster_indices(g, y, 5, 42)
    assert all((x == z).all() for x, z in zip(a, b))
    assert all(len(ix) == 100 for ix in a)  # equal cluster sizes -> same n


def test_one_se_rule_prefers_simpler():
    F = np.array([[1.00, 0.999], [1.01, 1.008], [0.99, 0.995]])
    out = one_se_choice(F, ["simple", "complex"], [1, 2])
    assert out["chosen"] == "simple"


def test_fast_logistic_matches_statsmodels():
    from pediurf.calibration import slope_citl, slope_citl_statsmodels
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.6, 800); y = (rng.uniform(size=800) < p ** 1.2).astype(int)
    assert np.allclose(slope_citl(y, p), slope_citl_statsmodels(y, p), atol=1e-6)
