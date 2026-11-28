import numpy as np
import pytest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

from pediurf.metrics import all_metrics


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_against_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.choice(3, 500, p=[.6, .3, .1])
    P = np.round(rng.dirichlet([2, 1, 1], 500), 2)  # rounding creates ties
    P /= P.sum(1, keepdims=True)
    lab = P.argmax(1)
    m = all_metrics(y, P)
    assert np.isclose(m["auc_macro"], roc_auc_score(y, P, multi_class="ovr"))
    assert np.isclose(m["auc_hand_till"], roc_auc_score(y, P, multi_class="ovo", average="macro"))
    assert np.isclose(m["accuracy"], accuracy_score(y, lab))
    assert np.isclose(m["balanced_accuracy"], balanced_accuracy_score(y, lab))
    assert np.isclose(m["macro_f1"], f1_score(y, lab, average="macro", zero_division=0))
    assert np.isclose(m["mcc"], matthews_corrcoef(y, lab))
    assert np.allclose([m["recall_distal"], m["recall_midshaft"], m["recall_proximal"]],
                       recall_score(y, lab, average=None, labels=[0, 1, 2], zero_division=0))
    assert np.allclose([m["precision_distal"], m["precision_midshaft"], m["precision_proximal"]],
                       precision_score(y, lab, average=None, labels=[0, 1, 2], zero_division=0))
