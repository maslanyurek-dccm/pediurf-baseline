"""Single source of every evaluation metric (docs/analysis_plan.md, section 8).

Implemented directly (ranks / confusion matrix) for bootstrap speed; `tests/test_metrics.py`
checks every function against scikit-learn.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

LABELS = [0, 1, 2]
EPS = 1e-15


def log_loss(y, P):
    P = np.clip(np.asarray(P, float), EPS, 1.0)
    return float(-np.mean(np.log(P[np.arange(len(y)), y])))


def brier(y, P):
    """Multiclass Brier score, sum form: mean over records of sum_k (p_k - 1[y=k])^2, range 0–2."""
    Y = np.eye(3)[y]
    return float(((np.asarray(P) - Y) ** 2).sum(1).mean())


def auc_binary(pos, score):
    """Mann–Whitney AUC with average ranks for ties (equals sklearn roc_auc_score)."""
    pos = np.asarray(pos, bool)
    n1 = pos.sum(); n0 = len(pos) - n1
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_ovr_per_class(y, P):
    return [auc_binary(y == k, P[:, k]) for k in LABELS]


def auc_hand_till(y, P):
    """Hand & Till (2001) M: mean over class pairs of [A(i|j) + A(j|i)] / 2."""
    vals = []
    for i in range(3):
        for j in range(i + 1, 3):
            m = (y == i) | (y == j)
            a_ij = auc_binary(y[m] == i, P[m, i])
            a_ji = auc_binary(y[m] == j, P[m, j])
            vals.append((a_ij + a_ji) / 2)
    return float(np.mean(vals))


def prob_metrics(y, P, scores_only=False) -> dict:
    """Metrics of the probability / ranking output. scores_only: P are scores (no log-loss/Brier)."""
    P = np.asarray(P, float)
    pc = auc_ovr_per_class(y, P)
    out = {"auc_macro": float(np.mean(pc)), "auc_distal": pc[0], "auc_midshaft": pc[1],
           "auc_proximal": pc[2], "auc_hand_till": auc_hand_till(y, P)}
    if not scores_only:
        out.update(log_loss=log_loss(y, P), brier=brier(y, P))
    return out


def confusion(y, lab):
    return np.bincount(np.asarray(y) * 3 + np.asarray(lab), minlength=9).reshape(3, 3)


def label_metrics(y, lab) -> dict:
    """Metrics of a class-label output (rows of the confusion matrix = true class)."""
    C = confusion(y, lab).astype(float)
    n = C.sum(); tp = np.diag(C); t = C.sum(1); p = C.sum(0)
    rec = np.divide(tp, t, out=np.zeros(3), where=t > 0)
    pre = np.divide(tp, p, out=np.zeros(3), where=p > 0)
    f1 = np.divide(2 * pre * rec, pre + rec, out=np.zeros(3), where=(pre + rec) > 0)
    den = np.sqrt((n ** 2 - (p ** 2).sum()) * (n ** 2 - (t ** 2).sum()))
    mcc = float((tp.sum() * n - (p * t).sum()) / den) if den > 0 else 0.0  # Gorodkin (2004) R_K
    macro_p, macro_r = float(pre.mean()), float(rec.mean())
    return {"accuracy": float(tp.sum() / n), "balanced_accuracy": macro_r, "macro_f1": float(f1.mean()),
            "mcc": mcc,
            "recall_distal": float(rec[0]), "recall_midshaft": float(rec[1]), "recall_proximal": float(rec[2]),
            "precision_distal": float(pre[0]), "precision_midshaft": float(pre[1]),
            "precision_proximal": float(pre[2]),
            "macro_precision": macro_p, "macro_recall": macro_r,
            # Tang et al. (2026) "F1": harmonic mean of macro precision and macro recall
            "f1_tang": float(2 * macro_p * macro_r / (macro_p + macro_r)) if macro_p + macro_r > 0 else 0.0,
            "n_correct": float(tp.sum()),
            "n_distal_to_proximal": float(C[0, 2]), "n_midshaft_to_proximal": float(C[1, 2]),
            "n_pred_proximal": float(p[2])}


def all_metrics(y, P=None, lab=None, scores_only=False) -> dict:
    out = {}
    if P is not None:
        out.update(prob_metrics(y, P, scores_only))
        if lab is None:
            lab = np.asarray(P).argmax(1)
    if lab is not None:
        out.update(label_metrics(y, lab))
    return out
