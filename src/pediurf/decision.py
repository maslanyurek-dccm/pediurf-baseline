"""Decision rules D0–D3 (docs/analysis_plan.md, section 6). D4 is a fitted model (models.Spec(weighted=True))."""
from __future__ import annotations

import numpy as np


def argmax(P):
    return np.asarray(P).argmax(1)


def equal_prior_scores(P, pi):
    """D1: p'_k = (p_k/pi_k) / sum_j (p_j/pi_j). pi = training class proportions. Not calibrated."""
    Q = np.asarray(P) / np.asarray(pi)
    return Q / Q.sum(1, keepdims=True)


def weighted_labels(P, w):
    return (np.asarray(P) * np.asarray(w)).argmax(1)


def weight_grid(cfg):
    d = cfg["decision"]
    step = d["weight_grid_step"]
    wm = np.round(np.arange(d["w_mid_range"][0], d["w_mid_range"][1] + step / 2, step), 4)
    wp = np.round(np.arange(d["w_prox_range"][0], d["w_prox_range"][1] + step / 2, step), 4)
    return wm, wp


def select_weights(oof_list, y, pi, cfg, objective: str):
    """D2 (objective='ba') / D3 ('f1'): maximise mean over repeats of the OOF objective.
    Ties -> weights closest in log space to D1's 1/pi (normalised so w_distal = 1)."""
    wm, wp = weight_grid(cfg)
    score = np.zeros((len(wm), len(wp)))
    for P in oof_list:
        # labels for all grid points, vectorised over w_prox for each w_mid
        for i, a in enumerate(wm):
            S = P[:, None, :] * np.stack([np.ones_like(wp), np.full_like(wp, a), wp], 1)[None]  # n × G × 3
            L = S.argmax(2)  # n × G
            # confusion matrices for all G grid points at once: G × 3 × 3
            idx = (y[:, None] * 3 + L) + 9 * np.arange(L.shape[1])[None]
            C = np.bincount(idx.ravel(), minlength=9 * L.shape[1]).reshape(-1, 3, 3).astype(float)
            tp = C[:, [0, 1, 2], [0, 1, 2]]
            rec = tp / C.sum(2)
            if objective == "ba":
                score[i] += rec.mean(1)
            else:
                pcol = C.sum(1)
                pre = np.divide(tp, pcol, out=np.zeros_like(tp), where=pcol > 0)
                f1 = np.divide(2 * pre * rec, pre + rec, out=np.zeros_like(tp), where=(pre + rec) > 0)
                score[i] += f1.mean(1)
    score /= len(oof_list)
    best = score.max()
    cand = np.argwhere(np.isclose(score, best, rtol=0, atol=1e-12))
    ref = np.log(np.array([pi[0] / pi[1], pi[0] / pi[2]]))  # D1 weights relative to distal
    dist = [np.hypot(np.log(wm[i]) - ref[0], np.log(wp[j]) - ref[1]) for i, j in cand]
    i, j = cand[int(np.argmin(dist))]
    return {"w": [1.0, float(wm[i]), float(wp[j])], "oof_score": float(best), "n_ties": int(len(cand))}
