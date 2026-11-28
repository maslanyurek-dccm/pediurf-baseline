"""Paired cluster bootstrap (docs/analysis_plan.md, section 9): resample prefix clusters with replacement;
one index set is generated once and reused for every model and metric."""
from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_indices(groups, y, B: int, seed: int):
    groups = pd.Series(np.asarray(groups))
    members = [np.asarray(ix) for ix in groups.groupby(groups, sort=True).indices.values()]
    rng = np.random.default_rng(seed)
    out, redraws = [], 0
    while len(out) < B:
        pick = rng.integers(0, len(members), len(members))
        ix = np.concatenate([members[i] for i in pick])
        if len(np.unique(np.asarray(y)[ix])) < 3:
            redraws += 1
            continue
        out.append(ix)
    return out, redraws


def percentile_ci(values, level=0.95):
    a = (1 - level) / 2
    v = np.asarray(values, float)
    return float(np.percentile(v, 100 * a)), float(np.percentile(v, 100 * (1 - a)))
