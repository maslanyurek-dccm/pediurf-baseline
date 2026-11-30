"""Robustness analyses (docs/analysis_plan.md, section 11). Receives DataFrames from evaluate.py; never reads
the test file itself."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pediurf.bootstrap import cluster_indices, percentile_ci
from pediurf.decision import weighted_labels
from pediurf.io import ROOT
from pediurf.metrics import all_metrics
from pediurf.models import CellReference, ParametricModel, Spec
from pediurf.select import cv_splits, select_parametric

KEYS = ["auc_macro", "auc_distal", "auc_midshaft", "auc_proximal", "auc_hand_till", "log_loss", "brier",
        "accuracy", "balanced_accuracy", "macro_f1", "mcc", "recall_proximal", "precision_proximal"]


def eval_ci(y, groups, preds: dict, cfg, analysis: str) -> list[dict]:
    idx, _ = cluster_indices(groups, y, cfg["bootstrap"]["B"], cfg["seeds"]["bootstrap"])
    out = []
    for name, (P, lab) in preds.items():
        est = all_metrics(y, P, lab)
        reps = pd.DataFrame([all_metrics(y[ix], P[ix], None if lab is None else lab[ix]) for ix in idx])
        for k in KEYS:
            lo, hi = percentile_ci(reps[k])
            out.append({"analysis": analysis, "row": name, "metric": k, "est": est[k], "lo": lo, "hi": hi,
                        "n_test": int(len(y))})
    return out


def _std_preds(tr, te, prim: Spec, alpha: float):
    pi = np.bincount(tr["y"], minlength=3) / len(tr)
    Pp = ParametricModel(Spec(prim.family, prim.df, age=prim.age)).fit(tr).predict_proba(te)
    Pm = ParametricModel(Spec("M1", age=prim.age)).fit(tr).predict_proba(te)
    return {"Primary D0": (Pp, None), "Primary D1": (Pp, weighted_labels(Pp, 1 / pi)),
            "M1 D0": (Pm, None), f"Cell reference alpha={alpha:g}": (CellReference(alpha).fit(tr).predict_proba(te), None)}


def temporal(tr, te, cfg):
    a = pd.concat([tr, te], ignore_index=True)
    rows, meta = [], {}
    for label, cut in [("primary", cfg["temporal"]["cutoff_primary"]), ("sensitivity", cfg["temporal"]["cutoff_sensitivity"])]:
        cut = pd.Timestamp(cut)
        first = a.groupby("prefix")["date"].transform("min")
        # training: records before the cut; test: prefixes that start on or after the cut;
        # later records of prefixes that started before the cut are left out of both sets
        keep_tr, keep_te = a["date"] < cut, first >= cut
        excluded = ~(keep_tr | keep_te)
        t_tr, t_te = a[keep_tr].reset_index(drop=True), a[keep_te].reset_index(drop=True)
        assert not set(t_tr["prefix"]) & set(t_te["prefix"])
        assert len(t_tr) + len(t_te) + int(excluded.sum()) == len(a)
        sel, table, alpha_tab, _ = select_parametric(t_tr, cfg)
        prim = Spec(sel["primary"]["family"], sel["primary"]["df"])
        alpha = float(sel["alpha"]["chosen"])
        preds = _std_preds(t_tr, t_te, prim, alpha)
        rows += eval_ci(t_te["y"].values, t_te["prefix"].values, preds, cfg, f"temporal_{label}")
        meta[label] = {"cutoff": str(cut.date()), "n_train": int(len(t_tr)), "n_test": int(len(t_te)),
                       "n_excluded": int(excluded.sum()),
                       "train_dates": [str(t_tr["date"].min().date()), str(t_tr["date"].max().date())],
                       "test_dates": [str(t_te["date"].min().date()), str(t_te["date"].max().date())],
                       "primary_selected": sel["primary"], "alpha_selected": alpha,
                       "train_class_pct": (100 * np.bincount(t_tr.y, minlength=3) / len(t_tr)).tolist(),
                       "test_class_pct": (100 * np.bincount(t_te.y, minlength=3) / len(t_te)).tolist()}
        table.to_csv(ROOT / "results" / f"robustness_temporal_{label}_selection.csv", index=False)
    return rows, meta


def repeated_prefixes(tr, te, cfg, sel):
    prim = Spec(sel["primary"]["family"], sel["primary"]["df"])
    alpha = float(sel["alpha"]["chosen"])
    rows, meta = [], {}
    cross = set(tr["prefix"]) & set(te["prefix"])
    allp = pd.concat([tr, te])["prefix"]
    rep = set(allp[allp.duplicated(keep=False)])
    for label, keep in [("excl_cross_split_prefixes", ~te["prefix"].isin(cross)),
                        ("excl_all_repeated_prefixes", ~te["prefix"].isin(rep))]:
        sub = te[keep.values].reset_index(drop=True)
        preds = _std_preds(tr, sub, prim, alpha)
        rows += eval_ci(sub["y"].values, sub["prefix"].values, preds, cfg, f"repeated_{label}")
        meta[label] = {"n_test": int(len(sub)), "n_removed": int((~keep).sum())}
    return rows, meta


def full_cv(tr, te, cfg, sel):
    a = pd.concat([tr, te], ignore_index=True)
    prim = Spec(sel["primary"]["family"], sel["primary"]["df"])
    splits = cv_splits(a, cfg, seed_key="cv_full", repeats=cfg["robustness"]["full_cv_repeats"],
                       folds=cfg["robustness"]["full_cv_folds"])
    out = []
    for r, f, i_tr, i_te in splits:
        d_tr, d_te = a.iloc[i_tr], a.iloc[i_te]
        for name, sp in [("Primary", prim), ("M1", Spec("M1"))]:
            P = ParametricModel(Spec(sp.family, sp.df)).fit(d_tr).predict_proba(d_te)
            m = all_metrics(d_te["y"].values, P)
            out.append({"repeat": r, "fold": f, "model": name, "n_test": len(d_te), **{k: m[k] for k in KEYS}})
    folds = pd.DataFrame(out)
    folds.to_csv(ROOT / "results" / "robustness_fullcv_folds.csv", index=False)
    summ = folds.groupby("model")[KEYS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    return summ.reset_index()


def encoding(tr, te, cfg, sel):
    prim = Spec(sel["primary"]["family"], sel["primary"]["df"])
    alpha = float(sel["alpha"]["chosen"])
    rows = []
    # (ii) completed years, M* -> 0
    preds = {}
    for name, sp in [("Primary, completed years", Spec(prim.family, prim.df, age="age_int")),
                     ("M1, completed years", Spec("M1", age="age_int"))]:
        preds[name] = (ParametricModel(sp).fit(tr).predict_proba(te), None)
    preds["Cell reference, continuous-age cells"] = (CellReference(alpha, key="age_cont").fit(tr).predict_proba(te), None)
    rows += eval_ci(te["y"].values, te["prefix"].values, preds, cfg, "encoding")
    # excluding month-coded infants (train and test)
    tr2 = tr[tr.age_code.str[0] != "M"].reset_index(drop=True)
    te2 = te[te.age_code.str[0] != "M"].reset_index(drop=True)
    rows += eval_ci(te2["y"].values, te2["prefix"].values, _std_preds(tr2, te2, prim, alpha), cfg, "excl_infants")
    return rows, {"excl_infants_n_train": int(len(tr2)), "excl_infants_n_test": int(len(te2))}


def run_all(tr, te, cfg, sel):
    res = ROOT / cfg["paths"]["results"]
    rows, meta = [], {}
    r, m = repeated_prefixes(tr, te, cfg, sel); rows += r; meta["repeated"] = m
    r, m = encoding(tr, te, cfg, sel); rows += r; meta["encoding"] = m
    pd.DataFrame(rows).to_csv(res / "robustness_metrics.csv", index=False)
    full_cv(tr, te, cfg, sel).to_csv(res / "robustness_fullcv_summary.csv", index=False)
    print("robustness: repeated/encoding/fullcv done", flush=True)
    r, m = temporal(tr, te, cfg); rows += r; meta["temporal"] = m
    pd.DataFrame(rows).to_csv(res / "robustness_metrics.csv", index=False)
    (res / "robustness_meta.json").write_text(json.dumps(meta, indent=1, default=float))
