"""All selections, on TRAINING data only (docs/analysis_plan.md, sections 3–7 and 12).

Run: PYTHONPATH=src python -m pediurf.select            (parametric family, α, decision weights, recalibration)
     PYTHONPATH=src python -m pediurf.select --ml       (flexible classifiers; slow)
Functions accept any training DataFrame so that robustness analyses (temporal split) can reuse them.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from pediurf.calibration import Dirichlet, Temperature
from pediurf.decision import select_weights
from pediurf.io import ROOT, age_months, load_config, read_train
from pediurf.metrics import brier, log_loss, prob_metrics
from pediurf.models import (CellReference, ML_NAMES, ParametricModel, Spec, candidate_specs,
                            fit_statsmodels, ml_spec)

FAMILY_ORDER = {"M0": 0, "M1": 1, "M2": 2, "M3": 3, "M4": 4}


def cv_splits(d: pd.DataFrame, cfg, seed_key="cv_select", repeats=None, folds=None):
    repeats = repeats or cfg["selection"]["cv_repeats"]
    folds = folds or cfg["selection"]["cv_folds"]
    out = []
    for r in range(repeats):
        sgk = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=cfg["seeds"][seed_key] + r)
        for f, (a, b) in enumerate(sgk.split(np.zeros(len(d)), d["y"].values, d["prefix"].values)):
            out.append((r, f, a, b))
    return out


def one_se_choice(F: np.ndarray, keys: list, complexity: list) -> dict:
    """F: folds × candidates validation losses. Paired 1-SE rule; lowest complexity among tied."""
    mean = F.mean(0)
    b = int(np.argmin(mean))
    diff = F - F[:, [b]]
    se = diff.std(0, ddof=1) / np.sqrt(F.shape[0])
    tied = [i for i in range(F.shape[1]) if mean[i] - mean[b] <= se[i] or i == b]
    pick = min(tied, key=lambda i: complexity[i])
    return {"best_by_mean": keys[b], "chosen": keys[pick], "tied": [keys[i] for i in tied],
            "mean": dict(zip(keys, mean.tolist())), "se_vs_best": dict(zip(keys, se.tolist()))}


def oof_predictions(make_model, d, splits):
    """Returns list (one per repeat) of n×3 OOF probability arrays."""
    reps = sorted({r for r, *_ in splits})
    out = {r: np.full((len(d), 3), np.nan) for r in reps}
    for r, f, a, b in splits:
        m = make_model().fit(d.iloc[a])
        out[r][b] = m.predict_proba(d.iloc[b])
    return [out[r] for r in reps]


def select_parametric(d: pd.DataFrame, cfg) -> dict:
    t0 = time.time()
    splits = cv_splits(d, cfg)
    y = d["y"].values
    specs = candidate_specs(cfg["spline"]["df_grid"])
    names = [s.name for s in specs]
    F = np.zeros((len(splits), len(specs)))
    A = np.zeros_like(F); Bs = np.zeros_like(F)
    for i, (r, f, a, b) in enumerate(splits):
        for j, s in enumerate(specs):
            m = ParametricModel(Spec(s.family, s.df)).fit(d.iloc[a])
            P = m.predict_proba(d.iloc[b])
            F[i, j] = log_loss(y[b], P); Bs[i, j] = brier(y[b], P)
            A[i, j] = prob_metrics(y[b], P)["auc_macro"] if s.family != "M0" else 0.5
    full = [ParametricModel(Spec(s.family, s.df)).fit(d) for s in specs]
    npar = [m.n_params_ for m in full]
    complexity = [(npar[j], specs[j].df or 0, FAMILY_ORDER[specs[j].family]) for j in range(len(specs))]
    choice = one_se_choice(F, names, complexity)
    primary = specs[names.index(choice["chosen"])]
    table = pd.DataFrame({"model": names, "family": [s.family for s in specs], "df": [s.df for s in specs],
                          "n_params": npar, "cv_logloss_mean": F.mean(0), "cv_logloss_sd": F.std(0, ddof=1),
                          "se_diff_vs_best": [choice["se_vs_best"][n] for n in names],
                          "cv_brier_mean": Bs.mean(0), "cv_auc_macro_mean": A.mean(0),
                          "tied_with_best": [n in choice["tied"] for n in names],
                          "chosen": [n == choice["chosen"] for n in names]})

    # ---- cell reference alpha
    alphas = cfg["cell_reference"]["alpha_grid"]
    FA = np.zeros((len(splits), len(alphas)))
    for i, (r, f, a, b) in enumerate(splits):
        for j, al in enumerate(alphas):
            FA[i, j] = log_loss(y[b], CellReference(al).fit(d.iloc[a]).predict_proba(d.iloc[b]))
    achoice = one_se_choice(FA, [str(a) for a in alphas], [-a for a in alphas])  # prefer larger alpha
    alpha_tab = pd.DataFrame({"alpha": alphas, "cv_logloss_mean": FA.mean(0), "cv_logloss_sd": FA.std(0, ddof=1),
                              "chosen": [str(a) == achoice["chosen"] for a in alphas]})

    # ---- OOF predictions: primary and M1, unweighted and weighted (D4)
    pi = np.bincount(y, minlength=3) / len(y)
    oof = {}
    for tag, s in [("primary", primary), ("M1", Spec("M1"))]:
        for w in (False, True):
            oof[f"{tag}{'_D4' if w else ''}"] = oof_predictions(
                lambda s=s, w=w: ParametricModel(Spec(s.family, s.df, weighted=w)), d, splits)
    dec = {}
    for tag in ("primary", "M1"):
        dec[tag] = {"D2_ba": select_weights(oof[tag], y, pi, cfg, "ba"),
                    "D3_f1": select_weights(oof[tag], y, pi, cfg, "f1")}
    # ---- recalibration of D4, fitted on pooled OOF predictions
    recal = {}
    for tag in ("primary_D4", "M1_D4"):
        Pp = np.vstack(oof[tag]); yp = np.tile(y, len(oof[tag]))
        T = Temperature().fit(Pp, yp); D = Dirichlet().fit(Pp, yp)
        recal[tag] = {"temperature_T": T.T_, "dirichlet_coef": D.clf_.coef_.tolist(),
                      "dirichlet_intercept": D.clf_.intercept_.tolist(),
                      "oof_logloss_raw": log_loss(yp, Pp), "oof_logloss_temp": log_loss(yp, T.transform(Pp)),
                      "oof_logloss_dirichlet": log_loss(yp, D.transform(Pp))}
    knots = full[names.index(choice["chosen"])].spec.knots
    return {"n_train": int(len(d)), "n_folds": len(splits), "primary": {"family": primary.family, "df": primary.df,
            "name": primary.name, "knots_inner": knots[0] if knots else None,
            "knots_boundary": [knots[1], knots[2]] if knots else None},
            "selection": choice, "alpha": {"chosen": float(achoice["chosen"]), **achoice},
            "pi_train": pi.tolist(), "decision_weights": dec, "recalibration": recal,
            "seconds": round(time.time() - t0, 1)}, table, alpha_tab, oof


def model_fit_table(d: pd.DataFrame, cfg) -> pd.DataFrame:
    """Training-set likelihood summaries for M0–M4 (statsmodels) and nested LR tests."""
    rows, ll = [], {}
    for s in candidate_specs(cfg["spline"]["df_grid"]):
        res, m = fit_statsmodels(s, d)
        k = 2 * int(np.linalg.matrix_rank(res.model.exog))
        ll[s.name] = (res.llf, k)
        rows.append({"model": s.name, "n_params": k, "loglik": res.llf, "AIC": -2 * res.llf + 2 * k,
                     "BIC": -2 * res.llf + np.log(len(d)) * k, "converged": bool(res.mle_retvals["converged"]),
                     "knots": None if m.spec.knots is None else json.dumps(m.spec.knots)})
    t = pd.DataFrame(rows)
    tests = []
    for df in cfg["spline"]["df_grid"]:
        for big, small in [(f"M2(df={df})", "M1"), (f"M3(df={df})", f"M2(df={df})"), (f"M4(df={df})", f"M3(df={df})")]:
            chi = 2 * (ll[big][0] - ll[small][0]); k = ll[big][1] - ll[small][1]
            tests.append({"model": big, "vs": small, "chi2": chi, "df": k, "p": stats.chi2.sf(chi, k)})
    return t.merge(pd.DataFrame(tests), on="model", how="left")


def coefficients(spec: Spec, d: pd.DataFrame) -> pd.DataFrame:
    """Unpenalised MNLogit coefficients (reference = distal) with SE, Wald 95% CI and odds ratios.
    Spline basis columns are renamed 'spline basis j' (patsy cr, centred); knots are reported separately."""
    res, m = fit_statsmodels(spec, d)
    rows = []
    params, bse = np.asarray(res.params), np.asarray(res.bse)
    names, j_sp = [], 0
    for col in m.columns_:
        if col.startswith("cr("):
            j_sp += 1
            names.append(f"spline basis {j_sp}")
        else:
            names.append(col)
    for j, cls in enumerate(["Midshaft vs Distal", "Proximal vs Distal"]):
        for i, col in enumerate(names):
            b, se = params[i, j], bse[i, j]
            rows.append({"contrast": cls, "term": col, "coef": b, "se": se,
                         "coef_lo": b - 1.959964 * se, "coef_hi": b + 1.959964 * se, "OR": np.exp(b),
                         "OR_lo": np.exp(b - 1.959964 * se), "OR_hi": np.exp(b + 1.959964 * se)})
    return pd.DataFrame(rows)


def m1_coefficients(d: pd.DataFrame) -> pd.DataFrame:
    return coefficients(Spec("M1"), d).drop(columns=["coef_lo", "coef_hi"])


def cell_predictions(d: pd.DataFrame, sel: dict) -> pd.DataFrame:
    """Predicted probabilities for every possible age code × sex cell from models fitted on the training set
    only: the selected model, M1 and the smoothed cell-frequency reference (selected alpha). Age codes are
    converted exactly as in io.prepare (months/12). Uses no test data."""
    codes = [f"M{m}" for m in range(5, 13)] + [f"Y{y}" for y in range(1, 18)]
    grid = pd.DataFrame([{"age_code": c, "sex": s} for c in codes for s in ("female", "male")])
    grid["male"] = (grid.sex == "male").astype(int)
    grid["age_cont"] = grid.age_code.map(age_months) / 12.0
    out = grid[["age_code", "sex"]].copy()
    p = sel["primary"]
    models = {p["name"]: ParametricModel(Spec(p["family"], p["df"])).fit(d), "M1": ParametricModel(Spec("M1")).fit(d),
              f"Cell reference (alpha={float(sel['alpha']['chosen']):g})": CellReference(float(sel["alpha"]["chosen"])).fit(d)}
    for lab, mod in models.items():
        P = mod.predict_proba(grid)
        for k, cls in enumerate(["distal", "midshaft", "proximal"]):
            out[f"{lab}: p_{cls}"] = P[:, k]
    out["cell_seen_in_training"] = pd.Index(grid.age_code + "|" + grid.sex).isin(CellReference(0).fit(d).table_.index)
    return out


def select_ml(d: pd.DataFrame, cfg) -> tuple[dict, dict]:
    """Flexible classifiers: grids and scoring (macro AUC) of the first submitted version, inner CV grouped by prefix. Also 5×5 OOF
    predictions of each selected configuration (for supplement recalibration)."""
    X, y, g = d[["age_cont", "male"]].values, d["y"].values, d["prefix"].values
    cv = StratifiedGroupKFold(cfg["selection"]["cv_folds"], shuffle=True, random_state=cfg["seeds"]["cv_select"])
    best, oof = {}, {}
    splits = cv_splits(d, cfg)
    for strat, bal in [("standard", False), ("cost_sensitive", True)]:
        for name in ML_NAMES:
            t0 = time.time()
            pipe, grid = ml_spec(name, bal)
            fk = {"m__sample_weight": compute_sample_weight("balanced", y)} if (bal and name == "GB") else {}
            gs = GridSearchCV(pipe, grid, scoring="roc_auc_ovr", cv=cv, n_jobs=1).fit(X, y, groups=g, **fk)
            key = f"{name}|{strat}"
            best[key] = {"params": {k.replace("m__", ""): v for k, v in gs.best_params_.items()},
                         "cv_auc_grid_best": float(gs.best_score_)}
            reps = {}
            for r, f, a, b in splits:
                p2, _ = ml_spec(name, bal); p2.set_params(**gs.best_params_)
                kw = {"m__sample_weight": compute_sample_weight("balanced", y[a])} if (bal and name == "GB") else {}
                p2.fit(X[a], y[a], **kw)
                reps.setdefault(r, np.full((len(d), 3), np.nan))[b] = p2.predict_proba(X[b])
            oof[key] = [reps[r] for r in sorted(reps)]
            best[key]["cv_auc_5x5_mean"] = float(np.mean([prob_metrics(y, P)["auc_macro"] for P in oof[key]]))
            best[key]["seconds"] = round(time.time() - t0, 1)
            print(key, best[key], flush=True)
    return best, oof


def main():
    cfg = load_config()
    d = read_train()
    res_dir, der = ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["derived"]
    if "--ml" in sys.argv:
        best, oof = select_ml(d, cfg)
        (res_dir / "selection_ml.json").write_text(json.dumps(best, indent=1, default=str))
        np.savez_compressed(der / "oof_ml.npz", **{k.replace("|", "__"): np.stack(v) for k, v in oof.items()})
        return
    sel, table, alpha_tab, oof = select_parametric(d, cfg)
    table.to_csv(res_dir / "selection_cv.csv", index=False)
    alpha_tab.to_csv(res_dir / "selection_alpha.csv", index=False)
    (res_dir / "selection.json").write_text(json.dumps(sel, indent=1, default=float))
    np.savez_compressed(der / "oof_parametric.npz", **{k: np.stack(v) for k, v in oof.items()})
    model_fit_table(d, cfg).to_csv(res_dir / "model_fit_train.csv", index=False)
    m1_coefficients(d).to_csv(res_dir / "m1_coefficients_train.csv", index=False)
    pr = sel["primary"]
    coefficients(Spec(pr["family"], pr["df"]), d).to_csv(res_dir / "primary_coefficients_train.csv", index=False)
    cell_predictions(d, sel).to_csv(res_dir / "cell_predictions_train_fit.csv", index=False)
    print(json.dumps({k: sel[k] for k in ("primary", "alpha", "seconds")}, indent=1, default=float))
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
