"""Test-set evaluation. This is the only module that fits and evaluates models on the test file.

Every model is fitted on the training set with the choices stored in results/selection*.json
(training data only) and evaluated once on the test set.
Run: PYTHONPATH=src python -m pediurf.evaluate [--skip-robustness]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from pediurf.bootstrap import cluster_indices, percentile_ci
from pediurf.calibration import Dirichlet, Temperature, calibration_metrics
from pediurf.decision import equal_prior_scores, weighted_labels
from pediurf.io import ROOT, _read_test_raw, load_config, prepare, read_train
from pediurf.metrics import all_metrics, confusion
from pediurf.models import CellReference, ML_NAMES, ParametricModel, Spec, candidate_specs, ml_spec

CLASSES = ["Distal", "Midshaft", "Proximal"]


def read_test() -> pd.DataFrame:
    raw, _ = _read_test_raw()
    return prepare(raw, "test")


class Rows:
    """Collects evaluated outputs: name -> dict(P, lab, scores_only, group)."""

    def __init__(self):
        self.d = {}

    def add(self, name, P=None, lab=None, group="", scores_only=False, calib=False):
        if lab is None and P is not None:
            lab = np.asarray(P).argmax(1)
        self.d[name] = {"P": None if P is None else np.asarray(P, float), "lab": lab, "group": group,
                        "scores_only": scores_only, "calib": calib}


def fit_predict(spec: Spec, tr, te):
    m = ParametricModel(spec).fit(tr)
    return m.predict_proba(te), m


def build_rows(tr, te, cfg, sel, selml, oof, oofml):
    R = Rows()
    y_tr = tr["y"].values
    pi = np.bincount(y_tr, minlength=3) / len(y_tr)
    prim = Spec(sel["primary"]["family"], sel["primary"]["df"])
    info = {"primary_name": prim.name, "age_only_spline": f"Age only (spline, df={prim.df})"}

    # ---- parametric family (all candidates) and ablations
    P_by = {}
    for s in candidate_specs(cfg["spline"]["df_grid"]):
        P_by[s.name], _ = fit_predict(Spec(s.family, s.df), tr, te)
        R.add(s.name, P_by[s.name], group="family")
    P_prim, P_m1 = P_by[prim.name], P_by["M1"]
    R.add("Majority (always distal; training priors)", P_by["M0"], group="reference")
    for nm, sp in [("Age only (linear)", Spec("M1", drop="sex")), ("Sex only", Spec("M1", drop="age")),
                   (f"Age only (spline, df={prim.df})", Spec(prim.family, prim.df, drop="sex"))]:
        R.add(nm, fit_predict(sp, tr, te)[0], group="ablation")

    # ---- decision rules
    D = sel["decision_weights"]
    for tag, P0, sp in [("Primary", P_prim, prim), ("M1", P_m1, Spec("M1"))]:
        R.add(f"{tag} D0 argmax", P0, group="decision", calib=True)
        R.add(f"{tag} D1 equal-prior", P0, weighted_labels(P0, 1 / pi), group="decision")
        key = "primary" if tag == "Primary" else "M1"
        R.add(f"{tag} D2 BA-weights", P0, weighted_labels(P0, D[key]["D2_ba"]["w"]), group="decision")
        R.add(f"{tag} D3 F1-weights", P0, weighted_labels(P0, D[key]["D3_f1"]["w"]), group="decision")
        P4, _ = fit_predict(Spec(sp.family, sp.df, weighted=True), tr, te)
        R.add(f"{tag} D4 cost-sensitive", P4, group="decision", calib=True)
        Po = np.vstack(list(oof[f"{key}_D4"])); yo = np.tile(y_tr, oof[f"{key}_D4"].shape[0])
        R.add(f"{tag} D4 + temperature", Temperature().fit(Po, yo).transform(P4), group="recalibration", calib=True)
        R.add(f"{tag} D4 + Dirichlet", Dirichlet().fit(Po, yo).transform(P4), group="recalibration", calib=True)
    info["equal_prior_scores_primary"] = equal_prior_scores(P_prim, pi)

    # ---- cell-frequency reference (all alpha) and ceilings
    a_star = float(sel["alpha"]["chosen"])
    for a in cfg["cell_reference"]["alpha_grid"]:
        ref = CellReference(a).fit(tr)
        R.add(f"Cell reference alpha={a:g}", ref.predict_proba(te), group="cell", calib=(a == a_star))
        info["n_unseen_test_records"] = ref.n_unseen_
    info["alpha_primary"] = a_star
    ceil = CellReference(0.0).fit(te)
    R.add("Test-sample ceiling", ceil.predict_proba(te), group="ceiling")
    Pcf = np.zeros((len(te), 3))
    skf = StratifiedKFold(cfg["ceiling"]["crossfit_k"], shuffle=True, random_state=cfg["seeds"]["global"])
    for a_ix, b_ix in skf.split(np.zeros(len(te)), te["y"].values):
        r = CellReference(a_star).fit(te.iloc[a_ix]); r.pi_ = pi
        Pcf[b_ix] = r.predict_proba(te.iloc[b_ix])
    R.add("Cross-fitted test-cell reference", Pcf, group="ceiling")

    # ---- flexible classifiers (supplement)
    X_tr, X_te = tr[["age_cont", "male"]].values, te[["age_cont", "male"]].values
    for strat, bal in [("standard", False), ("cost_sensitive", True)]:
        for name in ML_NAMES:
            key = f"{name}|{strat}"
            pipe, _ = ml_spec(name, bal)
            pipe.set_params(**{f"m__{k}": v for k, v in selml[key]["params"].items()})
            kw = {"m__sample_weight": compute_sample_weight("balanced", y_tr)} if (bal and name == "GB") else {}
            pipe.fit(X_tr, y_tr, **kw)
            P = pipe.predict_proba(X_te)
            R.add(f"ML {name} {strat}", P, group="ml")
            if name == "SVM":
                R.add(f"ML SVM {strat} [decision_function]", pipe.decision_function(X_te),
                      group="ml_svm", scores_only=True)
                R.add(f"ML SVM {strat} [predict]", None, pipe.predict(X_te), group="ml_svm")
            if bal:
                Po = np.vstack(list(oofml[key.replace("|", "__")])); yo = np.tile(y_tr, oofml[key.replace("|", "__")].shape[0])
                R.add(f"ML {name} {strat} + temperature", Temperature().fit(Po, yo).transform(P), group="ml_recal")
                R.add(f"ML {name} {strat} + Dirichlet", Dirichlet().fit(Po, yo).transform(P), group="ml_recal")
    return R, info


def evaluate_rows(R: Rows, y, idx):
    """Point estimates and bootstrap replicates for every row (same indices for all rows)."""
    point, reps = {}, {}
    for name, r in R.d.items():
        point[name] = all_metrics(y, r["P"], r["lab"], r["scores_only"])
        keys = list(point[name])
        arr = np.empty((len(idx), len(keys)))
        for b, ix in enumerate(idx):
            m = all_metrics(y[ix], None if r["P"] is None else r["P"][ix],
                            None if r["lab"] is None else r["lab"][ix], r["scores_only"])
            arr[b] = [m[k] for k in keys]
        reps[name] = pd.DataFrame(arr, columns=keys)
    return point, reps


def calib_rows(R: Rows, y, idx, n_bins):
    out = []
    for name, r in R.d.items():
        if not r["calib"]:
            continue
        est = calibration_metrics(y, r["P"], n_bins)
        arr = pd.DataFrame([calibration_metrics(y[ix], r["P"][ix], n_bins) for ix in idx])
        for k, v in est.items():
            lo, hi = percentile_ci(arr[k])
            out.append({"row": name, "metric": k, "est": v, "lo": lo, "hi": hi})
        for k in range(3):
            out.append({"row": name, "metric": f"prob_range_{CLASSES[k].lower()}",
                        "est": f"{r['P'][:, k].min():.3f}-{r['P'][:, k].max():.3f}", "lo": None, "hi": None})
    return pd.DataFrame(out)


def contrasts(info):
    p = info["primary_name"]
    c = [("Primary D0 argmax", "M1 D0 argmax", "primary vs M1"),
         (p, "M1", "primary vs M1 (family row)"),
         ("Primary D0 argmax", f"Cell reference alpha={info['alpha_primary']:g}", "primary vs cell reference"),
         ("Primary D0 argmax", "Age only (linear)", "primary vs age only (linear)"),
         ("Primary D0 argmax", info["age_only_spline"], "primary vs age only (spline)"),
         ("Primary D0 argmax", "Sex only", "primary vs sex only"),
         ("Primary D4 cost-sensitive", "Primary D0 argmax", "D4 vs D0 (primary)"),
         ("M1 D4 cost-sensitive", "M1 D0 argmax", "D4 vs D0 (M1)"),
         ("Primary D4 + temperature", "Primary D0 argmax", "D4+temperature vs D0 (primary)"),
         ("Primary D4 + Dirichlet", "Primary D0 argmax", "D4+Dirichlet vs D0 (primary)"),
         ("Test-sample ceiling", "Primary D0 argmax", "ceiling vs primary"),
         ("Cross-fitted test-cell reference", "Primary D0 argmax", "cross-fitted ceiling vs primary")]
    for n in ML_NAMES:
        for s in ("standard", "cost_sensitive"):
            c.append((f"ML {n} {s}", "Primary D0 argmax", f"ML {n} {s} vs primary"))
        c.append((f"ML {n} cost_sensitive", f"ML {n} standard", f"ML {n} cost-sensitive vs standard"))
    for s in ("standard", "cost_sensitive"):
        c.append((f"ML SVM {s} [decision_function]", f"ML SVM {s}", f"SVM {s}: decision_function vs predict_proba"))
    return c


def delta_table(point, reps, info):
    out = []
    for a, b, label in contrasts(info):
        if a not in point or b not in point:
            continue
        common = [k for k in point[a] if k in point[b]]
        for k in common:
            d = reps[a][k] - reps[b][k]
            lo, hi = percentile_ci(d)
            out.append({"contrast": label, "a": a, "b": b, "metric": k,
                        "est": point[a][k] - point[b][k], "lo": lo, "hi": hi, "se_boot": float(d.std(ddof=1))})
    return pd.DataFrame(out)


def descriptives(tr, te, cfg):
    a = pd.concat([tr, te], ignore_index=True)
    rows = []
    for nm, d in [("Total", a), ("Training", tr), ("Test", te)]:
        for k, c in enumerate(CLASSES + ["All"]):
            s = d if c == "All" else d[d.y == k]
            rows.append({"set": nm, "class": c, "n": len(s), "pct_of_set": 100 * len(s) / len(d),
                         "age_mean": s.age_cont.mean(), "age_sd": s.age_cont.std(),
                         "age_median": s.age_cont.median(), "age_q1": s.age_cont.quantile(.25),
                         "age_q3": s.age_cont.quantile(.75), "female_n": int((s.male == 0).sum()),
                         "male_n": int(s.male.sum()), "male_pct": 100 * s.male.mean()})
    t1 = pd.DataFrame(rows)
    kw = stats.kruskal(*[a.age_cont[a.y == k] for k in range(3)])
    chi = stats.chi2_contingency(pd.crosstab(a.male, a.y))
    tests = {"kruskal_H": kw.statistic, "kruskal_p": kw.pvalue, "kruskal_eps2": kw.statistic / (len(a) - 1),
             "chi2_sex_class": chi[0], "chi2_sex_class_p": chi[1], "chi2_df": int(chi[2]),
             "cramers_v": float(np.sqrt(chi[0] / len(a)))}
    epi = pd.read_csv(ROOT / cfg["paths"]["inputs"] / "external_epi.csv")
    return t1, tests, epi


def main():
    t0 = time.time()
    cfg = load_config()
    res = ROOT / cfg["paths"]["results"]; der = ROOT / cfg["paths"]["derived"]
    tr, te = read_train(), read_test()
    y = te["y"].values
    sel = json.loads((res / "selection.json").read_text())
    selml = json.loads((res / "selection_ml.json").read_text())
    oof = np.load(der / "oof_parametric.npz"); oofml = np.load(der / "oof_ml.npz")

    R, info = build_rows(tr, te, cfg, sel, selml, oof, oofml)
    idx, redraws = cluster_indices(te["prefix"].values, y, cfg["bootstrap"]["B"], cfg["seeds"]["bootstrap"])
    print(f"rows built ({len(R.d)}), {time.time() - t0:.0f}s; bootstrap redraws={redraws}", flush=True)

    point, reps = evaluate_rows(R, y, idx)
    rows = []
    for name, m in point.items():
        for k, v in m.items():
            lo, hi = percentile_ci(reps[name][k])
            rows.append({"row": name, "group": R.d[name]["group"], "metric": k, "est": v, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(res / "test_metrics.csv", index=False)
    dt = delta_table(point, reps, info); dt.to_csv(res / "test_deltas.csv", index=False)
    print(f"metrics done {time.time() - t0:.0f}s", flush=True)

    calib_rows(R, y, idx, cfg["calibration"]["ece_bins"]).to_csv(res / "test_calibration.csv", index=False)
    print(f"calibration done {time.time() - t0:.0f}s", flush=True)

    # confusion matrices, prior-shift agreement, trade-off curve
    cms = {n: confusion(y, r["lab"]).tolist() for n, r in R.d.items() if r["lab"] is not None}
    (res / "confusion_matrices.json").write_text(json.dumps(cms, indent=1))
    agree = {}
    for tag in ("Primary", "M1"):
        l1, l4 = R.d[f"{tag} D1 equal-prior"]["lab"], R.d[f"{tag} D4 cost-sensitive"]["lab"]
        agree[tag] = {"pct_agreement": float(100 * (l1 == l4).mean()), "n_disagree": int((l1 != l4).sum()),
                      "cohen_kappa": float(cohen_kappa_score(l1, l4))}
    pi = np.bincount(tr.y, minlength=3) / len(tr)
    P = R.d["Primary D0 argmax"]["P"]; curve = []
    for w in np.round(np.arange(1, 1 / pi[2] + 1e-9, cfg["decision"]["tradeoff_step"]), 4):
        lab = weighted_labels(P, [1, 1, w]); m = all_metrics(y, None, lab)
        curve.append({"w_prox": w, **{k: m[k] for k in ("recall_proximal", "precision_proximal", "accuracy",
                                                         "balanced_accuracy", "macro_f1", "n_pred_proximal")}})
    pd.DataFrame(curve).to_csv(res / "tradeoff_curve.csv", index=False)

    # precision of the design: SE of paired deltas, MDD, approximate power
    prec = []
    for c in dt[dt.metric == "auc_macro"].itertuples():
        se = c.se_boot
        prec.append({"contrast": c.contrast, "se": se, "ci_halfwidth": (c.hi - c.lo) / 2, "mdd_80": 2.80 * se,
                     **{f"power_delta_{d}": float(stats.norm.cdf(d / se - 1.96) + stats.norm.cdf(-d / se - 1.96))
                        for d in cfg["robustness"]["power_delta_auc"]}})
    pd.DataFrame(prec).to_csv(res / "precision_mdd.csv", index=False)

    # descriptives
    t1, tests, epi = descriptives(tr, te, cfg)
    t1.to_csv(res / "table1.csv", index=False)
    meta = {"info": {k: v for k, v in info.items() if not isinstance(v, np.ndarray)},
            "bootstrap": {"B": len(idx), "redraws": redraws, "unit": "prefix cluster", "seed": cfg["seeds"]["bootstrap"],
                          "n_clusters_test": int(te["prefix"].nunique())},
            "prior_shift_agreement": agree, "descriptive_tests": tests,
            "n_test": int(len(te)), "n_train": int(len(tr)), "pi_train": pi.tolist(),
            "selection_primary": sel["primary"], "decision_weights": sel["decision_weights"]}
    (res / "evaluation_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    np.savez_compressed(der / "test_predictions.npz", y=y, age=te["age_cont"].values, male=te["male"].values,
                        age_code=te["age_code"].values.astype(str),
                        **{f"P__{n}": r["P"] for n, r in R.d.items() if r["P"] is not None},
                        **{f"L__{n}": r["lab"] for n, r in R.d.items() if r["lab"] is not None})
    print(f"main evaluation done {time.time() - t0:.0f}s", flush=True)

    if "--skip-robustness" not in sys.argv:
        from pediurf.robustness import run_all
        run_all(tr, te, cfg, sel)
        print(f"robustness done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
