"""Tables (CSV) and results/numbers.json — the single source of every number quoted in the text.
Reads results/ only. Run: PYTHONPATH=src python -m pediurf.tables"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pediurf.io import ROOT

RES = ROOT / "results"
TAB = RES / "tables"
EN = "–"


def f3(x):
    return f"{x:.3f}"


def ci(est, lo, hi, d=3):
    sep = " to " if min(lo, hi) < 0 else EN
    return f"{est:.{d}f} ({lo:.{d}f}{sep}{hi:.{d}f})".replace("-", "−")


def sci(est, lo, hi, d=3):
    """signed, for differences; more decimals when a bound would round to zero"""
    while d < 5 and any(0 < abs(v) < 0.5 * 10 ** -d for v in (est, lo, hi)):
        d += 1
    return f"{est:+.{d}f} ({lo:+.{d}f} to {hi:+.{d}f})".replace("-", "−")


def pval(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


class Metrics:
    def __init__(self):
        self.t = pd.read_csv(RES / "test_metrics.csv")
        self.d = pd.read_csv(RES / "test_deltas.csv")
        self.c = pd.read_csv(RES / "test_calibration.csv")

    def get(self, row, metric):
        r = self.t[(self.t.row == row) & (self.t.metric == metric)]
        if r.empty:
            return None
        r = r.iloc[0]; return float(r.est), float(r.lo), float(r.hi)

    def fmt(self, row, metric, d=3):
        v = self.get(row, metric)
        return "NA" if v is None or np.isnan(v[0]) else ci(*v, d=d)

    def delta(self, contrast, metric):
        r = self.d[(self.d.contrast == contrast) & (self.d.metric == metric)].iloc[0]
        return float(r.est), float(r.lo), float(r.hi)

    def cal(self, row, metric):
        r = self.c[(self.c.row == row) & (self.c.metric == metric)].iloc[0]
        return r.est, r.lo, r.hi


MAIN = ["auc_macro", "auc_hand_till", "log_loss", "brier", "accuracy", "balanced_accuracy", "macro_f1", "mcc"]
NAMES = {"auc_macro": "Macro OvR AUC", "auc_hand_till": "Hand–Till AUC", "log_loss": "Log-loss", "brier": "Brier (0–2)",
         "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1", "mcc": "MCC",
         "auc_distal": "AUC distal", "auc_midshaft": "AUC midshaft", "auc_proximal": "AUC proximal",
         "recall_distal": "Recall distal", "recall_midshaft": "Recall midshaft", "recall_proximal": "Recall proximal",
         "precision_proximal": "Precision proximal", "n_distal_to_proximal": "Distal → proximal, n",
         "n_midshaft_to_proximal": "Midshaft → proximal, n"}


def table(M, rows, metrics, labels=None):
    out = []
    for r in rows:
        lab = (labels or {}).get(r, r)
        rec = {"Model": lab}
        for m in metrics:
            if m.startswith("n_"):
                v = M.get(r, m); rec[NAMES.get(m, m)] = "NA" if v is None else f"{int(v[0])}"
            else:
                rec[NAMES.get(m, m)] = M.fmt(r, m)
        out.append(rec)
    return pd.DataFrame(out)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    M = Metrics()
    aud = json.loads((RES / "audit.json").read_text())
    meta = json.loads((RES / "evaluation_meta.json").read_text())
    sel = json.loads((RES / "selection.json").read_text())
    selml = json.loads((RES / "selection_ml.json").read_text())
    rob = pd.read_csv(RES / "robustness_metrics.csv")
    robm = json.loads((RES / "robustness_meta.json").read_text())
    fcv = pd.read_csv(RES / "robustness_fullcv_summary.csv")
    fit = pd.read_csv(RES / "model_fit_train.csv")
    selcv = pd.read_csv(RES / "selection_cv.csv")
    prec = pd.read_csv(RES / "precision_mdd.csv")
    t1 = pd.read_csv(RES / "table1.csv")
    tang = pd.read_csv(ROOT / "inputs/tang_table2.csv")
    epi = pd.read_csv(ROOT / "inputs/external_epi.csv")
    prim = sel["primary"]["name"]
    a_star = float(sel["alpha"]["chosen"])
    cellref = f"Cell reference alpha={a_star:g}"
    N = {}

    # ------------------------------------------------------------------ Table 1
    rows = []
    for c in ["Distal", "Midshaft", "Proximal", "All"]:
        rec = {"Fracture site": c if c != "All" else "Total"}
        for s in ["Total", "Training", "Test"]:
            r = t1[(t1.set == s) & (t1["class"] == c)].iloc[0]
            rec[f"{s}: n (%)"] = f"{r.n} ({r.pct_of_set:.1f})"
            rec[f"{s}: age, median (IQR)"] = f"{r.age_median:g} ({r.age_q1:g}{EN}{r.age_q3:g})"
            rec[f"{s}: male, n (%)"] = f"{r.male_n} ({r.male_pct:.1f})"
            if s == "Total":
                rec["Total: age, mean ± SD"] = f"{r.age_mean:.2f} ± {r.age_sd:.2f}"
        rows.append(rec)
    T1 = pd.DataFrame(rows); T1.to_csv(TAB / "Table3_cohort.csv", index=False)
    dt = meta["descriptive_tests"]
    N.update({"kw_H": f"{dt['kruskal_H']:.1f}", "kw_eps2": f"{dt['kruskal_eps2']:.3f}", "kw_p": pval(dt["kruskal_p"]),
              "chi2_sex": f"{dt['chi2_sex_class']:.1f}", "chi2_p": pval(dt["chi2_sex_class_p"]),
              "cramers_v": f"{dt['cramers_v']:.3f}"})
    for s in ["Total", "Training", "Test"]:
        for c in ["Distal", "Midshaft", "Proximal"]:
            r = t1[(t1.set == s) & (t1["class"] == c)].iloc[0]
            N[f"{s.lower()}_{c.lower()}_n"] = f"{r.n:,}"; N[f"{s.lower()}_{c.lower()}_pct"] = f"{r.pct_of_set:.1f}"
        r = t1[(t1.set == s) & (t1["class"] == "All")].iloc[0]
        N[f"{s.lower()}_n"] = f"{r.n:,}"; N[f"{s.lower()}_male_pct"] = f"{r.male_pct:.1f}"
    for c in ["Distal", "Midshaft", "Proximal"]:
        r = t1[(t1.set == "Total") & (t1["class"] == c)].iloc[0]
        N[f"{c.lower()}_female_male"] = f"{r.male_pct:.1f}"
        N[f"{c.lower()}_age_median"] = f"{r.age_median:g}"

    # case-mix vs external (Table S2)
    h = epi.iloc[0]
    tot = t1[(t1.set == "Total")]
    CM = pd.DataFrame([
        {"Source": "PediURF (this study)", "Setting": "Shenzhen Children's Hospital, 2013–2024; forearm fractures with AP+lateral views",
         "Distal %": f"{tot[tot['class'] == 'Distal'].pct_of_set.iloc[0]:.1f}", "Midshaft %": f"{tot[tot['class'] == 'Midshaft'].pct_of_set.iloc[0]:.1f}",
         "Proximal %": f"{tot[tot['class'] == 'Proximal'].pct_of_set.iloc[0]:.1f}", "Male %": f"{tot[tot['class'] == 'All'].male_pct.iloc[0]:.1f}"},
        {"Source": "Husum et al. 2025 [2]", "Setting": h.population, "Distal %": f"{h.distal_pct:.1f}", "Midshaft %": f"{h.midshaft_pct:.1f}",
         "Proximal %": f"{h.proximal_pct:.1f}", "Male %": f"{h.male_pct:.0f} (per fracture)"},
        {"Source": "Hedström et al. 2010 [1]", "Setting": epi.iloc[1].population, "Distal %": "NA", "Midshaft %": "NA", "Proximal %": "NA",
         "Male %": "61 (all fracture events); M:F incidence ratio 1.5 (all), 1.7 (distal forearm)"}])
    CM.to_csv(TAB / "TableS2_case_mix.csv", index=False)
    N["husum_distal"], N["husum_mid"], N["husum_prox"] = f"{h.distal_pct:.1f}", f"{h.midshaft_pct:.1f}", f"{h.proximal_pct:.1f}"
    N["midshaft_ratio_vs_husum"] = f"{float(N['total_midshaft_pct']) / h.midshaft_pct:.1f}"

    # ------------------------------------------------------------------ Table 2: parametric models + references
    rows2 = ["Majority (always distal; training priors)", "Sex only", "Age only (linear)", f"Age only (spline, df={sel['primary']['df']})",
             "M1 D0 argmax", "Primary D0 argmax", cellref, "Cross-fitted test-cell reference", "Test-sample ceiling"]
    labels2 = {"Majority (always distal; training priors)": "M0: class priors (always distal)",
               "Sex only": "Sex only", "Age only (linear)": "Age only (linear)",
               f"Age only (spline, df={sel['primary']['df']})": f"Age only (natural spline, df = {sel['primary']['df']})",
               "M1 D0 argmax": "M1: linear age + sex", "Primary D0 argmax": f"{prim}: spline age + sex + age×sex (primary)",
               cellref: f"Smoothed cell-frequency reference (α = {a_star:g})",
               "Cross-fitted test-cell reference": "Cross-fitted test-cell reference†",
               "Test-sample ceiling": "Test-sample ceiling (test-cell proportions)†"}
    T2 = table(M, rows2, MAIN + ["auc_distal", "auc_midshaft", "auc_proximal"], labels2)
    T2.to_csv(TAB / "Table4_models_references.csv", index=False)

    # ------------------------------------------------------------------ Table 3: Tang comparison
    rows3 = []
    for _, r in tang.iterrows():
        rows3.append({"Model": r.model, "Input / unit": "dual-view, case level" if r.model == "URFNet" else "single image, image level",
                      "Accuracy %": f"{r.accuracy_pct:.2f} ± {r.accuracy_sd:.2f}", "Precision %": f"{r.precision_pct:.2f} ± {r.precision_sd:.2f}",
                      "Recall %": f"{r.recall_pct:.2f} ± {r.recall_sd:.2f}", "F1 %": f"{r.f1_pct:.2f} ± {r.f1_sd:.2f}", "Source": "Tang et al. [6], Table 2",
                      "_acc": r.accuracy_pct})
    base = [("Majority (always distal; training priors)", "Always distal"), ("Primary D0 argmax", f"Age + sex, {prim} (argmax)"),
            ("Primary D1 equal-prior", f"Age + sex, {prim} (equal-prior rule D1)"), ("M1 D0 argmax", "Age + sex, M1 (argmax)"),
            ("Test-sample ceiling", "Test-sample ceiling (age × sex)†")]
    for key, lab in base:
        g = lambda m: M.get(key, m)
        rows3.append({"Model": lab, "Input / unit": "age + sex; case = image level", "Accuracy %": ci(*[100 * x for x in g("accuracy")], d=1),
                      "Precision %": ci(*[100 * x for x in g("macro_precision")], d=1), "Recall %": ci(*[100 * x for x in g("macro_recall")], d=1),
                      "F1 %": ci(*[100 * x for x in g("f1_tang")], d=1) + f"; macro-F1 {100 * g('macro_f1')[0]:.1f}",
                      "Source": "this study", "_acc": 100 * g("accuracy")[0]})
    T3 = pd.DataFrame(rows3).sort_values("_acc", ascending=False).drop(columns="_acc")
    T3.to_csv(TAB / "Table5_image_models_vs_baseline.csv", index=False)
    acc_p = 100 * M.get("Primary D0 argmax", "accuracy")[0]; ba_p = 100 * M.get("Primary D0 argmax", "balanced_accuracy")[0]
    acc_lo, acc_hi = (100 * x for x in M.get("Primary D0 argmax", "accuracy")[1:])
    ba_lo = 100 * M.get("Primary D0 argmax", "balanced_accuracy")[1]
    below = tang[(tang.accuracy_pct < acc_p) & (tang.model != "URFNet")]
    below_both = below[below.recall_pct < ba_p]
    not_above_ci = tang[(tang.accuracy_pct <= acc_hi) & (tang.model != "URFNet")]
    within_ci_above_est = not_above_ci[not_above_ci.accuracy_pct >= acc_p]
    N.update({"tang_n_models": f"{(tang.model != 'URFNet').sum()}", "tang_n_below_acc": f"{len(below)}",
              "tang_below_acc_models": ", ".join(below.sort_values("accuracy_pct").model),
              "tang_below_acc_range": f"{below.accuracy_pct.min():.2f}{EN}{below.accuracy_pct.max():.2f}",
              "tang_below_recall_range": f"{below.recall_pct.min():.2f}{EN}{below.recall_pct.max():.2f}",
              "tang_n_not_above_ci": f"{len(not_above_ci)}",
              "tang_within_ci_above_est": ", ".join(within_ci_above_est.sort_values("accuracy_pct").model),
              "acc_primary_ci_hi_pct": f"{acc_hi:.1f}", "acc_primary_ci_pct": f"{acc_lo:.1f}{EN}{acc_hi:.1f}",
              "ba_primary_ci_lo_pct": f"{ba_lo:.1f}",
              "tang_all_recall_below_ba_lo": "yes" if (below.recall_pct < ba_lo).all() else "no",
              "tang_n_below_both": f"{len(below_both)}",
              "urfnet_acc": f"{tang[tang.model == 'URFNet'].accuracy_pct.iloc[0]:.2f}",
              "urfnet_recall": f"{tang[tang.model == 'URFNet'].recall_pct.iloc[0]:.1f}",
              "mnv3_acc": f"{tang[tang.model == 'MobileNet_V3_Small'].accuracy_pct.iloc[0]:.2f}",
              "tang_best_comparator_acc": f"{tang[tang.model != 'URFNet'].accuracy_pct.max():.2f}",
              "tang_best_comparator": tang[tang.model != 'URFNet'].sort_values('accuracy_pct').model.iloc[-1],
              "acc_primary_pct": f"{acc_p:.1f}", "ba_primary_pct": f"{ba_p:.1f}",
              "acc_distal_pct": f"{100 * M.get('Majority (always distal; training priors)', 'accuracy')[0]:.1f}",
              "acc_ceiling_pct": f"{100 * M.get('Test-sample ceiling', 'accuracy')[0]:.1f}",
              "f1tang_primary_pct": f"{100 * M.get('Primary D0 argmax', 'f1_tang')[0]:.1f}"})

    # ------------------------------------------------------------------ Table 4: decision rules + recalibration
    rows4 = [f"Primary {k}" for k in ["D0 argmax", "D1 equal-prior", "D2 BA-weights", "D3 F1-weights", "D4 cost-sensitive",
                                       "D4 + temperature", "D4 + Dirichlet"]]
    met4 = ["auc_macro", "log_loss", "brier", "accuracy", "balanced_accuracy", "macro_f1", "recall_distal", "recall_midshaft",
            "recall_proximal", "precision_proximal", "n_distal_to_proximal", "n_midshaft_to_proximal"]
    T4 = table(M, rows4, met4, {r: r.replace("Primary ", "") for r in rows4}); T4.to_csv(TAB / "Table6_decision_rules.csv", index=False)
    T4s = table(M, [r.replace("Primary", "M1") for r in rows4], met4); T4s.to_csv(TAB / "TableS6_decision_rules_M1.csv", index=False)

    # calibration table (S7)
    cal = M.c.copy()
    S7 = []
    for row in cal.row.unique():
        for cls in ["distal", "midshaft", "proximal"]:
            g = lambda m: cal[(cal.row == row) & (cal.metric == f"{m}_{cls}")].iloc[0]
            rr = g("prob_range")
            S7.append({"Model": row, "Class": cls, "Slope": ci(float(g("slope").est), float(g("slope").lo), float(g("slope").hi), 2),
                       "CITL": ci(float(g("citl").est), float(g("citl").lo), float(g("citl").hi), 2),
                       "ECE (deciles)": ci(float(g("ece_q").est), float(g("ece_q").lo), float(g("ece_q").hi)),
                       "ECE (unique values)": ci(float(g("ece_u").est), float(g("ece_u").lo), float(g("ece_u").hi)),
                       "Predicted range": rr.est})
    pd.DataFrame(S7).to_csv(TAB / "TableS7_calibration.csv", index=False)

    # ------------------------------------------------------------------ Table 5: robustness summary
    R5 = []
    def add5(analysis, label, row, n):
        g = lambda m: rob[(rob.analysis == analysis) & (rob.row == row) & (rob.metric == m)].iloc[0]
        R5.append({"Analysis": label, "Model": row, "n test": n, "Macro AUC": ci(g("auc_macro").est, g("auc_macro").lo, g("auc_macro").hi),
                   "Log-loss": ci(g("log_loss").est, g("log_loss").lo, g("log_loss").hi),
                   "Accuracy": ci(g("accuracy").est, g("accuracy").lo, g("accuracy").hi),
                   "BA (D1 row: equal-prior)": ci(g("balanced_accuracy").est, g("balanced_accuracy").lo, g("balanced_accuracy").hi),
                   "Recall proximal": ci(g("recall_proximal").est, g("recall_proximal").lo, g("recall_proximal").hi)})
    for lab, key in [("Temporal: 2013–2020 → 2021–2024", "temporal_primary"), ("Temporal: 2013–2021 → 2022–2024", "temporal_sensitivity"),
                     ("Test excl. cross-split prefixes", "repeated_excl_cross_split_prefixes"),
                     ("Test excl. all repeated prefixes", "repeated_excl_all_repeated_prefixes"), ("Excluding month-coded infants", "excl_infants")]:
        sub = rob[rob.analysis == key]
        for row in ["Primary D0", "Primary D1", "M1 D0"]:
            add5(key, lab, row, int(sub.n_test.iloc[0]))
    for row in ["Primary, completed years", "M1, completed years", "Cell reference, continuous-age cells"]:
        add5("encoding", "Age encoding", row, int(rob[rob.analysis == "encoding"].n_test.iloc[0]))
    T5 = pd.DataFrame(R5); T5.to_csv(TAB / "Table7_robustness.csv", index=False)
    fcv.to_csv(TAB / "TableS9_fullcv.csv", index=False)

    # ------------------------------------------------------------------ supplementary tables
    fit.round(4).to_csv(TAB / "TableS3_model_fit_training.csv", index=False)
    selcv.round(4).to_csv(TAB / "TableS4_selection_cv.csv", index=False)
    pd.read_csv(RES / "selection_alpha.csv").merge(
        table(M, [f"Cell reference alpha={a:g}" for a in [0.5, 1.5, 3, 10]], ["auc_macro", "log_loss", "brier", "accuracy"])
        .assign(alpha=[0.5, 1.5, 3, 10]), on="alpha").to_csv(TAB / "TableS5_alpha.csv", index=False)
    fam = [r for r in M.t.row.unique() if r.startswith(("M0", "M1", "M2", "M3", "M4")) and " " not in r]
    table(M, fam, MAIN + ["auc_distal", "auc_midshaft", "auc_proximal"]).to_csv(TAB / "TableS4b_family_test.csv", index=False)
    mlrows = [r for r in M.t.row.unique() if r.startswith("ML ")]
    S8 = table(M, mlrows, ["auc_macro", "auc_distal", "auc_midshaft", "auc_proximal", "log_loss", "brier", "accuracy",
                           "balanced_accuracy", "recall_proximal"])
    S8["ΔAUC vs primary (95% CI)"] = [sci(*M.delta(f"{r} vs primary", "auc_macro")) if (M.d.contrast == f"{r} vs primary").any() else "" for r in mlrows]
    S8["Hyperparameters"] = [", ".join(f"{k}={v}" for k, v in selml["|".join([r.split()[1], r.split()[2]])]["params"].items())
                             if len(r.split()) == 3 else "" for r in mlrows]
    S8.to_csv(TAB / "TableS8_flexible_classifiers.csv", index=False)
    pd.read_csv(RES / "m1_coefficients_train.csv").round(4).to_csv(TAB / "TableS10b_M1_coefficients.csv", index=False)
    pd.read_csv(RES / "primary_coefficients_train.csv").round(4).to_csv(TAB / "TableS10_primary_coefficients.csv", index=False)
    prec.round(4).to_csv(TAB / "TableS11_precision.csv", index=False)
    cell = pd.read_csv(ROOT / "data_derived/cell_table.csv")
    cp = pd.read_csv(RES / "cell_predictions_train_fit.csv").drop(columns="cell_seen_in_training")
    cell = cell.merge(cp, on=["age_code", "sex"], how="left", validate="one_to_one")
    assert cell.filter(like=": p_").notna().all().all(), "cell without predictions"
    cell.round(4).to_csv(TAB / "TableS1_cell_table.csv", index=False)

    # ------------------------------------------------------------------ numbers.json (text values)
    def put(key, row, metric, pct=False):
        v = M.get(row, metric)
        if pct:
            v = tuple(100 * x for x in v); N[key] = ci(*v, d=1)
        else:
            N[key] = ci(*v)
        N[key + "_est"] = f"{v[0]:.1f}" if pct else f"{v[0]:.3f}"
    P0 = "Primary D0 argmax"
    for k, m in [("auc", "auc_macro"), ("ht", "auc_hand_till"), ("ll", "log_loss"), ("brier", "brier"), ("acc", "accuracy"),
                 ("ba", "balanced_accuracy"), ("f1", "macro_f1"), ("mcc", "mcc"), ("aucd", "auc_distal"), ("aucm", "auc_midshaft"),
                 ("aucp", "auc_proximal")]:
        put(f"{k}_primary", P0, m); put(f"{k}_m1", "M1 D0 argmax", m)
        put(f"{k}_ceiling", "Test-sample ceiling", m); put(f"{k}_cellref", cellref, m)
        put(f"{k}_crossfit", "Cross-fitted test-cell reference", m)
    put("auc_ageonly", "Age only (linear)", "auc_macro"); put("auc_sexonly", "Sex only", "auc_macro")
    put("auc_ageonly_spline", f"Age only (spline, df={sel['primary']['df']})", "auc_macro")
    put("aucp_ageonly", "Age only (linear)", "auc_proximal")
    put("ll_m0", "Majority (always distal; training priors)", "log_loss"); put("brier_m0", "Majority (always distal; training priors)", "brier")
    put("acc_m0", "Majority (always distal; training priors)", "accuracy")
    N["ncorrect_primary"] = f"{int(M.get(P0, 'n_correct')[0])}"; N["ncorrect_ceiling"] = f"{int(M.get('Test-sample ceiling', 'n_correct')[0])}"
    N["ncorrect_m0"] = f"{int(M.get('Majority (always distal; training priors)', 'n_correct')[0])}"
    for rule, key in [("D1 equal-prior", "d1"), ("D2 BA-weights", "d2"), ("D3 F1-weights", "d3"), ("D4 cost-sensitive", "d4"),
                      ("D4 + temperature", "d4t"), ("D4 + Dirichlet", "d4d")]:
        for tag, pre in [("Primary", ""), ("M1", "m1_")]:
            row = f"{tag} {rule}"
            for m, mk in [("accuracy", "acc"), ("balanced_accuracy", "ba"), ("macro_f1", "f1"), ("recall_proximal", "recp"),
                          ("precision_proximal", "precp"), ("recall_distal", "recd"), ("recall_midshaft", "recm"),
                          ("auc_macro", "auc"), ("log_loss", "ll"), ("brier", "brier")]:
                put(f"{pre}{key}_{mk}", row, m)
            for m, mk in [("n_distal_to_proximal", "d2p"), ("n_midshaft_to_proximal", "m2p"), ("n_pred_proximal", "npredp")]:
                N[f"{pre}{key}_{mk}"] = f"{int(M.get(row, m)[0])}"
    for m, mk in [("recall_distal", "recd"), ("recall_midshaft", "recm")]:
        put(f"d0_{mk}", P0, m)
    cm = json.loads((RES / "confusion_matrices.json").read_text())
    N["d0_prox_to_distal"] = f"{cm[P0][2][0]}"; N["n_test_prox"] = f"{sum(cm[P0][2])}"
    N["d1_tp_prox"] = f"{cm['Primary D1 equal-prior'][2][2]}"
    for c, key in [("primary vs M1", "pm1"), ("primary vs cell reference", "pcell"), ("primary vs age only (linear)", "page"),
                   ("primary vs age only (spline)", "pages"), ("primary vs sex only", "psex"), ("D4 vs D0 (primary)", "d4d0"),
                   ("D4 vs D0 (M1)", "m1_d4d0"), ("D4+temperature vs D0 (primary)", "d4td0"), ("D4+Dirichlet vs D0 (primary)", "d4dd0"),
                   ("ceiling vs primary", "ceilp"), ("cross-fitted ceiling vs primary", "cfp")]:
        for m, mk in [("auc_macro", "auc"), ("log_loss", "ll"), ("brier", "brier"), ("auc_proximal", "aucp")]:
            N[f"delta_{key}_{mk}"] = sci(*M.delta(c, m))
    for n in ["LR", "GNB", "SVM", "RF", "GB"]:
        for s, sk in [("standard", "std"), ("cost_sensitive", "cs")]:
            put(f"ml_{n.lower()}_{sk}_auc", f"ML {n} {s}", "auc_macro")
            N[f"delta_ml_{n.lower()}_{sk}_auc"] = sci(*M.delta(f"ML {n} {s} vs primary", "auc_macro"))
        N[f"delta_ml_{n.lower()}_cs_vs_std_auc"] = sci(*M.delta(f"ML {n} cost-sensitive vs standard", "auc_macro"))
    for s, sk in [("standard", "std"), ("cost_sensitive", "cs")]:
        for out, ok in [("[decision_function]", "df"), ("[predict]", "pr")]:
            for m, mk in [("recall_proximal", "recp"), ("balanced_accuracy", "ba")]:
                put(f"svm_{sk}_{ok}_{mk}", f"ML SVM {s} {out}", m)
        put(f"svm_{sk}_proba_recp", f"ML SVM {s}", "recall_proximal"); put(f"svm_{sk}_df_auc", f"ML SVM {s} [decision_function]", "auc_macro")
    N["svm_cs_C"] = str(selml["SVM|cost_sensitive"]["params"]["C"]); N["svm_cs_gamma"] = str(selml["SVM|cost_sensitive"]["params"]["gamma"])
    N["lr_std_C"] = str(selml["LR|standard"]["params"]["C"]); N["lr_cs_C"] = str(selml["LR|cost_sensitive"]["params"]["C"])
    for tag in ("Primary", "M1"):
        a = meta["prior_shift_agreement"][tag]; pre = "" if tag == "Primary" else "m1_"
        N[f"{pre}d1d4_agree"] = f"{a['pct_agreement']:.1f}"; N[f"{pre}d1d4_kappa"] = f"{a['cohen_kappa']:.3f}"
        N[f"{pre}d1d4_ndis"] = f"{a['n_disagree']}"
    # calibration
    for row, key in [(P0, "p"), ("M1 D0 argmax", "m1"), ("Primary D4 cost-sensitive", "d4"), ("Primary D4 + Dirichlet", "d4d"),
                     ("Primary D4 + temperature", "d4t")]:
        for cls in ["distal", "midshaft", "proximal"]:
            for m in ["slope", "citl", "ece_q", "ece_u"]:
                e, lo, hi = M.cal(row, f"{m}_{cls}")
                N[f"cal_{key}_{m}_{cls}"] = ci(float(e), float(lo), float(hi), 2 if m in ("slope", "citl") else 3)
    # selection
    s = sel["selection"]
    N.update({"primary_name": prim, "primary_df": f"{sel['primary']['df']}",
              "knots_inner": " and ".join(f"{k:g}" for k in sel["primary"]["knots_inner"]),
              "knots_boundary": " and ".join(f"{k:.2f}" for k in sel["primary"]["knots_boundary"]),
              "cvll_primary": f"{s['mean'][prim]:.4f}", "cvll_m1": f"{s['mean']['M1']:.4f}", "cvll_m0": f"{s['mean']['M0']:.4f}",
              "n_candidates": f"{len(s['mean'])}", "alpha_primary": f"{a_star:g}", "alpha_best_mean": sel["alpha"]["best_by_mean"],
              "n_unseen": f"{meta['info']['n_unseen_test_records']}", "T_d4": f"{sel['recalibration']['primary_D4']['temperature_T']:.2f}"})
    for k, w in [("d2", sel["decision_weights"]["primary"]["D2_ba"]["w"]), ("d3", sel["decision_weights"]["primary"]["D3_f1"]["w"])]:
        N[f"{k}_weights"] = f"({w[0]:g}, {w[1]:.2f}, {w[2]:.2f})"
    pi = meta["pi_train"]; N["d1_weights"] = f"(1, {pi[0] / pi[1]:.2f}, {pi[0] / pi[2]:.2f})"
    N["pi_train"] = ", ".join(f"{p:.3f}" for p in pi)
    fr = fit.set_index("model")
    for a, b, key in [("M2(df=3)", "M1", "lr_nonlin"), (prim, f"M2(df={sel['primary']['df']})", "lr_inter"),
                      (f"M4(df={sel['primary']['df']})", prim, "lr_full")]:
        r = fr.loc[a]; N[f"{key}_chi2"] = f"{r.chi2:.1f}"; N[f"{key}_df"] = f"{int(r.df)}"; N[f"{key}_p"] = pval(r.p)
    N["aic_m1"] = f"{fr.loc['M1'].AIC:.1f}"; N["aic_primary"] = f"{fr.loc[prim].AIC:.1f}"
    N["bic_m1"] = f"{fr.loc['M1'].BIC:.1f}"; N["bic_primary"] = f"{fr.loc[prim].BIC:.1f}"
    N["ll_train_m1"] = f"{fr.loc['M1'].loglik:.1f}"; N["ll_train_primary"] = f"{fr.loc[prim].loglik:.1f}"
    co = pd.read_csv(RES / "m1_coefficients_train.csv")
    for contrast, ck in [("Midshaft vs Distal", "md"), ("Proximal vs Distal", "pd")]:
        for term, tk in [("age_cont", "age"), ("male", "male")]:
            r = co[(co.contrast == contrast) & (co.term == term)].iloc[0]
            N[f"or_{ck}_{tk}"] = ci(r.OR, r.OR_lo, r.OR_hi)
    # precision
    pr = prec.set_index("contrast").loc["primary vs M1"]
    N.update({"se_pm1": f"{pr.se:.4f}", "mdd_pm1": f"{pr.mdd_80:.3f}", "ciw_auc_primary": f"{(M.get(P0, 'auc_macro')[2] - M.get(P0, 'auc_macro')[1]):.3f}",
              "power_pm1_001": f"{100 * pr.power_delta_0_01:.0f}" if "power_delta_0_01" in pr else f"{100 * pr['power_delta_0.01']:.0f}",
              "power_pm1_002": f"{100 * pr['power_delta_0.02']:.0f}", "power_pm1_003": f"{100 * pr['power_delta_0.03']:.0f}"})
    N["pd1"], N["pd2"], N["pd3"] = "0.01", "0.02", "0.03"
    prs = prec[prec.contrast.str.startswith("ML ") & prec.contrast.str.contains("vs primary")]
    N["mdd_ml_range"] = f"{prs.mdd_80.min():.3f}{EN}{prs.mdd_80.max():.3f}"
    # robustness
    def rget(an, row, m):
        r = rob[(rob.analysis == an) & (rob.row == row) & (rob.metric == m)].iloc[0]; return ci(r.est, r.lo, r.hi)
    for an, key in [("temporal_primary", "temp"), ("temporal_sensitivity", "temp2"), ("repeated_excl_cross_split_prefixes", "rxc"),
                    ("repeated_excl_all_repeated_prefixes", "rxa"), ("excl_infants", "inf")]:
        for row, rk in [("Primary D0", "p"), ("M1 D0", "m1"), ("Primary D1", "d1")]:
            for m, mk in [("auc_macro", "auc"), ("log_loss", "ll"), ("accuracy", "acc"), ("balanced_accuracy", "ba"), ("recall_proximal", "recp")]:
                N[f"rob_{key}_{rk}_{mk}"] = rget(an, row, m)
        N[f"rob_{key}_n"] = f"{int(rob[rob.analysis == an].n_test.iloc[0]):,}"
    for row, rk in [("Primary, completed years", "p"), ("M1, completed years", "m1"), ("Cell reference, continuous-age cells", "cell")]:
        N[f"rob_enc_{rk}_auc"] = rget("encoding", row, "auc_macro")
    for lab in ("primary", "sensitivity"):
        t = robm["temporal"][lab]; k = "temp" if lab == "primary" else "temp2"
        N[f"rob_{k}_ntrain"] = f"{t['n_train']:,}"; N[f"rob_{k}_moved"] = f"{t['n_moved_to_early']}"
        N[f"rob_{k}_selected"] = f"{t['primary_selected']['name']}"
    N["rob_rxc_removed"] = f"{robm['repeated']['excl_cross_split_prefixes']['n_removed']}"
    N["rob_rxa_removed"] = f"{robm['repeated']['excl_all_repeated_prefixes']['n_removed']}"
    fc = fcv.set_index("model")
    for mod, k in [("Primary", "p"), ("M1", "m1")]:
        N[f"fcv_{k}_auc"] = f"{fc.loc[mod].auc_macro_mean:.3f} ± {fc.loc[mod].auc_macro_std:.3f}"
        N[f"fcv_{k}_ll"] = f"{fc.loc[mod].log_loss_mean:.3f} ± {fc.loc[mod].log_loss_std:.3f}"
    # audit facts
    N.update({"n_rep_prefixes": f"{aud['n_rep_prefixes']}", "n_rep_records": f"{aud['n_rep_records']}",
              "n_rep_cross": f"{aud['n_rep_prefixes_cross_split']}", "n_rep_cross_test": f"{aud['n_rep_test_records_cross_split']}",
              "rep_span_max": f"{aud['rep_span_max']:.1f}", "n_m12": f"{aud['n_M12']}", "n_month": f"{aud['n_month_coded']}",
              "date_min": aud["date_min"], "date_max": aud["date_max"], "cells_train": f"{aud['cells_train_populated']}",
              "cells_test": f"{aud['cells_test_populated']}", "cells_train_lt10": f"{aud['cells_train_lt10']}",
              "cells_test_lt10": f"{aud['cells_test_lt10']}", "cells_possible": f"{aud['cells_possible']}",
              "n_age_codes": f"{aud['age_codes_distinct']}", "B": f"{meta['bootstrap']['B']:,}",
              "n_clusters_test": f"{meta['bootstrap']['n_clusters_test']:,}", "n_id_17": f"{aud['n_id_17']}",
              "n_id_18_total": f"{aud['n_id_18']:,}",
              "n_before_2021": f"{aud['n_before_2021']:,}", "n_from_2021": f"{aud['n_from_2021']:,}"})
    # ------------------------------------------------------------------ Table 0 (study at a glance) and summary table
    T0 = pd.DataFrame([
        {"Item": "Problem", "Content": "Published PediURF image models are compared only with each other. The share of the site label "
         "explained by age and sex alone is unknown."},
        {"Item": "Research questions", "Content": "(1) How well do age and sex predict fracture site (probability, ranking, decision)? "
         "(2) What is the ceiling for any age-and-sex model on the official test set? (3) Do published image models exceed it? "
         "(4) How do decision rules, class weighting and recalibration trade proximal recall against precision and calibration?"},
        {"Item": "Objectives", "Content": "Estimate P(site | age, sex) with a parametric multinomial model selected in training data; "
         "evaluate it once on the official test set with cluster-bootstrap CIs; place it beside published results; test robustness."},
        {"Item": "Contributions", "Content": f"A reproducible non-imaging baseline (macro AUC {N['auc_primary']}; accuracy {N['acc_primary']}); "
         f"test-sample ceilings (AUC {N['auc_ceiling_est']}, accuracy {N['acc_ceiling_est']}); evidence that {N['tang_n_below_acc']} of "
         f"{N['tang_n_models']} published comparator networks had mean accuracies below the baseline and "
         f"{N['tang_n_not_above_ci']} did not exceed the upper limit of its 95% CI; decision-rule and recalibration results; "
         "open code and the full cell table."}])
    T0.to_csv(TAB / "Table1_study_at_a_glance.csv", index=False)
    T0b = pd.DataFrame([
        {"Question": "Discrimination (ranking)", "Result": f"Macro AUC {N['auc_primary']}; Hand–Till {N['ht_primary']}; proximal AUC {N['aucp_primary']}"},
        {"Question": "Probability accuracy", "Result": f"Log-loss {N['ll_primary']} (M0 {N['ll_m0_est']}); Brier {N['brier_primary']}"},
        {"Question": "Class decisions (argmax)", "Result": f"Accuracy {N['acc_primary']}; balanced accuracy {N['ba_primary']}; proximal recall 0"},
        {"Question": "Selected vs linear-age model", "Result": f"ΔAUC {N['delta_pm1_auc']}; Δlog-loss {N['delta_pm1_ll']}"},
        {"Question": "Ceiling for any age-and-sex model†", "Result": f"Macro AUC {N['auc_ceiling']}; accuracy {N['acc_ceiling']}; cross-fitted AUC {N['auc_crossfit']}"},
        {"Question": "Published image models", "Result": f"{N['tang_n_below_acc']}/{N['tang_n_models']} comparators with mean accuracy below the baseline; {N['tang_n_not_above_ci']}/{N['tang_n_models']} not above the upper 95% CI limit ({N['acc_primary_ci_hi_pct']}%); URFNet {N['urfnet_acc']}%"},
        {"Question": "Equal-prior decision rule (D1)", "Result": f"Proximal recall {N['d1_recp']}; proximal precision {N['d1_precp']}; balanced accuracy {N['d1_ba']}"},
        {"Question": "Cost-sensitive training (D4)", "Result": f"Same decisions as D1 for {N['d1d4_agree']}%; log-loss {N['d4_ll']}; after Dirichlet recalibration {N['d4d_ll']}"},
        {"Question": "Temporal validation (2021–2024)", "Result": f"Macro AUC {N['rob_temp_p_auc']}"}])
    T0b.to_csv(TAB / "Table2_summary.csv", index=False)
    (RES / "numbers_all.json").write_text(json.dumps(N, indent=1, ensure_ascii=False), encoding="utf-8")
    paper_tables()
    print(f"tables written; numbers_all.json keys: {len(N)}")


def paper_tables():
    """Rename the full tables to the numbering of the paper and write the shortened main tables.

    Main text: Tables 1-5. Complete versions: Supplementary Tables S12-S15.
    """
    full = {"Table4_models_references": "TableS12_models_references",
            "Table5_image_models_vs_baseline": "TableS13_image_models_vs_baseline",
            "Table6_decision_rules": "TableS14_decision_rules",
            "Table7_robustness": "TableS15_robustness"}
    for old, new in full.items():
        (TAB / f"{old}.csv").replace(TAB / f"{new}.csv")
    (TAB / "Table2_summary.csv").unlink(missing_ok=True)

    pd.DataFrame({"Item": ["Problem", "Research questions", "Objectives", "Contributions"], "Content": [
        "Published PediURF image models are compared only with each other; how much of the site label age and sex "
        "already explain is unknown.",
        "(1) How well do age and sex predict fracture site as a probability, a ranking and a decision? (2) What is the "
        "ceiling for any age-and-sex model on the official test set? (3) Do published image models exceed this baseline? "
        "(4) How do decision rules and class weighting trade proximal recall against precision and calibration?",
        "Select a parametric multinomial model in the training data, evaluate it once on the official test set with "
        "cluster-bootstrap CIs, compare it with published results and check its robustness.",
        "A reproducible non-imaging baseline with the full age-by-sex cell table; test-sample information ceilings; a "
        "comparison with all published PediURF image models; decision-rule and calibration results; open code."]}
    ).to_csv(TAB / "Table1_study_at_a_glance.csv", index=False)

    cohort = pd.read_csv(TAB / "Table3_cohort.csv").drop(columns=["Total: age, mean ± SD"])
    cohort.to_csv(TAB / "Table2_cohort.csv", index=False)
    (TAB / "Table3_cohort.csv").unlink()

    m = pd.read_csv(TAB / "TableS12_models_references.csv").set_index("Model")
    rows = ["M0: class priors (always distal)", "Age only (linear)", "M1: linear age + sex",
            "M3(df=3): spline age + sex + age×sex (primary)", "Smoothed cell-frequency reference (α = 10)",
            "Cross-fitted test-cell reference†", "Test-sample ceiling (test-cell proportions)†"]
    cols = ["Macro OvR AUC", "Log-loss", "Brier (0–2)", "Accuracy", "Balanced accuracy", "AUC proximal"]
    m = m.loc[rows, cols].reset_index()
    m["Model"] = m["Model"].replace({"M3(df=3): spline age + sex + age×sex (primary)": "M3: spline age + sex + age×sex (selected)",
                                     "Cross-fitted test-cell reference†": "Cross-fitted test-cell reference",
                                     "Test-sample ceiling (test-cell proportions)†": "Test-sample ceiling"})
    m.to_csv(TAB / "Table3_models.csv", index=False)

    im = pd.read_csv(TAB / "TableS13_image_models_vs_baseline.csv").set_index("Model")
    rows = ["URFNet", "Vit_L", "MobileNet_V3_Small", "Test-sample ceiling (age × sex)†", "Age + sex, M3(df=3) (argmax)",
            "ResNet50", "EfficientFormer_L3", "EfficientFormer_L1", "MobileNet_V2", "EfficientNet_B1", "DenseNet169",
            "Always distal"]
    im = im.loc[rows].reset_index()

    def point(v, keep_ci=False):
        v = str(v).split(";")[0].strip()
        if "±" in v:
            return v.split("±")[0].strip()
        return v if keep_ci else v.split("(")[0].strip()

    short = pd.DataFrame({
        "Model": im["Model"].replace({"Age + sex, M3(df=3) (argmax)": "Age and sex, selected model",
                                      "Test-sample ceiling (age × sex)†": "Ceiling for age and sex",
                                      "Always distal": "Always distal"}),
        "Input": im["Input / unit"].map(lambda u: "Two views" if u.startswith("dual") else
                                        ("Single image" if u.startswith("single") else "Age and sex")),
        "Accuracy %": [point(v, keep_ci=not str(v).count("±")) for v in im["Accuracy %"]],
        "Precision %": im["Precision %"].map(point), "Recall %": im["Recall %"].map(point),
        "F1 %": im["F1 %"].map(point)})
    short.loc[short.Model == "Always distal", "Input"] = "None"
    short.to_csv(TAB / "Table4_image_models.csv", index=False)

    dr = pd.read_csv(TAB / "TableS14_decision_rules.csv").set_index("Model")
    rows = ["D0 argmax", "D1 equal-prior", "D2 BA-weights", "D4 cost-sensitive", "D4 + Dirichlet"]
    cols = ["Log-loss", "Accuracy", "Balanced accuracy", "Recall proximal", "Precision proximal",
            "Distal → proximal, n", "Midshaft → proximal, n"]
    dr.loc[rows, cols].reset_index().to_csv(TAB / "Table5_decision_rules.csv", index=False)


if __name__ == "__main__":
    main()
