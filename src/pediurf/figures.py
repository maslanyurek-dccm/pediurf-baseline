"""Figures (300-dpi PNG + vector PDF). Reads results/ and data_derived/ only.
Run: PYTHONPATH=src python -m pediurf.figures"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from statsmodels.nonparametric.smoothers_lowess import lowess  # noqa: E402

from pediurf.io import ROOT, load_config, read_train  # noqa: E402
from pediurf.models import Spec, fit_statsmodels  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
CLS = ["Distal", "Midshaft", "Proximal"]
COL = {"Distal": "#2b6cb0", "Midshaft": "#c05621", "Proximal": "#2f855a"}
SEX = {0: ("Girls", "-"), 1: ("Boys", "--")}


def save(fig, name):
    d = ROOT / "figures"; d.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig1_flow(aud, meta, sel, rob):
    """Study workflow. Box sizes are computed from the rendered text so that nothing overflows."""
    fig = plt.figure(figsize=(7.2, 8.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 120)
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    FS, PADX, PADY, EC = 7.4, 2.2, 1.6, "#4a5568"

    def size(title, lines):
        t = ax.text(0, 0, "\n".join([title] + lines), fontsize=FS, linespacing=1.35)
        bb = t.get_window_extent(rend); t.remove()
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return x1 - x0 + 2 * PADX, y1 - y0 + 2 * PADY

    def box(cx, top, w, h, title, lines, fc):
        ax.add_patch(FancyBboxPatch((cx - w / 2, top - h), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fc, ec=EC, lw=0.8))
        ax.text(cx, top - PADY, title, ha="center", va="top", fontsize=FS, fontweight="bold", linespacing=1.35)
        ax.text(cx, top - PADY - 2.45, "\n".join(lines), ha="center", va="top", fontsize=FS, linespacing=1.35)
        return dict(cx=cx, top=top, bottom=top - h, left=cx - w / 2, right=cx + w / 2, mid=top - h / 2)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=EC, lw=0.8,
                                                            mutation_scale=8, shrinkA=0, shrinkB=0))

    def line(xs, ys):
        ax.plot(xs, ys, color=EC, lw=0.8, solid_capstyle="butt")

    primary = sel["primary"]["name"].replace("(df=3)", " (df = 3)")
    alpha = f"{float(sel['alpha']['chosen']):g}"
    B = f"{meta['bootstrap']['B']:,}"
    C = {
        "data": ("PediURF metadata (figshare, version 2)",
                 [f"{aud['n_total']:,} records with a confirmed forearm fracture",
                  "Predictors: age and sex", "Outcome: distal, midshaft or proximal"]),
        "audit": ("Data audit",
                  [f"Examination dates {aud['date_min'][:4]}–{aud['date_max'][:4]}",
                   f"{aud['n_rep_prefixes']} repeated identifier prefixes, {aud['n_rep_prefixes_cross_split']} across splits",
                   "Age codes and age-by-sex cell table"]),
        "split": ("Official split (primary analysis)",
                  [f"Training set: n = {aud['n_train']:,}", f"Test set: n = {aud['n_test']:,}"]),
        "second": ("Secondary designs",
                   ["Temporal split: 2013–2020 vs 2021–2024", "(alternative cut-point 2022)",
                    "Later records of earlier prefixes excluded",
                    f"({rob['temporal']['primary']['n_excluded']} and {rob['temporal']['sensitivity']['n_excluded']} records)",
                    "Grouped CV on all records (10 × 5)"]),
        "select": ("Model selection (training set only)",
                   ["5 × 5 CV grouped by prefix", "M0–M4, spline df 3–5", "Log-loss with one-SE rule",
                    f"Selected: {primary}", f"Cell reference: α = {alpha}",
                    "Decision weights (D2, D3)", "Recalibration maps for D4"]),
        "robust": ("Robustness",
                   ["Temporal validation", "Exclusion of repeated prefixes", "Age encoding, infants",
                    "α sensitivity", "Precision (MDD)"]),
        "evaluation": ("Test-set evaluation (re-run in revision)",
                 ["Probabilities: log-loss, Brier score, calibration", "Ranking: one-vs-rest and Hand–Till AUC",
                  "Labels: accuracy, BA, macro-F1, MCC,", "recall and precision",
                  f"Paired cluster bootstrap, B = {B}"]),
        "compare": ("Comparisons on the test set",
                    ["Smoothed cell-frequency reference", "Test-sample ceiling, cross-fitted version",
                     "Published image models (Tang et al.)", "Flexible classifiers (supplement)"]),
    }
    S = {k: size(*v) for k, v in C.items()}
    wl = max(S[k][0] for k in ("split", "select", "evaluation")); wr = max(S[k][0] for k in ("second", "robust", "compare"))
    wc = max(S[k][0] for k in ("data", "audit"))
    gapx, gapy = 6.0, 4.0
    xl = 50 - gapx / 2 - wl / 2; xr = 50 + gapx / 2 + wr / 2
    h = lambda *ks: max(S[k][1] for k in ks)
    top = 118
    b_data = box(50, top, wc, h("data"), *C["data"], "#ebf8ff"); top = b_data["bottom"] - gapy
    b_audit = box(50, top, wc, h("audit"), *C["audit"], "#f7fafc"); top = b_audit["bottom"] - gapy * 1.4
    hr = h("split", "second")
    b_split = box(xl, top, wl, hr, *C["split"], "#ebf8ff"); b_sec = box(xr, top, wr, hr, *C["second"], "#f7fafc")
    top = b_split["bottom"] - gapy; hr = h("select", "robust")
    b_sel = box(xl, top, wl, hr, *C["select"], "#f0fff4"); b_rob = box(xr, top, wr, hr, *C["robust"], "#f7fafc")
    top = b_sel["bottom"] - gapy; hr = h("evaluation", "compare")
    b_test = box(xl, top, wl, hr, *C["evaluation"], "#fffaf0"); b_cmp = box(xr, top, wr, hr, *C["compare"], "#f7fafc")

    arrow(50, b_data["bottom"], 50, b_audit["top"])
    yb = (b_audit["bottom"] + b_split["top"]) / 2
    line([50, 50], [b_audit["bottom"], yb]); line([xl, xr], [yb, yb])
    arrow(xl, yb, xl, b_split["top"]); arrow(xr, yb, xr, b_sec["top"])
    arrow(xl, b_split["bottom"], xl, b_sel["top"]); arrow(xr, b_sec["bottom"], xr, b_rob["top"])
    arrow(xl, b_sel["bottom"], xl, b_test["top"])
    arrow(b_test["right"], b_test["mid"], b_cmp["left"], b_cmp["mid"])
    lo = b_test["bottom"] - 2
    fig.set_size_inches(7.2, 8.6 * (120 - lo) / 120)  # crop without changing the scale
    ax.set_ylim(lo, 120)
    save(fig, "Figure1_study_flow")


def fig2_probabilities(sel, pred):
    tr = read_train()
    prim = Spec(sel["primary"]["family"], sel["primary"]["df"])
    res, m = fit_statsmodels(prim, tr)
    grid = pd.DataFrame([(a, s) for s in (0, 1) for a in np.linspace(tr.age_cont.min(), 17, 200)],
                        columns=["age_cont", "male"]); grid["y"] = 0
    X = m._design(grid, fit=False)
    rng = np.random.default_rng(load_config()["seeds"]["global"])
    beta = np.asarray(res.params).ravel(order="F"); cov = np.asarray(res.cov_params())
    draws = rng.multivariate_normal(beta, cov, 2000)
    K = X.shape[1]

    def probs(b):
        eta = np.column_stack([np.zeros(len(X)), X @ b[:K], X @ b[K:]])
        e = np.exp(eta - eta.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
    Pm = probs(beta); Pd = np.stack([probs(b) for b in draws])
    lo, hi = np.percentile(Pd, [2.5, 97.5], axis=0)
    obs = pd.DataFrame({"age": np.r_[tr.age_int.values, np.where(pred["age"] < 1, 0, np.floor(pred["age"]))],
                        "male": np.r_[tr.male.values, pred["male"]], "y": np.r_[tr.y.values, pred["y"]],
                        "set": ["Training"] * len(tr) + ["Test"] * len(pred["y"])})
    obs["age"] = obs.age.clip(upper=15)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=False)
    for k, ax in enumerate(axes):
        for s in (0, 1):
            sub = grid.male == s
            ax.plot(grid.age_cont[sub], Pm[sub, k], SEX[s][1], color=COL[CLS[k]], lw=1.4, label=f"{SEX[s][0]} (model)")
            ax.fill_between(grid.age_cont[sub], lo[sub, k], hi[sub, k], color=COL[CLS[k]], alpha=0.15, lw=0)
            for st, mk in [("Training", "o"), ("Test", "^")]:
                g = obs[(obs.male == s) & (obs.set == st)].groupby("age")["y"].agg(
                    p=lambda v: (v == k).mean(), n="size").reset_index()
                ax.scatter(g.age + (0.12 if st == "Test" else 0), g.p, s=4 + g.n / 4, marker=mk,
                           facecolors="none" if s == 0 else COL[CLS[k]], edgecolors=COL[CLS[k]], lw=0.7, alpha=0.8,
                           label=f"{SEX[s][0]}, {st.lower()} (observed)")
        ax.set_title(f"P({CLS[k]} | age, sex)"); ax.set_xlabel("Age (years; ≥15 pooled for observed points)")
        ax.set_ylim(0, 1 if k < 2 else 0.5); ax.set_xticks(range(0, 18, 2))
    axes[0].set_ylabel("Probability")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, "Figure2_probability_by_age_sex")


def fig3_calibration(pred):
    rows = [("Primary D0 argmax", "Primary model"), ("Primary D4 cost-sensitive", "Cost-sensitive (D4)"),
            ("Primary D4 + Dirichlet", "D4 + Dirichlet recalibration")]
    y = pred["y"]
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 8))
    for i, (key, lab) in enumerate(rows):
        P = pred[f"P__{key}"]
        for k in range(3):
            ax = axes[i, k]; yk = (y == k).astype(float); pk = P[:, k]
            g = pd.DataFrame({"p": np.round(pk, 6), "y": yk}).groupby("p")["y"].agg(["mean", "size"]).reset_index()
            ax.scatter(g.p, g["mean"], s=3 + g["size"] / 2, color=COL[CLS[k]], alpha=0.6, lw=0)
            q = pd.qcut(pk, 10, duplicates="drop"); gq = pd.DataFrame({"p": pk, "y": yk, "q": q}).groupby("q", observed=True).mean()
            ax.plot(gq.p, gq.y, "s", ms=3.5, mfc="white", mec="black", mew=0.7)
            lw = lowess(yk, pk, frac=0.75, it=0, return_sorted=True)  # it=0: no robustness iterations for binary y
            ax.plot(lw[:, 0], lw[:, 1], color="black", lw=1)
            hi = max(pk.max(), g["mean"].max()) * 1.05
            ax.plot([0, hi], [0, hi], ":", color="grey", lw=0.8); ax.set_xlim(0, hi); ax.set_ylim(0, hi)
            if i == 0: ax.set_title(CLS[k])
            if k == 0: ax.set_ylabel(f"{lab}\nobserved proportion")
            if i == 2: ax.set_xlabel("Predicted probability")
    fig.tight_layout(); save(fig, "FigureS2_calibration")


def fig4_decisions(cms, curve, meta):
    keys = [("Primary D0 argmax", "D0 argmax"), ("Primary D1 equal-prior", "D1 equal-prior"),
            ("Primary D2 BA-weights", "D2 BA-optimised weights"), ("Primary D4 cost-sensitive", "D4 cost-sensitive")]
    fig = plt.figure(figsize=(10, 7.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.35])
    for i, (k, lab) in enumerate(keys):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        C = np.array(cms[k]); R = C / C.sum(1, keepdims=True)
        ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
        for a in range(3):
            for b in range(3):
                ax.text(b, a, f"{C[a, b]}\n({R[a, b]:.0%})", ha="center", va="center", fontsize=10,
                        color="white" if R[a, b] > 0.6 else "black")
        ax.set_xticks(range(3)); ax.set_xticklabels(["D", "M", "P"], fontsize=9); ax.set_yticks(range(3))
        ax.set_yticklabels(["D", "M", "P"], fontsize=9); ax.set_title(lab, fontsize=10)
        ax.set_xlabel("Predicted", fontsize=9); ax.spines[:].set_visible(False)
        ax.set_ylabel("True", fontsize=9)
    ax = fig.add_subplot(gs[:, 2])
    for c, lab, col in [("recall_proximal", "Proximal recall", COL["Proximal"]), ("precision_proximal", "Proximal precision", "#805ad5"),
                        ("accuracy", "Accuracy", "black"), ("balanced_accuracy", "Balanced accuracy", "grey")]:
        ax.plot(curve.w_prox, curve[c], color=col, lw=1.5, label=lab)
    ax.axvline(1 / meta["pi_train"][2] * meta["pi_train"][0], ls=":", color="grey", lw=0.8)
    ax.set_xlabel("Proximal weight (distal = midshaft = 1)", fontsize=9); ax.set_ylim(0, 1.05)
    ax.tick_params(labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    ax.set_title("Exploratory trade-off on test set\n(dotted line = D1)", fontsize=10)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.2, wspace=0.35, hspace=0.6); save(fig, "Figure4_decision_rules")


def fig5_tang(tang, base):
    t = tang.sort_values("accuracy_pct")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    ypos = np.arange(len(t))
    for ax, col, sd, bkey, title in [(axes[0], "accuracy_pct", "accuracy_sd", "accuracy", "Accuracy (%)"),
                                     (axes[1], "recall_pct", "recall_sd", "macro_recall", "Recall (%): macro recall or balanced accuracy")]:
        colors = ["#c53030" if v < 100 * base["Primary D0 argmax"]["accuracy"][0] else "#4a5568" for v in t.accuracy_pct]
        ax.errorbar(t[col], ypos, xerr=t[sd], fmt="o", ms=3.5, color="#4a5568", ecolor="#a0aec0", lw=0.8, zorder=3,
                    label="Image model, mean ± SD over 5 seeds" if ax is axes[0] else None)
        ax.scatter(t[col], ypos, s=12, c=colors, zorder=4)
        for name, ls, c in [("Majority (always distal; training priors)", ":", "black"), ("Primary D0 argmax", "-", "#2b6cb0"),
                            ("Test-sample ceiling", "--", "#2f855a")]:
            est, lo, hi = base[name][bkey]
            ax.axvline(100 * est, ls=ls, color=c, lw=1, label={"Majority (always distal; training priors)": "Always distal",
                                                              "Primary D0 argmax": "Age + sex model (band: bootstrap 95% CI)",
                                                              "Test-sample ceiling": "Test-sample ceiling (age × sex)"}[name])
            if name == "Primary D0 argmax":
                ax.axvspan(100 * lo, 100 * hi, color=c, alpha=0.1, lw=0)
        ax.set_xlabel(title); ax.grid(axis="x", lw=0.3)
    axes[0].set_yticks(ypos); axes[0].set_yticklabels(t.model, fontsize=7)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); save(fig, "Figure3_image_models_vs_baseline")


def figS_years():
    y = pd.read_csv(ROOT / "data_derived/cases_by_year.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    ax[0].bar(y.year, y.n, color="#a0aec0"); ax[0].set_title("Records per examination year"); ax[0].set_xlabel("Year")
    for c, col in [("distal_pct", COL["Distal"]), ("midshaft_pct", COL["Midshaft"]), ("proximal_pct", COL["Proximal"]),
                   ("male_pct", "black")]:
        ax[1].plot(y.year, y[c], "o-", ms=3, color=col, label=c.replace("_pct", " %"))
    ax[1].axvline(2020.5, ls=":", color="grey"); ax[1].set_title("Class and sex distribution by year")
    ax[1].legend(frameon=False, fontsize=7, ncol=2); ax[1].set_xlabel("Year (2024: Jan–Apr)")
    fig.tight_layout(); save(fig, "FigureS1_years")


def main():
    res = ROOT / "results"
    aud = json.loads((res / "audit.json").read_text()); meta = json.loads((res / "evaluation_meta.json").read_text())
    sel = json.loads((res / "selection.json").read_text())
    rob = json.loads((res / "robustness_meta.json").read_text())
    pred = dict(np.load(ROOT / "data_derived/test_predictions.npz", allow_pickle=False))
    cms = json.loads((res / "confusion_matrices.json").read_text())
    curve = pd.read_csv(res / "tradeoff_curve.csv")
    tm = pd.read_csv(res / "test_metrics.csv")
    base = {r: {m: tuple(tm[(tm.row == r) & (tm.metric == m)][["est", "lo", "hi"]].values[0])
                for m in ("accuracy", "macro_recall")} for r in
            ["Majority (always distal; training priors)", "Primary D0 argmax", "Test-sample ceiling"]}
    fig1_flow(aud, meta, sel, rob); fig2_probabilities(sel, pred); fig3_calibration(pred)
    fig4_decisions(cms, curve, meta); fig5_tang(pd.read_csv(ROOT / "inputs/tang_table2.csv"), base); figS_years()
    print("figures written")


if __name__ == "__main__":
    main()
