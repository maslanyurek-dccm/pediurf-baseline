# Analysis plan — PediURF demographic baseline (major revision)

**Status:** fixed on 23 November 2026, before any revised model was fitted or evaluated on the test set.
Freeze record: `docs/analysis_plan_freeze.md`. Changes after freezing are listed in §13 with date and reason.

**Note on the test set.** The official test set was evaluated in
the submitted version of this manuscript, and its descriptive composition (counts by class, sex, age
code and cell, in the data audit) was inspected again during the revision. The analyses below are therefore
**not** preregistered, prespecified or a-priori. The paper therefore states: *"The analysis plan was fixed
before re-running the test evaluation in the revision."* No choice below uses test outcomes, and no
test-set result from the submitted version is used to choose between options.

---

## 1. Estimand and intended use

- **Population:** children (0–17 y) with a radiographically confirmed forearm (ulna and/or radius)
  fracture with complete AP + lateral views in the PediURF source population (Shenzhen Children's
  Hospital, 2013–2024), labelled into one of three sites by the dataset creators.
- **Estimand:** P(site = k | age, sex, confirmed forearm fracture), k ∈ {distal, midshaft, proximal}.
- **Not** a probability of fracture, not a screening or diagnostic model.
- **Prediction time / use:** a non-imaging reference available before image analysis, used to
  (a) benchmark image-only and multimodal models on the same split, (b) supply class priors.
- **Output types are evaluated separately:** probabilities (log-loss, Brier, calibration), rankings
  (OvR AUC, Hand–Till), class labels (accuracy, BA, macro-F1, MCC, per-class recall/precision).

## 2. Data and preprocessing

- Files: figshare 10.6084/m9.figshare.29998954 v2 (checksums in `docs/data_audit.md`). Test-file
  column names taken from the training file.
- **Primary analysis set:** official split, train n = 4,212, test n = 1,053, all records.
- **Cluster unit:** 6-digit folder-ID prefix (17-digit IDs zero-padded; non-standard IDs: leading
  6 digits). Used for grouped CV and cluster bootstrap. Folder IDs are never published.
- **Age:** primary = continuous years, `M*` → months/12, `Yk` → k (M12 = Y1 = 1.0).
  Alternatives (robustness analyses): (ii) completed years, `M*` → 0; (iii) categorical code (cells only).
- **Sex:** male = 1, female = 0.
- **Date:** 8-digit field of the folder ID, interpreted as examination date (assumption, stated).

## 3. Inner cross-validation (all selection; training set only)

- **Scheme ("selection CV"):** 5 repeats × `StratifiedGroupKFold(n_splits=5, shuffle=True)`,
  stratified by class, grouped by prefix; repeat r uses seed `cv_select + r`.
  25 train/validation pairs, identical for every candidate.
- Spline knots and any scaling are recomputed inside each training fold.
- Out-of-fold (OOF) predictions: for each repeat, every training record receives one OOF prediction;
  OOF sets are used for decision-weight and recalibration fitting (§6, §7).
- **Paired 1-SE rule:** among candidates, compute mean validation log-loss over the 25 folds; let b be
  the best. A candidate is "tied with b" if its mean is ≤ mean(b) + SE, where SE = SD of the 25
  per-fold paired differences (candidate − b) / √25. Among tied candidates, choose the one with the
  fewest parameters (ties in parameter count → smaller df, then simpler family in the order M0 < M1 <
  M2 < M3 < M4). This is the operationalisation of "lowest log-loss; on ties, the simpler model".

## 4. Models

All fitted by unpenalised multinomial maximum likelihood (`statsmodels` MNLogit; reference category
distal); a `scikit-learn` `LogisticRegression(penalty=None)` fit must agree to ≤ 1e-4 in predicted
probabilities (unit test). Spline = natural cubic regression spline, `patsy cr(age, df, constraints="center")`
(full-rank basis; the uncentred basis used previously was collinear with the intercept),
knots at quantiles of training age.

| ID | Linear predictor (per non-reference class) | df grid | parameters (×2 classes) |
|---|---|---|---|
| M0 | intercept | — | 2 |
| M1 | age + sex | — | 6 |
| M2 | spline(age, df) + sex | 3, 4, 5 | 2(df+2) |
| M3 | spline(age, df) + sex + age×sex (linear) | 3, 4, 5 | 2(df+3) |
| M4 | spline(age, df) × sex | 3, 4, 5 | 2(2df+2) |

- **Candidates for the primary model:** 11 (M0, M1, M2–M4 × df).
- **Primary model** = output of the §3 rule. Fixed before test evaluation; recorded in
  `results/selection.json`.
- **M1 is kept as the comparison model** in all main tables (it was the submitted reference).
- **Single-variable ablations** (test metrics only, no selection): age only and sex only, in M1 form
  (linear age; sex) and in the primary model's form with the sex (or age) terms removed.
- Reported for M0–M4 (training fit): coefficients/ORs with Wald 95% CIs (M1), log-likelihood,
  parameter count, AIC, BIC, LR tests M2 vs M1, M3 vs M2, M4 vs M3 (df = difference in rank),
  knot positions and df; and their test metrics.
- **Cell-frequency reference** ("smoothed age-by-sex cell-frequency reference"): cells = age code ×
  sex. p̂_cell = (n_cell,k + α π_k) / (n_cell + α), π = training class proportions; cells without
  training records → π. α ∈ {0.5, 1.5, 3, 10}; **primary α** selected by mean selection-CV log-loss
  (smallest; ties as §3, preferring larger α = more shrinkage). All four α are reported. Number of
  test records in unseen cells reported.

## 5. Information-ceiling references (test sample; not deployable)

- **Test-sample ceiling:** p = test cell proportions (age code × sex). Reported as the maximum
  accuracy, per-class OvR AUC and Brier achievable on *this* test sample by any function of
  (age code, sex), with the short derivation in Methods/Supplement; explicitly not a ceiling for BA,
  macro-F1 or recall. Flagged in tables ("uses test labels").
- **Cross-fitted alternative:** test split into K = 5 stratified folds (seed `global`); each fold
  predicted with the cell proportions of the other four test folds, shrunk with the primary α toward π.
  Reported with the same flag.

## 6. Decision rules (on the primary model; M1 for comparison)

π_k = training class proportion. All weights chosen on training OOF predictions only.
- **D0** argmax p.
- **D1** equal-prior rescaling: p′_k = (p_k/π_k) / Σ_j (p_j/π_j); argmax p′. p′ is a decision score,
  not a calibrated probability.
- **D2 / D3** weighted argmax of w ⊙ p with w = (1, w_mid, w_prox); grid w_mid ∈ {0.50, 0.55, …, 4.00},
  w_prox ∈ {0.50, 0.55, …, 12.00} (step 0.05). D2 maximises mean (over 5 repeats) OOF balanced
  accuracy, D3 mean OOF macro-F1. Ties → the w closest (Euclidean in log w) to D1's weights (1/π).
- **D4** cost-sensitive training: same specification as the primary model, fitted with
  inverse-frequency class weights (balanced weights, n/(3 n_k)); argmax.
- **Prior-shift equivalence:** state theory (weighted likelihood of a correctly specified multinomial
  model shifts intercepts by log w_k; slopes change only under misspecification). Empirical checks:
  D1 vs D4 patient-level agreement (%), Cohen's κ, ΔAUC (D4 − D0 probabilities) with CI, for the
  primary model and for M1. Hypothesis to report as found: the AUC loss of weighting is smaller for
  the primary (spline) model than for M1.
- **Trade-off curve:** w_prox from 1 to 1/π_prox (step 0.05) with w_mid = 1: test proximal recall,
  accuracy, BA, proximal precision (descriptive curve; no selection).
- Per rule: confusion matrix; per-class recall and precision with CI; number of distal and midshaft
  cases assigned to proximal.
- **Supplement (flexible classifiers):** cost-sensitive minus standard paired ΔAUC with CI for each ML algorithm.

## 7. Calibration

- Per-class OvR: calibration slope and calibration-in-the-large (logistic recalibration on logit p;
  CITL with slope fixed at 1), each with cluster-bootstrap CI.
- **ECE:** primary = 10 equal-frequency bins per class, built on sorted predicted probability with
  ties kept in the same bin; secondary = grouping by unique predicted value (one group per cell).
  Both with CI. Absolute-difference ECE weighted by bin size.
- Reliability plots: unique-value/cell groups (point size ∝ n), quantile bins, LOESS (frac = 0.75)
  curve.
- **Post hoc recalibration of D4** (and of the cost-sensitive ML models in the supplement):
  temperature scaling (1 parameter) and Dirichlet/matrix scaling on log p (3×3 + 3, unregularised),
  each fitted on D4's training OOF predictions (pooled over repeats), then applied to the test set.
  Question reported: does recalibration recover the calibration of the unweighted model?

## 8. Metrics (single implementation in `metrics.py`)

Macro OvR ROC-AUC (primary discrimination; equal class weight justified by the clinical importance of
the rare proximal class), per-class OvR AUC, Hand–Till (`multi_class="ovo"`, macro), log-loss
(natural log, probabilities clipped at 1e-15), multiclass Brier (sum over classes, range 0–2),
accuracy, balanced accuracy, macro-F1, MCC (multiclass, Gorodkin), per-class recall and precision,
confusion matrices. Tang-comparable metrics (§10).

## 9. Uncertainty

- **Test CIs:** percentile bootstrap, B = 2000, resampling **prefix clusters** with replacement
  (seed `bootstrap`); one index set generated once and used for every model and metric (paired).
  Samples in which a class is absent are redrawn (count reported).
- **Differences:** paired cluster-bootstrap Δ with 95% percentile CI. Planned contrasts:
  primary vs M1; primary vs cell reference (primary α); primary vs ablations; D4 vs D0 (AUC);
  each ML algorithm vs primary (supplement); cost-sensitive vs standard per algorithm (supplement).
  **No p-values, no multiplicity adjustment, no equivalence margins.** CIs are stated as unadjusted;
  wording avoids "significant"/"non-significant".
- **Precision:** bootstrap SE of ΔAUC for primary vs M1 and for typical ML contrasts;
  minimum detectable difference at 80% power, two-sided 5%: MDD ≈ 2.80 × SE; and the probability of
  a CI excluding 0 for true ΔAUC = 0.01, 0.02, 0.03 under a normal approximation with that SE.

## 10. Comparison with published image models

- Source: `inputs/tang_table2.csv` (Tang et al. 2026, Table 2; 21 comparators + URFNet, mean ± SD of
  5 seeds), checked once more line by line against the PDF before use.
- Baseline rows: always-distal; primary model D0 and D1; M1 D0; test-sample ceiling.
- Baseline metrics: accuracy, macro precision, macro recall (= BA), **Tang-style F1** = harmonic mean
  of macro P and macro R, and true macro-F1. Units: image-level for comparators, case-level for
  URFNet; baseline values are identical at both levels (both views share label and demographics).
- Notes in table: averaging not stated by Tang et al.; image-level units for the comparators and
  case-level units for URFNet.

## 11. Robustness and secondary analyses

- **Temporal split:** training uses the records dated before the cut and testing uses the prefixes
  whose first record falls on or after the cut. Later records of prefixes that started before the
  cut are left out (amended on 2026-11-29, see the note below). Primary cut 2021-01-01 (2013–2020 → 2021–2024), sensitivity
  2022-01-01. Full §3–§4 selection repeated on the temporal training part; evaluated once on the
  later part. Reported as secondary, not replacing the official split.
  *Amendment, 2026-11-29.* The frozen plan assigned such prefixes wholly to the earlier period, which
  placed 10 (2021 cut) and 12 (2022 cut) records dated after the cut in the training data. The rule
  was changed to keep the training period strictly before the cut. Test sets, model settings and
  seeds are unchanged; the macro AUC of the selected model was 0.675 and 0.674 under both rules.
- **Repeated prefixes:** test-set re-evaluation of the already-fitted models (a) excluding test
  records whose prefix also occurs in training; (b) excluding all records with repeated prefixes from
  the test set. Training fits unchanged.
- **Repeated CV on all records:** 10 repeats × 5-fold `StratifiedGroupKFold` (seed `cv_full + r`) on all
  5,265 records for the primary specification (fixed, not re-selected) and M1; mean ± fold-level SD
  and fold distribution of macro AUC, log-loss, Brier, BA.
- **Age encoding:** primary specification refitted with age encoding (ii); cell reference with
  continuous-age cells (M12 merged with Y1) vs age-code cells; and excluding month-coded infants.
- **α sensitivity:** §4 cell reference, all α.
- **Precision:** §9.
- Terminology: "internal holdout validation"; external validation absent (limitation).

## 12. Supplement-only analyses and descriptives

- **Flexible classifiers:** LR, GNB, SVM-RBF, RF, GB with the hyperparameter grids and scoring (macro AUC)
  of the submitted version, standard and
  cost-sensitive, but inner CV now grouped by prefix (`StratifiedGroupKFold`, 5 folds, seed
  `cv_select`). Report test macro AUC, per-class AUC, log-loss, Brier, BA, proximal recall, ΔAUC vs
  primary (CI), selected hyperparameters (incl. LR C for both strategies). SVM: AUC and labels from
  `predict_proba` (Platt, internal CV), `decision_function` (OvR scores) and `predict`.
- **Descriptives:** cohort table with total/train/test columns; class-wise age and sex; Kruskal–Wallis + ε²,
  χ² + Cramér's V on all records (descriptive); case-mix comparison with `inputs/external_epi.csv`
  (only verified values); class and sex by year.

## 13. Change log

(empty at freeze)

- **2026-11-24 — clarification (implementation detail, no change of rule).** Spline knots: with
  `cr(df, constraints="center")` the basis has df columns and df + 1 knots; the df − 1 inner knots are
  at equally spaced quantiles of training age, the two boundary knots at the training minimum and
  maximum (patsy default); values outside are extrapolated linearly. In sklearn ≥ 1.8 the unpenalised
  fit is written `C=np.inf` (identical results to `penalty=None`). Neither affects any selection.
