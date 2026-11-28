# PediURF non-imaging baseline

Analysis code for the article *A Reproducible Non-Imaging Baseline for Machine-Learning Models of
Fracture-Site Classification in the PediURF Pediatric Forearm Radiograph Dataset*.

The code estimates how well patient age and sex alone predict the fracture site (distal, midshaft,
proximal) in the PediURF dataset, on its official training/test split. It fits multinomial models with
linear or natural-spline age, sex and an age-by-sex term, selects among them by cross-validated
log-loss in the training set, and evaluates the selected model once on the test set with cluster-bootstrap
confidence intervals. It also reports the information ceiling of the age-by-sex table, decision rules for
the rare proximal class, calibration and recalibration, robustness analyses and a comparison with the
published PediURF image models.

## Data

Download `train.csv` and `test.csv` from figshare (PediURF, version 2,
DOI [10.6084/m9.figshare.29998954](https://doi.org/10.6084/m9.figshare.29998954), CC BY 4.0) into `data/`.
Folder identifiers are not redistributed. The age-by-sex-by-class counts of both splits are in
`data_derived/cell_table.csv`, and every model in the study can be refitted from this table.

## Reproduce

```
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # exact versions: requirements-lock.txt
python run_all.py
```

Results are written to `results/` (tables in `results/tables/`, numbered as in the article) and figures to
`figures/`. All random seeds are in `config.yaml`. Only `src/pediurf/evaluate.py` fits and evaluates
models on the test file; `tests/test_isolation.py` checks this.

With the versions in `requirements-lock.txt`, a full run reproduces every reported value. The only exception
is the probability output of the support vector machine (Platt scaling in libsvm), which can differ in the
third decimal between operating systems; this affects only Supplementary Table S8.

## Contents

| Path | Content |
|---|---|
| `src/pediurf/` | data audit, model selection, evaluation, robustness, tables, figures |
| `tests/` | unit and consistency tests |
| `docs/analysis_plan.md` | analysis plan fixed before the test evaluation, with its freeze record |
| `docs/data_audit.md` | data audit (file checksums, identifier structure, repeated prefixes, cell table) |
| `inputs/` | published values used for comparison (Tang et al. 2026, Table 2; external epidemiology) |
| `tools/check_tang_table.py` | check of `inputs/tang_table2.csv` against the article PDF |

## Citation

Please cite the article and the PediURF dataset (Tang et al., Sci Data 2026). See `CITATION.cff`.

## License

Code: MIT. Data: CC BY 4.0 (Tang et al.).
