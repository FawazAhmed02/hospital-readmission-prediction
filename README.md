# Predicting 30-Day Hospital Readmission

Kaggle challenge (IBA Karachi, *Introduction to Machine Learning*, Fall 2026): predict whether a patient is
readmitted within 30 days of discharge from 12 linked, synthetic EHR tables. The metric is **ROC-AUC**.

This repository contains the final pipeline and every experiment that led to it, with about 15 model families
compared on identical cross-validation folds.

## Result

| | |
|---|---|
| Final model | Weighted rank average of shallow LightGBM, shallow XGBoost and an Explainable Boosting Machine (weights 1 : 1 : 2), 10-fold CV, averaged over 3 different fold splits |
| Cross-validated AUC | **0.7527** (per split: 0.7530 / 0.7528 / 0.7523) |
| Public leaderboard | 0.74674 |
| Private leaderboard | 0.75624 |

Main finding: the signal is mostly **additive**. Shallower trees scored better (31 leaves: 0.7486, 4 leaves: 0.7517), and a
model built for additive effects (the EBM) is the strongest single contributor to the blend.

## Quick start

The whole pipeline, from raw CSVs to `submission.csv`, is one notebook:

```bash
pip install -r kaggle_codebase/requirements.txt
# download the competition files into ./data/  (see "Data" below)
jupyter notebook kaggle_codebase/readmission_pipeline.ipynb      # Run All
```

* On Kaggle: attach the competition dataset and run all cells. The data folder is found automatically.
* Runtime is about 80–90 minutes on a 10-core laptop. Set `FOLD_SPLITS = [42]` in the second code cell for a
  roughly 30 minute run with one split instead of three.
* The notebook writes `submission.csv` and the documented feature table (`final_columns.csv`) to `outputs/`.

Tested with Python 3.13, pandas 3.1, numpy 2.5, scikit-learn 1.9, LightGBM 4.7, XGBoost 3.4 and interpret-core 0.7.
Other versions will probably work, but exact scores can shift slightly.

## Data

The data is **not included**. It belongs to the course competition and cannot be redistributed. Download it from the
Kaggle competition page and place the CSVs in `data/`: `train.csv`, `test.csv`, `index_encounters.csv`, `patients.csv`,
`hospitals.csv`, `diagnoses.csv`, `procedures.csv`, `lab_results.csv`, `vitals.csv`, `medications.csv`,
`unit_transfers.csv`, `prior_utilization.csv`, `discharge_planning.csv`, `icd10_lookup.csv`.

## Approach

1. **Data pipeline.** All 12 tables are cleaned, aggregated to one row per encounter and left-joined, giving 290
   features (documented column by column in `final_columns.csv`). Cleaning highlights:
   * lab units harmonised (mg/dL vs µmol/L, ...) and implausible values repaired or set to missing
   * °F temperatures converted to °C, impossible vital signs removed
   * ICD-10 codes with the dot missing (27.5%) repaired so they match the lookup
   * placeholder strings (`Not Available`, `?`, ...) turned into real missing values
   * `prior_utilization` restricted to visits *before* the index admission (no look-ahead)
2. **No leakage.** Every encoder, imputer, scaler and category list is fit on training rows only. Target encoding is
   done out-of-fold inside each CV fold. Adversarial validation (AUC 0.501) shows no train/test shift.
3. **Validation.** Stratified CV with identical folds for every model, so out-of-fold predictions can be blended.
   The final score is repeated over 3 fold splits, because a single split moves by about ±0.0005.
4. **Models and blend.** Models are compared in `NN_*/` folders. The final blend rank-averages LightGBM, XGBoost and EBM.

### Model comparison (CV AUC; 5-fold on identical folds unless noted)

| Model | CV AUC |
|---|---|
| Shallow LightGBM (4 leaves, 5 seeds) | 0.7517 |
| Shallow XGBoost (depth 2) | 0.7515 |
| Explainable Boosting Machine | 0.7501 |
| LightGBM (deeper, baseline) | 0.7488 |
| XGBoost (deeper, baseline) | 0.7480 |
| Tuned CatBoost | 0.7470 |
| Spline Logistic Regression | 0.7470 |
| Logistic Regression | 0.7463 |
| AdaBoost (stumps) | 0.7407 |
| MLP (10-fold, so not directly comparable) | 0.7425 |
| Random Forest | 0.7295 |
| k-Nearest Neighbours | 0.7154 |
| Gaussian Naive Bayes | 0.7007 |
| Decision Tree | 0.6966 |

Blends, stacks and negative results (feature selection looked like a gain but vanished under nested CV; an MLP gain
on CV did not appear on the public leaderboard) are written up in `FINAL_REPORT.md`.

## Repository layout

```
kaggle_codebase/        self-contained final notebook + requirements.txt  (start here)
common/                 shared code for the experiments
  features.py             raw tables -> feature table (v1, used by the final model)
  features_v2.py / _v3.py  later feature experiments (LACE/HOSPITAL scores, consistent lab flags)
  cv.py                   shared CV runner: every model calls run_cv(fit_predict, ...)
  prep.py                 fold-safe preprocessing for scikit-learn models
  target_encoding.py      out-of-fold smoothed target encoding
  make_final_columns.py   generates final_columns.csv
00_eda/                 exploratory analysis
01_ ... 19_             one folder per model family (LR, RF, LightGBM, XGBoost, CatBoost, EBM, NB, KNN, DT, AdaBoost, ...)
07_deep_analysis/       ablations, tuning sweeps, train/test shift, missingness analysis
13_feature_selection/   null-importance selection and the nested check that debunked it
06_, 12_, 15_, 20_, 25_-38_  blends and stacks, repeated CV, model zoo, final push
39_auto/                scripted candidate build + submit pipeline (needs a Kaggle token; see below)
final_columns.csv       every column: source table, how it was created, % missing
FINAL_REPORT.md/.tex    full written report
```

Experiment scripts in the numbered folders write `oof.npy`, `test_pred.npy`, `submission.csv` and `results.json`
next to themselves. Only the small `results.json` files are tracked in git.

### Re-running the experiment scripts

The experiments use a cached feature table instead of the notebook's in-memory one:

```bash
cd common && python features.py          # builds features.parquet (also features_v2/_v3.py if needed)
python ../01_logistic_regression/train.py
python ../08_lightgbm_shallow/train.py
```

`39_auto/auto.py` submits to Kaggle and expects a `.env` file in the repository root containing
`Kaggle_token=<your token>`. That file is git-ignored. Never commit it.

## Notes

* `FINAL_REPORT.md` was written while submission #27 (an equal-weight LightGBM + XGBoost + EBM blend) was the
  best candidate. The notebook implements the model finally selected (weights 1 : 1 : 2), so the numbers in the table
  above come from the notebook.
* Early stopping uses the validation fold for the tree models, which makes their CV slightly optimistic. The effect is
  measured in `34_final_push/es_bias_check.py`. Leaderboard scores are the unbiased check.
