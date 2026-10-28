# 30-Day Readmission Prediction — Approach Report

**Competition:** Machine Learning Fall 26, Challenge 1 (IBA Karachi)
**Task:** predict the probability of unplanned readmission within 30 days, for each index hospital stay.
**Metric:** ROC-AUC. About 10% of stays are positive, so the classes are imbalanced.

## 1. Results (Day 1 — 26 Oct 2026)

| # | Folder | Model | 5-fold CV AUC | Fold std | Public LB | Submitted |
|---|---|---|---|---|---|---|
| 1 | `06_ensemble` | Rank-average blend: LR + LightGBM + XGBoost | **0.75116** | – | **0.74455** | yes |
| 2 | `03_lightgbm` | LightGBM | 0.74881 | 0.0060 | 0.74300 | yes |
| 3 | `04_xgboost` | XGBoost | 0.74802 | 0.0072 | 0.74144 | yes |
| 4 | `01_logistic_regression` | Logistic Regression | 0.74627 | 0.0070 | 0.74133 | yes |
| 5 | `05_catboost` | CatBoost | 0.74622 | 0.0055 | 0.73986 | yes |
| – | `02_random_forest` | Random Forest | ~0.731 (3 folds, stopped) | – | – | no |
| – | `06_ensemble` | Blend: LR + LGB + XGB + CatBoost | 0.75157 | – | – | no (`submission_LR_LGB_XGB_CAT.csv`) |

**How to read these numbers**
- CV AUC comes from 77k labelled rows, so it is the best estimate of the private leaderboard.
- The public LB uses only a sample of the test set. It ran about 0.005 below CV for every model, and the models ranked in the same order on both.
- So use CV to choose the final 3 submissions.

## 2. Pipeline

```
data/ ──> 00_eda/eda.py          (inspect data quality)
      ──> common/features.py     (clean + aggregate 12 tables -> 1 row per stay, 290 features)
      ──> common/cv.py           (shared 5-fold stratified CV, seed 42 -> oof.npy, test_pred.npy, submission.csv)
      ──> 0X_<model>/train.py    (one model per folder)
      ──> 06_ensemble/blend.py   (rank-average of out-of-fold / test predictions)
```

Every model uses the **same features and the same folds**, so their CV scores are directly comparable. Each test prediction is the average of the 5 fold models.

## 3. EDA findings and the cleaning applied (`00_eda/eda_output.txt`)

| Issue found | Fix |
|---|---|
| `insurance_type` mixes cases (`MEDICARE` vs `Medicare`) | Title-case it |
| Placeholder values: `Not Available`, `Not Mapped`, `?`, `Unknown`, `U` | Convert to missing, then a separate `NA` category |
| 27% of ICD-10 codes lack the dot (`E669`) and miss the lookup | Re-insert the dot after the 3rd character |
| Labs use mixed units (Albumin g/L vs g/dL, Creatinine µmol/L, Glucose mmol/L, Hemoglobin g/L) | Convert to one unit per lab |
| 10× decimal errors (Sodium 1450) and labs with no unit | Rescale only when the result falls in a clinically plausible range; otherwise set to missing |
| Temperature mixes °F and °C | Convert values above 50 from °F to °C |
| SpO2 = 0 and HR = 300 | Set to missing |
| Dates come in 4+ formats across tables | `pd.to_datetime(format="mixed")` |
| Heavy missingness (weight 87%, follow-up days 42%, attending specialty 46%) | Keep the NaNs (tree models handle them) and add `has_*` / `*_missing` flags, because missingness can itself carry signal |
| Birth year 1900 gives impossible ages | Set ages outside 18–110 to missing |

## 4. Feature engineering (290 features)

- **Stay:** length of stay; admission and discharge day of week; admission hour; weekend discharge; admission type and source; service line; discharge disposition; frequency encodings for hospital and attending physician.
- **Patient:** age, sex, race, language, marital status, insurance, deprivation index, ZIP3 frequency.
- **Hospital:** bed size, teaching status, urban/rural, ownership.
- **Diagnoses:** counts (total, unique, chronic, not-present-on-admission); counts per ICD chapter; flags for the top 40 3-character codes; chapter and code of the principal diagnosis.
- **Procedures:** count.
- **Labs (13 tests):** first, last, min, max and mean; number of draws; last minus first; total high and low flags.
- **Vitals (6 types):** mean, min, max, std, last and count.
- **Medications:** counts; one column per drug class and per route; drugs continued at discharge; high-risk drugs at discharge (anticoagulant, insulin, opioid, loop diuretic, benzodiazepine).
- **Unit transfers:** hours in ED, ward, step-down and ICU; number of transfers; ICU flag.
- **Prior utilization:** ED, inpatient and outpatient visits in the last 30, 90, 180 and 365 days and overall; days since the last inpatient, ED and any visit; visits at the same hospital.
- **Discharge planning:** follow-up days; home-health referral; medication reconciliation; education; a flag for no plan at all.

**Top LightGBM features by gain:** first creatinine, hospital, principal diagnosis code, deprivation index, age, number of chronic diagnoses, heart failure (I50), number of diagnoses, discharge disposition, first hemoglobin, change in creatinine, follow-up days, and days since the last inpatient stay.

## 5. Models

| Model | Key settings | Why |
|---|---|---|
| Logistic Regression | Median imputation + missing indicators, standard scaling, one-hot encoding, `C=0.05`, `class_weight=balanced` | An interpretable linear baseline |
| Random Forest | 400 trees, `min_samples_leaf=20`, `max_features=0.2`, `balanced_subsample` | A bagging baseline. It was the weakest model and slow, so it was stopped |
| LightGBM | lr 0.03, 31 leaves, `min_child_samples=100`, 50% feature and 80% row sampling, L2=5, early stopping (150) | Gradient boosting that handles NaNs and categoricals natively |
| XGBoost | lr 0.03, depth 5, `min_child_weight=10`, 50% column and 80% row sampling, L2=5, early stopping | A second boosting implementation that adds diversity |
| CatBoost | lr 0.06, depth 6, L2=5, ordered target statistics for categoricals, early stopping | Strong on categorical data |
| Blend | Average of the predictions' ranks | AUC depends only on ranking, so ranks blend models whose scores are on different scales; the blend beat every single model |

**Class imbalance:** AUC does not depend on the decision threshold, so no resampling was needed. Stratified folds keep 10% positives in every fold, and LR and RF use balanced class weights.

**Leakage check:** no target-derived features are used. Every table contains only information from before discharge, and prior visits are restricted to dates before the index admission.

## 6. Next steps
- Out-of-fold target encoding for attending physician, hospital and principal diagnosis.
- Tune LightGBM and CatBoost (lower learning rate, more regularisation) and average several random seeds.
- Comorbidity indices (Charlson/Elixhauser-style) built from ICD codes.
- Stack the models with a logistic-regression meta-model instead of a simple average.

---

## Day 2 (27 Oct 2026): analysis-driven improvements

### 7. Deep analysis (`07_deep_analysis/analysis.py` → `analysis_output.txt`)
- **Joins:** every child-table id matches an index stay. Diagnoses, labs, vitals and transfers cover 100% of stays, discharge planning 89%, procedures 17%.
- **Train/test shift:** none. The adversarial AUC is 0.501, and years and hospitals are split identically between train and test, so random stratified CV is valid.
- **Duplicates:** 0.1–0.2% exact duplicate rows in the child tables (minor).
- **Group effects:**
  - Hospital and ZIP3 rates vary about 2× more than chance would explain, so they carry real signal.
  - Attending physician varies only slightly more than chance (0.041 vs 0.035), so its signal is weak.
- **Missingness carries signal:** for example, stays with a BNP test were readmitted 15.5% of the time vs 9.3% without; ICU and lactate show the same pattern.

### 8. Feature set v2 and ablation (`common/features_v2.py`, `07_deep_analysis/ablation_add.py`)
v2 added 99 clinically motivated features:
- all 82 ICD flags
- "test ordered" flags
- abnormal flags on each lab's last value
- last-24h vitals and an unstable-at-discharge count
- medication changes
- care path (last unit, ICU re-entry, LOS vs service-line median, discharge hour and day)
- extra prior-visit windows
- the LACE and HOSPITAL readmission scores
- target encoding

**As a whole, v2 scored lower than v1 (0.7455 vs 0.7486).** Forward ablation (v1 plus one group at a time) showed:
- No group beat run-to-run noise. The noise floor, measured with 3 seeds, is about ±0.0004.
- Most groups restate information v1 already has, such as raw lab values, chronic-diagnosis counts and visit counts.
- The raw principal diagnosis as an 82-level categorical clearly hurt (−0.002) because LightGBM overfits it.

**Decision:** keep v1 features. v2 is kept for reference and was tested with the spline Logistic Regression, where it also scored lower (0.7451 vs 0.7470).

### 9. Tuning: the main finding (`tuning.py`, `tuning_shallow.py`)
| LightGBM leaves | CV AUC |
|---|---|
| 31 (Day 1) | 0.7486 |
| 15 | 0.7501 (3-seed average) |
| 7 | 0.7513 |
| **4** | **0.7517** |
| 3 | 0.7517 |
| 2 | 0.7513 |

The signal is mostly **additive**: very shallow trees (2–3 splits each) generalise best, and deeper trees fit noise. 30% feature sampling per tree beat 20% and 15%. Extra regularisation (min leaf size 300, L2 20) gave about +0.0001.

### 10. Day 2 models (same 5 folds; nothing submitted yet)
| Folder | Model | CV AUC |
|---|---|---|
| `12_blend_v2` | Rank average: LGB-shallow + XGB-shallow + Cat-tuned + LR-splines | **0.75183** |
| `08_lightgbm_shallow` | LightGBM, 4 leaves, lr 0.02, 5-seed average | **0.75170** |
| `09_xgboost_shallow` | XGBoost, depth 2, lr 0.02 | 0.75145 |
| `11_logreg_splines/features` | Spline LR (GAM-style), v1 | 0.74699 |
| `10_catboost_tuned` | CatBoost, depth 3, lr 0.03, rsm 0.3 | 0.74697 |
| `11_logreg_splines/features_v2` | Spline LR, v2 | 0.74510 |
| `12_blend_v2` | Learned-weight stack (nested CV) | 0.75115 (worse than a plain average, so not used) |

Blending adds only about +0.0001 now. LightGBM and XGBoost are 0.996 rank-correlated, so they give the blend almost the same signal twice. The blend is safer than a single model but not much stronger.

### 11. Day 2 submissions (public leaderboard)
| Submission | CV AUC | Public |
|---|---|---|
| 12 rank blend (LGB-shallow + XGB-shallow + Cat + LR-splines) | 0.75183 | **0.74498** (best) |
| 09 XGBoost depth 2 | 0.75145 | 0.74494 |
| 08 LightGBM 4 leaves, 5 seeds | 0.75170 | 0.74481 |

All three beat the Day 1 best (0.74455), as CV predicted. Public rank: 30 of 73.

---

## Day 3 (28 Oct 2026): feature audit and selection

### 12. Feature audit (`13_feature_selection/audit.py` → `feature_audit.csv`)
For every feature the audit records missing rate, unique values, variance, dominant-value share, univariate AUC, maximum correlation with another feature, LightGBM gain, and **null importance**: the gain it gets when the target is randomly shuffled (25 shuffles).
- 1 near-constant feature (≥ 99% one value).
- 68 near-duplicates (|ρ| ≥ 0.98 with another feature).
- **226 of 290 features did not beat their best shuffled-target run.** The model uses them no more than pure noise.
- Strongest real signal: heart failure (I50), number of chronic diagnoses, number of diagnoses, discharge disposition, prior ED visits, count of high labs, prior visits at the same hospital, creatinine (first and max), minimum SpO2, age.

### 13. Selection, and why it was rejected (`select_features.py`, `nested_check.py`)
Ranking features on the full training set, then scoring by CV, made top-70 look like +0.0012 (0.7528 vs 0.7516, both seeds agree).
The **nested** check re-ranks features inside each fold using only that fold's training rows:

| Kept | Leak-free CV AUC |
|---|---|
| top 50 | 0.75048 |
| top 70 | 0.75148 |
| top 90 | 0.75164 |
| all 290 | 0.75134 |

The apparent gain was **selection bias**: the validation rows had influenced which features were chosen. Measured honestly, selection gains at most +0.0003, which is within the ±0.0004 noise. **Decision: keep all 290 features.** Shallow trees already ignore noise columns on their own.

### 14. Date-format audit
Every date column uses one consistent format per table. Vitals use MM/DD/YYYY (the first field is never above 12), which pandas reads correctly by default. Length of stay, prior-visit windows and unit hours are therefore computed correctly.

### 15. Explainable Boosting Machine (`14_ebm`)
An EBM learns one curve per feature plus 10 automatically chosen pairwise interactions. It was run with 4 bagged copies (reduced to save battery).
- **CV AUC 0.7501** on its own, about 0.0016 below shallow LightGBM.
- It is less correlated with the tree models (rank correlation 0.972, vs 0.996 between LightGBM and XGBoost), so it adds new information to a blend.

### 16. Blend v3 (`15_blend_v3`)
| Rank-average blend | CV AUC |
|---|---|
| **LightGBM-shallow + XGBoost-shallow + EBM** | **0.75229** |
| LightGBM-shallow + EBM | 0.75214 |
| Boosters + spline LR + EBM | 0.75210 |
| All 7 models | 0.75180 |
| Previous best (blend v2, public 0.74498) | 0.75183 |
| Learned-weight stack (nested) | 0.75117 |

Adding the EBM gives +0.0005 CV over blend v2. It is the first gain that comes from a genuinely different model rather than from tuning.
