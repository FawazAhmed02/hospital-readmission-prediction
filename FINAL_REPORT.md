# Predicting 30-Day Hospital Readmission: Final Report
**Introduction to Machine Learning, Kaggle Challenge 1 (IBA Karachi, Fall 2026)**
**Student:** Fawaz Ahmed · **Kaggle team:** Fawaz Ahmed · **Metric:** ROC-AUC

| Item | Value |
|---|---|
| Final model | Weighted rank average (LightGBM : XGBoost : EBM = 1 : 1 : 2) of shallow LightGBM, shallow XGBoost and an Explainable Boosting Machine, each trained with 10-fold CV on 3 different fold splits (`ebm_heavy_3split`) |
| Cross-validated AUC | **0.7527**: mean over 3 different 10-fold splits (0.7530 / 0.7528 / 0.7523) |
| Final leaderboard scores | Public **0.74674** (rank 135 of 244 on the public leaderboard snapshot of 11 Nov 2026); private **0.75624** |
| Code | `kaggle_codebase/readmission_pipeline.ipynb` (raw CSVs → `submission.csv`, reproduces the final submission); every experiment in its own numbered folder |
| Column list | `final_columns.csv` (290 columns) |

---

## 1. Data pipeline

### 1.1 Tables used and dropped
**All 12 tables were used.** Each was tested by removing it and re-scoring with the same 5 folds (`07_deep_analysis/ablation.py`). Labs were the most valuable and vitals the least. No table *reduced* accuracy, so none was dropped.

| Table | Rows | Used? | Join key | Why / measured value |
|---|---|---|---|---|
| train / test | 76,975 / 32,812 | yes | `encounter_id` | the stays to predict |
| index_encounters | 109,787 | yes | `encounter_id` | admission/discharge, service, disposition: core context |
| patients | 109,787 | yes | `patient_id` | age, insurance, deprivation: social risk |
| hospitals | 40 | yes | `hospital_id` | size, teaching, setting |
| diagnoses (+ icd10_lookup) | 451,976 | yes | `encounter_id`, `icd10_code` | comorbidity burden; diagnosis counts are among the top features |
| procedures | 19,547 | yes | `encounter_id` | only 17% of stays have one; kept as counts |
| lab_results | 1,668,783 | yes | `encounter_id` | **most valuable**: removing labs costs −0.0057 AUC |
| vitals | 2,267,367 | yes | `encounter_id` | least valuable (−0.0006 when removed) but not harmful |
| medications | 447,278 | yes | `encounter_id` | drug classes, high-risk drugs at discharge |
| unit_transfers | 211,097 | yes | `encounter_id` | ICU/step-down time = acuity |
| prior_utilization | 714,062 | yes | `patient_id` | prior ED/inpatient use is a strong risk signal |
| discharge_planning | 97,552 | yes | `encounter_id` | follow-up timing, home-health referral |

### 1.2 How tables were joined
`train`/`test` → `index_encounters` (on `encounter_id`) → `patients` (on `patient_id`) and `hospitals` (on `hospital_id`). All encounter-level tables were first **aggregated to one row per `encounter_id`**, then **left-joined**, so every stay is kept even when a table has no rows for it. `prior_utilization` is joined on `patient_id` and filtered to visits **before** the index admission date. Every child-table ID matched an index stay (100% join coverage, checked in `07_deep_analysis`).

### 1.3 How each many-rows table was aggregated
| Table | Aggregations |
|---|---|
| diagnoses | count, distinct codes, chronic-condition count, not-present-on-admission count, count per ICD chapter, flags for the 40 most common 3-character code groups (chosen on train), principal diagnosis chapter and code |
| procedures | count, distinct codes |
| lab_results (13 tests) | per test: first, last, min, max, mean, count, last − first; overall: total tests, count flagged high, count flagged low |
| vitals (6 types) | per type: mean, min, max, std, last, count |
| medications | counts, distinct drugs and classes, count per class and per route, continued-at-discharge count, high-risk drugs continued at discharge |
| unit_transfers | hours per unit (ED/ward/step-down/ICU), number of transfers, ICU flag |
| prior_utilization | ED/inpatient/outpatient counts in the last 30/90/180/365 days and all-time; days since last inpatient/ED/any visit; visits at the same hospital |
| discharge_planning | at most one row per stay: follow-up days, home-health referral, medication reconciliation, education, flag for follow-up missing |

---

## 2. Final dataset
- **Rows:** 109,787 (76,975 train + 32,812 test), exactly one per `encounter_id`.
- **Columns:** **290** features (275 numeric, 15 categorical) + the target.
- **Full column list:** `final_columns.csv`, which gives each column's name, source table, how it was created, type and % missing in train. It is generated from the actual feature file by `common/make_final_columns.py`, so it always matches the code.

| Source table | Columns |
|---|---|
| lab_results | 94 |
| diagnoses (+ icd10_lookup) | 63 |
| vitals | 36 |
| medications | 33 |
| prior_utilization | 19 |
| index_encounters | 18 |
| patients (+ age) | 9 |
| unit_transfers | 6 |
| discharge_planning | 6 |
| hospitals | 4 |
| procedures | 2 |

---

## 3. Data quality: problems found and how they were handled
| Problem found | Evidence | Handling |
|---|---|---|
| **Mixed lab units** | Albumin in g/L and g/dL; Creatinine in mg/dL and µmol/L; Glucose in mg/dL and mmol/L; Hemoglobin in g/L and g/dL | converted to one unit per test (e.g. µmol/L ÷ 88.4) |
| **Lab values with no unit, and 10× decimal errors** | e.g. sodium of 1450; 1–5% of rows have no unit | for each test, out-of-range values are rescaled only if the result lands in a clinically plausible range; otherwise set to missing |
| **Temperature in °F and °C** | TEMP ranges 35.2–101.1 | values above 50 converted °F → °C |
| **Impossible vitals** | SpO2 = 0, HR = 300 | set to missing |
| **ICD codes without the dot** | 27.5% of codes (`E669` vs `E66.9`) failed to match the lookup | dot re-inserted after the 3rd character → 100% match |
| **Inconsistent category spelling** | `MEDICARE` vs `Medicare`, etc. | case-normalised |
| **Placeholder strings** | `Not Available`, `Not Mapped`, `?`, `Unknown`, sex `U` | converted to missing (own category `NA`) |
| **Mixed date formats** | ISO timestamps, `MM/DD/YYYY HH:MM` (vitals), `20-Nov-2021` (procedures), `YYYYMMDD` (medications) | parsed per table; vitals confirmed month-first (first field never > 12) |
| **Exact duplicate rows** | 0.1–0.2% in diagnoses, labs, vitals, medications, prior visits | do not change min/max/last; tested removal with no effect |
| **Implausible ages** | birth year 1900 | ages outside 18–110 set to missing |
| **Abnormal flags depend on the hospital** | at some hospitals ~98% of lab results have no H/L flag | investigated: re-flagged every result with reference ranges learned from flagged training rows (99.7% agreement). This did **not** improve CV (0.75116 vs 0.75145), because `hospital_id` and the raw lab values already capture it. Kept the original features |

**Train/test consistency:** adversarial validation (a model trained to tell train rows from test rows) scored AUC 0.501, i.e. no detectable difference between train and test.

---

## 4. Missing values: causes and treatment
| Field | Missing | Likely cause (evidence) | Treatment |
|---|---|---|---|
| `admit_weight_kg` | 87% | not routinely recorded; 77–99% missing at every hospital. Patients who *were* weighed are readmitted more (12.6% vs 9.7%), so weighing reflects clinical concern | kept as NaN + `has_weight` flag |
| `attending_specialty` | 46% | **source system**: ~99% missing at 5 hospitals, ~0% at 16 | missing → own category `NA` |
| `insurance_type` | 17% | partly source system (one hospital 94% missing) | own category `NA` |
| `followup_scheduled_days` | 48% of plans | no follow-up booked; more common for SNF/rehab/left-against-advice discharges. **Informative:** 12.0% readmitted when missing vs 8.6% | NaN + `dp_followup_missing` flag |
| discharge-planning row | 11% of stays | no plan documented | NaN + `dp_has_plan` flag |
| education / med reconciliation | 16–18% | concentrated at some hospitals (up to 81%) → documentation practice | NaN (trees learn the split) |
| lab test results (e.g. BNP 88%, lactate 90%) | varies | **test not ordered**; ordering is itself a signal (BNP ordered: 15.5% readmitted vs 9.3%) | NaN (trees treat "not ordered" as its own branch); counts = 0 |
| procedures | 83% of stays | **structural**: most stays have no procedure | counts filled with 0 |
| zip3 / deprivation / language / marital | 4–9% | evenly spread across hospitals → looks random | NaN / `NA` category |
| prior visits | patients with no history | structural: no earlier visits | counts 0; "days since" stays NaN |

**Model-specific handling (fit on training folds only):** tree models (LightGBM, XGBoost, EBM) use NaN natively. Scikit-learn models (Logistic Regression, NB, KNN, Decision Tree, Random Forest, AdaBoost, MLP) use median imputation plus missing-indicator columns, fit inside each training fold (`common/prep.py`).

---

## 5. Models
### 5.1 Evaluation protocol
- **5-fold stratified cross-validation** (seed 42), the **same folds for every model**, so all scores are directly comparable. Each fold keeps the 10% positive rate.
- The score is ROC-AUC of the out-of-fold predictions. Test predictions are the average of the fold models.
- **Every imputer, scaler and encoder is fit on training data only:** frequency encodings and top-k category lists are computed from train rows, and model preprocessing is fit inside each training fold.
- **Noise level:** re-running the same model with different random seeds moves CV by about ±0.0004, so smaller differences are treated as ties.
- **Public leaderboard vs CV:** during the competition, public scores were consistently about 0.006 below CV, with the same ranking of models. The private score of the final submission (0.75624) is *above* its CV (0.7527), so the public gap reflected the particular public subset of the test set, not overfitting to CV (see section 6).

### 5.2 Comparison table (all models, same folds)
| # | Model | Key hyperparameters | How tuned | CV AUC |
|---|---|---|---|---|
| **1** | **Blend: LightGBM + XGBoost + EBM, 10-fold, 3 fold splits (FINAL)** | rank average, weights 1 : 1 : 2 | subsets compared on OOF; learned stacking gave the same score; equal weights score 0.75267, so the weighting is a tie on CV | **0.7527** (3-split mean) |
| 2 | LightGBM (shallow, 3 seeds per fold, 10-fold) | 4 leaves, lr 0.02, feature_fraction 0.3, min_child 300, L2 20, early stopping 300 | leaf-count sweep 2/3/4/7/15/31 + regularisation grid (`07_deep_analysis/tuning*.py`) | 0.7517 (5-fold: 0.7516) |
| 3 | XGBoost (shallow, 10-fold) | max_depth 2, lr 0.02, colsample 0.3, min_child_weight 20, early stopping | mirrored LightGBM findings | 0.7515 (5-fold: 0.7513) |
| 4 | Explainable Boosting Machine (10-fold) | 10 interactions, 8 bags, lr 0.02 | interactions ∈ {10, 25}: 25 overfits (0.7509) | 0.7512 (5-fold: 0.7503) |
| 4b | Blend + neural network (v5) | 4 members, equal weight | — | 0.7535 (split 42), but **lower public** (0.74489) → not used |
| 5 | Stacking meta-model (LR on model log-odds + 6 raw features) | C = 1 | nested 5-fold over OOF | 0.7523 (same as blend) |
| 6 | Spline Logistic Regression (GAM-style) | 5-knot cubic splines, C = 0.02 | v1 vs v2 features | 0.7470 |
| 7 | CatBoost (fully tuned, `33_catboost_full`) | depth 4, lr 0.015, L2 10, rsm 0.3, **+ raw attending/ZIP3/principal-ICD as native categoricals** | depth ∈ {4, 6, 8} × with/without raw ids × lr ∈ {0.03, 0.015} | 0.7477 (split 42) |
| 8 | Logistic Regression | C 0.05, balanced class weights, one-hot | — | 0.7463 |
| 9 | Neural network (MLP, Apple M4 GPU, 10-fold) | 256-128, BatchNorm, dropout 0.5, AdamW lr 1e-3, 3 seeds | grid: width {128, 256, 512}, dropout {0.3, 0.5}, lr {3e-4, 1e-3}, weight decay {1e-4, 1e-3} | 0.7425 (5-fold 0.7397) |
| 10 | AdaBoost (decision stumps) | 800 stumps, lr 0.3 | (n, lr) ∈ {(300, 0.5), (800, 0.3)} | 0.7407 |
| 11 | Random Forest | 400 trees, min_samples_leaf 20, max_features 0.2, balanced | — | 0.7295 |
| 12 | K-Nearest Neighbours | k = 1500, distance-weighted, PCA 40 | k ∈ {50, 150, 400, 800, 1500}; plateaus at large k | 0.7154 |
| 13 | Gaussian Naive Bayes | var_smoothing 0.1, quantile-normal inputs | var_smoothing ∈ {1e-9 … 1.0}; peak at 0.1 | 0.7007 |
| 14 | Decision Tree | max_depth 6, min_samples_leaf 200, balanced | depth ∈ {4, 6, 8, 10}; peak at 6 | 0.6966 |

### 5.3 Key experiments and decisions
1. **Shallow trees win (biggest single gain).** LightGBM CV rose as trees got *smaller*: 31 leaves 0.7486 → 15: 0.7501 → 7: 0.7513 → **4: 0.7517** (2–3 leaves no better). The signal is mostly **additive** (separate per-feature effects), so deep trees fit noise. The same reason explains why plain Logistic Regression (0.7463) is close to boosting, and why AdaBoost with stumps is the best course model.
2. **More features did not help.** A second feature set (+99 clinical features: all 82 ICD flags, the LACE and HOSPITAL readmission scores, last-24h vitals, medication changes, target encoding) scored *lower* (0.7455 vs 0.7486). A one-group-at-a-time ablation showed no group beat the noise. They restate information the trees already had. Rejected.
3. **Feature selection was a trap, caught by nested CV.** Null-importance selection (features compared against a shuffled target) made "top 70 features" look like +0.0012. In a **nested** check, where features are ranked inside each training fold only, the gain shrank to +0.0001. It was selection bias. All 290 features were kept.
4. **Ensembling works through diversity.** LightGBM and XGBoost are 0.996 rank-correlated (nearly redundant). The EBM is 0.972 correlated, so adding it lifted the blend from 0.7518 to 0.7523. Weak course models (RF, KNN, NB, DT) *lowered* the blend.
5. **Stacking ≈ averaging.** A logistic meta-model with nested CV gave 0.7523, the same as the rank average. Its learned weights were ~equal for LightGBM, XGBoost and EBM, which confirms the simple blend. (The final submission later gave the EBM double weight because its errors are the least correlated with the trees'; on CV this is a tie with equal weights, 0.75270 vs 0.75267, i.e. a low-risk tilt rather than a measured gain.)
6. **10-fold training and a lucky split.** With fold split 42, 10-fold training looked like +0.0006 (LightGBM) and +0.0011 (EBM). **Repeated CV over 3 different splits** showed split 42 was simply favourable for every model: averaged over splits, 10-fold vs 5-fold differs by only +0.0001 to +0.0009. The blend's gain over single models, however, held on all 3 splits (+0.0010 on average). 10-fold is kept because it averages more models for the test prediction.
7. **Neural network: CV vs public.** Adding the MLP raised CV slightly (0.7531 → 0.7535), but the public score fell each time its weight increased (0.74622 without → 0.74568 at half weight → 0.74489 at full weight). Each step is within the public noise (about ±0.005), but the consistent direction made the safer choice to leave it out. The blend without it scored 0.74630, and the final submission, which also has no MLP, scored 0.74674.
8. **All-boosting stack (`32_boost_stack`).** 13 boosting base models (LightGBM variants, XGBoost variants, EBM, CatBoost, HistGradientBoosting, AdaBoost) with a LightGBM meta-learner, scored with nested CV on 2 fold splits: 0.7522–0.7524, *below* the plain 3-model average (0.7529). The extra boosters are weaker and too similar for a learned combiner to gain.
9. **Fully tuned CatBoost (`33_catboost_full`).** Raw high-cardinality ids helped CatBoost (+0.0010 at every depth: its ordered target statistics extract signal where manual target encoding failed), and depth 4 was best again. But at 0.7477 it is still 0.005 below LightGBM, and adding it lowered the blend (0.7531 → 0.7527–0.7530).

10. **Final selection from automated candidate builds (`39_auto`).** After the repeated-CV experiments, six candidates were decided in advance by CV and built and uploaded by a script (`39_auto/auto.py`). Public scores were only logged, never used to choose or tune anything. All candidates are within CV noise (about ±0.0004) of each other:

    | Candidate | Description | CV | Public |
    |---|---|---|---|
    | **`ebm_heavy_3split` (FINAL)** | LGB + XGB + EBM, weights 1 : 1 : 2, 3 fold splits | 0.7527 | **0.74674** |
    | `stack3_core6` | logistic-regression stack of LGB, XGB, EBM, CatBoost, HGB, AdaBoost, 3 splits | 0.75247 | 0.74657 |
    | `combo_29_32` | rank average of the repeated-CV blend and the all-boosting stack | n/a | 0.74650 |
    | `fullfit` | LGB + XGB + EBM refit on 100% of train | 0.7514 | 0.74648 |
    | `blend5` | LGB + XGB + EBM, 5 fold splits (150 models) | 0.75279 | 0.74644 |
    | `zoo_diverse` | LGB + XGB + EBM + extra LightGBM variants, 2 splits | 0.75275 | 0.74613 |

    Using 5 splits or adding extra model variants gave the same CV within noise, so the simpler 3-split, 3-model blend was kept.

---

## 6. Results and discussion
**Final leaderboard scores:** public **0.74674**, private **0.75624** (10-fold blend of LightGBM + XGBoost + EBM with weights 1 : 1 : 2, averaged over 3 fold splits; `ebm_heavy_3split`). On the public leaderboard snapshot of 11 Nov 2026 the submission is rank 135 of 244 (top public score 0.75127). The public score is computed on only part of the test set, so the private score is the better estimate of generalisation. The private score is 0.0035 above CV and 0.0095 above public, which suggests the earlier ~0.006 public-below-CV gap was sampling noise in the public subset rather than a flaw in the validation scheme.

| Submission | CV | Public |
|---|---|---|
| Day 1: rank blend LR + LGB + XGB | 0.7512 | 0.74455 |
| Day 2: shallow LightGBM | 0.7517 | 0.74481 |
| Day 2: shallow XGBoost | 0.7515 | 0.74494 |
| Day 2: blend LGB + XGB + Cat + LR-spline | 0.7518 | 0.74498 |
| Day 3: blend LGB + XGB + EBM (5-fold) | 0.7523 | 0.74622 |
| Day 3: v4 (10-fold LGB + EBM, XGB, MLP at half weight) | 0.7532 | 0.74568 |
| Day 3: v5 (all 10-fold + MLP, equal weights) | 0.7535 | 0.74489 |
| Day 3: #27, 10-fold LGB + XGB + EBM, equal weights (earlier best) | 0.7531 (0.7527 over 3 splits) | 0.74630 |
| **5 Nov: `ebm_heavy_3split`, LGB + XGB + EBM weights 1 : 1 : 2, 3 splits (FINAL)** | **0.7527 (3-split mean)** | **0.74674** (private 0.75624) |

**Why this model performed best.** Readmission risk in this data is mostly a *sum* of separate effects: kidney function (creatinine), heart failure, comorbidity count, age, prior ED/inpatient use, discharge destination, oxygen saturation. Very shallow boosted trees and the EBM capture these smooth, mostly independent effects without memorising noise. Averaging models that make *different* errors (trees vs the EBM's per-feature curves) reduced the remaining error.

**What did not work, and why.** Deeper trees, extra hand-crafted clinical features, feature selection, target encoding of physician/ZIP, CatBoost, and the course models (NB, KNN, Decision Tree, Random Forest) all scored below the shallow boosted blend. Each is documented with its score in its folder and in `REPORT.md`.

**What I would try next.**
- Report every comparison as a repeated-CV average from the start (a single lucky split misled two decisions here).
- Understand why the neural network helped CV but not the public score (e.g. calibration, or test-set differences in rare categories).
- Monotone constraints (e.g. risk never decreasing with prior admissions) for more robust, explainable models.
- Patient-level text or sequence features, if richer data were available (e.g. the order and timing of lab trends).

---
### Appendix: repository map
| Folder | Contents |
|---|---|
| `00_eda/` | first EDA script and output |
| `common/` | `features.py` (cleaning + features), `cv.py` (shared CV), `prep.py` (fold-fitted preprocessing), `make_final_columns.py` |
| `01`–`06` | Day 1 models: LR, RF, LightGBM, XGBoost, CatBoost, blend |
| `07_deep_analysis/` | join/shift/missingness analysis, ablation, tuning |
| `08`–`12` | Day 2: shallow LightGBM/XGBoost, tuned CatBoost, spline LR, blend v2 |
| `13_feature_selection/` | feature audit, null importance, nested check |
| `14_ebm/`, `15_blend_v3/` | EBM and the best blend |
| `16`–`19` | course models: Naive Bayes, KNN, Decision Tree, AdaBoost |
| `20_stacking/` | stacking meta-models (nested CV) |
| `21_final/` | output of the earlier `final_pipeline.ipynb` (submission #27, equal-weight blend) |
| `kaggle_codebase/` | **final notebook** `readmission_pipeline.ipynb` (raw CSVs → final submission) and `requirements.txt` |
| `22_mlp/`, `23_lightgbm_variants/`, `24_tenfold/` | neural network (+ tuning grid), 10-fold LightGBM / XGBoost / EBM / MLP |
| `25_blend_v4/`, `26_blend_v5/`, `27_blend_no_mlp/` | Day 3 blends (#27 = equal-weight blend) |
| `28_repeated_cv/`, `29_blend_repeated/` | repeated 10-fold CV over fold seeds 7 and 2026; 90-model averaged blend |
| `30_gbdt_zoo/`, `31_blend_zoo/` | 7 diverse LightGBM/XGBoost configs on 2 splits; greedy blend selection (none added value) |
| `32_boost_stack/` | all-boosting stack (CatBoost, HistGradientBoosting, AdaBoost + others; LightGBM meta-learner) |
| `33_catboost_full/` | CatBoost tuning grid, including native handling of raw id columns |
| `34_final_push/`, `35_blend_cat/`, `36_blend_v6/`, `37_mlp_10seed/`, `38_stack_v2/` | early-stopping bias check, residual analysis, further blends/stacks with CatBoost and the MLP |
| `39_auto/` | scripted candidate builds and uploads; `builds/ebm_heavy_3split` is the final submission |
| `REPORT.md` | full day-by-day experiment log |
