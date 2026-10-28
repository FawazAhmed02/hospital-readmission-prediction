"""Builds final_pipeline.ipynb (the required 'organized notebook from raw CSVs to final submission').
The feature-engineering cells are taken verbatim from common/features.py so the notebook and the
per-approach folders always run the same code.
Run: .venv/bin/python build_notebook.py
"""
import re

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells += [md("""# 30-Day Readmission Prediction: Final Pipeline
**Course:** Introduction to Machine Learning, Kaggle Challenge 1 (IBA Karachi, Fall 2026)
**Task:** predict the probability of unplanned readmission within 30 days (`readmit_30d`). **Metric:** ROC-AUC.

This notebook runs end to end, **from the raw CSV files to the final submission file**:
1. Load the raw tables and do quick EDA checks
2. Clean the data and build one row per `encounter_id` (train and test)
3. Final dataset summary + `final_columns.csv`
4. Cross-validation setup (5-fold stratified, the same folds for every model)
5. Train the final models with **10-fold CV**: shallow LightGBM, shallow XGBoost, Explainable Boosting Machine
6. Equal-weight rank-average blend → `submission.csv` (this reproduces Kaggle submission #27, public 0.74630)
7. Model comparison table (all models tried, from the per-approach folders)

**Rule compliance:** every encoder, imputer and scaler is fit on **training data only**. Frequency counts and top-k
category lists are computed from train rows; model preprocessing is fit inside each CV training fold.
Only competition data is used.

> Runtime on a plugged-in Apple M4: the feature build takes about 1 minute, LightGBM about 10 minutes, XGBoost about 7 and the EBM about 10–15.
> Set `RUN_EBM = False` to skip it. The blend then uses LightGBM + XGBoost only."""),
          code("""import os, json, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 50)

D = "data/"                 # raw competition CSVs
OUT_DIR = "21_final"        # final OOF / test predictions + submission
os.makedirs(OUT_DIR, exist_ok=True)
RUN_EBM = True
SEED = 42""")]

cells += [md("## 1. Raw data: quick EDA checks\nFull EDA outputs: `00_eda/eda_output.txt` and `07_deep_analysis/analysis_output.txt`."),
          code("""train = pd.read_csv(D + "train.csv"); test = pd.read_csv(D + "test.csv")
print("train", train.shape, "test", test.shape, "| positive rate", round(train.readmit_30d.mean(), 4))
for t in ["index_encounters", "patients", "hospitals", "diagnoses", "procedures", "lab_results", "vitals",
          "medications", "unit_transfers", "prior_utilization", "discharge_planning", "icd10_lookup"]:
    df = pd.read_csv(D + t + ".csv")
    print(f"{t:20s} rows={len(df):>9,}  cols={df.shape[1]:>2}  exact-duplicate rows={df.duplicated().mean():.4f}")"""),
          code("""# Examples of data-quality problems found (all handled in section 2)
lab = pd.read_csv(D + "lab_results.csv")
print("Lab units per test (mixed units must be harmonised):")
print(pd.crosstab(lab.lab_name, lab.unit.fillna("(missing)")).to_string())
pat = pd.read_csv(D + "patients.csv")
print("\\ninsurance_type (inconsistent case):", pat.insurance_type.value_counts(dropna=False).to_dict())
vit = pd.read_csv(D + "vitals.csv")
print("\\nTEMP range (mix of Celsius and Fahrenheit):", vit[vit.vital_type=="TEMP"].value.describe()[["min","50%","max"]].to_dict())
dx = pd.read_csv(D + "diagnoses.csv"); lk = pd.read_csv(D + "icd10_lookup.csv")
print("\\nICD codes not matching lookup as recorded (missing dot):", round((~dx.icd10_code.isin(lk.icd10_code)).mean(), 3))
del lab, vit""")]

# ---- feature engineering: verbatim sections of common/features.py ----
src = open("common/features.py").read()
src = src.split('D = "../data/"', 1)[1]
src = src.replace('X.to_parquet("features.parquet")', 'X.to_parquet("common/features.parquet")')
parts = re.split(r"\n# -{8,} (.+?) -{8,}\n", src)
helpers = parts[0]
cells += [md("""## 2. Cleaning and feature engineering (one row per encounter)
Every table is used. The ablation study (`07_deep_analysis`) showed **labs** carry the most signal (removing them costs −0.006 AUC)
and **vitals** the least (−0.0006), but no table hurt, so none were dropped. Many-rows-per-stay tables are aggregated
(counts, first/last/min/max/mean, trends, flags) and left-joined on `encounter_id`. Prior visits are joined on `patient_id` and
restricted to dates **before** the index admission. Stays missing from a table get NaN (or 0 for counts), and the trees use that missingness as signal."""),
          code(helpers.strip())]
for i in range(1, len(parts), 2):
    cells += [md(f"### 2.{(i + 1) // 2} {parts[i].strip().capitalize()}"), code(parts[i + 1].strip())]

cells += [md("## 3. Final dataset\nEvery column, its source table and how it was made is listed in `final_columns.csv`."),
          code("""%run common/make_final_columns.py
fc = pd.read_csv("final_columns.csv"); fc.head(15)""")]

cells += [md("""## 4. Cross-validation setup
Model comparison used 5-fold **stratified** CV (each fold keeps the 10% positive rate) with `random_state=42`, the same folds for every model.
The final models use **10-fold** stratified CV, so each fold model trains on 90% of the rows. Out-of-fold (OOF) predictions give the CV AUC,
and test predictions are the average of the 10 fold models. Repeated CV over three different fold splits (`28_repeated_cv`) showed that
10-fold vs 5-fold makes little difference to CV, but 10 fold models give a smoother test prediction.
Adversarial validation (AUC 0.501) showed no train/test shift, so a random split is valid."""),
          code("""from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
X = pd.read_parquet("common/features.parquet")
Xtr, Xte = X.loc[train.encounter_id], X.loc[test.encounter_id]
y = train.readmit_30d.values
N_FOLDS = 10
FOLDS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(Xtr, y))

def run_cv(fit_predict, name):
    oof, tp, t0 = np.zeros(len(y)), np.zeros(len(Xte)), time.time()
    for k, (tr, va) in enumerate(FOLDS):
        pv, pt = fit_predict(Xtr.iloc[tr], y[tr], Xtr.iloc[va], y[va], Xte)
        oof[va] = pv; tp += pt / len(FOLDS)
        print(f"[{name}] fold {k}: AUC {roc_auc_score(y[va], pv):.5f}")
    auc = roc_auc_score(y, oof)
    print(f"[{name}] CV AUC {auc:.5f}  ({(time.time()-t0)/60:.1f} min)")
    np.save(f"{OUT_DIR}/{name}_oof.npy", oof); np.save(f"{OUT_DIR}/{name}_test.npy", tp)
    return auc, oof, tp
RESULTS = {}""")]

cells += [md("""## 5. Final models
**Why shallow trees:** tuning (`07_deep_analysis/tuning*.py`) showed the signal is mostly **additive**. LightGBM improved as trees got
smaller: 31 leaves → 0.7486, 15 → 0.7501, 7 → 0.7513, **4 → 0.7517**. So all boosted models here are very shallow, with a low learning rate and early stopping.

### 5.1 LightGBM, 4 leaves, 3-seed average per fold"""),
          code("""import lightgbm as lgb
LGB_PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=4, min_child_samples=300, feature_fraction=0.3,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, cat_smooth=50, min_data_per_group=200, verbose=-1,
                  num_threads=6)
def lgb_fp(Xa, ya, Xb, yb, Xt):
    pv, pt = np.zeros(len(Xb)), np.zeros(len(Xt))
    for s in [42, 1, 2]:
        m = lgb.train(dict(LGB_PARAMS, seed=s), lgb.Dataset(Xa, ya), 10000, valid_sets=[lgb.Dataset(Xb, yb)],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        pv += m.predict(Xb, num_iteration=m.best_iteration) / 3; pt += m.predict(Xt, num_iteration=m.best_iteration) / 3
    return pv, pt
RESULTS["LightGBM-shallow"] = run_cv(lgb_fp, "LightGBM-shallow")"""),
          md("### 5.2 XGBoost, depth 2"),
          code("""import xgboost as xgb
def xgb_fp(Xa, ya, Xb, yb, Xt):
    m = xgb.XGBClassifier(n_estimators=8000, learning_rate=0.02, max_depth=2, min_child_weight=20, subsample=0.8,
                          colsample_bytree=0.3, reg_lambda=5.0, tree_method="hist", enable_categorical=True,
                          max_cat_to_onehot=1, eval_metric="auc", early_stopping_rounds=300, n_jobs=-1, random_state=SEED)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]
RESULTS["XGBoost-shallow"] = run_cv(xgb_fp, "XGBoost-shallow")"""),
          md("""### 5.3 Explainable Boosting Machine
A GAM-style model: one learned curve per feature plus 10 automatically detected pairwise interactions. It's weaker on its own than
LightGBM, but its errors differ from the trees' (rank correlation 0.97, vs 0.996 between LightGBM and XGBoost), so it improves the blend."""),
          code("""if RUN_EBM:
    from interpret.glassbox import ExplainableBoostingClassifier
    def ebm_fp(Xa, ya, Xb, yb, Xt):
        cats = [c for c in Xa.columns if str(Xa[c].dtype) == "category"]
        f = lambda Z: Z.assign(**{c: Z[c].astype(str) for c in cats})
        m = ExplainableBoostingClassifier(interactions=10, outer_bags=8, learning_rate=0.02, max_rounds=5000,
                                          early_stopping_rounds=100, min_samples_leaf=50, n_jobs=-1, random_state=SEED)
        m.fit(f(Xa), ya)
        return m.predict_proba(f(Xb))[:, 1], m.predict_proba(f(Xt))[:, 1]
    RESULTS["EBM"] = run_cv(ebm_fp, "EBM")""")]

cells += [md("""## 6. Final blend and submission
**Equal-weight rank average** of the three final models. A neural network was also tried as a fourth member: it raised CV slightly
(0.75351) but every blend that included it scored *lower* on the public leaderboard (0.74568, 0.74489), so the final blend leaves it out.
Equal weights are used because tuned weights gave no reliable gain. AUC depends only on the ordering, so averaging ranks combines models whose probabilities are on
different scales. A learned stacking meta-model (`20_stacking`, nested CV) gave the same score (0.75232 vs 0.75229) and gave these
three models almost equal weight, so the simpler rank average is used."""),
          code("""from scipy.stats import rankdata
r = lambda a: rankdata(a) / len(a)
names = list(RESULTS)
oof_blend = np.mean([r(RESULTS[k][1]) for k in names], axis=0)
test_blend = np.mean([r(RESULTS[k][2]) for k in names], axis=0)
print({k: round(v[0], 5) for k, v in RESULTS.items()})
print("BLEND", "+".join(names), "CV AUC:", round(roc_auc_score(y, oof_blend), 5))
sub = pd.DataFrame({"encounter_id": test.encounter_id, "readmit_30d": test_blend})
assert len(sub) == len(test) and sub.readmit_30d.between(0, 1).all() and sub.encounter_id.is_unique
sub.to_csv(f"{OUT_DIR}/submission.csv", index=False)
json.dump({k: v[0] for k, v in RESULTS.items()} | {"blend": roc_auc_score(y, oof_blend)}, open(f"{OUT_DIR}/results.json", "w"), indent=2)
sub.head()""")]

cells += [md("## 7. Comparison of every model tried\nCollected from each approach folder's `results.json`. Same 5 folds for all of them."),
          code("""import glob
rows = []
for f in sorted(glob.glob("[0-2][0-9]_*/**/results.json", recursive=True)):
    j = json.load(open(f))
    if "cv_auc" in j: rows.append({"folder": os.path.dirname(f), "model": j.get("model"), "cv_auc": j["cv_auc"]})
pd.DataFrame(rows).sort_values("cv_auc", ascending=False).reset_index(drop=True)""")]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "kaggle-venv", "display_name": "Python (kaggle venv)", "language": "python"}})
nbf.write(nb, "final_pipeline.ipynb")
print("final_pipeline.ipynb written with", len(cells), "cells")
