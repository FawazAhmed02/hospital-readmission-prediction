"""Builds kaggle_codebase/readmission_pipeline.ipynb: ONE self-contained notebook (no project imports) that goes
from the raw competition CSVs to the final selected submission `ebm_heavy_3split`.
Feature-engineering and column-description code is copied verbatim from common/features.py and
common/make_final_columns.py, so the notebook runs exactly the code used in the competition.
Run: .venv/bin/python build_kaggle_notebook.py
"""
import re

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C += [md("""# 30-Day Hospital Readmission: Full Pipeline (raw CSVs → submission)
**Introduction to Machine Learning, Kaggle Challenge 1, IBA Karachi, Fall 2026**, Fawaz Ahmed

This notebook reproduces my final selected submission **`ebm_heavy_3split`** (public AUC 0.74674, private AUC 0.75624) from the
raw competition files. Steps:

1. **Load and check** the 12 raw tables
2. **Clean and combine** them into one row per `encounter_id` (290 features). This is the core of the work
3. **Document** every column (`final_columns.csv`)
4. **Validate**: stratified 10-fold cross-validation, repeated on 3 different fold splits
5. **Train** three models: shallow LightGBM, shallow XGBoost, Explainable Boosting Machine (EBM)
6. **Blend**: weighted rank average (LightGBM : XGBoost : EBM = 1 : 1 : 2), averaged over the 3 fold splits → `submission.csv`

**Rule compliance:** only competition data is used. Every encoder, imputer or category list is **fit on training rows only**.

**How to run**
* **On Kaggle:** add the competition dataset to the notebook and run all cells. The data folder is found automatically under `/kaggle/input/`.
  The EBM needs the `interpret` package, which is installed in cell 2 (requires *Internet: on*).
* **Locally:** put the competition CSVs in `data/` or `../data/` next to this notebook, then
  `pip install -r requirements.txt` and run all cells.
* **Runtime:** about 80–90 min on a 10-core laptop (Apple M4), longer on Kaggle's 4-core machines. For a quick look, set
  `FOLD_SPLITS = [42]` in the next cell (about 30 min, 1 split instead of 3)."""),
      code("""import os, glob, json, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 50)

# locate the raw data (Kaggle or local)
_c = glob.glob("/kaggle/input/*/train.csv") + glob.glob("data/train.csv") + glob.glob("../data/train.csv")
assert _c, "Competition CSVs not found: put them in data/ (local) or attach the competition dataset (Kaggle)."
D = os.path.dirname(_c[0]) + "/"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs"
os.makedirs(OUT, exist_ok=True)

FOLD_SPLITS = [42, 7, 2026]               # 3 independent 10-fold splits (use [42] for a quick run)
N_FOLDS = 10
WEIGHTS = {"LGB": 1.0, "XGB": 1.0, "EBM": 2.0}
print("data:", D, "| outputs:", OUT)"""),
      code("""# The EBM model comes from InterpretML; install it if missing (Kaggle images do not include it)
try:
    import interpret
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "interpret-core"])
import interpret, lightgbm, xgboost, sklearn
print("versions | pandas", pd.__version__, "| lightgbm", lightgbm.__version__, "| xgboost", xgboost.__version__,
      "| scikit-learn", sklearn.__version__, "| interpret", interpret.__version__)""")]

C += [md("## 1. Raw data: load and check"),
      code("""train = pd.read_csv(D + "train.csv"); test = pd.read_csv(D + "test.csv")
print("train", train.shape, "test", test.shape, "| readmission rate", round(train.readmit_30d.mean(), 4))
for t in ["index_encounters", "patients", "hospitals", "diagnoses", "procedures", "lab_results", "vitals",
          "medications", "unit_transfers", "prior_utilization", "discharge_planning", "icd10_lookup"]:
    df = pd.read_csv(D + t + ".csv")
    print(f"{t:20s} rows={len(df):>9,}  cols={df.shape[1]:>2}  exact-duplicate rows={df.duplicated().mean():.4f}")"""),
      code("""# Data-quality problems that section 2 fixes
lab = pd.read_csv(D + "lab_results.csv")
print("Lab results per test and unit (mixed units -> must be harmonised):")
print(pd.crosstab(lab.lab_name, lab.unit.fillna("(missing)")).to_string())
pat = pd.read_csv(D + "patients.csv")
print("\\ninsurance_type (inconsistent letter case):", pat.insurance_type.value_counts(dropna=False).to_dict())
vit = pd.read_csv(D + "vitals.csv")
print("\\nTEMP range (Celsius and Fahrenheit mixed):", vit[vit.vital_type == "TEMP"].value.describe()[["min", "50%", "max"]].to_dict())
dx_ = pd.read_csv(D + "diagnoses.csv"); lk_ = pd.read_csv(D + "icd10_lookup.csv")
print("\\nShare of ICD codes not matching the lookup as recorded (dot missing):", round((~dx_.icd10_code.isin(lk_.icd10_code)).mean(), 3))
del lab, vit, dx_, lk_""")]

# ---- feature engineering, verbatim from common/features.py ----
src = open("common/features.py").read().split('D = "../data/"', 1)[1]
src = src.replace('X.to_parquet("features.parquet")', 'X.to_parquet(f"{OUT}/features.parquet")')
parts = re.split(r"\n# -{8,} (.+?) -{8,}\n", src)
C += [md("""## 2. Cleaning and combining the tables (one row per encounter)
* `train.csv` / `test.csv` → `index_encounters` (on `encounter_id`) → `patients` (on `patient_id`) and `hospitals` (on `hospital_id`).
* Every table with many rows per stay is **aggregated to one row per `encounter_id` first**, then **left-joined**, so no stay is lost.
* `prior_utilization` is joined on `patient_id` and restricted to visits **before** the index admission.
* All 12 tables are used. Removing labs costs −0.0057 AUC, the most of any table, and no table hurt accuracy.

Helper functions: placeholder strings (`Not Available`, `Not Mapped`, `?`, `Unknown`, `U`) become missing; mixed date formats are parsed."""),
      code(parts[0].strip())]
NOTES = {
    "base": "Length of stay, calendar features, cleaned categoricals, train-only frequency encodings, age (outside 18–110 → missing).",
    "diagnoses": "ICD codes recorded without the dot (27.5%) are repaired so 100% match the lookup; then counts, chapter counts, top-40 code-group flags (chosen on train).",
    "procedures": "Most stays have no procedure (structural zero) → counts.",
    "labs": "Units harmonised to one per test; 10× typos and unitless values rescaled only if the result lands in a plausible range, else set to missing. Then first/last/min/max/mean/count/trend per test.",
    "vitals": "Temperature °F → °C; impossible SpO2 (<50) and HR (>250) set to missing; then summary statistics per vital sign.",
    "medications": "Counts by drug class and route; drugs continued at discharge; high-risk drugs at discharge.",
    "unit": "Hours spent in ED / ward / step-down / ICU; number of transfers.",
    "prior": "Prior ED / inpatient / outpatient visits in 30/90/180/365-day windows and all-time; days since the last visit.",
    "discharge": "At most one row per stay; Y/N → 1/0; flag for a missing follow-up appointment.",
    "assemble": "Left-join everything on `encounter_id`; counts with no rows → 0; categorical columns → pandas `category` (missing = 'NA').",
}
for i in range(1, len(parts), 2):
    title = parts[i].strip()
    note = next((v for k, v in NOTES.items() if title.lower().startswith(k)), "")
    C += [md(f"### 2.{(i + 1) // 2} {title.capitalize()}\n{note}"), code(parts[i + 1].strip())]

# ---- column documentation, describe() verbatim from common/make_final_columns.py ----
mfc = open("common/make_final_columns.py").read()
describe_src = mfc[mfc.index("LAB_STAT = {"):mfc.index("rows = []")]
C += [md("## 3. Final dataset and column documentation\nOne row per encounter. Every column, its source table, how it was created, and its % missing (train) → `final_columns.csv`."),
      code("Xtr_doc = X.loc[train.encounter_id]\n" + describe_src.strip() + """

rows = []
for c in X.columns:
    src_t, how = describe(c)
    s = Xtr_doc[c]
    rows.append({"column": c, "source_table": src_t, "how_created": how,
                 "dtype": "categorical" if str(s.dtype) == "category" else "numeric",
                 "missing_pct_train": round(100 * (s.isna().mean() if str(s.dtype) != "category" else (s.astype(str) == "NA").mean()), 1)})
fc = pd.DataFrame(rows); fc.to_csv(f"{OUT}/final_columns.csv", index=False)
print(f"final table: {X.shape[0]} rows x {X.shape[1]} columns (train {len(train)}, test {len(test)})")
print(fc.source_table.value_counts().to_string())
fc.head(10)""")]

C += [md("""## 4. Validation protocol
* **Stratified 10-fold CV**: every fold keeps the 10% readmission rate, and each model trains on 90% of the training rows.
* The score is **ROC-AUC of the out-of-fold (OOF) predictions**. The test prediction is the average of the 10 fold models.
* Repeated on **3 different fold splits** (seeds 42, 7, 2026), because a single split can be lucky by about ±0.0005.
* Adversarial validation (a model trying to tell train rows from test rows) scored AUC 0.501, i.e. there is no train/test shift, so random folds are valid."""),
      code("""from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
Xtr, Xte = X.loc[train.encounter_id], X.loc[test.encounter_id]
y = train.readmit_30d.values

# Out-of-fold (OOF) scheme: each training row is scored by a model that never saw it; the test prediction is the
# average of the fold models. Same fold_seed => identical folds for every model, so OOF predictions can be blended.
def run_cv(fit_predict, name, fold_seed):
    oof, tp, t0 = np.zeros(len(y)), np.zeros(len(Xte)), time.time()
    for tr, va in StratifiedKFold(N_FOLDS, shuffle=True, random_state=fold_seed).split(Xtr, y):
        pv, pt = fit_predict(Xtr.iloc[tr], y[tr], Xtr.iloc[va], y[va], Xte)
        oof[va] = pv; tp += pt / N_FOLDS
    print(f"  {name:4s} split {fold_seed}: CV AUC {roc_auc_score(y, oof):.5f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return oof, tp""")]

C += [md("""## 5. Models
Tuning showed the signal is mostly **additive** (separate per-feature effects): LightGBM improved as trees got *smaller*
(31 leaves 0.7486 → 15: 0.7501 → 7: 0.7513 → **4: 0.7517**). So both tree models are very shallow, with a low learning rate,
strong regularisation and early stopping. The EBM learns one smooth curve per feature plus 10 pairwise interactions. Its errors
differ most from the trees', which is why it gets double weight in the blend."""),
      code("""import lightgbm as lgb
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingClassifier

LGB_PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=4, min_child_samples=300, feature_fraction=0.3,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, cat_smooth=50, min_data_per_group=200,
                  verbose=-1, num_threads=6)

# NOTE: early stopping uses the validation fold, which makes per-model CV slightly optimistic (quantified in
# 34_final_push/es_bias_check.py); the public/private leaderboard scores are the unbiased check.
def lgb_fp(Xa, ya, Xb, yb, Xt):                       # LightGBM, 4 leaves, average of 3 seeds
    pv, pt = np.zeros(len(Xb)), np.zeros(len(Xt))
    for s in (42, 1, 2):
        m = lgb.train(dict(LGB_PARAMS, seed=s), lgb.Dataset(Xa, ya), 10000, valid_sets=[lgb.Dataset(Xb, yb)],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        pv += m.predict(Xb, num_iteration=m.best_iteration) / 3
        pt += m.predict(Xt, num_iteration=m.best_iteration) / 3
    return pv, pt

def xgb_fp(Xa, ya, Xb, yb, Xt):                       # XGBoost, depth 2
    m = xgb.XGBClassifier(n_estimators=8000, learning_rate=0.02, max_depth=2, min_child_weight=20, subsample=0.8,
                          colsample_bytree=0.3, reg_lambda=5.0, tree_method="hist", enable_categorical=True,
                          max_cat_to_onehot=1, eval_metric="auc", early_stopping_rounds=300, n_jobs=-1, random_state=42)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]

def ebm_fp(Xa, ya, Xb, yb, Xt):                       # Explainable Boosting Machine
    cats = [c for c in Xa.columns if str(Xa[c].dtype) == "category"]
    f = lambda Z: Z.assign(**{c: Z[c].astype(str) for c in cats})
    m = ExplainableBoostingClassifier(interactions=10, outer_bags=8, learning_rate=0.02, max_rounds=5000,
                                      early_stopping_rounds=100, min_samples_leaf=50, n_jobs=-1, random_state=42)
    m.fit(f(Xa), ya)
    return m.predict_proba(f(Xb))[:, 1], m.predict_proba(f(Xt))[:, 1]

# Weights live in WEIGHTS (cell 1); the EBM gets 2x because its errors are the least correlated with the trees
MODELS = {"LGB": lgb_fp, "XGB": xgb_fp, "EBM": ebm_fp}""")]

C += [md("""## 6. Train on each fold split and blend
For each fold split: train the 3 models, convert each model's predictions to **ranks** (AUC depends only on the ordering, and ranks
put the models on one scale), and take the weighted average (1 : 1 : 2). The final test prediction averages the 3 splits."""),
      code("""from scipy.stats import rankdata
rank = lambda a: rankdata(a) / len(a)
w = [WEIGHTS[k] for k in MODELS]
cv_per_split, test_per_split = {}, []
for s in FOLD_SPLITS:
    print(f"fold split {s}")
    res = {k: run_cv(fp, k, s) for k, fp in MODELS.items()}
    oof_blend = np.average([rank(res[k][0]) for k in MODELS], axis=0, weights=w)
    test_per_split.append(np.average([rank(res[k][1]) for k in MODELS], axis=0, weights=w))
    cv_per_split[s] = roc_auc_score(y, oof_blend)
    print(f"  BLEND split {s}: CV AUC {cv_per_split[s]:.5f}")
print("blend CV per split:", {k: round(v, 5) for k, v in cv_per_split.items()},
      "| mean:", round(np.mean(list(cv_per_split.values())), 5))"""),
      md("## 7. Write the submission"),
      code("""# sanity checks mirror what Kaggle validates: row count, unique ids, probabilities in [0, 1]
sub = pd.DataFrame({"encounter_id": test.encounter_id, "readmit_30d": np.mean(test_per_split, axis=0)})
assert len(sub) == len(test) and sub.encounter_id.is_unique and sub.readmit_30d.between(0, 1).all()
sub.to_csv(f"{OUT}/submission.csv", index=False)
print("saved", f"{OUT}/submission.csv", sub.shape)
sub.head()""")]

nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "kaggle-venv", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "kaggle_codebase/readmission_pipeline.ipynb")
print("written with", len(C), "cells")
