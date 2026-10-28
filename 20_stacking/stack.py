"""Approach 20: stacking (a meta-model learns how to combine base models).
Level-0: out-of-fold (OOF) predictions of base models, all produced on the SAME 5 folds, so every
training row's prediction came from a model that never saw that row.
Level-1 (meta-model) candidates:
  (a) Logistic Regression on the logit of each base model's OOF probability
  (b) (a) + a few strong raw features (lets the meta-model learn WHEN to trust which model)
  (c) shallow LightGBM on base logits + raw features
Honest evaluation: the meta-model is itself evaluated by an OUTER 5-fold CV over the OOF rows
(different random split), i.e. nested, so its score is not inflated by fitting on what it is scored on.
Compared against the simple rank average of the same models.
Test predictions: meta-model refit on all OOF rows, applied to the base models' test predictions.
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "common"))
from cv import load

BASE = {"LGB-shallow": "08_lightgbm_shallow", "XGB-shallow": "09_xgboost_shallow", "EBM": "14_ebm",
        "Cat-tuned": "10_catboost_tuned", "LR-splines": "11_logreg_splines/features"}
RAW = ["age", "los_days", "dx_chronic_n", "lab_Creatinine_first", "prior_alld_ED", "deprivation_index"]

y = pd.read_csv(os.path.join(ROOT, "data", "train.csv")).readmit_30d.values
ids = pd.read_csv(os.path.join(ROOT, "data", "test.csv")).encounter_id.values
Xtr, _, Xte, _ = load("features.parquet")
# clip before logit so probabilities of exactly 0 or 1 do not become +/-inf
clip = lambda p: logit(np.clip(p, 1e-5, 1 - 1e-5))
names = [k for k, d in BASE.items() if os.path.exists(os.path.join(ROOT, d, "oof.npy"))]
O = pd.DataFrame({k: clip(np.load(os.path.join(ROOT, BASE[k], "oof.npy"))) for k in names})
T = pd.DataFrame({k: clip(np.load(os.path.join(ROOT, BASE[k], "test_pred.npy"))) for k in names})
R_tr = Xtr[RAW].reset_index(drop=True).fillna(Xtr[RAW].median())
R_te = Xte[RAW].reset_index(drop=True).fillna(Xtr[RAW].median())  # train medians only

metas = {
    "a_LR_on_logits": (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), False),
    "b_LR_logits+raw": (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), True),
    "c_LGB_logits+raw": (lambda: lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=4,
                                                    min_child_samples=300, subsample=0.8, subsample_freq=1,
                                                    colsample_bytree=0.8, verbose=-1, random_state=0), True),
}
res = {"base_oof_auc": {k: round(roc_auc_score(y, O[k]), 5) for k in names},
       "rank_avg_all": round(roc_auc_score(y, np.mean([rankdata(O[k]) for k in names], axis=0)), 5),
       "rank_avg_LGB_XGB_EBM": round(roc_auc_score(y, np.mean([rankdata(O[k]) for k in ["LGB-shallow", "XGB-shallow", "EBM"]], axis=0)), 5)}
for name, (make, raw) in metas.items():
    F = pd.concat([O, R_tr], axis=1) if raw else O
    Ft = pd.concat([T, R_te], axis=1) if raw else T
    nested = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(F, y):
        m = make().fit(F.iloc[a], y[a])
        nested[b] = m.predict_proba(F.iloc[b])[:, 1]
    res[name] = round(roc_auc_score(y, nested), 5)
    m = make().fit(F, y)
    pd.DataFrame({"encounter_id": ids, "readmit_30d": m.predict_proba(Ft)[:, 1]}).to_csv(
        os.path.join(OUT, f"submission_{name}.csv"), index=False)
    if name.startswith("a_"):
        coef = m[-1].coef_[0]
        res["a_meta_weights"] = dict(zip(names, np.round(coef, 3).tolist()))
    print(name, res[name], flush=True)
print(json.dumps(res, indent=2))
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)
