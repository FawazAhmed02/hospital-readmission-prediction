"""Test diagnosis-flag additions found by the residual analysis, on 2 fold splits with the tuned shallow LightGBM.
  v1                : current features
  v1 + dementia     : flag for F03.90 (unspecified dementia), under-predicted by +3.9 points (z=3.8)
  v1 + all ICD flags: one flag per each of the 82 codes (previously only top-40 3-char groups; earlier test used
                      a deeper model and one split only)
Output: test_dx_results.csv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
sys.path.insert(0, os.path.join(ROOT, "07_deep_analysis"))
from ablation import BASE
from cv import load
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

P = dict(BASE, learning_rate=0.02, num_leaves=4, min_child_samples=300, feature_fraction=0.3, lambda_l2=20.0)
X, y, _, _ = load("features.parquet")
dx = pd.read_csv(f"{ROOT}/data/diagnoses.csv")
code = dx.icd10_code.astype(str).str.strip().str.upper().str.replace(".", "", regex=False)
flags = pd.crosstab(dx.encounter_id, code).clip(upper=1).add_prefix("icdf_")
flags = flags.reindex(X.index).fillna(0)


def cv(Xv, seed):
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xv, y):
        m = lgb.train(dict(P, seed=11), lgb.Dataset(Xv.iloc[tr], y[tr]), 10000,
                      valid_sets=[lgb.Dataset(Xv.iloc[va], y[va])], callbacks=[lgb.early_stopping(300, verbose=False)])
        oof[va] = m.predict(Xv.iloc[va], num_iteration=m.best_iteration)
    return roc_auc_score(y, oof)


V = {"v1": X, "v1 + dementia flag": X.join(flags[["icdf_F0390"]]), "v1 + all 82 ICD flags": X.join(flags)}
rows = []
for name, Xv in V.items():
    a = [round(cv(Xv, s), 5) for s in (42, 7)]
    rows.append((name, Xv.shape[1], *a, round(np.mean(a), 5)))
    print(rows[-1], flush=True)
    pd.DataFrame(rows, columns=["variant", "n_feat", "split42", "split7", "mean"]).to_csv(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_dx_results.csv"), index=False)
