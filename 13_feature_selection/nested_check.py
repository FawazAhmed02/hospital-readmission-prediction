"""Nested (leak-free) check of feature selection.
select_features.py ranked features with importances computed on ALL training rows, so its CV score
is slightly optimistic (the validation rows influenced which features were chosen).
Here, inside each outer fold, features are ranked using ONLY that fold's training rows
(LightGBM gain, 3 seeds), the top-K are kept, and the model is scored on the untouched fold.
If the gain over all-features survives here, the selection is real.
Output: nested_results.csv
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from cv import load

X, y, _, _ = load("features.parquet")
P = dict(objective="binary", learning_rate=0.02, num_leaves=4, min_child_samples=300, feature_fraction=0.3,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, cat_smooth=50, min_data_per_group=200,
         verbose=-1, num_threads=10)
RANK_P = dict(P, learning_rate=0.05)
KS = [50, 70, 90, 290]

oof = {k: np.zeros(len(y)) for k in KS}
for f, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
    Xa, ya, Xb, yb = X.iloc[tr], y[tr], X.iloc[va], y[va]
    g = np.mean([lgb.train(dict(RANK_P, seed=s), lgb.Dataset(Xa, ya), 600).feature_importance("gain")
                 for s in range(3)], axis=0)
    order = X.columns[np.argsort(-g)]
    for k in KS:
        cols = list(order[:k])
        m = lgb.train(dict(P, seed=42), lgb.Dataset(Xa[cols], ya), 10000, valid_sets=[lgb.Dataset(Xb[cols], yb)],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        oof[k][va] = m.predict(Xb[cols], num_iteration=m.best_iteration)
    print(f"fold {f} done", flush=True)

res = pd.DataFrame([(k, round(roc_auc_score(y, oof[k]), 5)) for k in KS], columns=["top_k_in_fold", "nested_cv_auc"])
res.to_csv(os.path.join(HERE, "nested_results.csv"), index=False)
print(res.to_string(index=False))
