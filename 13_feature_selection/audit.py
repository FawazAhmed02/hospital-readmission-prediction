"""Feature audit (Day 3): decide, per feature, whether it earns its place.
For each of the 290 v1 features it records:
  - missing rate, number of unique values, variance of the non-missing values, dominant-value share
  - univariate AUC (signal on its own)
  - redundancy: highest |Spearman correlation| with any other feature (and which one)
  - LightGBM gain importance (mean of 3 seeds) with the real target
  - NULL importance: gain when the target is randomly shuffled (25 shuffles). A feature whose real
    importance does not clearly beat its shuffled importance is being used to fit noise.
    null_score = log(1e-10 + real_gain / (1 + 75th percentile of null gains))
Output: feature_audit.csv
Note: importances are computed on the full training set; subsets are then validated by CV in select.py.
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import load

X, y, _, _ = load("features.parquet")
P = dict(objective="binary", learning_rate=0.05, num_leaves=4, min_child_samples=300, feature_fraction=0.3,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, cat_smooth=50, min_data_per_group=200,
         verbose=-1, num_threads=10)
ROUNDS = 600  # ~ the early-stopped length at lr 0.05 for 4-leaf trees

cats = [c for c in X.columns if str(X[c].dtype) == "category"]
nums = [c for c in X.columns if c not in cats]
rows = {}
for c in X.columns:
    s = X[c]
    miss = s.isna().mean() if c in nums else (s.astype(str) == "NA").mean()
    vc = s.value_counts(dropna=False, normalize=True)
    r = {"type": "cat" if c in cats else "num", "missing": round(miss, 4), "n_unique": s.nunique(),
         "top_value_share": round(vc.iloc[0], 4)}
    if c in nums:
        v = s.dropna()
        r["variance"] = float(v.var()) if len(v) > 1 else 0.0
        auc = roc_auc_score(y, s.fillna(s.median())) if s.nunique() > 1 else 0.5
        r["uni_auc"] = round(max(auc, 1 - auc), 4)
    else:
        rate = pd.Series(y).groupby(s.astype(str).values).transform("mean")
        r["uni_auc"] = round(roc_auc_score(y, rate), 4)
    rows[c] = r
A = pd.DataFrame(rows).T
print("basic stats done", flush=True)

# redundancy: highest absolute Spearman correlation with another numeric feature
R = X[nums].rank().corr().abs()
R = R.mask(np.eye(len(R), dtype=bool), 0.0)  # ignore self-correlation
A.loc[nums, "max_corr"] = R.max().round(4)
A.loc[nums, "max_corr_with"] = R.idxmax()
print("correlation done", flush=True)


def gains(target, seed):
    m = lgb.train(dict(P, seed=seed), lgb.Dataset(X, target), ROUNDS)
    return pd.Series(m.feature_importance("gain"), X.columns)


A["gain"] = np.mean([gains(y, s) for s in range(3)], axis=0)
rng = np.random.default_rng(0)
null = pd.concat([gains(rng.permutation(y), 100 + i) for i in range(25)], axis=1)
print("null importance done", flush=True)
A["null_gain_p75"] = null.quantile(0.75, axis=1)
A["null_gain_max"] = null.max(axis=1)
A["null_score"] = np.log(1e-10 + A.gain / (1 + A.null_gain_p75))
A["beats_null_max"] = A.gain > A.null_gain_max
A = A.sort_values("null_score", ascending=False)
A.to_csv("feature_audit.csv")

print("\nfeatures:", len(A))
print("near-constant (top value >= 99%):", int((A.top_value_share >= 0.99).sum()))
print("redundant (|rho| >= 0.98 with another):", int((A.max_corr >= 0.98).sum()))
print("gain does NOT beat best shuffled run:", int((~A.beats_null_max).sum()))
print("\nTop 25 by null score:\n", A[["uni_auc", "gain", "null_gain_p75", "null_score"]].head(25).to_string())
print("\nBottom 25 by null score:\n", A[["uni_auc", "gain", "null_gain_p75", "null_score"]].tail(25).to_string())
