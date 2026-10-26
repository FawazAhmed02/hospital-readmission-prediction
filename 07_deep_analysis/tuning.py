"""LightGBM tuning around the shallow-tree finding from ablation_add.py, plus a seed-noise check.
Same 5 folds as every other experiment. Output: tuning_results.csv
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation import BASE, cv_auc
from cv import load

X1, y, _, _ = load("features.parquet")
X2, _, _, _ = load("features_v2.parquet")
X1o = X1.join(X2[[c for c in X2.columns if c.startswith("ordered_")]])  # v1 + ordered flags (only helpful add)

rows = []
def log(name, auc):
    rows.append((name, auc))
    print(f"{name:55s} {auc}", flush=True)
    pd.DataFrame(rows, columns=["experiment", "cv_auc"]).to_csv("tuning_results.csv", index=False)

S = dict(BASE, num_leaves=15, learning_rate=0.02, feature_fraction=0.3)  # best from ablation (0.75088)

# 1) noise floor: same config, different model seeds
for s in [1, 2, 3]:
    log(f"noise: 15 leaves ff.3 seed={s}", cv_auc(X1, y, dict(S, seed=s)))

# 2) neighbourhood of the best config
grid = {
    "4 leaves": dict(num_leaves=4),
    "7 leaves ff.3": dict(num_leaves=7),
    "15 leaves ff.2": dict(feature_fraction=0.2),
    "15 leaves ff.15": dict(feature_fraction=0.15),
    "15 leaves min_child 300": dict(min_child_samples=300),
    "15 leaves l2=20": dict(lambda_l2=20.0),
    "15 leaves lr.01": dict(learning_rate=0.01),
    "15 leaves path_smooth 50": dict(path_smooth=50.0),
}
for k, v in grid.items():
    log(f"v1 {k}", cv_auc(X1, y, dict(S, **v)))

# 3) best config on v1 + ordered flags
log("v1+ordered 15 leaves ff.3", cv_auc(X1o, y, S))
