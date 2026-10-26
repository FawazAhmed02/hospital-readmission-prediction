"""Second tuning pass: how shallow is optimal? (tuning.py showed 4 leaves > 7 > 15)
Output: tuning_shallow_results.csv
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation import BASE, cv_auc
from cv import load

X1, y, _, _ = load("features.parquet")
S = dict(BASE, learning_rate=0.02, feature_fraction=0.3)
REG = dict(min_child_samples=300, lambda_l2=20.0)

rows = []
def log(name, auc):
    rows.append((name, auc))
    print(f"{name:45s} {auc}", flush=True)
    pd.DataFrame(rows, columns=["experiment", "cv_auc"]).to_csv("tuning_shallow_results.csv", index=False)

for leaves in [2, 3, 4]:
    log(f"{leaves} leaves", cv_auc(X1, y, dict(S, num_leaves=leaves)))
    log(f"{leaves} leaves + min_child300 l2=20", cv_auc(X1, y, dict(S, num_leaves=leaves, **REG)))
log("4 leaves seed=7 (noise check)", cv_auc(X1, y, dict(S, num_leaves=4, seed=7)))
