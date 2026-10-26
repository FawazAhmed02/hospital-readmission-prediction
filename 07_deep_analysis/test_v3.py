"""Does the consistent lab-abnormality fix (features_v3) beat v1? Same folds, tuned shallow LightGBM, 2 seeds.
Variants: v1 | v3 (v1 + new columns) | v3 with the hospital-dependent lab_abn_H/L removed.
Output: test_v3_results.csv
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation import BASE, cv_auc
from cv import load

P = dict(BASE, learning_rate=0.02, num_leaves=4, min_child_samples=300, feature_fraction=0.3, lambda_l2=20.0)
X1, y, _, _ = load("features.parquet")
X3, _, _, _ = load("features_v3.parquet")
variants = {"v1": X1, "v3 (v1 + consistent lab flags)": X3,
            "v3 minus source-flag counts": X3.drop(columns=["lab_abn_H", "lab_abn_L"])}
rows = []
for name, X in variants.items():
    a = [cv_auc(X, y, dict(P, seed=s)) for s in (42, 1)]
    rows.append((name, X.shape[1], a[0], a[1], round(sum(a) / 2, 5)))
    print(rows[-1], flush=True)
    pd.DataFrame(rows, columns=["variant", "n_features", "seed42", "seed1", "mean"]).to_csv("test_v3_results.csv", index=False)
