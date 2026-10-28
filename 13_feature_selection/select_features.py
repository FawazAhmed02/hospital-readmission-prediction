"""Feature selection: validate candidate subsets from feature_audit.csv by 5-fold CV.
Model: tuned shallow LightGBM (08). Each subset is scored with 2 seeds and averaged, because
single-run noise is ~±0.0004 and most subset differences are of that order.
Writes the feature list of every subset to subsets/<name>.txt and results to select_results.csv.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "07_deep_analysis"))
from ablation import BASE, cv_auc
from cv import load

P = dict(BASE, learning_rate=0.02, num_leaves=4, min_child_samples=300, feature_fraction=0.3, lambda_l2=20.0)
X, y, _, _ = load("features.parquet")
A = pd.read_csv(os.path.join(HERE, "feature_audit.csv"), index_col=0)

# redundancy: for each pair with |rho| >= 0.98 drop the member with lower real gain
redundant = set()
for f, r in A[A.max_corr >= 0.98].iterrows():
    g = r.max_corr_with
    if f not in redundant and g not in redundant:
        redundant.add(f if A.loc[f, "gain"] < A.loc[g, "gain"] else g)

ranked = A.index.tolist()  # already sorted by null_score (best first)
subsets = {
    "all_290": list(X.columns),
    "drop_near_constant": [c for c in X.columns if A.loc[c, "top_value_share"] < 0.99],
    "drop_redundant": [c for c in X.columns if c not in redundant],
    "beats_null_max": A.index[A.beats_null_max].tolist(),
    "null_score_gt_0": A.index[A.null_score > 0].tolist(),
}
for k in [40, 70, 100, 140, 180, 230]:
    subsets[f"top{k}_null_score"] = ranked[:k]

os.makedirs(os.path.join(HERE, "subsets"), exist_ok=True)
rows = []
for name, cols in subsets.items():
    open(os.path.join(HERE, "subsets", f"{name}.txt"), "w").write("\n".join(cols))
    a = [cv_auc(X[cols], y, dict(P, seed=s)) for s in (42, 1)]
    rows.append((name, len(cols), a[0], a[1], round(sum(a) / 2, 5)))
    print(f"{name:22s} n={len(cols):3d}  seeds={a}  mean={rows[-1][-1]}", flush=True)
    pd.DataFrame(rows, columns=["subset", "n_features", "auc_seed42", "auc_seed1", "auc_mean"]).to_csv(
        os.path.join(HERE, "select_results.csv"), index=False)
