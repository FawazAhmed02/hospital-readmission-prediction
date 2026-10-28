"""Approach 23: LightGBM variants for the ensemble.
  (a) 10-fold: same tuned shallow model, but each fold model trains on 90% of the rows instead of 80%.
      More data per model usually helps a little; test predictions average 10 models instead of 5.
      (Each OOF prediction is still out-of-fold, so the CV AUC stays an honest estimate.)
  (b) DART boosting: randomly drops existing trees when adding new ones (dropout for boosting), which reduces
      over-reliance on the first trees, another form of regularisation and a different model for blending.
      DART has no early stopping, so the number of rounds is fixed (chosen from the gbdt early-stopping lengths).
Usage: train.py tenfold | dart
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import lightgbm as lgb
import numpy as np
from cv import run_cv

MODE = sys.argv[1]
P = dict(objective="binary", learning_rate=0.02, num_leaves=4, min_child_samples=300, feature_fraction=0.3,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, cat_smooth=50, min_data_per_group=200,
         verbose=-1, num_threads=6)


def fp_tenfold(Xa, ya, Xb, yb, Xt):
    pv, pt = np.zeros(len(Xb)), np.zeros(len(Xt))
    for s in (42, 1, 2):
        m = lgb.train(dict(P, seed=s), lgb.Dataset(Xa, ya), 10000, valid_sets=[lgb.Dataset(Xb, yb)],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        pv += m.predict(Xb, num_iteration=m.best_iteration) / 3
        pt += m.predict(Xt, num_iteration=m.best_iteration) / 3
    return pv, pt


def fp_dart(Xa, ya, Xb, yb, Xt):
    m = lgb.train(dict(P, boosting="dart", learning_rate=0.05, drop_rate=0.1, skip_drop=0.5, seed=42),
                  lgb.Dataset(Xa, ya), 1500)
    return m.predict(Xb), m.predict(Xt)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODE)
    os.makedirs(out, exist_ok=True)
    if MODE == "tenfold":
        run_cv(fp_tenfold, out, "LightGBM-shallow-10fold-3seed", n_splits=10)
    else:
        run_cv(fp_dart, out, "LightGBM-DART")
