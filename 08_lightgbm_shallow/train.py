"""Approach 8 (Day 2): shallow LightGBM, 5-seed average.
Why (all measured in 07_deep_analysis, same 5 folds):
  - 15 -> 7 -> 4 leaves improved CV 0.7501 -> 0.7513 -> 0.7517; 2-3 leaves no better (signal is additive)
  - feature_fraction 0.3 beat 0.2 / 0.15; min_child 300 + L2 20 is a free extra safeguard
  - single-seed noise is ~±0.0004, so 5 seeds are averaged inside each fold to stabilise predictions
  - v1 features: none of the v2 additions beat noise in the forward ablation
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import lightgbm as lgb
import numpy as np
from cv import run_cv

PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=4, min_child_samples=300,
              feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0,
              cat_smooth=50, min_data_per_group=200, verbose=-1)
SEEDS = [42, 1, 2, 3, 4]


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    pv, pt = np.zeros(len(Xva)), np.zeros(len(Xte))
    for s in SEEDS:
        m = lgb.train(dict(PARAMS, seed=s), lgb.Dataset(Xtr, ytr), num_boost_round=10000,
                      valid_sets=[lgb.Dataset(Xva, yva)], callbacks=[lgb.early_stopping(300, verbose=False)])
        pv += m.predict(Xva, num_iteration=m.best_iteration) / len(SEEDS)
        pt += m.predict(Xte, num_iteration=m.best_iteration) / len(SEEDS)
    return pv, pt


if __name__ == "__main__":
    run_cv(fit_predict, os.path.dirname(os.path.abspath(__file__)), "LightGBM-shallow-5seed")
