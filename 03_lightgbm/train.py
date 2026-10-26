"""Approach 3: LightGBM gradient boosting (native categorical + missing handling, early stopping)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import lightgbm as lgb
from cv import run_cv

# Day-1 "reasonable default" booster. Later experiments (08) showed much shallower trees score better.
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=100,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              cat_smooth=50, min_data_per_group=200, verbose=-1, seed=42)


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    # NOTE: early stopping on the validation fold makes this fold's AUC slightly optimistic (see 34_final_push/es_bias_check.py)
    m = lgb.train(PARAMS, lgb.Dataset(Xtr, ytr), num_boost_round=3000,
                  valid_sets=[lgb.Dataset(Xva, yva)],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    return m.predict(Xva, num_iteration=m.best_iteration), m.predict(Xte, num_iteration=m.best_iteration)


if __name__ == "__main__":
    run_cv(fit_predict, os.path.dirname(os.path.abspath(__file__)), "LightGBM")
