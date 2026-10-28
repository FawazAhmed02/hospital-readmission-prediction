"""Approach 30: a 'zoo' of diverse, individually strong gradient-boosting configurations.
Why: the only reliable gain so far came from blending models that make DIFFERENT errors (EBM added +0.0005 on top of
LightGBM/XGBoost). Here several good-but-different boosting setups are trained so the blend can average out
each one's idiosyncratic mistakes. Every config is scored on 2 fold splits (seeds 42 and 7) so that the
decision is not driven by one lucky split (see 28_repeated_cv).
Usage: train.py <config_name> <fold_seed>
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from cv import run_cv

BASE = dict(objective="binary", learning_rate=0.02, num_leaves=4, min_child_samples=300, feature_fraction=0.3,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, cat_smooth=50, min_data_per_group=200,
            verbose=-1, num_threads=8)
LGB_CFG = {
    "lgb_l3_ff20": dict(num_leaves=3, feature_fraction=0.2),
    "lgb_l7_ff30_reg": dict(num_leaves=7, min_child_samples=500, lambda_l2=50.0),
    "lgb_l4_ff50": dict(feature_fraction=0.5),
    "lgb_l4_extratrees": dict(extra_trees=True, learning_rate=0.03),
    "lgb_l5_goss": dict(num_leaves=5, data_sample_strategy="goss", bagging_freq=0, bagging_fraction=1.0),
}
XGB_CFG = {
    "xgb_d3_slow": dict(max_depth=3, learning_rate=0.015, min_child_weight=50, colsample_bytree=0.25, reg_lambda=20.0),
    "xgb_d2_cs50": dict(max_depth=2, learning_rate=0.02, min_child_weight=20, colsample_bytree=0.5, reg_lambda=5.0),
}


def lgb_fp(cfg):
    def fp(Xa, ya, Xb, yb, Xt):
        m = lgb.train(dict(BASE, **cfg, seed=11), lgb.Dataset(Xa, ya), 10000, valid_sets=[lgb.Dataset(Xb, yb)],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        return m.predict(Xb, num_iteration=m.best_iteration), m.predict(Xt, num_iteration=m.best_iteration)
    return fp


def xgb_fp(cfg):
    def fp(Xa, ya, Xb, yb, Xt):
        m = xgb.XGBClassifier(n_estimators=10000, subsample=0.8, tree_method="hist", enable_categorical=True,
                              max_cat_to_onehot=1, eval_metric="auc", early_stopping_rounds=300, n_jobs=8,
                              random_state=11, **cfg)
        m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
        return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]
    return fp


if __name__ == "__main__":
    name, fold_seed = sys.argv[1], int(sys.argv[2])
    fp = lgb_fp(LGB_CFG[name]) if name in LGB_CFG else xgb_fp(XGB_CFG[name])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}_s{fold_seed}")
    os.makedirs(out, exist_ok=True)
    run_cv(fp, out, f"{name}[foldseed {fold_seed}]", seed=fold_seed)
