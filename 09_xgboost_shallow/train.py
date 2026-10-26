"""Approach 9 (Day 2): shallow XGBoost.
Why: 07_deep_analysis showed the signal is mostly additive -> very shallow trees (4 leaves in LightGBM)
beat deeper ones. XGBoost grows depth-wise, so max_depth=2 is the equivalent of 4 leaves.
Features: v1 (none of the v2 additions helped in the forward ablation).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import xgboost as xgb
from cv import run_cv


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    m = xgb.XGBClassifier(n_estimators=8000, learning_rate=0.02, max_depth=2, min_child_weight=20,
                          subsample=0.8, colsample_bytree=0.3, reg_lambda=5.0, tree_method="hist",
                          enable_categorical=True, max_cat_to_onehot=1, eval_metric="auc",
                          early_stopping_rounds=300, n_jobs=-1, random_state=42)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]


if __name__ == "__main__":
    run_cv(fit_predict, os.path.dirname(os.path.abspath(__file__)), "XGBoost-shallow")
