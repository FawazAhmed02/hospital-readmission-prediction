"""Approach 4: XGBoost (hist trees, native categorical support, early stopping)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import xgboost as xgb
from cv import run_cv


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    # enable_categorical + max_cat_to_onehot=1 -> use native partition-based categorical splits, not one-hot
    m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=5, min_child_weight=10,
                          subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist",
                          enable_categorical=True, max_cat_to_onehot=1, eval_metric="auc",
                          early_stopping_rounds=150, n_jobs=-1, random_state=42)
    # early stopping on the validation fold (slightly optimistic; see 34_final_push/es_bias_check.py)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]


if __name__ == "__main__":
    run_cv(fit_predict, os.path.dirname(os.path.abspath(__file__)), "XGBoost")
