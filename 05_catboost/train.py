"""Approach 5: CatBoost (ordered target statistics for categoricals, early stopping)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from catboost import CatBoostClassifier
from cv import run_cv


def prep(X, cats):
    # CatBoost wants string categoricals (not pandas category dtype with NaN)
    X = X.copy()
    for c in cats:
        X[c] = X[c].astype(str)
    return X


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
    m = CatBoostClassifier(iterations=2000, learning_rate=0.06, depth=6, l2_leaf_reg=5,
                           eval_metric="AUC", od_type="Iter", od_wait=150, random_seed=42,
                           verbose=0, thread_count=-1)
    m.fit(prep(Xtr, cats), ytr, cat_features=cats, eval_set=(prep(Xva, cats), yva), use_best_model=True)
    return m.predict_proba(prep(Xva, cats))[:, 1], m.predict_proba(prep(Xte, cats))[:, 1]


if __name__ == "__main__":
    run_cv(fit_predict, os.path.dirname(os.path.abspath(__file__)), "CatBoost")
