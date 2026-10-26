"""Approach 10 (Day 2): re-tuned CatBoost.
Why: Day-1 CatBoost (depth 6, lr 0.06) scored lowest of the boosters (0.7462). 07_deep_analysis showed
shallow + slow learning wins on this data, so: depth 3, lr 0.03, stronger L2, column sampling (rsm).
Features: v1.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from catboost import CatBoostClassifier
from cv import run_cv


def prep(X, cats):
    X = X.copy()
    for c in cats:
        X[c] = X[c].astype(str)
    return X


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
    m = CatBoostClassifier(iterations=6000, learning_rate=0.03, depth=3, l2_leaf_reg=10, rsm=0.3,
                           eval_metric="AUC", od_type="Iter", od_wait=300, random_seed=42,
                           verbose=0, thread_count=-1)
    m.fit(prep(Xtr, cats), ytr, cat_features=cats, eval_set=(prep(Xva, cats), yva), use_best_model=True)
    return m.predict_proba(prep(Xva, cats))[:, 1], m.predict_proba(prep(Xte, cats))[:, 1]


if __name__ == "__main__":
    run_cv(fit_predict, os.path.dirname(os.path.abspath(__file__)), "CatBoost-tuned")
