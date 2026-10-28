"""Approach 2: Random Forest (ordinal-encoded categoricals, missing -> -999)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import run_cv
from sklearn.ensemble import RandomForestClassifier


def prep(X):
    X = X.copy()
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].cat.codes  # ordinal codes: sklearn RF has no native categorical support
    return X.fillna(-999)  # sentinel far outside real ranges so trees can split "missing" off


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    # min_samples_leaf=20 and max_features=0.2 regularise the forest; the signal is weak/noisy so deep trees overfit
    m = RandomForestClassifier(n_estimators=400, min_samples_leaf=20, max_features=0.2,
                               class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    m.fit(prep(Xtr), ytr)
    return m.predict_proba(prep(Xva))[:, 1], m.predict_proba(prep(Xte))[:, 1]


if __name__ == "__main__":
    run_cv(fit_predict, os.path.dirname(os.path.abspath(__file__)), "RandomForest")
