"""Approach 1: Logistic Regression baseline (median impute + scaling + one-hot, class_weight=balanced)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import run_cv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    # all preprocessing lives inside the pipeline, so it is re-fit on each training fold only (no leakage)
    cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
    nums = [c for c in Xtr.columns if c not in cats]
    pre = ColumnTransformer([
        # missing-value indicators keep "was it measured?" information; scaling is required for regularised LR
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats),  # pool rare levels, ignore unseen ones
    ])
    # strong L2 (C=0.05) because there are ~290 correlated features; "balanced" counters the class imbalance
    model = make_pipeline(pre, LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000))
    # one-hot encoder needs plain strings, not pandas categoricals
    to_str = lambda X: X.assign(**{c: X[c].astype(str) for c in cats})
    model.fit(to_str(Xtr), ytr)
    return model.predict_proba(to_str(Xva))[:, 1], model.predict_proba(to_str(Xte))[:, 1]


if __name__ == "__main__":
    run_cv(fit_predict, os.path.dirname(os.path.abspath(__file__)), "LogisticRegression")
