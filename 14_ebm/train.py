"""Approach 14 (Day 3): Explainable Boosting Machine (EBM, InterpretML).
Why: every experiment so far says the signal is mostly ADDITIVE (4-leaf trees beat deeper trees;
plain LR is close to boosting). An EBM is exactly that model class: one learned curve per feature
(cyclic gradient boosting, one feature at a time) + a small number of automatically detected pairwise
interactions. It is a strong, interpretable fit for additive data and differs from tree ensembles,
which helps in a blend.
Handles missing values and categoricals natively. Features: v1 (optionally a selected subset).
Usage: train.py [path/to/feature_list.txt]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import run_cv
from interpret.glassbox import ExplainableBoostingClassifier

FEATS = open(sys.argv[1]).read().split() if len(sys.argv) > 1 else None


def prep(X):
    X = X[FEATS] if FEATS else X
    return X.assign(**{c: X[c].astype(str) for c in X.columns if str(X[c].dtype) == "category"})


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    m = ExplainableBoostingClassifier(interactions=int(os.environ.get("EBM_INTER", 10)), outer_bags=int(os.environ.get("EBM_BAGS", 8)), learning_rate=0.02,
                                      max_rounds=5000, early_stopping_rounds=100,
                                      min_samples_leaf=50, n_jobs=-1, random_state=42)
    m.fit(prep(Xtr), ytr)
    return m.predict_proba(prep(Xva))[:, 1], m.predict_proba(prep(Xte))[:, 1]


if __name__ == "__main__":
    out = os.path.dirname(os.path.abspath(__file__))
    if FEATS:
        out = os.path.join(out, os.path.basename(sys.argv[1]).replace(".txt", ""))
        os.makedirs(out, exist_ok=True)
    run_cv(fit_predict, out, f"EBM[{len(FEATS) if FEATS else 'all'} feats]")
