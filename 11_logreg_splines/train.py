"""Approach 11 (Day 2): Logistic Regression with spline features (a GAM-style additive model).
Why: the signal is mostly additive (plain LR 0.7463 vs LightGBM 0.7488; 4-leaf trees beat deeper ones).
Plain LR can only fit straight lines per feature; splines let each feature have its own smooth curve
(e.g. risk rising with creatinine then flattening), while staying additive and interpretable.
Pipeline per numeric feature: median-impute (+missing indicator) -> quantile scaling -> cubic B-spline (5 knots).
Categoricals: one-hot (rare levels pooled). L2-regularised LR.
Usage: train.py [features.parquet|features_v2.parquet]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import run_cv
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer

FEATURES = sys.argv[1] if len(sys.argv) > 1 else "features.parquet"
DROP = ["attending_id_cat", "zip3_cat"]  # raw high-cardinality ids (v2 only)


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    Xtr, Xva, Xte = (X.drop(columns=[c for c in DROP if c in X]) for X in (Xtr, Xva, Xte))
    cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
    nums = [c for c in Xtr.columns if c not in cats]
    many = [c for c in nums if Xtr[c].nunique() > 10]   # continuous -> splines
    few = [c for c in nums if c not in many]            # binary/low-count -> as is
    spline = make_pipeline(SimpleImputer(strategy="median"),
                           QuantileTransformer(n_quantiles=200, output_distribution="uniform"),
                           SplineTransformer(n_knots=5, degree=3))
    pre = ColumnTransformer([
        ("spl", make_union(spline, MissingIndicator(features="all")), many),
        ("few", make_pipeline(SimpleImputer(strategy="most_frequent")), few),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30), cats),
    ], sparse_threshold=0)
    to_str = lambda X: X.assign(**{c: X[c].astype(str) for c in cats})
    model = make_pipeline(pre, LogisticRegression(C=0.02, max_iter=3000))
    model.fit(to_str(Xtr), ytr)
    return model.predict_proba(to_str(Xva))[:, 1], model.predict_proba(to_str(Xte))[:, 1]


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), FEATURES.split(".")[0])
    os.makedirs(out, exist_ok=True)
    run_cv(fit_predict, out, f"LogReg-splines[{FEATURES}]", features=FEATURES)
