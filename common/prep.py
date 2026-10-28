"""Shared preprocessing for scikit-learn course models (NB, KNN, Decision Tree, Random Forest, AdaBoost).
Every step is FIT ON THE TRAINING FOLD ONLY (inside the CV loop) and then applied to validation/test:
  numeric     -> median imputation + missing-value indicator columns (+ optional scaling)
  categorical -> one-hot encoding (levels seen < 30 times pooled into 'infrequent'; unseen levels ignored)
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def split_cols(X):
    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    return cats, [c for c in X.columns if c not in cats]


def to_str(X, cats):
    return X.assign(**{c: X[c].astype(str) for c in cats})


def preprocessor(X, num_scaler=None, onehot=True):
    cats, nums = split_cols(X)
    num_steps = [SimpleImputer(strategy="median", add_indicator=True)] + ([num_scaler] if num_scaler else [])
    cat_enc = (OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False) if onehot
               else make_pipeline())
    return ColumnTransformer([("num", make_pipeline(*num_steps), nums), ("cat", cat_enc, cats)],
                             sparse_threshold=0), cats


def sk_fit_predict(make_model, num_scaler=None, extra_steps=()):
    """Builds a fit_predict(Xtr, ytr, Xva, yva, Xte) for run_cv with a fold-fitted preprocessing pipeline."""
    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        pre, cats = preprocessor(Xtr, num_scaler)
        model = make_pipeline(pre, *extra_steps, make_model())
        model.fit(to_str(Xtr, cats), ytr)
        return (model.predict_proba(to_str(Xva, cats))[:, 1], model.predict_proba(to_str(Xte, cats))[:, 1])
    return fit_predict
