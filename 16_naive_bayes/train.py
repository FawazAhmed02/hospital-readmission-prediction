"""Approach 16 (course model): Gaussian Naive Bayes.
NB assumes each feature is normally distributed within each class and features are independent.
To make the first assumption more reasonable, numeric features are mapped to a normal shape with a
QuantileTransformer (fit on the training fold only). Tuning: var_smoothing grid {1e-9, 1e-3, 0.1, 0.3, 1.0}, chosen by 5-fold CV AUC (grid extended after 0.1 was best at the edge).
Expected weakness: many features are strongly correlated (e.g. lab min/mean/max), which violates the
independence assumption, so NB double-counts evidence.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import run_cv
from prep import sk_fit_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import QuantileTransformer

OUT = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    best = None
    for vs in [1e-9, 1e-3, 1e-1, 0.3, 1.0]:
        d = os.path.join(OUT, f"var_smoothing_{vs:g}")
        os.makedirs(d, exist_ok=True)
        r = run_cv(sk_fit_predict(lambda: GaussianNB(var_smoothing=vs),
                                  num_scaler=QuantileTransformer(n_quantiles=200, output_distribution="normal")),
                   d, f"NaiveBayes(var_smoothing={vs:g})")
        best = r if best is None or r["cv_auc"] > best["cv_auc"] else best
    print("BEST:", best)
