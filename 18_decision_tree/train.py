"""Approach 18 (course model): single Decision Tree (CART).
Tuning: max_depth {4, 6, 8, 10} with min_samples_leaf=200 (a tree that is too deep memorises the 10%
positives), class_weight=balanced. Chosen by 5-fold CV AUC. Interpretable, but a single tree gives
coarse, step-shaped probabilities, which limits ROC-AUC.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import run_cv
from prep import sk_fit_predict
from sklearn.tree import DecisionTreeClassifier

OUT = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    best = None
    for depth in [4, 6, 8, 10]:
        d = os.path.join(OUT, f"depth_{depth}")
        os.makedirs(d, exist_ok=True)
        r = run_cv(sk_fit_predict(lambda: DecisionTreeClassifier(max_depth=depth, min_samples_leaf=200,
                                                                 class_weight="balanced", random_state=42)),
                   d, f"DecisionTree(depth={depth})")
        best = r if best is None or r["cv_auc"] > best["cv_auc"] else best
    print("BEST:", best)
