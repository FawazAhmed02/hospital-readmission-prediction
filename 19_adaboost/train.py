"""Approach 19 (course model): AdaBoost with decision stumps.
AdaBoost fits many weak learners in sequence, each re-weighting the stays the previous ones got wrong.
Base learner: depth-1 trees (stumps), which fits the finding that the signal is mostly additive.
Tuning: (n_estimators, learning_rate) in {(300, 0.5), (800, 0.3)}, chosen by 5-fold CV AUC.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import run_cv
from prep import sk_fit_predict
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

OUT = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    best = None
    for n, lr in [(300, 0.5), (800, 0.3)]:
        d = os.path.join(OUT, f"n{n}_lr{lr}")
        os.makedirs(d, exist_ok=True)
        r = run_cv(sk_fit_predict(lambda: AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=n,
                                                             learning_rate=lr, random_state=42)),
                   d, f"AdaBoost(stumps, n={n}, lr={lr})")
        best = r if best is None or r["cv_auc"] > best["cv_auc"] else best
    print("BEST:", best)
