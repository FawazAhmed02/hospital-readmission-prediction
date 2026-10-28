"""Approach 32, level 0: extra BOOSTING base models for the all-boosting stack, on fold splits 42 and 7.
  cat : CatBoost (depth 3, lr 0.03, L2 10, rsm 0.3) on the rules-compliant features (old 10_ run used pre-fix features)
  hgb : scikit-learn HistGradientBoosting (max_leaf_nodes 4, lr 0.03, L2 20, early stopping on an internal 10% split)
  ada : AdaBoost with 300 decision stumps, lr 0.5 (same setting as 19_adaboost)
Usage: train_bases.py cat|hgb|ada <fold_seed>
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from catboost import CatBoostClassifier
from cv import run_cv
from prep import sk_fit_predict, to_str
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier


def cat_fp(Xa, ya, Xb, yb, Xt):
    cats = [c for c in Xa.columns if str(Xa[c].dtype) == "category"]
    m = CatBoostClassifier(iterations=6000, learning_rate=0.03, depth=3, l2_leaf_reg=10, rsm=0.3, eval_metric="AUC",
                           od_type="Iter", od_wait=300, random_seed=42, verbose=0, thread_count=8)
    m.fit(to_str(Xa, cats), ya, cat_features=cats, eval_set=(to_str(Xb, cats), yb), use_best_model=True)
    return m.predict_proba(to_str(Xb, cats))[:, 1], m.predict_proba(to_str(Xt, cats))[:, 1]


def hgb_fp(Xa, ya, Xb, yb, Xt):
    m = HistGradientBoostingClassifier(max_leaf_nodes=4, learning_rate=0.03, l2_regularization=20.0, max_iter=5000,
                                       min_samples_leaf=300, max_features=0.3, early_stopping=True,
                                       validation_fraction=0.1, n_iter_no_change=200, categorical_features="from_dtype",
                                       random_state=42)
    m.fit(Xa, ya)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]


ada_fp = sk_fit_predict(lambda: AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=300,
                                                   learning_rate=0.5, random_state=42))

if __name__ == "__main__":
    which, fold_seed = sys.argv[1], int(sys.argv[2])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{which}_s{fold_seed}")
    os.makedirs(out, exist_ok=True)
    run_cv({"cat": cat_fp, "hgb": hgb_fp, "ada": ada_fp}[which], out, f"{which}[foldseed {fold_seed}]", seed=fold_seed)
