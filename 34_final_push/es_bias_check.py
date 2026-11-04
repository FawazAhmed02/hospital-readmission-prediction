"""How much does early stopping on the scored validation fold inflate a TREE model's CV?
Same LightGBM (4 leaves, final settings), same folds (split 42), single seed, two ways:
  (a) early stopping on the validation fold (what all tree models in this project do)
  (b) early stopping on a 10% inner slice of the training fold (validation fold untouched)
"""
import os, sys
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from cv import load
X, y, _, _ = load("features.parquet")
P = dict(objective="binary", learning_rate=0.02, num_leaves=4, min_child_samples=300, feature_fraction=0.3,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, cat_smooth=50, min_data_per_group=200, verbose=-1,
         num_threads=8, seed=42)
for split in (42, 7):
    oa, ob = np.zeros(len(y)), np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=split).split(X, y):
        m = lgb.train(P, lgb.Dataset(X.iloc[tr], y[tr]), 10000, valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        oa[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
        # (b) honest variant: the stopping round is chosen on a slice of the TRAINING fold, never on the scored fold
        Xa, Xe, ya, ye = train_test_split(X.iloc[tr], y[tr], test_size=0.1, stratify=y[tr], random_state=0)
        m = lgb.train(P, lgb.Dataset(Xa, ya), 10000, valid_sets=[lgb.Dataset(Xe, ye)],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        ob[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
    # the gap between the two numbers is the optimism introduced by early-stopping on the scored fold
    print(f"split {split}: early-stop on val fold {roc_auc_score(y, oa):.5f} | inner early-stop {roc_auc_score(y, ob):.5f}", flush=True)
