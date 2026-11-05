"""Full-data refit: LightGBM, XGBoost and EBM trained on ALL 76,975 training rows (instead of 90% per fold model).
The number of boosting rounds is chosen by 5-fold CV on the training data (lgb.cv / xgb.cv), then scaled by 1.1
because the final model sees 25% more rows than each CV fold model. The EBM uses its own internal validation bags.
Test prediction = equal-weight rank average of the three. CV reported = the lgb.cv / xgb.cv AUC at the chosen round.
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from cv import load
from interpret.glassbox import ExplainableBoostingClassifier

X, y, Xt, ids = load("features.parquet")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "builds", "fullfit")
os.makedirs(out, exist_ok=True)
res, preds = {}, {}

P = dict(objective="binary", metric="auc", learning_rate=0.02, num_leaves=4, min_child_samples=300,
         feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, cat_smooth=50,
         min_data_per_group=200, verbose=-1, num_threads=8, seed=42)
cvr = lgb.cv(P, lgb.Dataset(X, y), 10000, nfold=5, stratified=True, seed=42,
             callbacks=[lgb.early_stopping(300, verbose=False)])
key = [k for k in cvr if k.endswith("auc-mean")][0]
n = len(cvr[key])
res["lgb_cv_auc"], res["lgb_rounds"] = round(cvr[key][-1], 5), n
pl = np.zeros(len(Xt))
for s in (42, 1, 2):
    pl += lgb.train(dict(P, seed=s), lgb.Dataset(X, y), int(n * 1.1)).predict(Xt) / 3
preds["LGB"] = pl
print("LGB done", res, flush=True)

D = xgb.DMatrix(X, y, enable_categorical=True)
XP = dict(objective="binary:logistic", eval_metric="auc", eta=0.02, max_depth=2, min_child_weight=20, subsample=0.8,
          colsample_bytree=0.3, reg_lambda=5.0, tree_method="hist", max_cat_to_onehot=1, nthread=8, seed=42)
xc = xgb.cv(XP, D, 10000, nfold=5, stratified=True, early_stopping_rounds=300, seed=42)
res["xgb_cv_auc"], res["xgb_rounds"] = round(float(xc["test-auc-mean"].iloc[-1]), 5), len(xc)
preds["XGB"] = xgb.train(XP, D, int(len(xc) * 1.1)).predict(xgb.DMatrix(Xt, enable_categorical=True))
print("XGB done", res, flush=True)

cats = [c for c in X.columns if str(X[c].dtype) == "category"]
f = lambda Z: Z.assign(**{c: Z[c].astype(str) for c in cats})
ebm = ExplainableBoostingClassifier(interactions=10, outer_bags=8, learning_rate=0.02, max_rounds=5000,
                                    early_stopping_rounds=100, min_samples_leaf=50, n_jobs=-1, random_state=42)
preds["EBM"] = ebm.fit(f(X), y).predict_proba(f(Xt))[:, 1]
print("EBM done", flush=True)

r = lambda v: rankdata(v) / len(v)
pd.DataFrame({"encounter_id": ids, "readmit_30d": np.mean([r(p) for p in preds.values()], axis=0)}).to_csv(
    f"{out}/submission.csv", index=False)
res["name"], res["cv_auc"] = "fullfit", res["lgb_cv_auc"]
json.dump(res, open(f"{out}/results.json", "w"), indent=2)
print(json.dumps(res))
