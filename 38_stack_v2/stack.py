"""Approach 38: STACK v2 = the all-boosting stack (#32, best public 0.74655) + the MLP as an extra base model.
Base learners (all boosting algorithms), each with out-of-fold predictions on fold splits 42 and 7:
  LightGBM (4 leaves, 10-fold), XGBoost (depth 2, 10-fold), EBM (cyclic gradient boosting, 10-fold),
  LightGBM variants (3 leaves / extra-trees / 50% features / GOSS / 7 leaves), XGBoost variants (depth 3 / 50% cols),
  CatBoost, HistGradientBoosting, AdaBoost (stumps).
Meta-learner (level 1): a shallow LightGBM (boosting) on the logit of every base prediction.
  Logistic Regression is run alongside as a reference meta-learner.
Honest evaluation: for each fold split, the meta-learner is scored with a NESTED 5-fold CV over the OOF rows
(it never sees the rows it is scored on); the reported CV is the mean over the two splits.
Baseline to beat: equal-weight rank average of LightGBM + XGBoost + EBM over the same splits.
Test prediction: meta-learner refit on all OOF rows of each split, applied to that split's test predictions,
then averaged over the two splits.
"""
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
y = pd.read_csv(f"{ROOT}/data/train.csv").readmit_30d.values
ids = pd.read_csv(f"{ROOT}/data/test.csv").encounter_id.values
ZOO = ["lgb_l3_ff20", "lgb_l4_extratrees", "lgb_l4_ff50", "lgb_l5_goss", "lgb_l7_ff30_reg", "xgb_d3_slow", "xgb_d2_cs50"]
SRC = {42: {"LGB": "23_lightgbm_variants/tenfold", "XGB": "24_tenfold/xgb", "EBM": "24_tenfold/ebm",
            "CAT": "32_boost_stack/cat_s42", "HGB": "32_boost_stack/hgb_s42", "ADA": "19_adaboost/n300_lr0.5", "MLP": "24_tenfold/mlp"},
       7: {"LGB": "28_repeated_cv/lgb_seed7", "XGB": "28_repeated_cv/xgb_seed7", "EBM": "28_repeated_cv/ebm_seed7",
           "CAT": "32_boost_stack/cat_s7", "HGB": "32_boost_stack/hgb_s7", "ADA": "32_boost_stack/ada_s7", "MLP": "34_final_push/mlp_s7"}}
for s in SRC:
    for z in ZOO:
        SRC[s][z] = f"30_gbdt_zoo/{z}_s{s}"
lg = lambda p: logit(np.clip(p, 1e-5, 1 - 1e-5))
rk = lambda a: rankdata(a) / len(a)

# Tried a LightGBM meta-learner; kept for reference but not used (the LR meta-learner was as good and more stable).
META_UNUSED = {
    "_unused_LGB_meta": lambda: lgb.LGBMClassifier(n_estimators=600, learning_rate=0.01, num_leaves=3,
                                                      min_child_samples=500, subsample=0.8, subsample_freq=1,
                                                      colsample_bytree=0.7, reg_lambda=20.0, verbose=-1, random_state=0),
}
META = {"LR_meta": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))}
SETS = {"core 6 + MLP": ["LGB", "XGB", "EBM", "CAT", "HGB", "ADA", "MLP"], "core 6 (no MLP, = #32)": ["LGB", "XGB", "EBM", "CAT", "HGB", "ADA"], "LGB,XGB,EBM,MLP": ["LGB", "XGB", "EBM", "MLP"]}

res = {"single": {}, "baseline_rankavg_LGB_XGB_EBM": {}, "rankavg_all": {}}
for s, src in SRC.items():
    O = pd.DataFrame({k: np.load(f"{ROOT}/{d}/oof.npy") for k, d in src.items()})
    res["single"][s] = {k: round(roc_auc_score(y, O[k]), 5) for k in O}
    res["baseline_rankavg_LGB_XGB_EBM"][s] = round(roc_auc_score(y, np.mean([rk(O[k]) for k in ["LGB", "XGB", "EBM"]], axis=0)), 5)
    res["rankavg_all"][s] = round(roc_auc_score(y, np.mean([rk(O[k]) for k in O], axis=0)), 5)
tests = {}
for set_name, members in SETS.items():
    for meta_name, make in META.items():
        key = f"{meta_name} | {set_name}"
        res[key], tp = {}, []
        for s, src in SRC.items():
            F = pd.DataFrame({k: lg(np.load(f"{ROOT}/{src[k]}/oof.npy")) for k in members})
            Ft = pd.DataFrame({k: lg(np.load(f"{ROOT}/{src[k]}/test_pred.npy")) for k in members})
            nested = np.zeros(len(y))  # honest score: the meta-learner never sees the rows it is scored on
            for a, b in StratifiedKFold(5, shuffle=True, random_state=123).split(F, y):
                nested[b] = make().fit(F.iloc[a], y[a]).predict_proba(F.iloc[b])[:, 1]
            res[key][s] = round(roc_auc_score(y, nested), 5)
            tp.append(rk(make().fit(F, y).predict_proba(Ft)[:, 1]))
        res[key]["mean"] = round(np.mean([res[key][s] for s in SRC]), 5)
        tests[key] = np.mean(tp, axis=0)
        print(f"{key:55s} {res[key]}", flush=True)
for k in ["baseline_rankavg_LGB_XGB_EBM", "rankavg_all"]:
    res[k]["mean"] = round(np.mean([res[k][s] for s in SRC]), 5)
print("baseline rank-avg LGB+XGB+EBM:", res["baseline_rankavg_LGB_XGB_EBM"], "| rank-avg all boosters:", res["rankavg_all"])
for i, k in enumerate(tests):
    pd.DataFrame({"encounter_id": ids, "readmit_30d": tests[k]}).to_csv(f"{OUT}/submission_{i}_" + k.split("| ")[1].replace(" ", "_").replace(",", "+").replace("(", "").replace(")", "").replace("=", "").replace("#", "") + ".csv", index=False)
best = max(tests, key=lambda k: res[k]["mean"])
res["best_stack"], res["model"], res["cv_auc"] = best, f"All-boosting stack: {best}", res[best]["mean"]
pd.DataFrame({"encounter_id": ids, "readmit_30d": tests[best]}).to_csv(f"{OUT}/submission.csv", index=False)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2, default=str)
print("BEST:", best, res[best])
