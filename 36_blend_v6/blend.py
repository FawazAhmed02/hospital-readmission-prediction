"""Approach 36: blend v6 = 3-split repeated 10-fold LightGBM + XGBoost + EBM + MLP (half weight).
The MLP gain was verified on 3 independent fold splits (+0.00052, +0.00055, +0.00047), so it is not split luck.
Honest CV = mean over splits of each split's blend AUC = 0.75318 (vs 0.75267 without the MLP).
Test prediction: rank average over 3 splits; within each split weights LGB:XGB:EBM:MLP = 1:1:1:0.5.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
y = pd.read_csv(f"{ROOT}/data/train.csv").readmit_30d.values
ids = pd.read_csv(f"{ROOT}/data/test.csv").encounter_id.values
S = {42: ["23_lightgbm_variants/tenfold", "24_tenfold/xgb", "24_tenfold/ebm", "24_tenfold/mlp"],
     7: ["28_repeated_cv/lgb_seed7", "28_repeated_cv/xgb_seed7", "28_repeated_cv/ebm_seed7", "34_final_push/mlp_s7"],
     2026: ["28_repeated_cv/lgb_seed2026", "28_repeated_cv/xgb_seed2026", "28_repeated_cv/ebm_seed2026", "34_final_push/mlp_s2026"]}
W = [1, 1, 1, 0.5]  # MLP at half weight: it adds diversity but is the noisiest model
r = lambda a: rankdata(a) / len(a)
per, tests = {}, []
for s, dirs in S.items():
    per[s] = round(roc_auc_score(y, np.average([r(np.load(f"{ROOT}/{d}/oof.npy")) for d in dirs], axis=0, weights=W)), 5)
    tests.append(np.average([r(np.load(f"{ROOT}/{d}/test_pred.npy")) for d in dirs], axis=0, weights=W))
res = {"model": "Blend v6: 3-split LGB+XGB+EBM+MLP(0.5)", "per_split": per, "cv_auc": round(np.mean(list(per.values())), 5)}
pd.DataFrame({"encounter_id": ids, "readmit_30d": np.mean(tests, axis=0)}).to_csv(f"{OUT}/submission.csv", index=False)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2); print(res)
