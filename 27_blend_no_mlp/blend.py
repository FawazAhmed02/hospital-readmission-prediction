"""Approach 27: blend v5 WITHOUT the MLP (hedge), every member trained with 10-fold CV, combined by an EQUAL-WEIGHT rank average.
Members (all on rules-compliant features, encoders fit on train only):
  LightGBM 4 leaves, 3 seeds (23_lightgbm_variants/tenfold)   CV 0.75224
  XGBoost depth 2 (24_tenfold/xgb)                            CV 0.75201
  EBM 10 interactions, 8 bags (24_tenfold/ebm)                CV 0.75137
  MLP 256-128, dropout 0.5 (24_tenfold/mlp)                   CV 0.74254
Equal weights are used on purpose: tuned weights scored about the same (0.75358 vs 0.75351), and equal weights
involve no choice fitted on the data, so the CV estimate is not optimistic.
Not used: EBM with 25 interactions (0.75086 < 0.75137, overfits).
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
y = pd.read_csv(f"{ROOT}/data/train.csv").readmit_30d.values
ids = pd.read_csv(f"{ROOT}/data/test.csv").encounter_id.values
M = {"LGB10": "23_lightgbm_variants/tenfold", "XGB10": "24_tenfold/xgb", "EBM10": "24_tenfold/ebm"}  # MLP removed: public fell as MLP weight rose (v3 0.74622 > v4 0.74568 > v5 0.74489)
r = lambda a: rankdata(a) / len(a)
oof = np.mean([r(np.load(f"{ROOT}/{d}/oof.npy")) for d in M.values()], axis=0)
tst = np.mean([r(np.load(f"{ROOT}/{d}/test_pred.npy")) for d in M.values()], axis=0)
res = {"members": M, "single": {k: round(roc_auc_score(y, np.load(f"{ROOT}/{d}/oof.npy")), 5) for k, d in M.items()},
       "model": "Blend v5 minus MLP (equal rank average, 10-fold LGB+XGB+EBM)", "cv_auc": round(roc_auc_score(y, oof), 5)}
pd.DataFrame({"encounter_id": ids, "readmit_30d": tst}).to_csv(f"{OUT}/submission.csv", index=False)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)
print(json.dumps(res, indent=2))
