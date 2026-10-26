"""Approach 6: rank-average blend of the gradient-boosting models (uses saved OOF/test predictions)."""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
MODELS = [m for m in ["01_logistic_regression", "03_lightgbm", "04_xgboost", "05_catboost"] if os.path.exists(os.path.join(ROOT, m, "oof.npy"))]

y = pd.read_csv(os.path.join(ROOT, "data", "train.csv")).readmit_30d.values
ids = pd.read_csv(os.path.join(ROOT, "data", "test.csv")).encounter_id.values
r = lambda a: rankdata(a) / len(a)  # rank-normalise so models with different probability scales average fairly (AUC only needs ordering)
oof = np.mean([r(np.load(os.path.join(ROOT, m, "oof.npy"))) for m in MODELS], axis=0)
test = np.mean([r(np.load(os.path.join(ROOT, m, "test_pred.npy"))) for m in MODELS], axis=0)
for m in MODELS:
    print(m, round(roc_auc_score(y, np.load(os.path.join(ROOT, m, "oof.npy"))), 5))
auc = roc_auc_score(y, oof)
print("blend cv_auc", round(auc, 5))
pd.DataFrame({"encounter_id": ids, "readmit_30d": test}).to_csv(os.path.join(OUT, "submission.csv"), index=False)
json.dump({"model": "RankBlend(" + "+".join(MODELS) + ")", "cv_auc": round(auc, 5)}, open(os.path.join(OUT, "results.json"), "w"), indent=2)
