"""Approach 25: blend v4, built from the strongest and most diverse members, all on rules-compliant features.
Members: 10-fold LightGBM (23), 10-fold EBM (24), 5-fold XGBoost (notebook, 21_final), MLP (22, dropout 0.5).
Each OOF prediction is out-of-fold for its own scheme, so blend AUC on OOF is an honest estimate.
Rank average; the MLP is tried at full and half weight because it is weaker but the most diverse.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
y = pd.read_csv(f"{ROOT}/data/train.csv").readmit_30d.values
ids = pd.read_csv(f"{ROOT}/data/test.csv").encounter_id.values
SRC = {"LGB10": ("23_lightgbm_variants/tenfold/oof.npy", "23_lightgbm_variants/tenfold/test_pred.npy"),
       "EBM10": ("24_tenfold/ebm/oof.npy", "24_tenfold/ebm/test_pred.npy"),
       "XGB5": ("21_final/XGBoost-shallow_oof.npy", "21_final/XGBoost-shallow_test.npy"),
       "LGB5": ("21_final/LightGBM-shallow_oof.npy", "21_final/LightGBM-shallow_test.npy"),
       "EBM5": ("21_final/EBM_oof.npy", "21_final/EBM_test.npy"),
       "MLP": ("22_mlp/features_drop50/oof.npy", "22_mlp/features_drop50/test_pred.npy")}
r = lambda a: rankdata(a) / len(a)
O = {k: r(np.load(f"{ROOT}/{a}")) for k, (a, b) in SRC.items()}
T = {k: r(np.load(f"{ROOT}/{b}")) for k, (a, b) in SRC.items()}
res = {"single": {k: round(roc_auc_score(y, v), 5) for k, v in O.items()}}
combos = {
    "notebook blend (LGB5+XGB5+EBM5)": (["LGB5", "XGB5", "EBM5"], None),
    "LGB10+XGB5+EBM10": (["LGB10", "XGB5", "EBM10"], None),
    "LGB10+EBM10": (["LGB10", "EBM10"], None),
    "LGB10+XGB5+EBM10+MLP": (["LGB10", "XGB5", "EBM10", "MLP"], None),
    "LGB10+XGB5+EBM10+MLP(half)": (["LGB10", "XGB5", "EBM10", "MLP"], [1, 1, 1, 0.5]),
    "LGB10+EBM10+MLP(half)": (["LGB10", "EBM10", "MLP"], [1, 1, 0.5]),
}
for name, (ks, w) in combos.items():
    res[name] = round(roc_auc_score(y, np.average([O[k] for k in ks], axis=0, weights=w)), 5)
    print(f"{name:35s} {res[name]}")
best = max(combos, key=lambda n: res[n])
ks, w = combos[best]
pd.DataFrame({"encounter_id": ids, "readmit_30d": np.average([T[k] for k in ks], axis=0, weights=w)}).to_csv(f"{OUT}/submission.csv", index=False)
res["best"] = best
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)
print("single:", res["single"]); print("BEST:", best, res[best])
