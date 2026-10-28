"""Approach 15 (Day 3): blend v3 = Day-2 models + EBM (14_ebm).
Two methods, both judged on out-of-fold (OOF) predictions over the same 5 folds:
  A) rank average of selected models
  B) weights learned by a non-negative logistic-regression stack on OOF ranks; to avoid overfitting
     the weights, they are evaluated with an outer 5-fold CV over the OOF rows (nested)
Writes submission_rankavg.csv and submission_stack.csv plus results.json.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = {
    "LGB-shallow": "08_lightgbm_shallow",
    "XGB-shallow": "09_xgboost_shallow",
    "Cat-tuned": "10_catboost_tuned",
    "LR-splines-v1": "11_logreg_splines/features",
    "LR-splines-v2": "11_logreg_splines/features_v2",
    "LR-day1": "01_logistic_regression",
    "EBM": "14_ebm",
}
y = pd.read_csv(os.path.join(ROOT, "data", "train.csv")).readmit_30d.values
ids = pd.read_csv(os.path.join(ROOT, "data", "test.csv")).encounter_id.values
r = lambda a: rankdata(a) / len(a)

oof, tst = {}, {}
for k, d in CANDIDATES.items():
    p = os.path.join(ROOT, d)
    if os.path.exists(os.path.join(p, "oof.npy")):
        oof[k], tst[k] = r(np.load(os.path.join(p, "oof.npy"))), r(np.load(os.path.join(p, "test_pred.npy")))
names = list(oof)
O, T = np.column_stack([oof[k] for k in names]), np.column_stack([tst[k] for k in names])
print("single models:", {k: round(roc_auc_score(y, oof[k]), 5) for k in names})
print("OOF rank correlation:\n", pd.DataFrame(O, columns=names).corr().round(3))


def fit_w(Oa, ya):
    """non-negative weights summing to 1 that maximise a smooth AUC proxy (logistic loss on the blend)"""
    def loss(w):
        w = np.abs(w) / np.abs(w).sum()
        z = (Oa @ w - 0.5) * 12
        return np.mean(np.log1p(np.exp(-z * (2 * ya - 1))))
    w = minimize(loss, np.ones(Oa.shape[1]) / Oa.shape[1], method="Nelder-Mead", options={"maxiter": 4000}).x
    return np.abs(w) / np.abs(w).sum()


# nested evaluation of the learned weights (honest estimate)
nested = np.zeros(len(y))
for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(O, y):
    nested[b] = O[b] @ fit_w(O[a], y[a])
w = fit_w(O, y)
res = {"weights": dict(zip(names, np.round(w, 3).tolist())),
       "stack_nested_cv_auc": round(roc_auc_score(y, nested), 5)}

# rank averages of sensible subsets
subsets = {"all": names, "LGB+XGB+EBM": ["LGB-shallow", "XGB-shallow", "EBM"], "LGB+EBM": ["LGB-shallow", "EBM"],
           "boosters": [n for n in names if n in ("LGB-shallow", "XGB-shallow", "Cat-tuned")],
           "boosters+best_LR+EBM": ["EBM"] + [n for n in names if n in ("LGB-shallow", "XGB-shallow", "Cat-tuned")]
           + [max([n for n in names if n.startswith("LR")], key=lambda n: roc_auc_score(y, oof[n]))]}
for s, cols in subsets.items():
    idx = [names.index(c) for c in cols]
    res[f"rankavg_{s}"] = {"models": cols, "cv_auc": round(roc_auc_score(y, O[:, idx].mean(1)), 5)}
best = max(subsets, key=lambda s: res[f"rankavg_{s}"]["cv_auc"])
idx = [names.index(c) for c in subsets[best]]
pd.DataFrame({"encounter_id": ids, "readmit_30d": T[:, idx].mean(1)}).to_csv(os.path.join(OUT, "submission_rankavg.csv"), index=False)
pd.DataFrame({"encounter_id": ids, "readmit_30d": T @ w}).to_csv(os.path.join(OUT, "submission_stack.csv"), index=False)
res["best_rankavg_subset"] = best
print(json.dumps(res, indent=2))
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)
