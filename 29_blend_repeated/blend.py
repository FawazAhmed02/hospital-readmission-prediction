"""Approach 29: blend of LightGBM + XGBoost + EBM, each averaged over 3 different 10-fold splits (fold seeds 42, 7, 2026).
Honest CV: for each fold seed, the equal-weight rank blend's OOF AUC is computed; the mean over seeds is the
estimate (no lucky-split effect). The test prediction averages all 3 splits x 10 folds x 3 algorithms.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
y = pd.read_csv(f"{ROOT}/data/train.csv").readmit_30d.values
ids = pd.read_csv(f"{ROOT}/data/test.csv").encounter_id.values
D = {42: {"lgb": "23_lightgbm_variants/tenfold", "xgb": "24_tenfold/xgb", "ebm": "24_tenfold/ebm"}}
for s in (7, 2026):
    D[s] = {m: f"28_repeated_cv/{m}_seed{s}" for m in ("lgb", "xgb", "ebm")}
r = lambda a: rankdata(a) / len(a)
res, tests = {"per_model_per_split": {}, "blend_per_split": {}}, []
for s, md in D.items():
    oofs = {m: np.load(f"{ROOT}/{d}/oof.npy") for m, d in md.items()}
    for m, o in oofs.items():
        res["per_model_per_split"][f"{m}_seed{s}"] = round(roc_auc_score(y, o), 5)
    res["blend_per_split"][s] = round(roc_auc_score(y, np.mean([r(o) for o in oofs.values()], axis=0)), 5)
    tests += [r(np.load(f"{ROOT}/{d}/test_pred.npy")) for d in md.values()]
for m in ("lgb", "xgb", "ebm"):
    res[f"{m}_mean_over_splits"] = round(np.mean([res["per_model_per_split"][f"{m}_seed{s}"] for s in D]), 5)
res["blend_mean_over_splits"] = round(np.mean(list(res["blend_per_split"].values())), 5)
res["model"], res["cv_auc"] = "Blend LGB+XGB+EBM, 3x repeated 10-fold", res["blend_mean_over_splits"]
pd.DataFrame({"encounter_id": ids, "readmit_30d": np.mean(tests, axis=0)}).to_csv(f"{OUT}/submission.csv", index=False)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)
print(json.dumps(res, indent=2))
