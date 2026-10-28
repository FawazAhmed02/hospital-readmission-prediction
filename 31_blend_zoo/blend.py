"""Approach 31: blend of the base models (10-fold LGB/XGB/EBM) + the diverse GBDT zoo (30_gbdt_zoo).
Member choice: greedy forward selection (add the member that most improves the equal-weight rank-average AUC),
scored as the MEAN over two independent fold splits (seeds 42 and 7), stopping when no member adds >= 0.0001.
Using two splits guards against picking members that only look good on one lucky split.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
y = pd.read_csv(f"{ROOT}/data/train.csv").readmit_30d.values
ids = pd.read_csv(f"{ROOT}/data/test.csv").encounter_id.values
ZOO = ["lgb_l3_ff20", "lgb_l7_ff30_reg", "lgb_l4_ff50", "lgb_l4_extratrees", "lgb_l5_goss", "xgb_d3_slow", "xgb_d2_cs50"]
SRC = {42: {"LGB": "23_lightgbm_variants/tenfold", "XGB": "24_tenfold/xgb", "EBM": "24_tenfold/ebm"},
       7: {"LGB": "28_repeated_cv/lgb_seed7", "XGB": "28_repeated_cv/xgb_seed7", "EBM": "28_repeated_cv/ebm_seed7"}}
for s in SRC:
    for z in ZOO:
        SRC[s][z] = f"30_gbdt_zoo/{z}_s{s}"
r = lambda a: rankdata(a) / len(a)
O = {s: {k: r(np.load(f"{ROOT}/{d}/oof.npy")) for k, d in m.items()} for s, m in SRC.items()}
T = {s: {k: r(np.load(f"{ROOT}/{d}/test_pred.npy")) for k, d in m.items()} for s, m in SRC.items()}
score = lambda ks: np.mean([roc_auc_score(y, np.mean([O[s][k] for k in ks], axis=0)) for s in SRC])
res = {"single_mean_over_splits": {k: round(np.mean([roc_auc_score(y, O[s][k]) for s in SRC]), 5) for k in SRC[42]}}
base = ["LGB", "XGB", "EBM"]
res["base_blend"] = round(score(base), 5)
sel, cur = list(base), score(base)
while True:
    cands = [(score(sel + [k]), k) for k in SRC[42] if k not in sel]
    if not cands:
        break
    best, k = max(cands)
    if best - cur < 1e-4:
        break
    sel.append(k); cur = best
    print(f"+ {k:20s} -> {best:.5f}")
res["selected"], res["cv_auc"] = sel, round(cur, 5)
res["model"] = "Zoo blend (greedy, 2-split mean)"
test = np.mean([T[s][k] for s in SRC for k in sel], axis=0)
pd.DataFrame({"encounter_id": ids, "readmit_30d": test}).to_csv(f"{OUT}/submission.csv", index=False)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)
print(json.dumps(res, indent=2))
