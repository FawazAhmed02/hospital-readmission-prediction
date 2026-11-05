"""Generic blend / stack builder for the automatic upload queue (39_auto).
Blend: weighted rank average of members, per fold split; CV = mean over splits of each split's blend OOF AUC;
test prediction = mean over splits.  Stack (--meta lr): Logistic-Regression meta-learner on member logits,
scored with a nested 5-fold CV over the OOF rows of each split (never sees the rows it is scored on).
Usage: blend_generic.py --name NAME --members LGB,XGB,EBM --splits 42,7,2026 [--weights 1,1,2] [--meta lr]
"""
import argparse
import json
import os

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
rc = lambda m, s: f"28_repeated_cv/{m}_seed{s}"
M = {
    "LGB": {42: "23_lightgbm_variants/tenfold", **{s: rc("lgb", s) for s in (7, 2026, 11, 99)}},
    "XGB": {42: "24_tenfold/xgb", **{s: rc("xgb", s) for s in (7, 2026, 11, 99)}},
    "EBM": {42: "24_tenfold/ebm", **{s: rc("ebm", s) for s in (7, 2026, 11, 99)}},
    "L3": {s: f"30_gbdt_zoo/lgb_l3_ff20_s{s}" for s in (42, 7)},
    "ET": {s: f"30_gbdt_zoo/lgb_l4_extratrees_s{s}" for s in (42, 7)},
    "CAT": {s: f"32_boost_stack/cat_s{s}" for s in (42, 7, 2026, 11, 99)},
    "HGB": {s: f"32_boost_stack/hgb_s{s}" for s in (42, 7, 2026, 11, 99)},
    "ADA": {42: "19_adaboost/n300_lr0.5", **{s: f"32_boost_stack/ada_s{s}" for s in (7, 2026, 11, 99)}},
    "DART": {42: "23_lightgbm_variants/dart"},
}
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--members", required=True)
ap.add_argument("--splits", required=True)
ap.add_argument("--weights", default=None)
ap.add_argument("--meta", default=None)
a = ap.parse_args()
members = a.members.split(",")
splits = [int(s) for s in a.splits.split(",")]
w = [float(x) for x in a.weights.split(",")] if a.weights else [1.0] * len(members)
y = pd.read_csv(f"{ROOT}/data/train.csv").readmit_30d.values
ids = pd.read_csv(f"{ROOT}/data/test.csv").encounter_id.values
r = lambda v: rankdata(v) / len(v)
lg = lambda p: logit(np.clip(p, 1e-5, 1 - 1e-5))
per, tests = {}, []
for s in splits:
    dirs = [M[m][s] for m in members]
    O = [np.load(f"{ROOT}/{d}/oof.npy") for d in dirs]
    T = [np.load(f"{ROOT}/{d}/test_pred.npy") for d in dirs]
    if a.meta == "lr":
        F, Ft = np.column_stack([lg(o) for o in O]), np.column_stack([lg(t) for t in T])
        make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        nested = np.zeros(len(y))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=123).split(F, y):
            nested[va] = make().fit(F[tr], y[tr]).predict_proba(F[va])[:, 1]
        per[s] = roc_auc_score(y, nested)
        tests.append(r(make().fit(F, y).predict_proba(Ft)[:, 1]))
    else:
        per[s] = roc_auc_score(y, np.average([r(o) for o in O], axis=0, weights=w))
        tests.append(np.average([r(t) for t in T], axis=0, weights=w))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "builds", a.name)
os.makedirs(out, exist_ok=True)
res = {"name": a.name, "members": members, "weights": w, "splits": splits, "meta": a.meta,
       "per_split": {s: round(v, 5) for s, v in per.items()}, "cv_auc": round(float(np.mean(list(per.values()))), 5)}
pd.DataFrame({"encounter_id": ids, "readmit_30d": np.mean(tests, axis=0)}).to_csv(f"{out}/submission.csv", index=False)
json.dump(res, open(f"{out}/results.json", "w"), indent=2)
print(json.dumps(res))
