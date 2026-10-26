"""Ablation study: measure (not guess) what each feature group / setting contributes.
Fast LightGBM, same 5 stratified folds for every experiment. Output: ablation_results.csv
Run: ../.venv/bin/python ablation.py
"""
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import load
from target_encoding import target_encode

BASE = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=100, feature_fraction=0.5,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, cat_smooth=50, min_data_per_group=200,
            verbose=-1, seed=42, num_threads=8)
TE_COLS = ["attending_id_cat", "zip3_cat", "primary_icd", "hospital_id"]
RAW_ID = ["attending_id_cat", "zip3_cat"]  # too high-cardinality to feed as raw categoricals


def cv_auc(Xtr, y, params=BASE, te=False):
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(Xtr, y):
        A, B = Xtr.iloc[tr], Xtr.iloc[va]
        if te:
            A, (B,) = target_encode(A, y[tr], [B], TE_COLS)
        A, B = A.drop(columns=[c for c in RAW_ID if c in A]), B.drop(columns=[c for c in RAW_ID if c in B])
        m = lgb.train(params, lgb.Dataset(A, y[tr]), 3000, valid_sets=[lgb.Dataset(B, y[va])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(B, num_iteration=m.best_iteration)
    return round(roc_auc_score(y, oof), 5)


if __name__ == "__main__":
    rows = []
    def log(name, auc):
        rows.append((name, auc))
        print(f"{name:45s} {auc}", flush=True)
        pd.DataFrame(rows, columns=["experiment", "cv_auc"]).to_csv("ablation_results.csv", index=False)


    X1, y, _, _ = load("features.parquet")
    log("v1 features (290)", cv_auc(X1, y))
    X2, y, _, _ = load("features_v2.parquet")
    log("v2 features (389)", cv_auc(X2, y))
    ref = cv_auc(X2, y, te=True)
    log("v2 + target encoding  [REFERENCE]", ref)

    groups = {
        "labs": [c for c in X2 if c.startswith(("lab_", "lastlab_", "ordered_"))],
        "vitals": [c for c in X2 if c.startswith(("vit_", "dc24_", "dc_unstable"))],
        "medications": [c for c in X2 if c.startswith(("med", "polypharmacy"))],
        "diagnoses": [c for c in X2 if c.startswith(("dx", "icd_", "primary_"))],
        "prior_utilization": [c for c in X2 if c.startswith("prior_")],
        "discharge_planning": [c for c in X2 if c.startswith("dp_")],
        "unit_transfers": [c for c in X2 if c.startswith(("unit_", "icu_", "last_unit"))],
        "procedures": [c for c in X2 if c.startswith("proc_")],
        "hospital_table": ["bed_size", "teaching_flag", "urban_rural", "ownership"],
        "scores_LACE_HOSPITAL": ["LACE", "HOSPITAL"],
    }
    for g, cols in groups.items():
        cols = [c for c in cols if c not in TE_COLS]
        log(f"drop {g} ({len(cols)} cols)", cv_auc(X2.drop(columns=cols), y, te=True))

    log("params: shallow (7 leaves, lr .02)", cv_auc(X2, y, dict(BASE, num_leaves=7, learning_rate=0.02), te=True))
    log("params: 15 leaves, lr .02, ff .3", cv_auc(X2, y, dict(BASE, num_leaves=15, learning_rate=0.02, feature_fraction=0.3), te=True))
    log("params: 63 leaves, lr .02", cv_auc(X2, y, dict(BASE, num_leaves=63, learning_rate=0.02, min_child_samples=200), te=True))
