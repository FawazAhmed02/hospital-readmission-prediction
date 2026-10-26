"""Shared 5-fold stratified CV runner. Every approach calls run_cv(fit_predict, out_dir)."""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(features="features.parquet"):
    """Returns (Xtr, y, Xte, test_ids). The feature table has one row per encounter (train + test), indexed by
    encounter_id, so rows are selected by id to keep train/test alignment explicit."""
    X = pd.read_parquet(os.path.join(ROOT, "common", features))
    train = pd.read_csv(os.path.join(ROOT, "data", "train.csv"))
    test = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
    Xtr = X.loc[train.encounter_id]
    Xte = X.loc[test.encounter_id]
    return Xtr, train.readmit_30d.values, Xte, test.encounter_id.values


def run_cv(fit_predict, out_dir, name, n_splits=5, seed=42, features="features.parquet"):
    """fit_predict(X_tr, y_tr, X_va, y_va, X_te) -> (pred_va, pred_te)
    Saves out-of-fold predictions (oof.npy) for blending/stacking, the fold-averaged test prediction
    (test_pred.npy), a Kaggle-format submission.csv and results.json. The default seed=42 gives every model
    IDENTICAL folds, which is what makes OOF predictions from different models safe to blend.
    """
    t0 = time.time()
    Xtr, y, Xte, test_ids = load(features)
    oof = np.zeros(len(y))  # every training row is predicted exactly once by a model that never saw it
    test_pred = np.zeros(len(Xte))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_scores = []
    for k, (tr, va) in enumerate(skf.split(Xtr, y)):
        p_va, p_te = fit_predict(Xtr.iloc[tr], y[tr], Xtr.iloc[va], y[va], Xte)
        oof[va] = p_va
        test_pred += p_te / n_splits  # test prediction = average of the fold models
        fold_scores.append(roc_auc_score(y[va], p_va))
        print(f"[{name}] fold {k}: AUC {fold_scores[-1]:.5f}", flush=True)
    auc = roc_auc_score(y, oof)  # headline CV metric: AUC over the pooled OOF predictions (competition metric is ROC-AUC)
    res = {"model": name, "cv_auc": round(auc, 5), "fold_auc_mean": round(float(np.mean(fold_scores)), 5),
           "fold_auc_std": round(float(np.std(fold_scores)), 5), "minutes": round((time.time() - t0) / 60, 2), "features": features, "n_features": Xtr.shape[1]}
    print(res)
    pd.DataFrame({"encounter_id": test_ids, "readmit_30d": test_pred}).to_csv(
        os.path.join(out_dir, "submission.csv"), index=False)
    np.save(os.path.join(out_dir, "oof.npy"), oof)
    np.save(os.path.join(out_dir, "test_pred.npy"), test_pred)
    json.dump(res, open(os.path.join(out_dir, "results.json"), "w"), indent=2)
    return res
