"""Fold-safe smoothed target encoding.

Called INSIDE each CV fold, using only that fold's training rows:
  - training rows get out-of-fold encodings (inner 5-fold), so a row never sees its own label
  - validation/test rows get encodings fit on the full fold-training data
Smoothing: enc = (sum_y + m * prior) / (count + m) shrinks small groups (e.g. a doctor with 20 patients)
toward the global rate. This matters because 07_deep_analysis showed attending_id has only weak signal.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def _fit(keys, y, m, prior):
    s = pd.DataFrame({"k": keys.astype(str).values, "y": y}).groupby("k").y.agg(["sum", "count"])
    return (s["sum"] + m * prior) / (s["count"] + m)


def target_encode(Xtr, ytr, others, cols, m=50, seed=0):
    """Returns (Xtr_new, [other_new...]) with added te_<col> columns."""
    prior = ytr.mean()
    Xtr = Xtr.copy()
    others = [o.copy() for o in others]
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for c in cols:
        te = np.zeros(len(Xtr))
        for a, b in skf.split(Xtr, ytr):
            mp = _fit(Xtr[c].iloc[a], ytr[a], m, prior)
            te[b] = Xtr[c].iloc[b].astype(str).map(mp).fillna(prior).values
        Xtr[f"te_{c}"] = te
        mp = _fit(Xtr[c], ytr, m, prior)
        for o in others:
            o[f"te_{c}"] = o[c].astype(str).map(mp).fillna(prior).values
    return Xtr, others
