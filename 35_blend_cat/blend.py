"""Approach 35: #29 repeated-CV blend (LGB+XGB+EBM, 90 models) + fully tuned CatBoost-F (raw ids) at half weight.
CatBoost adds diversity from its native handling of attending/ZIP3/principal-ICD ids (corr with LGB 0.964).
On split 42: base 0.75306 vs +CatF(0.5) 0.75295, i.e. equal within noise; uploaded as a diverse candidate.
"""
import os
import numpy as np, pandas as pd
from scipy.stats import rankdata
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = lambda a: rankdata(a) / len(a)
base = pd.read_csv(f"{ROOT}/29_blend_repeated/submission.csv")
cat = np.load(f"{ROOT}/33_catboost_full/F_s42/test_pred.npy")
pred = (3 * r(base.readmit_30d.values) + 0.5 * r(cat)) / 3.5
pd.DataFrame({"encounter_id": base.encounter_id, "readmit_30d": pred}).to_csv(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "submission.csv"), index=False)
print("written")
