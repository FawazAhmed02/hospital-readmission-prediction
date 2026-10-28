"""Approach 33: CatBoost, fully tuned.
CatBoost's distinctive strength is high-cardinality categorical features: it encodes them with ORDERED target
statistics (each row's encoding uses only rows "before" it in a random permutation), which avoids the target
leakage/overfitting that hurt our manual target encoding. So besides depth/regularisation, configs D-F also give
CatBoost the raw id columns it was designed for: attending physician (1,000 levels), ZIP3 (150), principal ICD code.
All on the rules-compliant features; up to 10,000 iterations with early stopping (patience 400), all CPU cores.
Usage: train.py <config A-F> <fold_seed>
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from catboost import CatBoostClassifier
from cv import run_cv, load
from prep import to_str

CFG = {
    "A": dict(depth=4, learning_rate=0.03, l2_leaf_reg=10, ids=False),
    "B": dict(depth=6, learning_rate=0.03, l2_leaf_reg=10, ids=False),
    "C": dict(depth=8, learning_rate=0.03, l2_leaf_reg=30, ids=False),
    "D": dict(depth=4, learning_rate=0.03, l2_leaf_reg=10, ids=True),
    "E": dict(depth=6, learning_rate=0.03, l2_leaf_reg=10, ids=True),
    "F": dict(depth=4, learning_rate=0.015, l2_leaf_reg=10, ids=True),
}
name, fold_seed = sys.argv[1], int(sys.argv[2])
cfg = dict(CFG[name])
use_ids = cfg.pop("ids")

# raw id columns (as strings) for CatBoost's native categorical handling
enc = pd.read_csv(f"{ROOT}/data/index_encounters.csv").set_index("encounter_id")
pat = pd.read_csv(f"{ROOT}/data/patients.csv").set_index("patient_id")
dx = pd.read_csv(f"{ROOT}/data/diagnoses.csv")
dx = dx[dx.is_primary == 1].drop_duplicates("encounter_id").set_index("encounter_id")
code = dx.icd10_code.astype(str).str.strip().str.upper().str.replace(".", "", regex=False)
IDS = pd.DataFrame({"attending_id_raw": enc.attending_id,
                    "zip3_raw": enc.patient_id.map(pat.zip3).fillna(-1).astype(int).astype(str),
                    "primary_icd_raw": code.reindex(enc.index).fillna("NA")})


def fit_predict(Xa, ya, Xb, yb, Xt):
    if use_ids:
        Xa, Xb, Xt = (X.join(IDS) for X in (Xa, Xb, Xt))
    cats = [c for c in Xa.columns if str(Xa[c].dtype) in ("category", "object", "str", "string")]
    m = CatBoostClassifier(iterations=10000, rsm=0.3, eval_metric="AUC", od_type="Iter", od_wait=400,
                           random_seed=42, verbose=0, thread_count=10, **cfg)
    m.fit(to_str(Xa, cats), ya, cat_features=cats, eval_set=(to_str(Xb, cats), yb), use_best_model=True)
    return m.predict_proba(to_str(Xb, cats))[:, 1], m.predict_proba(to_str(Xt, cats))[:, 1]


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}_s{fold_seed}")
    os.makedirs(out, exist_ok=True)
    desc = f"CatBoost-{name}(depth={cfg['depth']}, lr={cfg['learning_rate']}, l2={cfg['l2_leaf_reg']}, ids={use_ids})"
    run_cv(fit_predict, out, f"{desc}[foldseed {fold_seed}]", seed=fold_seed)
