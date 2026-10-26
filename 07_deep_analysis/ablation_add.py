"""Forward ablation: start from v1 (best so far) and add ONE new v2 feature group at a time.
v2 as a whole scored lower than v1, so this finds which additions help and which hurt.
Output: ablation_add_results.csv
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation import BASE, cv_auc  # noqa: E402  (ablation.py's experiments only run under __main__)
from cv import load

X1, y, _, _ = load("features.parquet")
X2, _, _, _ = load("features_v2.parquet")
X1.columns = [c.replace(".", "_") for c in X1.columns]
new = [c for c in X2.columns if c not in X1.columns]

groups = {
    "icd_82_flags": [c for c in new if c.startswith("icd_")],
    "primary_icd_cat": ["primary_icd"],
    "dx_secondary_n": ["dx_secondary_n"],
    "ordered_flags": [c for c in new if c.startswith("ordered_")],
    "lastlab_abnormal": [c for c in new if c.startswith("lastlab_")],
    "dc24_vitals+unstable": [c for c in new if c.startswith(("dc24_", "dc_unstable", "vit_shock"))],
    "med_changes": ["med_new_in_hosp", "med_stopped", "med_new_at_dc", "polypharmacy_dc"],
    "care_path": ["last_unit", "icu_entries", "los_vs_service", "discharge_hour", "discharge_friday"],
    "prior_extra": ["prior_ED_6m", "prior_IP_12m", "prior_other_hosp", "prior_acute_total"],
    "LACE+HOSPITAL": ["LACE", "HOSPITAL"],
}
rows = []
def log(name, auc):
    rows.append((name, auc))
    print(f"{name:45s} {auc}", flush=True)
    pd.DataFrame(rows, columns=["experiment", "cv_auc"]).to_csv("ablation_add_results.csv", index=False)

log("v1 baseline", cv_auc(X1, y))
for g, cols in groups.items():
    log(f"v1 + {g} ({len(cols)})", cv_auc(X1.join(X2[cols]), y))
# target encoding on top of v1 (needs the raw id columns)
ids = X2[["attending_id_cat", "zip3_cat", "primary_icd"]]
import ablation
ablation.TE_COLS = ["attending_id_cat", "zip3_cat", "primary_icd", "hospital_id"]
ablation.RAW_ID = ["attending_id_cat", "zip3_cat", "primary_icd"]
log("v1 + target encoding", cv_auc(X1.join(ids), y, te=True))
log("v1 params: 7 leaves lr .02", cv_auc(X1, y, dict(BASE, num_leaves=7, learning_rate=0.02)))
log("v1 params: 15 leaves lr .02 ff .3", cv_auc(X1, y, dict(BASE, num_leaves=15, learning_rate=0.02, feature_fraction=0.3)))
