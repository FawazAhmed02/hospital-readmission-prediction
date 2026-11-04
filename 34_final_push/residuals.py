"""Residual analysis: where is the current best model (#29 blend) systematically wrong?
For each piece of raw information we currently DISCARD (specific drug names, procedure codes, individual
diagnosis codes with present-on-admission status and position, diagnosis count by POA type, prior-visit
recency details), measure whether stays that have it are readmitted more/less than the model predicts.
residual = y - calibrated OOF probability. A group with |mean residual| far above its standard error
contains signal the model is missing.
Output: residuals_output.txt (printed)
"""
import os

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/data/"
tr = pd.read_csv(D + "train.csv")
y = tr.readmit_30d.values
oof = np.mean([pd.Series(np.load(f"{ROOT}/{d}/oof.npy")).rank(pct=True).values for d in
               ["23_lightgbm_variants/tenfold", "24_tenfold/xgb", "24_tenfold/ebm"]], axis=0)
p = IsotonicRegression(out_of_bounds="clip").fit(oof, y).predict(oof)  # calibrated probability
R = pd.Series(y - p, index=tr.encounter_id)
print(f"overall residual mean {R.mean():.5f}, n={len(R)}")


def report(name, keys, min_n=150, top=12):
    """keys: DataFrame [encounter_id, key] (one row per encounter-key pair)"""
    k = keys.drop_duplicates()
    k = k[k.encounter_id.isin(R.index)]
    k["r"] = k.encounter_id.map(R)
    g = k.groupby("key").r.agg(["mean", "count", "std"])
    g = g[g["count"] >= min_n]
    g["z"] = g["mean"] / (g["std"] / np.sqrt(g["count"]))
    g = g.reindex(g.z.abs().sort_values(ascending=False).index)
    print(f"\n=== {name}: {len(g)} groups with n>={min_n}; groups with |z|>3: {(g.z.abs() > 3).sum()} ===")
    print(g.head(top).round(4).to_string())


md = pd.read_csv(D + "medications.csv")
report("drug_name (we only use class)", md[["encounter_id"]].assign(key=md.drug_name.str.strip().str.lower()))
report("drug_name continued at discharge", md[md.continued_at_discharge == 1][["encounter_id"]].assign(
    key=md.drug_name.str.strip().str.lower()))
report("drug_name raw spelling (incl. case variants)", md[["encounter_id"]].assign(key=md.drug_name))
pr = pd.read_csv(D + "procedures.csv")
report("procedure code (we only count)", pr[["encounter_id"]].assign(key=pr.code.astype(str)), min_n=100)
report("procedure code_type", pr[["encounter_id"]].assign(key=pr.code_type))
dx = pd.read_csv(D + "diagnoses.csv")
code = dx.icd10_code.astype(str).str.strip().str.upper().str.replace(".", "", regex=False)
report("ICD code (any position)", dx[["encounter_id"]].assign(key=code))
report("ICD code x present_on_admission", dx[["encounter_id"]].assign(key=code + "|" + dx.present_on_admission.astype(str)))
report("present_on_admission value (any dx)", dx[["encounter_id"]].assign(key=dx.present_on_admission.astype(str)))
report("principal ICD code", dx[dx.is_primary == 1][["encounter_id"]].assign(key=code))
report("ICD in secondary position 2", dx[dx.seq == 2][["encounter_id"]].assign(key=code))
lab = pd.read_csv(D + "lab_results.csv", usecols=["encounter_id", "lab_name", "unit", "abnormal_flag"])
report("lab x unit (source system)", lab[["encounter_id"]].assign(key=lab.lab_name + "|" + lab.unit.astype(str)))
enc = pd.read_csv(D + "index_encounters.csv")
report("attending_specialty x service_line", enc[["encounter_id"]].assign(
    key=enc.attending_specialty.astype(str) + "|" + enc.service_line.astype(str)), min_n=300)
report("hospital x service_line", enc[["encounter_id"]].assign(key=enc.hospital_id + "|" + enc.service_line), min_n=300)
report("discharge_disposition x insurance", enc.merge(pd.read_csv(D + "patients.csv"), on="patient_id")[["encounter_id"]].assign(
    key=enc.discharge_disposition.astype(str).values), min_n=100)
ut = pd.read_csv(D + "unit_transfers.csv")
ut["in_dt"] = pd.to_datetime(ut.in_dt, format="mixed")
path = ut.sort_values(["encounter_id", "in_dt"]).groupby("encounter_id").unit.agg(lambda s: ">".join(s))
report("unit path (sequence)", path.rename("key").reset_index(), min_n=100)
pu = pd.read_csv(D + "prior_utilization.csv")
pu = pu.merge(enc[["encounter_id", "patient_id", "admit_dt"]], on="patient_id")
pu["days"] = (pd.to_datetime(pu.admit_dt, format="mixed") - pd.to_datetime(pu.visit_dt, format="mixed")).dt.days
print("\nprior visits with visit_dt AFTER index admission:", int((pu.days < 0).sum()), "rows")
pu["bucket"] = pd.cut(pu.days, [-10000, -1, 7, 14, 30, 60, 90, 180, 365, 100000]).astype(str)
report("prior visit type x recency bucket", pu[["encounter_id"]].assign(key=pu.visit_type + "|" + pu.bucket), min_n=200, top=15)
