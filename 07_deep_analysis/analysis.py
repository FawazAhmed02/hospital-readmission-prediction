"""Deep analysis (Day 2): join coverage, train/test shift, missingness signal, group effects, cleaning checks.
Run: ../.venv/bin/python analysis.py > analysis_output.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import load

D = "../data/"
sec = lambda t: print("\n" + "=" * 15, t, "=" * 15, flush=True)

train = pd.read_csv(D + "train.csv")
test = pd.read_csv(D + "test.csv")
enc = pd.read_csv(D + "index_encounters.csv")
ids = set(enc.encounter_id)

sec("1. JOIN COVERAGE (do child-table ids match index ids?)")
for t in ["diagnoses", "procedures", "lab_results", "vitals", "medications", "unit_transfers", "discharge_planning"]:
    e = pd.read_csv(D + t + ".csv", usecols=["encounter_id"]).encounter_id.astype(str)
    raw = e.isin(ids).mean()
    norm = e.str.strip().str.upper().isin(ids).mean()
    cov = len(set(e) & ids) / len(ids)
    print(f"{t:20s} rows matched raw={raw:.4f} normalised={norm:.4f} | share of stays covered={cov:.3f}")
    if raw < 1:
        print("   unmatched examples:", e[~e.isin(ids)].unique()[:5])

sec("2. DUPLICATE ROWS")
for t in ["diagnoses", "lab_results", "vitals", "medications", "unit_transfers", "prior_utilization"]:
    df = pd.read_csv(D + t + ".csv")
    print(f"{t:20s} exact duplicate rows: {df.duplicated().mean():.4f}")

sec("3. TRAIN vs TEST SHIFT")
enc["admit"] = pd.to_datetime(enc.admit_dt, format="mixed", errors="coerce")
enc["set"] = np.where(enc.encounter_id.isin(train.encounter_id), "train", "test")
print(pd.crosstab(enc.admit.dt.year, enc.set, normalize="columns").round(3))
print(pd.crosstab(enc.hospital_id, enc.set, normalize="columns").round(3).head(8))

Xtr, y, Xte, _ = load()
sec("4. ADVERSARIAL VALIDATION (can a model tell train from test?)")
import lightgbm as lgb
from sklearn.model_selection import cross_val_predict
# If a classifier can tell train rows from test rows (AUC >> 0.5) the two sets differ and CV may not transfer to the leaderboard
A = pd.concat([Xtr, Xte])
a = np.r_[np.zeros(len(Xtr)), np.ones(len(Xte))]
p = cross_val_predict(lgb.LGBMClassifier(n_estimators=200, verbose=-1), A, a, cv=3, method="predict_proba")[:, 1]
print("adversarial AUC (0.5 = no shift):", round(roc_auc_score(a, p), 4))

sec("5. TARGET RATE OVER TIME (train)")
yr = Xtr.admit_year
print(pd.DataFrame({"n": yr.value_counts().sort_index(), "rate": pd.Series(y, Xtr.index).groupby(yr).mean().round(4)}))

sec("6. MISSINGNESS AS SIGNAL (single-feature AUC of is-missing flag)")
ys = pd.Series(y, Xtr.index)
rows = []
for c in Xtr.columns:
    # a flag for "value is missing" can itself predict readmission (e.g. no discharge plan documented)
    m = Xtr[c].isna() if str(Xtr[c].dtype) != "category" else (Xtr[c] == "NA")
    if 0.01 < m.mean() < 0.99:
        rows.append((c, round(m.mean(), 3), round(ys[m].mean(), 4), round(ys[~m].mean(), 4)))
mis = pd.DataFrame(rows, columns=["col", "miss_rate", "y_if_missing", "y_if_present"])
mis["lift"] = (mis.y_if_missing - mis.y_if_present).abs()
print(mis.sort_values("lift", ascending=False).head(20).to_string(index=False))

sec("7. GROUP EFFECTS: is there real signal in high-cardinality ids?")
full = enc.merge(train, on="encounter_id")
pat = pd.read_csv(D + "patients.csv")
full = full.merge(pat[["patient_id", "zip3"]], on="patient_id", how="left")
for g in ["attending_id", "hospital_id", "zip3"]:
    s = full.groupby(g).readmit_30d.agg(["mean", "size"])
    # compare spread of group means vs the spread expected from pure binomial noise
    big = s[s["size"] >= 30]
    exp_sd = np.sqrt(0.1 * 0.9 / big["size"]).mean()
    print(f"{g:14s} groups={len(s)} (>=30 rows: {len(big)}) median size={s['size'].median():.0f} "
          f"sd of group rate={big['mean'].std():.4f} vs noise sd≈{exp_sd:.4f}")

sec("8. CLEANING CHECKS (after features.py)")
for c in ["lab_Albumin_mean", "lab_Creatinine_mean", "lab_Glucose_mean", "lab_Hemoglobin_mean", "lab_Sodium_mean",
          "vit_TEMP_mean", "vit_SPO2_min", "los_days", "age"]:
    print(f"{c:22s}", Xtr[c].describe(percentiles=[.01, .5, .99]).round(2).to_dict())
dx = pd.read_csv(D + "diagnoses.csv")
lk = pd.read_csv(D + "icd10_lookup.csv")
code = dx.icd10_code.astype(str).str.strip().str.upper().str.replace(".", "", regex=False)
fixed = np.where(code.str.len() > 3, code.str[:3] + "." + code.str[3:], code)
print("ICD match after fix:", pd.Series(fixed).isin(lk.icd10_code).mean().round(4))
print("unmatched after fix (top):", pd.Series(fixed)[~pd.Series(fixed).isin(lk.icd10_code)].value_counts().head(10).to_dict())
print("distinct ICD codes:", pd.Series(fixed).nunique())

sec("9. SINGLE-FEATURE AUC (top 30 numeric)")
res = []
for c in Xtr.columns:
    if str(Xtr[c].dtype) == "category":
        continue
    v = Xtr[c]
    if v.notna().sum() < 1000 or v.nunique() < 2:
        continue
    auc = roc_auc_score(y, v.fillna(v.median()))
    res.append((c, round(max(auc, 1 - auc), 4), "+" if auc > 0.5 else "-"))
print(pd.DataFrame(res, columns=["feature", "auc", "dir"]).sort_values("auc", ascending=False).head(30).to_string(index=False))

sec("10. CATEGORICAL TARGET RATES")
for c in ["discharge_disposition", "admission_source", "service_line", "insurance_type", "primary_chapter"]:
    t = ys.groupby(Xtr[c], observed=True).agg(["mean", "size"]).round(4).sort_values("mean")
    print(f"\n-- {c}\n", t.to_string())
