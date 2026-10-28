"""Generates final_columns.csv (required deliverable): every column of the final modelling table with its
source table(s) and how it was created. Built from the actual features.parquet so it cannot drift from the code.
Run: ../.venv/bin/python make_final_columns.py
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
X = pd.read_parquet(os.path.join(HERE, "features.parquet"))
train = pd.read_csv(os.path.join(HERE, "..", "data", "train.csv"))
Xtr = X.loc[train.encounter_id]

LAB_STAT = {"mean": "mean of all results in the stay", "min": "minimum result", "max": "maximum result",
            "last": "last result by collection time", "first": "first result by collection time",
            "n": "number of results (count)", "delta": "last minus first result (trend during the stay)"}
VIT_STAT = {"mean": "mean", "min": "minimum", "max": "maximum", "std": "standard deviation",
            "last": "last charted value", "n": "number of measurements"}
UNIT = {"Albumin": "g/dL", "Creatinine": "mg/dL", "Glucose": "mg/dL", "Hemoglobin": "g/dL", "Sodium": "mmol/L",
        "Potassium": "mmol/L", "Bun": "mg/dL", "Wbc": "10^3/uL", "Hba1C": "%", "Lactate": "mmol/L", "Inr": "ratio",
        "Bnp": "pg/mL", "Troponin_I": "ng/mL"}
BASE = {
    "hospital_id": ("index_encounters", "raw id, categorical"),
    "admission_type": ("index_encounters", "raw; 'Not Available' -> missing; categorical"),
    "admission_source": ("index_encounters", "raw; 'Not Available' -> missing; categorical"),
    "service_line": ("index_encounters", "raw, categorical"),
    "discharge_disposition": ("index_encounters", "raw; 'Not Mapped' -> missing; categorical"),
    "attending_specialty": ("index_encounters", "raw; missing kept as own category 'NA'"),
    "admit_weight_kg": ("index_encounters", "raw (87% missing; kept, plus has_weight flag)"),
    "los_days": ("index_encounters", "discharge_dt - admit_dt in days; negative -> missing"),
    "admit_year": ("index_encounters", "year of admit_dt"),
    "admit_month": ("index_encounters", "month of admit_dt"),
    "admit_dow": ("index_encounters", "day of week of admit_dt (0=Mon)"),
    "admit_hour": ("index_encounters", "hour of admit_dt"),
    "discharge_dow": ("index_encounters", "day of week of discharge_dt"),
    "discharge_weekend": ("index_encounters", "1 if discharged Sat/Sun"),
    "attending_freq": ("index_encounters", "number of TRAINING stays of the attending physician (fit on train only)"),
    "hospital_freq": ("index_encounters", "number of TRAINING stays at the hospital (fit on train only)"),
    "sex": ("patients", "raw; 'U' -> missing; categorical"),
    "race_ethnicity": ("patients", "raw; '?' and 'Unknown' -> missing; categorical"),
    "language": ("patients", "raw, categorical"),
    "marital_status": ("patients", "raw, categorical"),
    "insurance_type": ("patients", "raw, case-normalised (MEDICARE -> Medicare); categorical"),
    "zip3": ("patients", "raw first 3 ZIP digits (numeric)"),
    "deprivation_index": ("patients", "raw area deprivation score 0-100"),
    "zip3_freq": ("patients", "number of TRAINING patients in the same ZIP3 (fit on train only)"),
    "age": ("patients + index_encounters", "admit year - birth_year; outside 18-110 -> missing"),
    "bed_size": ("hospitals", "raw"), "teaching_flag": ("hospitals", "raw"),
    "urban_rural": ("hospitals", "raw, categorical"), "ownership": ("hospitals", "raw, categorical"),
    "dx_n": ("diagnoses", "count of diagnosis rows in the stay"),
    "dx_unique": ("diagnoses", "count of distinct ICD-10 codes"),
    "dx_chronic_n": ("diagnoses + icd10_lookup", "count of diagnoses with chronic_flag=1"),
    "dx_poa_n": ("diagnoses", "count of diagnoses NOT present on admission (POA='N')"),
    "dx_unmapped": ("diagnoses + icd10_lookup", "count of codes not found in lookup after dot-restoration"),
    "primary_chapter": ("diagnoses + icd10_lookup", "ICD chapter of the principal (is_primary=1) diagnosis"),
    "primary_cat3": ("diagnoses", "first 3 characters of the principal diagnosis code"),
    "proc_n": ("procedures", "count of procedures (0 if none)"),
    "proc_unique": ("procedures", "count of distinct procedure codes"),
    "lab_n_total": ("lab_results", "total number of lab results"),
    "lab_abn_H": ("lab_results", "count of results flagged H (high)"),
    "lab_abn_L": ("lab_results", "count of results flagged L (low)"),
    "med_n": ("medications", "count of medication orders"),
    "med_unique": ("medications", "count of distinct drug names"),
    "med_classes": ("medications", "count of distinct drug classes"),
    "med_cont_n": ("medications", "count continued at discharge"),
    "med_cont_missing": ("medications", "count with continued_at_discharge missing"),
    "med_discharge_n": ("medications", "count of medications continued at discharge"),
    "med_high_risk_discharge": ("medications", "count of anticoagulant/insulin/opioid/loop diuretic/benzodiazepine continued at discharge"),
    "unit_n_transfers": ("unit_transfers", "number of unit stays"),
    "unit_icu_flag": ("unit_transfers", "1 if any ICU time"),
    "dp_has_plan": ("discharge_planning", "1 if the stay has a discharge-planning row"),
    "has_weight": ("index_encounters", "1 if admit_weight_kg recorded"),
    "has_attending_specialty": ("index_encounters", "1 if attending_specialty recorded"),
    "dp_followup_scheduled_days": ("discharge_planning", "raw days to follow-up appointment"),
    "dp_home_health_referral": ("discharge_planning", "Y/N -> 1/0"),
    "dp_med_reconciliation_done": ("discharge_planning", "raw 1/0"),
    "dp_education_done": ("discharge_planning", "Yes/No -> 1/0"),
    "dp_followup_missing": ("discharge_planning", "1 if no follow-up days recorded"),
}


def describe(c):
    if c in BASE:
        return BASE[c]
    p = c.split("_")
    if c.startswith("lab_"):
        stat, lab = p[-1], "_".join(p[1:-1])
        return ("lab_results", f"{lab} ({UNIT.get(lab, '')}, units harmonised, implausible values fixed/removed): {LAB_STAT[stat]}")
    if c.startswith("vit_"):
        return ("vitals", f"{p[1]} (TEMP converted F->C; SpO2<50 and HR>250 removed): {VIT_STAT[p[2]]}")
    if c.startswith("dxch_"):
        return ("diagnoses + icd10_lookup", f"count of diagnoses in ICD chapter '{c[5:]}'")
    if c.startswith("dx3_"):
        return ("diagnoses", f"1 if any diagnosis starts with {c[4:]} (one of the 40 most common 3-char groups in TRAIN)")
    if c.startswith("medc_"):
        return ("medications", f"count of {c[5:]} orders")
    if c.startswith("medr_"):
        return ("medications", f"count of orders with route {c[5:]}")
    if c.startswith("unit_hrs_"):
        return ("unit_transfers", f"total hours in {c[9:]} (out_dt - in_dt)")
    if c.startswith("prior_days_since_last_"):
        return ("prior_utilization", f"days from the most recent prior {c.split('_')[-1]} visit to index admission")
    if c == "prior_same_hosp":
        return ("prior_utilization", "number of prior visits at the same hospital as the index stay")
    if c.startswith("prior_"):
        w, t = p[1], p[2]
        win = "all history" if w == "alld" else f"last {w[:-1]} days"
        return ("prior_utilization", f"count of prior {t} visits in {win} before admission")
    raise KeyError(c)


rows = []
for c in X.columns:
    src, how = describe(c)
    s = Xtr[c]
    rows.append({"column": c, "source_table": src, "how_created": how,
                 "dtype": "categorical" if str(s.dtype) == "category" else "numeric",
                 "missing_pct_train": round(100 * (s.isna().mean() if str(s.dtype) != "category" else (s.astype(str) == "NA").mean()), 1)})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "..", "final_columns.csv"), index=False)
print(f"final_columns.csv: {len(out)} columns; final table rows: train {len(Xtr)}, test {len(X) - len(Xtr)}")
print(out.source_table.value_counts().to_string())
