"""Exploratory data analysis: inspect messy columns, units, value ranges and missingness.
Run: ../.venv/bin/python eda.py > eda_output.txt
"""
import pandas as pd

D = "../data/"
pd.set_option("display.width", 200)

def section(t):
    print("\n" + "=" * 20, t, "=" * 20)

train = pd.read_csv(D + "train.csv")
section("TARGET")
print(train.readmit_30d.value_counts(normalize=True))

for name in ["index_encounters", "patients", "hospitals", "discharge_planning", "procedures"]:
    df = pd.read_csv(D + name + ".csv")
    section(name + f" shape={df.shape}")
    print("missing %:\n", (df.isna().mean() * 100).round(1))
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() < 60:
            print(f"\n-- {c}:", df[c].value_counts(dropna=False).to_dict())
        elif pd.api.types.is_numeric_dtype(df[c]):
            print(f"\n-- {c}: ", df[c].describe().round(2).to_dict())

section("DIAGNOSES")
dx = pd.read_csv(D + "diagnoses.csv")
print(dx.present_on_admission.value_counts(dropna=False))
lk = pd.read_csv(D + "icd10_lookup.csv")
print("codes not in lookup (raw):", (~dx.icd10_code.isin(lk.icd10_code)).mean())
print(dx.icd10_code[~dx.icd10_code.isin(lk.icd10_code)].value_counts().head(20))

section("LABS: units per lab")
lab = pd.read_csv(D + "lab_results.csv")
print(lab.groupby(["lab_name", "unit"], dropna=False).value.describe().round(2))
print(lab.abnormal_flag.value_counts(dropna=False))

section("VITALS: value ranges per type")
v = pd.read_csv(D + "vitals.csv")
print(v.groupby("vital_type").value.describe(percentiles=[.01, .5, .99]).round(1))

section("MEDICATIONS")
m = pd.read_csv(D + "medications.csv")
print(m.drug_class.value_counts(dropna=False))
print(m.route.value_counts(dropna=False))
print(m.continued_at_discharge.value_counts(dropna=False))

section("UNIT TRANSFERS / PRIOR UTILIZATION")
print(pd.read_csv(D + "unit_transfers.csv").unit.value_counts(dropna=False))
print(pd.read_csv(D + "prior_utilization.csv").visit_type.value_counts(dropna=False))
