"""Shared data cleaning + feature engineering.
Builds one row per encounter (train + test) and saves common/features.parquet.
Run once: ../.venv/bin/python features.py
"""
import numpy as np
import pandas as pd

D = "../data/"
NA_STR = {"Not Available", "Not Mapped", "?", "Unknown", "U", ""}


def clean_cat(s):
    s = s.astype("string").str.strip()
    return s.where(~s.isin(NA_STR))


def to_dt(s):
    return pd.to_datetime(s, format="mixed", errors="coerce")


# ---------------- base: encounters + patients + hospitals ----------------
# Rule: any encoder is FIT ON TRAINING ROWS ONLY (frequency counts, top-k category lists), then applied to test.
TRAIN_IDS = set(pd.read_csv(D + "train.csv").encounter_id)
enc = pd.read_csv(D + "index_encounters.csv")
is_tr = enc.encounter_id.isin(TRAIN_IDS)
pat = pd.read_csv(D + "patients.csv")
hos = pd.read_csv(D + "hospitals.csv")

enc["admit_dt"] = to_dt(enc.admit_dt)
enc["discharge_dt"] = to_dt(enc.discharge_dt)
enc["los_days"] = (enc.discharge_dt - enc.admit_dt).dt.total_seconds() / 86400
enc.loc[enc.los_days < 0, "los_days"] = np.nan  # discharge before admit = data-entry error
enc["admit_year"] = enc.admit_dt.dt.year
enc["admit_month"] = enc.admit_dt.dt.month
enc["admit_dow"] = enc.admit_dt.dt.dayofweek
enc["admit_hour"] = enc.admit_dt.dt.hour
enc["discharge_dow"] = enc.discharge_dt.dt.dayofweek
enc["discharge_weekend"] = (enc.discharge_dow >= 5).astype(int)
for c in ["admission_type", "admission_source", "service_line", "discharge_disposition", "attending_specialty"]:
    enc[c] = clean_cat(enc[c])
# frequency encodings for high-cardinality ids; counts come from TRAIN rows only so no test information leaks in
enc["attending_freq"] = enc.attending_id.map(enc.attending_id[is_tr].value_counts()).fillna(0)
enc["hospital_freq"] = enc.hospital_id.map(enc.hospital_id[is_tr].value_counts()).fillna(0)

pat["sex"] = clean_cat(pat.sex)
pat["race_ethnicity"] = clean_cat(pat.race_ethnicity)
pat["insurance_type"] = clean_cat(pat.insurance_type.str.title())  # MEDICARE -> Medicare
for c in ["language", "marital_status"]:
    pat[c] = clean_cat(pat[c])
train_patients = set(enc.patient_id[is_tr])
pat["zip3_freq"] = pat.zip3.map(pat.zip3[pat.patient_id.isin(train_patients)].value_counts()).fillna(0)

df = enc.merge(pat, on="patient_id", how="left").merge(hos, on="hospital_id", how="left")
df["age"] = df.admit_year - df.birth_year
df.loc[(df.age < 18) | (df.age > 110), "age"] = np.nan  # implausible ages (outside 18-110) -> missing

# ---------------- diagnoses ----------------
# ICD-10 codes arrive in mixed formats ("e11.9", "E119"); normalise so they join to the lookup table.
# Features: counts, chronic/present-on-admission flags, chapter counts, and a multi-hot of the 40 most common 3-char categories.
dx = pd.read_csv(D + "diagnoses.csv")
lk = pd.read_csv(D + "icd10_lookup.csv")
code = dx.icd10_code.astype(str).str.strip().str.upper().str.replace(".", "", regex=False)
dx["icd"] = np.where(code.str.len() > 3, code.str[:3] + "." + code.str[3:], code)  # restore decimal
dx = dx.merge(lk, left_on="icd", right_on="icd10_code", how="left", suffixes=("", "_lk"))
dx["poa_n"] = (dx.present_on_admission == "N").astype(int)
dx["cat3"] = dx.icd.str[:3]
g = dx.groupby("encounter_id")
dxf = pd.DataFrame({
    "dx_n": g.size(),
    "dx_unique": g.icd.nunique(),
    "dx_chronic_n": g.chronic_flag.sum(),
    "dx_poa_n": g.poa_n.sum(),
    "dx_unmapped": g.chapter.apply(lambda s: s.isna().sum()),
})
dxf = dxf.join(pd.crosstab(dx.encounter_id, dx.chapter).add_prefix("dxch_"))
top_cat = dx.cat3[dx.encounter_id.isin(TRAIN_IDS)].value_counts().index[:40]  # chosen on train only
dxf = dxf.join(pd.crosstab(dx.encounter_id, dx.cat3.where(dx.cat3.isin(top_cat))).add_prefix("dx3_").clip(upper=1))
prim = dx[dx.is_primary == 1].drop_duplicates("encounter_id").set_index("encounter_id")
dxf["primary_chapter"] = prim.chapter
dxf["primary_cat3"] = prim.cat3

# ---------------- procedures ----------------
pr = pd.read_csv(D + "procedures.csv")
prf = pr.groupby("encounter_id").agg(proc_n=("code", "size"), proc_unique=("code", "nunique"))

# ---------------- labs (unit harmonisation) ----------------
# Labs are recorded in mixed units (e.g. creatinine mg/dL vs umol/L); convert everything to one canonical unit first.
# Values still outside a clinically plausible range are retried with common unit/decimal fixes, else set to missing.
lab = pd.read_csv(D + "lab_results.csv")
lab["unit"] = lab.unit.astype("string")
conv = {("Albumin", "g/L"): 0.1, ("Creatinine", "umol/L"): 1 / 88.4,
        ("Glucose", "mmol/L"): 18.0, ("Hemoglobin", "g/L"): 0.1}
for (n, u), f in conv.items():
    m = (lab.lab_name == n) & (lab.unit == u)
    lab.loc[m, "value"] *= f
# plausible range per lab in canonical unit; missing-unit or 10x decimal errors get rescaled
rng = {"Albumin": (1, 6), "Creatinine": (0.2, 20), "Glucose": (20, 1500), "Hemoglobin": (3, 22),
       "Sodium": (100, 180), "Potassium": (1.5, 9), "Bun": (1, 200), "Wbc": (0.1, 100),
       "Hba1C": (3, 20), "Lactate": (0.2, 25), "Inr": (0.5, 12), "Bnp": (0, 40000), "Troponin_I": (0, 60)}
for n, (lo, hi) in rng.items():
    m = lab.lab_name == n
    v = lab.loc[m, "value"]
    for f in [0.1, 10, 1 / 88.4, 18.0]:  # try fixes for out-of-range values
        bad = (v < lo) | (v > hi)
        fixed = v * f
        v = v.where(~(bad & (fixed >= lo) & (fixed <= hi)), fixed)
    v = v.where((v >= lo) & (v <= hi))
    lab.loc[m, "value"] = v
lab["collected_dt"] = to_dt(lab.collected_dt)
lab = lab.sort_values(["encounter_id", "lab_name", "collected_dt"])
# summarise each test per stay; first/last/delta capture the trend during the stay (labs are sorted by time above)
lg = lab.groupby(["encounter_id", "lab_name"]).value
labf = pd.concat({"mean": lg.mean(), "min": lg.min(), "max": lg.max(), "last": lg.last(),
                  "first": lg.first(), "n": lg.size()}, axis=1).unstack()
labf.columns = [f"lab_{l}_{s}" for s, l in labf.columns]
for l in rng:
    if f"lab_{l}_last" in labf:
        labf[f"lab_{l}_delta"] = labf[f"lab_{l}_last"] - labf[f"lab_{l}_first"]
labf["lab_n_total"] = lab.groupby("encounter_id").size()
labf["lab_abn_H"] = (lab.abnormal_flag == "H").groupby(lab.encounter_id).sum()
labf["lab_abn_L"] = (lab.abnormal_flag == "L").groupby(lab.encounter_id).sum()

# ---------------- vitals ----------------
# Fix unit mix-ups (Fahrenheit temps) and physiologically impossible readings before aggregating.
vt = pd.read_csv(D + "vitals.csv")
t = vt.vital_type == "TEMP"
vt.loc[t & (vt.value > 50), "value"] = (vt.loc[t & (vt.value > 50), "value"] - 32) * 5 / 9  # F -> C
vt.loc[(vt.vital_type == "SPO2") & (vt.value < 50), "value"] = np.nan
vt.loc[(vt.vital_type == "HR") & (vt.value > 250), "value"] = np.nan
vt["charttime"] = to_dt(vt.charttime)
vt = vt.sort_values(["encounter_id", "vital_type", "charttime"])
vg = vt.groupby(["encounter_id", "vital_type"]).value
vtf = pd.concat({"mean": vg.mean(), "min": vg.min(), "max": vg.max(), "std": vg.std(),
                 "last": vg.last(), "n": vg.size()}, axis=1).unstack()
vtf.columns = [f"vit_{v}_{s}" for s, v in vtf.columns]

# ---------------- medications ----------------
# Discharge-time medication burden (esp. high-risk classes) is a standard readmission-risk signal.
md = pd.read_csv(D + "medications.csv")
md["drug_class"] = md.drug_class.astype("string").str.upper().str.strip()
mg = md.groupby("encounter_id")
mdf = pd.DataFrame({
    "med_n": mg.size(), "med_unique": mg.drug_name.nunique(), "med_classes": mg.drug_class.nunique(),
    "med_cont_n": mg.continued_at_discharge.sum(),
    "med_cont_missing": mg.continued_at_discharge.apply(lambda s: s.isna().sum()),
})
mdf = mdf.join(pd.crosstab(md.encounter_id, md.drug_class).add_prefix("medc_"))
mdf = mdf.join(pd.crosstab(md.encounter_id, md.route).add_prefix("medr_"))
cont = md[md.continued_at_discharge == 1]
mdf["med_discharge_n"] = cont.groupby("encounter_id").size()
mdf["med_high_risk_discharge"] = cont[cont.drug_class.isin(
    ["ANTICOAGULANT", "INSULIN", "OPIOID", "LOOP_DIURETIC", "BENZODIAZEPINE"])].groupby("encounter_id").size()

# ---------------- unit transfers ----------------
ut = pd.read_csv(D + "unit_transfers.csv")
ut["hrs"] = (to_dt(ut.out_dt) - to_dt(ut.in_dt)).dt.total_seconds() / 3600
utf = ut.pivot_table(index="encounter_id", columns="unit", values="hrs", aggfunc="sum").add_prefix("unit_hrs_")
utf["unit_n_transfers"] = ut.groupby("encounter_id").size()
utf["unit_icu_flag"] = utf.get("unit_hrs_ICU").notna().astype(int)

# ---------------- prior utilization (relative to index admission) ----------------
# Only visits BEFORE the index admission are counted (days_before >= 0), so there is no look-ahead leakage.
# Multiple look-back windows capture recent vs long-term utilisation; prior ED/inpatient use is a strong risk signal.
pu = pd.read_csv(D + "prior_utilization.csv")
pu["visit_dt"] = to_dt(pu.visit_dt)
pu = pu.merge(enc[["patient_id", "admit_dt", "hospital_id"]].rename(columns={"hospital_id": "idx_hosp"}),
              on="patient_id", how="inner")
pu["days_before"] = (pu.admit_dt - pu.visit_dt).dt.days
pu = pu[pu.days_before >= 0]  # keep only visits BEFORE the index admission
puf = pd.DataFrame(index=enc.patient_id.unique())
for w in [30, 90, 180, 365, 100000]:
    sub = pu[pu.days_before <= w]
    ct = pd.crosstab(sub.patient_id, sub.visit_type)
    puf = puf.join(ct.add_prefix(f"prior_{'all' if w == 100000 else w}d_"))
puf["prior_days_since_last_IP"] = pu[pu.visit_type == "IP"].groupby("patient_id").days_before.min()
puf["prior_days_since_last_ED"] = pu[pu.visit_type == "ED"].groupby("patient_id").days_before.min()
puf["prior_days_since_last_any"] = pu.groupby("patient_id").days_before.min()
puf["prior_same_hosp"] = (pu.hospital_id == pu.idx_hosp).groupby(pu.patient_id).sum()
puf = puf.fillna({c: 0 for c in puf.columns if c.startswith("prior_") and "days_since" not in c})

# ---------------- discharge planning ----------------
dp = pd.read_csv(D + "discharge_planning.csv")
dp["home_health_referral"] = (dp.home_health_referral == "Y").astype(float)
dp["education_done"] = dp.education_done.map({"Yes": 1.0, "No": 0.0})
dp["followup_missing"] = dp.followup_scheduled_days.isna().astype(int)
dp = dp.set_index("encounter_id").add_prefix("dp_")

# ---------------- assemble ----------------
# Missingness itself is informative here (e.g. no discharge plan), so explicit "has_*" flags are added.
X = df.set_index("encounter_id")
for part in [dxf, prf, labf, vtf, mdf, utf, dp]:
    X = X.join(part)
X = X.join(puf, on="patient_id")
X["dp_has_plan"] = X.dp_home_health_referral.notna().astype(int)
X["has_weight"] = X.admit_weight_kg.notna().astype(int)
X["has_attending_specialty"] = X.attending_specialty.notna().astype(int)
for c in ["proc_n", "med_n", "dx_n"]:
    X[c] = X[c].fillna(0)

# raw ids and dates are dropped: they are too high-cardinality (attending_id) or already converted into derived features above
X = X.drop(columns=["patient_id", "admit_dt", "discharge_dt", "birth_year", "attending_id"])
cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
for c in cat_cols:
    X[c] = X[c].astype("string").fillna("NA").astype("category")
X.columns = [str(c).replace(" ", "_").replace("/", "_") for c in X.columns]
X.to_parquet("features.parquet")
print("features:", X.shape, "categoricals:", cat_cols)
