"""Feature set v2 (Day 2). Builds on v1 (features.parquet) with additions motivated by 07_deep_analysis:
  - exact-duplicate rows removed from child tables
  - flags for ALL 82 ICD codes (only 82 exist) instead of top-40 3-char groups
  - "was this test ordered" flags (BNP / lactate / troponin ordering is itself predictive)
  - discharge-time state: last-24h vitals + instability count, last lab abnormal vs clinical ranges
  - medication changes: started in hospital, stopped, new at discharge
  - care path: last unit before discharge, ICU re-entry, LOS relative to service-line median
  - validated readmission scores: LACE and HOSPITAL score components
  - raw ids kept as categoricals (attending_id, zip3) for target encoding / CatBoost
Run after features.py: ../.venv/bin/python features_v2.py
"""
import numpy as np
import pandas as pd

D = "../data/"
to_dt = lambda s: pd.to_datetime(s, format="mixed", errors="coerce")
X = pd.read_parquet("features.parquet")

enc = pd.read_csv(D + "index_encounters.csv")
enc["admit_dt"] = to_dt(enc.admit_dt)
enc["discharge_dt"] = to_dt(enc.discharge_dt)
E = enc.set_index("encounter_id")
disc = E.discharge_dt

# ---------- ids for target encoding ----------
pat = pd.read_csv(D + "patients.csv").set_index("patient_id")
X["attending_id_cat"] = E.attending_id.reindex(X.index).astype("category")
X["zip3_cat"] = E.patient_id.map(pat.zip3).reindex(X.index).fillna(-1).astype(int).astype(str).astype("category")

# ---------- diagnoses: all 82 codes ----------
dx = pd.read_csv(D + "diagnoses.csv").drop_duplicates()
code = dx.icd10_code.astype(str).str.strip().str.upper().str.replace(".", "", regex=False)
dx["icd"] = np.where(code.str.len() > 3, code.str[:3] + "." + code.str[3:], code)
X = X.drop(columns=[c for c in X.columns if c.startswith("dx3_")])
X = X.join(pd.crosstab(dx.encounter_id, dx.icd).clip(upper=1).add_prefix("icd_"))
prim = dx[dx.is_primary == 1].drop_duplicates("encounter_id").set_index("encounter_id").icd
X["primary_icd"] = prim.reindex(X.index).fillna("NA").astype("category")
X["dx_secondary_n"] = dx[dx.is_primary != 1].groupby("encounter_id").size().reindex(X.index).fillna(0)

# ---------- labs: ordered flags + discharge-state abnormality ----------
lab = pd.read_csv(D + "lab_results.csv").drop_duplicates()
for l in ["Bnp", "Lactate", "Troponin_I", "Hba1C", "Inr", "Albumin"]:
    X[f"ordered_{l}"] = X[f"lab_{l}_n"].notna().astype(int) if f"lab_{l}_n" in X else 0
# clinical abnormal thresholds on the cleaned last value (canonical units from v1)
ab = {"Hemoglobin": ("<", 12), "Sodium": ("<", 135), "Creatinine": (">", 1.5), "Bun": (">", 30), "Wbc": (">", 12),
      "Potassium": (">", 5.2), "Albumin": ("<", 3.0), "Glucose": (">", 200), "Bnp": (">", 400), "Lactate": (">", 2.0)}
last_abn = []
for l, (op, t) in ab.items():
    v = X[f"lab_{l}_last"]
    f = (v < t) if op == "<" else (v > t)
    X[f"lastlab_abn_{l}"] = f.astype(float).where(v.notna())
    last_abn.append(f"lastlab_abn_{l}")
X["lastlab_abn_count"] = X[last_abn].sum(axis=1)

# ---------- vitals: last 24h before discharge ----------
vt = pd.read_csv(D + "vitals.csv").drop_duplicates()
t = vt.vital_type == "TEMP"
vt.loc[t & (vt.value > 50), "value"] = (vt.loc[t & (vt.value > 50), "value"] - 32) * 5 / 9
vt.loc[(vt.vital_type == "SPO2") & (vt.value < 50), "value"] = np.nan
vt.loc[(vt.vital_type == "HR") & (vt.value > 250), "value"] = np.nan
vt["charttime"] = to_dt(vt.charttime)
vt["hrs_to_dc"] = (vt.encounter_id.map(disc) - vt.charttime).dt.total_seconds() / 3600
last24 = vt[(vt.hrs_to_dc >= 0) & (vt.hrs_to_dc <= 24)]
l24 = last24.groupby(["encounter_id", "vital_type"]).value.agg(["mean", "max", "min"]).unstack()
l24.columns = [f"dc24_{v}_{s}" for s, v in l24.columns]
X = X.join(l24)
X["dc24_n_vitals"] = last24.groupby("encounter_id").size().reindex(X.index).fillna(0)
unstable = pd.DataFrame({
    "hr": X.vit_HR_last > 100, "sbp": X.vit_SBP_last < 90, "rr": X.vit_RR_last > 24,
    "spo2": X.vit_SPO2_last < 92, "temp": X.vit_TEMP_last > 37.8})
X["dc_unstable_count"] = unstable.sum(axis=1)
X["vit_shock_index_last"] = X.vit_HR_last / X.vit_SBP_last

# ---------- medications: changes ----------
md = pd.read_csv(D + "medications.csv").drop_duplicates()
md["start"] = pd.to_datetime(md.start_dt.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
md["stop"] = pd.to_datetime(md.stop_dt.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
md["admit"] = md.encounter_id.map(E.admit_dt).dt.normalize()
md["new_in_hosp"] = (md.start >= md.admit).astype(int)
md["stopped"] = md.stop.notna().astype(int)
md["new_at_dc"] = ((md.new_in_hosp == 1) & (md.continued_at_discharge == 1)).astype(int)
mg = md.groupby("encounter_id")
X = X.join(pd.DataFrame({"med_new_in_hosp": mg.new_in_hosp.sum(), "med_stopped": mg.stopped.sum(),
                         "med_new_at_dc": mg.new_at_dc.sum()}))
X["polypharmacy_dc"] = (X.med_discharge_n.fillna(0) >= 10).astype(int)

# ---------- care path ----------
ut = pd.read_csv(D + "unit_transfers.csv").drop_duplicates()
ut["in_dt"] = to_dt(ut.in_dt)
ut = ut.sort_values(["encounter_id", "in_dt"])
X["last_unit"] = ut.groupby("encounter_id").unit.last().reindex(X.index).fillna("NA").astype("category")
X["icu_entries"] = (ut.unit == "ICU").groupby(ut.encounter_id).sum().reindex(X.index).fillna(0)
X["unit_hrs_ICU"] = X.unit_hrs_ICU.fillna(0)
X["unit_hrs_STEPDOWN"] = X.unit_hrs_STEPDOWN.fillna(0)
X["los_vs_service"] = X.los_days / X.groupby("service_line", observed=True).los_days.transform("median")
X["discharge_hour"] = disc.reindex(X.index).dt.hour
X["discharge_friday"] = (X.discharge_dow == 4).astype(int)

# ---------- prior utilization: 6-month windows for scores, other-hospital visits ----------
pu = pd.read_csv(D + "prior_utilization.csv").drop_duplicates()
pu["visit_dt"] = to_dt(pu.visit_dt)
pu = pu.merge(enc[["encounter_id", "patient_id", "admit_dt", "hospital_id"]].rename(columns={"hospital_id": "h0"}),
              on="patient_id")
pu["days"] = (pu.admit_dt - pu.visit_dt).dt.days
pu = pu[pu.days >= 0]
pg = lambda m: pu[m].groupby("encounter_id").size().reindex(X.index).fillna(0)
X["prior_ED_6m"] = pg((pu.visit_type == "ED") & (pu.days <= 182))
X["prior_IP_12m"] = pg((pu.visit_type == "IP") & (pu.days <= 365))
X["prior_other_hosp"] = pg(pu.hospital_id != pu.h0)
X["prior_acute_total"] = pg(pu.visit_type.isin(["ED", "IP"]))

# ---------- LACE score ----------
los = X.los_days
L = np.select([los < 1, los < 2, los < 3, los < 4, los < 7, los < 14], [0, 1, 2, 3, 4, 5], 7)
A = (X.admission_type.astype(str) == "Emergency").astype(int) * 3
C = np.minimum(X.dx_chronic_n.fillna(0), 5)  # proxy for Charlson (chronic diagnosis count, capped)
Ep = np.minimum(X.prior_ED_6m, 4)
X["LACE"] = L + A + C + Ep

# ---------- HOSPITAL score ----------
X["HOSPITAL"] = ((X.lab_Hemoglobin_last < 12).astype(int) + (X.service_line.astype(str) == "Oncology").astype(int)
                 + (X.lab_Sodium_last < 135).astype(int) + (X.proc_n > 0).astype(int)
                 + 2 * (X.admission_type.astype(str).isin(["Emergency", "Urgent"])).astype(int)
                 + np.select([X.prior_IP_12m >= 5, X.prior_IP_12m >= 2], [5, 2], 0)
                 + 2 * (los >= 5).astype(int))

X.columns = [str(c).replace(" ", "_").replace("/", "_").replace(".", "_") for c in X.columns]
X.to_parquet("features_v2.parquet")
print("features v2:", X.shape)
