"""Feature set v3 = v1 + CONSISTENT lab-abnormality features.
Finding (Day 3): the raw abnormal_flag depends on the hospital's source system: at some hospitals ~98% of
results carry no flag, at others almost all do. So v1's lab_abn_H / lab_abn_L (top-10 features) partly
measure WHICH HOSPITAL rather than HOW SICK the patient is.
Fix: learn each lab's reference range from rows that DO carry a flag (TRAINING encounters only):
  upper limit = 2nd percentile of values flagged H, lower limit = 98th percentile of values flagged L
then re-flag EVERY result at EVERY hospital with those limits, so the counts mean the same thing everywhere.
New columns: labfix_abn_H, labfix_abn_L, labfix_abn_frac, labfix_<lab>_nabn (per-lab abnormal count),
             lab_flag_missing_frac (share of the stay's results without a source flag).
Lab cleaning below is identical to features.py (unit harmonisation + plausible-range repair).
Run after features.py: ../.venv/bin/python features_v3.py
"""
import numpy as np
import pandas as pd

D = "../data/"
X = pd.read_parquet("features.parquet")
TRAIN_IDS = set(pd.read_csv(D + "train.csv").encounter_id)

# ---- lab cleaning: same as features.py ----
lab = pd.read_csv(D + "lab_results.csv")
lab["unit"] = lab.unit.astype("string")
conv = {("Albumin", "g/L"): 0.1, ("Creatinine", "umol/L"): 1 / 88.4,
        ("Glucose", "mmol/L"): 18.0, ("Hemoglobin", "g/L"): 0.1}
for (n, u), f in conv.items():
    m = (lab.lab_name == n) & (lab.unit == u)
    lab.loc[m, "value"] *= f
rng = {"Albumin": (1, 6), "Creatinine": (0.2, 20), "Glucose": (20, 1500), "Hemoglobin": (3, 22),
       "Sodium": (100, 180), "Potassium": (1.5, 9), "Bun": (1, 200), "Wbc": (0.1, 100),
       "Hba1C": (3, 20), "Lactate": (0.2, 25), "Inr": (0.5, 12), "Bnp": (0, 40000), "Troponin_I": (0, 60)}
for n, (lo, hi) in rng.items():
    m = lab.lab_name == n
    v = lab.loc[m, "value"]
    for f in [0.1, 10, 1 / 88.4, 18.0]:
        bad = (v < lo) | (v > hi)
        fixed = v * f
        v = v.where(~(bad & (fixed >= lo) & (fixed <= hi)), fixed)
    v = v.where((v >= lo) & (v <= hi))
    lab.loc[m, "value"] = v

# ---- learn reference limits from flagged TRAINING rows ----
tr = lab[lab.encounter_id.isin(TRAIN_IDS) & lab.value.notna()]
limits = {}
for n in rng:
    t = tr[tr.lab_name == n]
    h = t.loc[t.abnormal_flag == "H", "value"]
    l = t.loc[t.abnormal_flag == "L", "value"]
    limits[n] = (l.quantile(0.98) if len(l) > 50 else -np.inf, h.quantile(0.02) if len(h) > 50 else np.inf)
print("learned reference limits (low, high):")
for n, (lo, hi) in limits.items():
    print(f"  {n:11s} {lo:9.3f} {hi:9.3f}")

lo = lab.lab_name.map({k: v[0] for k, v in limits.items()})
hi = lab.lab_name.map({k: v[1] for k, v in limits.items()})
lab["fixH"] = (lab.value >= hi).astype(int)
lab["fixL"] = (lab.value <= lo).astype(int)
lab["abn"] = lab.fixH | lab.fixL
lab["noflag"] = lab.abnormal_flag.isna().astype(int)
g = lab.groupby("encounter_id")
new = pd.DataFrame({"labfix_abn_H": g.fixH.sum(), "labfix_abn_L": g.fixL.sum(),
                    "labfix_abn_frac": g.abn.mean(), "lab_flag_missing_frac": g.noflag.mean()})
per = lab.groupby(["encounter_id", "lab_name"]).abn.sum().unstack()
per.columns = [f"labfix_{c}_nabn" for c in per.columns]
X = X.join(new).join(per)
X.to_parquet("features_v3.parquet")
print("features v3:", X.shape)
# sanity: agreement of re-flag with source flag where a source flag exists
s = lab[lab.abnormal_flag.notna() & lab.value.notna()]
agree = ((s.abnormal_flag == "H") == (s.fixH == 1)) & ((s.abnormal_flag == "L") == (s.fixL == 1))
print("agreement with source flags where present:", round(agree.mean(), 4))
