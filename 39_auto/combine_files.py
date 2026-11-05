"""Rank-average several existing submission files into one (e.g. #29 blend + #32 stack).
Usage: combine_files.py NAME file1.csv file2.csv [...]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name, files = sys.argv[1], sys.argv[2:]
subs = [pd.read_csv(os.path.join(ROOT, f)).set_index("encounter_id").readmit_30d for f in files]
idx = subs[0].index
pred = np.mean([rankdata(s.reindex(idx).values) / len(idx) for s in subs], axis=0)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "builds", name)
os.makedirs(out, exist_ok=True)
pd.DataFrame({"encounter_id": idx, "readmit_30d": pred}).to_csv(f"{out}/submission.csv", index=False)
print("written", name, "from", files)
