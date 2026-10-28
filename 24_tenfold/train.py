"""Approach 24: re-train blend members with 10-fold CV (each fold model sees 90% of rows instead of 80%).
Motivation: 23_lightgbm_variants showed LightGBM 10-fold = 0.75224 vs 5-fold 0.75160 (+0.0006).
Reuses the exact fit_predict functions of the original approach folders, so only the number of folds changes.
Usage: train.py xgb | ebm | mlp | ebm25
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from cv import run_cv

SRC = {"xgb": ("09_xgboost_shallow/train.py", "XGBoost-shallow-10fold"),
       "ebm": ("14_ebm/train.py", "EBM-8bags-10fold"),
       "mlp": ("22_mlp/train.py", "MLP-10fold"),
       "ebm25": ("14_ebm/train.py", "EBM-8bags-25inter-10fold")}  # run with EBM_INTER=25
which = sys.argv[1]
path, name = SRC[which]
sys.argv = [sys.argv[0]]  # the imported modules read sys.argv for optional args
spec = importlib.util.spec_from_file_location(f"m_{which}", os.path.join(ROOT, path))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), which)
os.makedirs(out, exist_ok=True)
run_cv(mod.fit_predict, out, name, n_splits=10)
