"""Approach 28: repeated 10-fold CV (3 different fold splits) for the no-MLP blend members.
Why: the final test prediction of each model is an average over fold models; using 3 different random splits
means 30 fold models per algorithm instead of 10, which lowers variance (more stable on the private LB).
Each split's OOF predictions are still out-of-fold, so the CV AUC of the averaged OOF stays honest.
Fold seed 42 already exists (23_lightgbm_variants/tenfold, 24_tenfold/xgb, 24_tenfold/ebm); this adds 7 and 2026.
Usage: train.py lgb|xgb|ebm <fold_seed>
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from cv import run_cv

SRC = {"lgb": ("23_lightgbm_variants/train.py", "fp_tenfold"), "xgb": ("09_xgboost_shallow/train.py", "fit_predict"),
       "ebm": ("14_ebm/train.py", "fit_predict")}
which, fold_seed = sys.argv[1], int(sys.argv[2])
path, fn = SRC[which]
sys.argv = [sys.argv[0], "tenfold"] if which == "lgb" else [sys.argv[0]]  # only 23_lightgbm_variants reads argv[1] (MODE)
spec = importlib.util.spec_from_file_location(f"m_{which}", os.path.join(ROOT, path))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{which}_seed{fold_seed}")
os.makedirs(out, exist_ok=True)
run_cv(getattr(mod, fn), out, f"{which.upper()}-10fold-foldseed{fold_seed}", n_splits=10, seed=fold_seed)
