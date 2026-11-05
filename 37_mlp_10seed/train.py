"""Approach 37: stronger MLP for the blend: 10 seeds per fold (was 3), dropout 0.5, 10-fold, on fold splits 42/7/2026.
The 3-seed MLP added a verified +0.0005 to the blend on all 3 splits; more seeds reduce its own noise, which
should make it a better blend member. Runs on the Apple M4 GPU (MPS).
Early stopping uses an inner 10% slice of the training fold (MLP_INNER=1), so OOF scores are not inflated.
Usage: train.py <fold_seed>
"""
import importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from cv import run_cv
seed = int(sys.argv[1]); sys.argv = [sys.argv[0]]
os.environ.update(MLP_DROP="0.5", MLP_SEEDS="10", MLP_INNER="1")  # honest early stopping
spec = importlib.util.spec_from_file_location("mlp", os.path.join(ROOT, "22_mlp/train.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"s{seed}"); os.makedirs(out, exist_ok=True)
run_cv(mod.fit_predict, out, f"MLP-10seeds-10fold-foldseed{seed}", n_splits=10, seed=seed)
