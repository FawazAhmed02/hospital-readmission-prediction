"""MLP (dropout 0.5) on extra 10-fold splits, to test honestly whether the MLP helps the blend across splits."""
import importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "common"))
from cv import run_cv
seed = int(sys.argv[1]); sys.argv = [sys.argv[0]]
os.environ["MLP_DROP"] = "0.5"
spec = importlib.util.spec_from_file_location("mlp", os.path.join(ROOT, "22_mlp/train.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
run_cv(mod.fit_predict, os.path.join(os.path.dirname(os.path.abspath(__file__)), f"mlp_s{seed}"), f"MLP-10fold-foldseed{seed}", n_splits=10, seed=seed)
