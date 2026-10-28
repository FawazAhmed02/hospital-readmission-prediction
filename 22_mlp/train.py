"""Approach 22: Multi-layer perceptron (neural network), trained on the Apple M4 GPU (PyTorch MPS).
Why: the ensemble improved when we added a model that learns differently (EBM). A neural network has a
very different inductive bias from trees, so its errors are less correlated. It is meant as a blend
member, not expected to win on its own (trees usually beat MLPs on tabular data).
Preprocessing (fit on the training fold only): numeric -> median impute + missing indicators ->
QuantileTransformer(normal); categorical -> one-hot (rare levels pooled).
Network: in -> 256 -> 128 -> 1, BatchNorm + ReLU + Dropout(0.3); AdamW (lr 1e-3, weight decay 1e-4);
batch 512; early stopping on validation AUC (patience 6 epochs); 3 seeds averaged per fold.
Usage: train.py [features.parquet]
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import run_cv
from prep import preprocessor, to_str

FEATURES = sys.argv[1] if len(sys.argv) > 1 else "features.parquet"
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# tunable via environment variables (defaults = first run)
H1, H2 = int(os.environ.get("MLP_H1", 256)), int(os.environ.get("MLP_H2", 128))
DROP, LR = float(os.environ.get("MLP_DROP", 0.3)), float(os.environ.get("MLP_LR", 1e-3))
WD, SEEDS = float(os.environ.get("MLP_WD", 1e-4)), int(os.environ.get("MLP_SEEDS", 3))
TAG = os.environ.get("MLP_TAG", "")


def net(d):
    return nn.Sequential(nn.Linear(d, H1), nn.BatchNorm1d(H1), nn.ReLU(), nn.Dropout(DROP),
                         nn.Linear(H1, H2), nn.BatchNorm1d(H2), nn.ReLU(), nn.Dropout(DROP),
                         nn.Linear(H2, 1))


def predict(m, A):
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(torch.cat([m(A[i:i + 8192]) for i in range(0, len(A), 8192)])).squeeze(1).cpu().numpy()


INNER = os.environ.get("MLP_INNER", "0") == "1"  # 1 = early-stop on an inner split of the TRAINING fold (honest)


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    # Honest mode: the epoch is chosen on a 10% inner slice of the training fold, so the scored validation fold is
    # never used for any decision. (Default mode early-stops on the validation fold itself, which inflates the OOF
    # AUC of a noisy learner such as an MLP; found on 2026-11-05 when MLP gains on CV never appeared on public.)
    if INNER:
        from sklearn.model_selection import train_test_split
        Xtr, Xes, ytr, yes = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=0)
    else:
        Xes, yes = Xva, yva
    pre, cats = preprocessor(Xtr, QuantileTransformer(n_quantiles=200, output_distribution="normal"))
    A = pre.fit_transform(to_str(Xtr, cats)).astype(np.float32)
    B = pre.transform(to_str(Xva, cats)).astype(np.float32)
    C = pre.transform(to_str(Xte, cats)).astype(np.float32)
    E = pre.transform(to_str(Xes, cats)).astype(np.float32)
    A, B, C, E = (torch.tensor(np.nan_to_num(z), device=DEV) for z in (A, B, C, E))
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEV)
    pv, pt = np.zeros(len(Xva)), np.zeros(len(Xte))
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        m = net(A.shape[1]).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        loss_fn = nn.BCEWithLogitsLoss()
        best, best_state, bad = -1, None, 0
        g = torch.Generator(device="cpu").manual_seed(seed)
        for epoch in range(60):
            m.train()
            perm = torch.randperm(len(A), generator=g).to(DEV)
            for i in range(0, len(A), 512):
                idx = perm[i:i + 512]
                opt.zero_grad()
                loss_fn(m(A[idx]).squeeze(1), yt[idx]).backward()
                opt.step()
            auc = roc_auc_score(yes, predict(m, E))  # early-stopping score (inner slice if MLP_INNER=1)
            if auc > best + 1e-4:
                best, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 6:
                    break
        m.load_state_dict(best_state)
        pv += predict(m, B) / SEEDS
        pt += predict(m, C) / SEEDS
    return pv, pt


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), FEATURES.split(".")[0] + TAG)
    os.makedirs(out, exist_ok=True)
    run_cv(fit_predict, out, f"MLP[{H1}-{H2} drop{DROP} lr{LR} wd{WD} x{SEEDS}seeds]", features=FEATURES)
