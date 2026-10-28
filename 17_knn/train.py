"""Approach 17 (course model): K-Nearest Neighbours.
KNN predicts from the readmission rate of the k most similar training stays. Distances are meaningless
across 290 raw features on different scales, so (all fit on the training fold only):
  impute -> standardise -> PCA to 40 components (removes redundant/noisy directions; makes search fast).
Tuning: k grid {50, 150, 400, 800, 1500} (extended after 400 was best at the edge) with distance weighting, chosen by 5-fold CV AUC.
A large k is needed because the positive rate is only 10%: small neighbourhoods give very noisy rates.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from cv import run_cv
from prep import sk_fit_predict
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

OUT = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    best = None
    for k in [50, 150, 400, 800, 1500]:
        d = os.path.join(OUT, f"k_{k}")
        os.makedirs(d, exist_ok=True)
        r = run_cv(sk_fit_predict(lambda: KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1),
                                  num_scaler=StandardScaler(),
                                  extra_steps=(StandardScaler(), PCA(n_components=40, random_state=42))),
                   d, f"KNN(k={k}, PCA40)")
        best = r if best is None or r["cv_auc"] > best["cv_auc"] else best
    print("BEST:", best)
