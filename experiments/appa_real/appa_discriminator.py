"""Separability of the APPA-REAL OOD sets from the in-distribution faces in the backbone's feature space.

A discriminator trained on the cached 2048-d backbone features and evaluated on held-out data approximates the best
separation of two image sets that the features allow; its AUROC is a ceiling for any score computed from the same
features, including the uncertainty estimates.
Pairs (negative, positive; PAIRS), each subsampled to equal size: APPA-REAL test against the near-OOD set (LAION crops
without an estimable age) and the far-OOD sets (Places365, ImageNet); LAION single-face crops against LAION crops
without an age (same source and crop pipeline); and face-against-face controls.
Models: logistic regression on standardized features (L2 penalty, C in {0.01, 0.1, 1} chosen by 3-fold inner
cross-validation) and a one-nearest-neighbor classifier (cosine distance), each in 5-fold stratified cross-validation,
on the features as they are and normalized to unit length; and the AUROC of the feature norm alone. Reads the feature
caches appa/feat/test.npz and appa/feat_ood/<set>/test.npz; writes <out>/discriminator.json (default out:
appa/ood/discriminator) and prints a table. CPU only.
"""
from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import json
import pathlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

A = pathlib.Path(f"{eueval_paths.WORKDIR}/appa")
SETS = {"appa_test": A / "feat/test.npz", "laion_id": A / "feat_ood/laion_id/test.npz",
        "laion_ood": A / "feat_ood/laion_ood/test.npz", "morph": A / "feat_ood/morph/test.npz",
        "places365": A / "feat_ood/places365/test.npz", "imagenet224": A / "feat_ood/imagenet224/test.npz"}
PAIRS = [("appa_test", "laion_ood", "APPA-REAL vs LAION no age"),
         ("laion_id", "laion_ood", "LAION single face vs LAION no age (same pipeline)"),
         ("appa_test", "places365", "APPA-REAL vs Places365"),
         ("appa_test", "imagenet224", "APPA-REAL vs ImageNet"),
         ("appa_test", "morph", "APPA-REAL vs MORPH (face vs face, control)"),
         ("appa_test", "laion_id", "APPA-REAL vs LAION single face (face vs face, control)")]


def load(name):
    return np.asarray(np.load(SETS[name], allow_pickle=True)["features"], np.float32)


def cv_auroc(x, y, model_fn, seed=0):
    out = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
        m = model_fn(); m.fit(x[tr], y[tr])
        s = m.predict_proba(x[te])[:, 1] if hasattr(m, "predict_proba") else m.decision_function(x[te])
        out.append(roc_auc_score(y[te], s))
    return float(np.mean(out)), float(np.std(out))


def logreg():
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GridSearchCV
    return GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                        {"logisticregression__C": [0.01, 0.1, 1.0]}, cv=3, scoring="roc_auc", n_jobs=4)


def knn():
    return KNeighborsClassifier(n_neighbors=1, metric="cosine")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=pathlib.Path, default=A / "ood" / "discriminator")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    res = {}
    rng = np.random.default_rng(0)
    for neg, pos, label in PAIRS:
        xn, xp = load(neg), load(pos)
        n = min(len(xn), len(xp))                       # balanced
        xn, xp = xn[rng.choice(len(xn), n, replace=False)], xp[rng.choice(len(xp), n, replace=False)]
        x = np.vstack([xn, xp]); y = np.r_[np.zeros(n), np.ones(n)]
        xu = x / np.linalg.norm(x, axis=1, keepdims=True)
        norm_auc = roc_auc_score(y, -np.linalg.norm(x, axis=1))   # norm alone (faces have larger norms)
        r = {"n_per_class": int(n), "norm_only_auroc": float(norm_auc)}
        for feat_name, xx in (("raw", x), ("unit", xu)):
            r[f"logreg_{feat_name}"] = cv_auroc(xx, y, logreg)
            r[f"knn1_{feat_name}"] = cv_auroc(xx, y, knn)
        res[label] = r
        print(f"{label:58s} n={n}  norm-only {norm_auc:.3f} | logreg raw {r['logreg_raw'][0]:.3f}±{r['logreg_raw'][1]:.3f} "
              f"unit {r['logreg_unit'][0]:.3f} | 1-NN raw {r['knn1_raw'][0]:.3f} unit {r['knn1_unit'][0]:.3f}", flush=True)
    (a.out / "discriminator.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
