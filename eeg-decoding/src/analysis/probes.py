"""Linear probes (logistic regression) on frozen features."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


def fit_probe(Xtr, ytr, C=0.05):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    clf.fit(sc.transform(Xtr), ytr)
    return sc, clf


def eval_probe(model, Xte, yte):
    sc, clf = model
    p = clf.predict(sc.transform(Xte))
    maj = np.bincount(yte).max() / len(yte)
    return {"acc": float((p == yte).mean()), "bal_acc": float(balanced_accuracy_score(yte, p)),
            "macro_f1": float(f1_score(yte, p, average="macro")), "majority": float(maj),
            "chance_bal_acc": 1.0 / len(np.unique(yte)), "n_test": int(len(yte))}
