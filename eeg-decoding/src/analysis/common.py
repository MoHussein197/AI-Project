"""Shared helpers for analysis on cached features (numpy only)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from src.data.data_loader import split_subjects
from src.retrieval.align import metrics_from_sim


def load_feats(base: str, enc: str, cond: str = "clean") -> Dict[str, np.ndarray]:
    return dict(np.load(Path(base) / f"feat_{enc}_{cond.replace(':', '')}.npz"))


def make_splits(meta: Dict[str, np.ndarray], seed: int = 42, val: float = 0.15, test: float = 0.15):
    """Same logic as data_loader: per-dataset subject split + global sentence split.
    Returns dict name -> boolean row masks: A_* (subject AND sentence disjoint), B_* (subject disjoint only)."""
    subj, ds, sid = meta["subject"], meta["dataset"], meta["sid"]
    ssplit = {"train": set(), "val": set(), "test": set()}
    for d in sorted(set(ds)):
        subs = sorted(set(subj[ds == d]))
        tr, va, te = split_subjects(subs, val, test, seed)
        ssplit["train"] |= set(tr); ssplit["val"] |= set(va); ssplit["test"] |= set(te)
    ids = sorted(set(sid.tolist()))
    perm = np.random.default_rng(seed + 1).permutation(len(ids))
    n_te, n_va = max(1, round(test * len(ids))), max(1, round(val * len(ids)))
    pick = lambda sl: {ids[i] for i in perm[sl]}
    sent = {"test": pick(slice(0, n_te)), "val": pick(slice(n_te, n_te + n_va)), "train": pick(slice(n_te + n_va, None))}
    out = {}
    for k in ("train", "val", "test"):
        sm = np.isin(subj, list(ssplit[k]))
        out[f"B_{k}"] = sm
        out[f"A_{k}"] = sm & np.isin(sid, list(sent[k]))
    out["subjects"] = {k: sorted(v) for k, v in ssplit.items()}
    return out


def length_classes(nwords: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """Sentence-length terciles (edges from the train rows)."""
    q = np.quantile(nwords[train_mask], [1 / 3, 2 / 3])
    return np.digitize(nwords, q)


def standardize(Xtr: np.ndarray, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return [((x - mu) / sd).astype(np.float32) for x in (Xtr, *others)]


def mean_by_sentence(X: np.ndarray, sid: np.ndarray):
    """Average rows that share a sentence id (= averaging over the test subjects who read it)."""
    ids = np.unique(sid)
    inv = np.searchsorted(ids, sid)
    out = np.zeros((len(ids), X.shape[1]), dtype=np.float64)
    np.add.at(out, inv, X)
    out /= np.bincount(inv)[:, None]
    return out.astype(np.float32), ids


def load_texts(base: str) -> Dict[int, str]:
    return {int(k): v for k, v in json.load(open(Path(base) / "sentences.json")).items()}
