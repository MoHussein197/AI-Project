"""Run an encoder over a DataLoader -> dict of numpy arrays (feats, sentence ids, metadata, quality summary)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from src.quality import channel_quality, quality_summary


@torch.no_grad()
def extract(fn: Callable, loader, device, noise: bool = False, seed: int = 0, degrade: Callable = None):
    """fn(x,mask)->(B,D). noise=True replaces EEG with Gaussian noise (input control).
    degrade(x,mask)->x corrupts the signal first (robustness experiments)."""
    g = torch.Generator().manual_seed(seed)
    F_, sid, subj, ds, task, qual, qsum, nw, vlen = [], [], [], [], [], [], [], [], []
    for b in loader:
        x, m = b["eeg"].to(device), b["mask"].to(device)
        if noise:
            x = torch.randn(x.shape, generator=g).to(device) * m[:, None, :]
        elif degrade is not None:
            x = degrade(x, m)
        F_.append(fn(x, m).float().cpu().numpy())
        qsum.append(quality_summary(channel_quality(x, m)).cpu().numpy())
        sid += b["sentence_id"].tolist(); subj += b["subject"]; ds += b["dataset"]; task += b["task"]
        nw += [len(t.split()) for t in b["text"]]
        vlen += m.sum(1).tolist()
        qual.append(b["quality"].numpy())
    return {"feats": np.concatenate(F_), "sid": np.array(sid, dtype=np.int64), "subject": np.array(subj),
            "dataset": np.array(ds), "task": np.array(task), "quality": np.concatenate(qual),
            "qsum": np.concatenate(qsum), "nwords": np.array(nw), "vlen": np.array(vlen)}
