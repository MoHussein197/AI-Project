"""Contrastive alignment of (frozen) EEG features with frozen sentence embeddings + retrieval metrics."""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Aligner(nn.Module):
    def __init__(self, eeg_dim: int, txt_dim: int, hid=512, out=256, dropout=0.3):
        super().__init__()
        self.eeg = nn.Sequential(nn.Dropout(dropout), nn.Linear(eeg_dim, hid), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hid, out))
        self.txt = nn.Linear(txt_dim, out)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, e, t):
        return F.normalize(self.eeg(e), dim=-1), F.normalize(self.txt(t), dim=-1)


def clip_loss(ze, zt, sids, scale):
    logits = scale * ze @ zt.T
    same = (sids[:, None] == sids[None, :]) & ~torch.eye(len(sids), dtype=torch.bool, device=sids.device)
    logits = logits.masked_fill(same, -1e4)             # same sentence, other subject = not a negative
    y = torch.arange(len(sids), device=sids.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def metrics_from_sim(sim: torch.Tensor, sids: np.ndarray, gallery_ids: np.ndarray) -> Dict[str, float]:
    """sim (Q,G) cosine scores; each query must pick its sentence out of the gallery."""
    gid = torch.from_numpy(gallery_ids)
    true = torch.from_numpy(sids)
    true_col = (gid[None, :] == true[:, None]).float().argmax(1)
    true_sim = sim[torch.arange(len(sim)), true_col]
    rank = (sim > true_sim[:, None]).sum(1) + 1          # 1 = best
    n = len(gallery_ids)
    out = {"n_queries": int(len(sim)), "n_gallery": int(n), "chance_top1": 1.0 / n,
           "mrr": float((1.0 / rank.float()).mean()), "median_rank": float(rank.float().median()),
           "mean_cos_true": float(true_sim.mean()), "mean_cos_all": float(sim.mean())}
    for k in (1, 5, 10):
        out[f"top{k}"] = float((rank <= k).float().mean())
    gen = torch.Generator().manual_seed(0)          # fixed random candidate pools (true + K-1 distractors)
    for K in (10, 50, 100):
        if K > n:
            continue
        r = torch.rand(sim.shape, generator=gen)
        r[torch.arange(len(sim)), true_col] = 2.0
        idx = r.topk(K, dim=1).indices                       # true column always selected
        pool = sim.gather(1, idx)
        rk = (pool > true_sim[:, None]).sum(1) + 1
        out[f"pool{K}_top1"] = float((rk == 1).float().mean())
        out[f"pool{K}_chance"] = 1.0 / K
    return out


@torch.no_grad()
def retrieval_metrics(model: Aligner, feats: np.ndarray, sids: np.ndarray,
                      gallery_ids: np.ndarray, gallery_txt: np.ndarray, device) -> Dict[str, float]:
    """Each EEG trial must pick its sentence out of the gallery of ALL unique sentences of the split."""
    model.eval()
    ze, zt = model(torch.from_numpy(feats).to(device), torch.from_numpy(gallery_txt).to(device))
    return metrics_from_sim((ze @ zt.T).cpu(), sids, gallery_ids)


def train_aligner(Xtr, Str, tr_txt, Xva, Sva, va_gal_ids, va_gal_txt, device, epochs=60, bs=256,
                  lr=1e-3, wd=1e-2, seed=0, patience=10, shuffle_labels=False, verbose=True):
    """Xtr (N,D) feats, Str (N,) sentence ids, tr_txt: dict id->embedding. Early-stop on val MRR."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    X = torch.from_numpy(Xtr).to(device)
    S = torch.from_numpy(Str).to(device)
    ids = sorted(tr_txt)
    T = {i: torch.from_numpy(tr_txt[i]) for i in ids}
    Ttr = torch.stack([T[int(s)] for s in Str]).to(device)
    if shuffle_labels:                                   # control: break EEG<->sentence pairing
        perm = torch.randperm(len(S), generator=g).to(device)
        Ttr, S = Ttr[perm], S[perm]
    model = Aligner(X.shape[1], Ttr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=g).to(device)
        for i in range(0, len(X) - bs + 1, bs):
            b = perm[i:i + bs]
            ze, zt = model(X[b], Ttr[b])
            loss = clip_loss(ze, zt, S[b], model.log_scale.exp().clamp(max=100))
            opt.zero_grad(); loss.backward(); opt.step()
        m = retrieval_metrics(model, Xva, Sva, va_gal_ids, va_gal_txt, device)
        if verbose and ep % 5 == 0:
            print(f"  ep{ep:3d} loss {loss.item():.3f} val MRR {m['mrr']:.4f} top5 {m['top5']:.4f}")
        if m["mrr"] > best:
            best, bad = m["mrr"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best
