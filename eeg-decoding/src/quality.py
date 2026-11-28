"""Signal-quality estimates computed from the (possibly degraded) model input itself, in torch.

Per channel: log10 variance over the valid samples and an SNR proxy 10*log10(P[1-30 Hz] / P[30-70 Hz]).
These are recomputed AFTER degradation so a quality-aware model can react to corrupted channels.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def channel_quality(x: torch.Tensor, mask: torch.Tensor, sfreq: float = 200.0) -> torch.Tensor:
    """x (B,C,T) zero-padded, mask (B,T) -> (B,C,2)."""
    x = x.float()
    n = mask.sum(1).clamp(min=1).float()[:, None]
    logvar = torch.log10((x ** 2).sum(-1) / n + 1e-8)
    spec = torch.fft.rfft(x, dim=-1).abs() ** 2
    f = torch.fft.rfftfreq(x.shape[-1], 1.0 / sfreq).to(x.device)
    sig = spec[..., (f >= 1) & (f < 30)].sum(-1) + 1e-8
    noi = spec[..., (f >= 30) & (f < 70)].sum(-1) + 1e-8
    return torch.stack([logvar, 10 * torch.log10(sig / noi)], -1)


def _robust_z(v: torch.Tensor) -> torch.Tensor:
    med = v.median(1, keepdim=True).values
    mad = (v - med).abs().median(1, keepdim=True).values * 1.4826 + 1e-3
    return (v - med) / mad


def quality_weights(q: torch.Tensor) -> torch.Tensor:
    """(B,C,2) -> (B,C) channel weights: down-weight channels with low SNR or outlying variance."""
    w = torch.sigmoid(_robust_z(q[..., 1])) * torch.exp(-F.relu(_robust_z(q[..., 0]).abs() - 2.0))
    return w / w.sum(1, keepdim=True).clamp(min=1e-6)


def quality_summary(q: torch.Tensor) -> torch.Tensor:
    """(B,C,2) -> (B,4): mean/std over channels of [log-variance, SNR]."""
    return torch.cat([q.mean(1), q.std(1)], dim=-1)
