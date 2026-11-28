"""Handcrafted baseline: log band power per channel (delta/theta/alpha/beta/gamma)."""
from __future__ import annotations

import torch

BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 70))


@torch.no_grad()
def bandpower(x: torch.Tensor, mask: torch.Tensor, sfreq: float = 200.0) -> torch.Tensor:
    """x (B,C,T) zero-padded, mask (B,T) -> (B, C*5) log10 band power."""
    n_valid = mask.sum(1).clamp(min=1).float()[:, None, None]
    spec = torch.fft.rfft(x.float(), dim=-1).abs() ** 2 / n_valid
    freqs = torch.fft.rfftfreq(x.shape[-1], d=1.0 / sfreq).to(x.device)
    out = [spec[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in BANDS]
    return torch.log10(torch.stack(out, -1) + 1e-8).flatten(1)
