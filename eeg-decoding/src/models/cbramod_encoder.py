"""Frozen pretrained CBraMod (Wang et al., ICLR 2025) as a feature extractor for 105-channel ZuCo EEG.

Input (B,C,T) at 200 Hz is cut into 1 s patches (B,C,T/200,200). CBraMod has no padding mask, so valid
patches are selected when pooling. Feature = [mean, std] over (channels x valid patches) -> 400-d.
Weights: HF hub 'weighting666/CBraMod' / pretrained_weights.pth (loaded with weights_only=True).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.cbramod.cbramod import CBraMod
from src.quality import channel_quality, quality_weights


def load_cbramod(path: str | None = None, device="cpu", pretrained: bool = True) -> CBraMod:
    model = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
    if pretrained:
        if path is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download("weighting666/CBraMod", "pretrained_weights.pth")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


class CBraModFeatures(nn.Module):
    def __init__(self, model: CBraMod, patch: int = 200, quality_weighted: bool = False):
        super().__init__()
        self.m, self.patch, self.qw = model, patch, quality_weighted

    @torch.no_grad()
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        N = T // self.patch
        valid = mask.view(B, N, self.patch).all(-1)                    # (B,N)
        valid[:, 0] = True                                             # never an empty sample
        # Scale z-scored EEG to the microvolt-ish range CBraMod was pretrained on (divided by 100 there).
        h = self.m(x.view(B, C, N, self.patch).float() * 0.1)          # (B,C,N,200)
        v = valid[:, None, :, None].to(h.dtype)
        if self.qw:                                                    # quality-aware channel pooling
            v = v * quality_weights(channel_quality(x, mask))[:, :, None, None].to(h.dtype) * C
        cnt = v.sum((1, 2)).clamp(min=1e-6)                            # (B,1)
        mean = (h * v).sum((1, 2)) / cnt
        var = (((h - mean[:, None, None, :]) ** 2) * v).sum((1, 2)) / cnt
        return torch.cat([mean, var.sqrt()], dim=-1)
