"""Small CNN-Transformer EEG encoder, self-supervised (v3).

Objectives (both label-free, no text, train split only):
  1. Block-masked prediction: mask contiguous ~1 s blocks (60 %) and predict the standardised log band
     power (delta..gamma, per channel) of the masked tokens. Smoother and more predictable than raw samples.
  2. Temporal-window contrast: two disjoint time windows (first / last half) of the SAME trial are positives,
     other trials in the batch are negatives.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.baseline import BANDS


class SSLEncoder(nn.Module):
    def __init__(self, n_ch=105, patch=100, dim=128, depth=4, heads=4, max_tokens=64,
                 mask_ratio=0.6, block=2, dropout=0.1, sfreq=200.0):
        super().__init__()
        self.patch, self.n_ch, self.mask_ratio, self.block, self.dim, self.sfreq = patch, n_ch, mask_ratio, block, dim, sfreq
        self.embed = nn.Conv1d(n_ch, dim, patch, stride=patch)      # spatio-temporal patch embedding
        self.pos = nn.Parameter(torch.zeros(1, max_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_ch * len(BANDS))
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 64))

    # ------------------------------------------------------------------ helpers
    def _tokens(self, x):
        t = self.embed(x).transpose(1, 2)
        return t + self.pos[:, : t.shape[1]]

    def _valid(self, mask):
        B, T = mask.shape
        return mask.view(B, T // self.patch, self.patch).all(-1)

    def _pool(self, h, valid):
        v = valid.unsqueeze(-1).to(h.dtype)
        return (h * v).sum(1) / v.sum(1).clamp(min=1)

    def encode_tok(self, x, valid):
        h = self.norm(self.blocks(self._tokens(x), src_key_padding_mask=~valid))
        return self._pool(h, valid)

    def encode(self, x, mask):
        """-> (B, dim) mean over valid tokens."""
        return self.encode_tok(x, self._valid(mask))

    def band_target(self, x):
        B, C, T = x.shape
        N = T // self.patch
        p = x.view(B, C, N, self.patch).float()
        spec = torch.fft.rfft(p, dim=-1).abs() ** 2 / self.patch
        f = torch.fft.rfftfreq(self.patch, 1.0 / self.sfreq).to(x.device)
        out = [spec[..., (f >= lo) & (f < hi)].mean(-1) for lo, hi in BANDS]
        return torch.log10(torch.stack(out, -1) + 1e-6).permute(0, 2, 1, 3).reshape(B, N, C * len(BANDS))

    # ------------------------------------------------------------------ objectives
    def ssl_loss(self, x, mask):
        B, C, T = x.shape
        valid = self._valid(mask)
        N = valid.shape[1]
        nb = N // self.block
        bvalid = valid[:, : nb * self.block].view(B, nb, self.block).all(-1)
        rnd = torch.rand(bvalid.shape, device=x.device).masked_fill(~bvalid, 2.0)
        n_mask = (bvalid.sum(1).float() * self.mask_ratio).ceil().long().clamp(min=1)
        mb = (rnd.argsort(1).argsort(1) < n_mask[:, None]) & bvalid
        masked = torch.zeros_like(valid)
        masked[:, : nb * self.block] = mb.repeat_interleave(self.block, 1)
        masked &= valid

        tok = self._tokens(x)
        tok = torch.where(masked.unsqueeze(-1), self.mask_token.to(tok.dtype).expand_as(tok), tok)
        h = self.norm(self.blocks(tok, src_key_padding_mask=~valid))
        pred = self.head(h).float()

        tgt = self.band_target(x)
        vm = valid.unsqueeze(-1).float()
        cnt = vm.sum().clamp(min=1)
        mu = (tgt * vm).sum((0, 1)) / cnt
        sd = (((tgt - mu) ** 2 * vm).sum((0, 1)) / cnt).sqrt() + 1e-3
        err = ((pred - (tgt - mu) / sd) ** 2).mean(-1)
        return (err * masked).sum() / masked.sum().clamp(min=1)

    @staticmethod
    def augment(x, mask):
        B, C, T = x.shape
        keep = (torch.rand(B, C, 1, device=x.device) > 0.2).to(x.dtype)
        gain = 0.8 + 0.4 * torch.rand(B, 1, 1, device=x.device)
        return (x * keep * gain + 0.2 * torch.randn_like(x)) * mask[:, None, :].to(x.dtype)

    def nce_loss(self, x, mask, temp=0.1):
        valid = self._valid(mask)
        N = valid.shape[1]
        nv = valid.sum(1)
        idx = torch.arange(N, device=x.device)[None]
        half = (nv // 2).clamp(min=1)[:, None]
        v1 = valid & (idx < half)
        v2 = valid & (idx >= nv[:, None] - half)
        z1 = F.normalize(self.proj(self.encode_tok(self.augment(x, mask), v1)), dim=-1)
        z2 = F.normalize(self.proj(self.encode_tok(self.augment(x, mask), v2)), dim=-1)
        logits = z1 @ z2.T / temp
        y = torch.arange(len(x), device=x.device)
        return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))
