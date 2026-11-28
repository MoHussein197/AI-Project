"""Small CNN-Transformer EEG encoder trained with masked patch reconstruction (self-supervised)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSLEncoder(nn.Module):
    def __init__(self, n_ch=105, patch=50, dim=128, depth=4, heads=4, max_tokens=64,
                 mask_ratio=0.5, dropout=0.1):
        super().__init__()
        self.patch, self.n_ch, self.mask_ratio, self.dim = patch, n_ch, mask_ratio, dim
        self.embed = nn.Conv1d(n_ch, dim, patch, stride=patch)      # spatio-temporal patch embedding
        self.pos = nn.Parameter(torch.zeros(1, max_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_ch * patch)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 64))   # NCE projection

    def _tokens(self, x):
        t = self.embed(x).transpose(1, 2)
        return t + self.pos[:, : t.shape[1]]

    def _valid(self, mask):
        B, T = mask.shape
        return mask.view(B, T // self.patch, self.patch).all(-1)

    def encode(self, x, mask):
        """-> (B, dim) mean over valid tokens."""
        valid = self._valid(mask)
        h = self.norm(self.blocks(self._tokens(x), src_key_padding_mask=~valid))
        v = valid.unsqueeze(-1).to(h.dtype)
        return (h * v).sum(1) / v.sum(1).clamp(min=1)

    def ssl_loss(self, x, mask):
        B, C, T = x.shape
        valid = self._valid(mask)
        tok = self._tokens(x)
        rnd = torch.rand(valid.shape, device=x.device).masked_fill(~valid, 2.0)
        n_mask = (valid.sum(1).float() * self.mask_ratio).ceil().long().clamp(min=1)
        ranks = rnd.argsort(1).argsort(1)
        masked = (ranks < n_mask[:, None]) & valid
        tok = torch.where(masked.unsqueeze(-1), self.mask_token.to(tok.dtype).expand_as(tok), tok)
        h = self.norm(self.blocks(tok, src_key_padding_mask=~valid))
        pred = self.head(h)
        N = T // self.patch
        target = x.view(B, C, N, self.patch).permute(0, 2, 1, 3).reshape(B, N, C * self.patch)
        err = ((pred.float() - target.float()) ** 2).mean(-1)
        return (err * masked).sum() / masked.sum().clamp(min=1)

    @staticmethod
    def augment(x, mask):
        """Random view of the same trial: channel dropout, gain, noise, patch dropout (all label-free)."""
        B, C, T = x.shape
        keep = (torch.rand(B, C, 1, device=x.device) > 0.2).to(x.dtype)
        gain = 0.8 + 0.4 * torch.rand(B, 1, 1, device=x.device)
        out = x * keep * gain + 0.2 * torch.randn_like(x)
        return out * mask[:, None, :].to(x.dtype)

    def nce_loss(self, x, mask, temp=0.1):
        z1 = F.normalize(self.proj(self.encode(self.augment(x, mask), mask)), dim=-1)
        z2 = F.normalize(self.proj(self.encode(self.augment(x, mask), mask)), dim=-1)
        logits = z1 @ z2.T / temp
        y = torch.arange(len(x), device=x.device)
        return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))
