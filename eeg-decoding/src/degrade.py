"""Controlled signal degradations applied to the (z-scored) model input.

spec strings:  clean | noise:<std> | chdrop:<frac> | burst:<frac>
  noise:s   add white Gaussian noise of std s (signal std = 1  ->  s=1 is 0 dB SNR)
  chdrop:p  zero out a random fraction p of channels (bad / disconnected electrodes)
  purenoise:_  replace the EEG entirely by N(0,1) noise (input control: decoding must fail)
  burst:p   a random fraction p of channels gets a 1 s, 8-sigma artifact burst (muscle/electrode pop)
"""
from __future__ import annotations

import torch


def make_degrader(spec: str, seed: int = 123):
    if spec in ("clean", "none", ""):
        return None
    kind, _, val = spec.partition(":")
    val = float(val)
    state = {}

    def gen(dev):
        if "g" not in state:
            state["g"] = torch.Generator(device=dev).manual_seed(seed)
        return state["g"]

    def fn(x, mask, quality=None):
        g = gen(x.device)
        B, C, T = x.shape
        m = mask[:, None, :].to(x.dtype)
        if kind == "noise":
            return (x + val * torch.randn(x.shape, generator=g, device=x.device)) * m
        if kind == "purenoise":
            return torch.randn(x.shape, generator=g, device=x.device) * m
        if kind == "chdrop":
            keep = (torch.rand(B, C, 1, generator=g, device=x.device) >= val).to(x.dtype)
            return x * keep
        if kind == "burst":
            hit = (torch.rand(B, C, 1, generator=g, device=x.device) < val).to(x.dtype)
            start = (torch.rand(B, 1, 1, generator=g, device=x.device) * max(T - 200, 1)).long()
            t = torch.arange(T, device=x.device)[None, None, :]
            win = ((t >= start) & (t < start + 200)).to(x.dtype)
            return (x + 8.0 * hit * win * torch.randn(x.shape, generator=g, device=x.device)) * m
        raise ValueError(spec)

    return fn
