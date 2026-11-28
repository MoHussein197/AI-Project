"""Extract and cache encoder features for EVERY trial (all subjects, both datasets), optionally degraded.

python -m src.experiments.extract_all --encoder cbramod --degrade noise:1.0 --out_dir /content/drive/MyDrive/eeg_feats
Writes <out_dir>/feat_<encoder>_<cond>.npz (+ sentences.json once). All later analysis runs on these files.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.data.data_loader import (ZuCoEEGDataset, _make_loader, build_arg_parser, build_cache,
                                  config_from_args)
from src.degrade import make_degrader
from src.experiments.run_retrieval import get_encoder
from src.features import extract
from src.utils.seed import set_seed


def main():
    p = build_arg_parser()
    p.set_defaults(batch_size=64, num_workers=2)
    p.add_argument("--encoder", required=True,
                   choices=["bandpower", "ssl", "ssl_random", "cbramod", "cbramod_random", "cbramod_qw"])
    p.add_argument("--ckpt", default=None)
    p.add_argument("--degrade", default="clean")
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    cfg = config_from_args(a)
    set_seed(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.degrade.replace(":", "")
    f = out / f"feat_{a.encoder}_{tag}.npz"
    if f.exists():
        print("exists, skipping", f)
        return
    entries = [e for d in cfg.datasets for e in build_cache(cfg, d)]
    ds = ZuCoEEGDataset(entries, {e.subject for e in entries})
    loader = _make_loader(ds, cfg, train=False)
    enc = get_encoder(a.encoder, a.ckpt, dev)
    res = extract(enc, loader, dev, degrade=make_degrader(a.degrade))
    np.savez_compressed(f, **res)
    sj = out / "sentences.json"
    if not sj.exists():
        json.dump({str(i): t for i, t in ds.sentence_table().items()}, open(sj, "w"))
    print(f"saved {f}  feats {res['feats'].shape}")


if __name__ == "__main__":
    main()
