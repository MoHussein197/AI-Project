"""Self-supervised masked-reconstruction pre-training on the TRAIN split of ZuCo (no text, no test subjects).

python -m src.experiments.train_ssl --data_root /content/drive/MyDrive --cache_dir .../eeg_cache \
    --ckpt_dir /content/drive/MyDrive/eeg_ckpt --epochs 30
"""
from __future__ import annotations

import time
from pathlib import Path

import torch

from src.data.data_loader import build_arg_parser, build_dataloaders, config_from_args
from src.models.ssl_encoder import SSLEncoder
from src.utils.seed import set_seed


def main():
    p = build_arg_parser()
    p.set_defaults(split_mode="subject_sentence")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--ckpt_name", default="ssl_v3.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--mask_ratio", type=float, default=0.6)
    p.add_argument("--patch", type=int, default=100)
    p.add_argument("--nce_weight", type=float, default=1.0)
    p.add_argument("--max_batches", type=int, default=0, help="debug: limit batches per epoch")
    a = p.parse_args()
    cfg = config_from_args(a)
    set_seed(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = build_dataloaders(cfg)
    model = SSLEncoder(dim=a.dim, depth=a.depth, patch=a.patch, mask_ratio=a.mask_ratio).to(dev)
    print("params (M):", sum(q.numel() for q in model.parameters()) / 1e6)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    total = a.epochs * len(bundle.loaders["train"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    ck = Path(a.ckpt_dir) / a.ckpt_name
    ck.parent.mkdir(parents=True, exist_ok=True)
    start, hist = 0, []
    if ck.exists():                                     # resume after a Colab disconnect
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        start, hist = s["epoch"], s["hist"]
        print("resumed from epoch", start)

    def run(loader, train):
        model.train(train)
        tot, n = 0.0, 0
        for i, b in enumerate(loader):
            if a.max_batches and i >= a.max_batches:
                break
            x, m = b["eeg"].to(dev), b["mask"].to(dev)
            with torch.set_grad_enabled(train), torch.autocast(dev, enabled=dev == "cuda"):
                loss = model.ssl_loss(x, m)
                if a.nce_weight > 0:
                    loss = loss + a.nce_weight * model.nce_loss(x, m)
            if train:
                opt.zero_grad(); scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
        return tot / max(n, 1)

    for ep in range(start, a.epochs):
        t0 = time.time()
        tr, va = run(bundle.loaders["train"], True), run(bundle.loaders["val"], False)
        hist.append({"epoch": ep + 1, "train": tr, "val": va})
        print(f"epoch {ep+1}/{a.epochs} train {tr:.4f} val {va:.4f} ({time.time()-t0:.0f}s)")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep + 1, "hist": hist, "args": vars(a)}, ck)
    print("saved", ck)


if __name__ == "__main__":
    main()
