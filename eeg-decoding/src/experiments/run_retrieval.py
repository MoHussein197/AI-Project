"""EEG -> sentence retrieval with a given encoder, plus noise-input and shuffled-label controls.

python -m src.experiments.run_retrieval --encoder bandpower|ssl|ssl_random [--ckpt PATH] --out results/x.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.data.data_loader import build_arg_parser, build_dataloaders, config_from_args
from src.features import extract
from src.models.baseline import bandpower
from src.models.ssl_encoder import SSLEncoder
from src.retrieval.align import retrieval_metrics, train_aligner
from src.retrieval.text import embed_table
from src.utils.seed import set_seed


def get_encoder(name, ckpt, dev):
    if name == "bandpower":
        return lambda x, m: bandpower(x, m)
    if name in ("cbramod", "cbramod_random", "cbramod_qw"):
        from src.models.cbramod_encoder import CBraModFeatures, load_cbramod
        return CBraModFeatures(load_cbramod(ckpt, dev, pretrained=name != "cbramod_random"),
                               quality_weighted=name == "cbramod_qw")
    model = SSLEncoder()
    if name == "ssl":
        s = torch.load(ckpt, map_location=dev)
        a = s["args"]
        model = SSLEncoder(dim=a["dim"], depth=a["depth"], patch=a.get("patch", 50))
        model.load_state_dict(s["model"])
    elif name != "ssl_random":
        raise ValueError(name)
    model.to(dev).eval()
    return lambda x, m: model.encode(x, m)


def main():
    p = build_arg_parser()
    p.set_defaults(split_mode="subject_sentence", num_workers=2, batch_size=64)
    p.add_argument("--encoder", choices=["bandpower", "ssl", "ssl_random", "cbramod", "cbramod_random", "cbramod_qw"], required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=60)
    a = p.parse_args()
    cfg = config_from_args(a)
    set_seed(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = build_dataloaders(cfg)
    enc = get_encoder(a.encoder, a.ckpt, dev)

    feats = {k: extract(enc, bundle.loaders[k], dev) for k in ("train", "val", "test")}
    noise_test = extract(enc, bundle.loaders["test"], dev, noise=True)
    mu, sd = feats["train"]["feats"].mean(0), feats["train"]["feats"].std(0) + 1e-6
    z = lambda d: ((d["feats"] - mu) / sd).astype(np.float32)

    table = {}
    for ds in bundle.datasets.values():
        table.update(ds.sentence_table())
    txt = embed_table(table, device=dev)
    gal = lambda k: (np.array(sorted(bundle.datasets[k].sentence_table())),
                     np.stack([txt[i] for i in sorted(bundle.datasets[k].sentence_table())]))
    (vg_ids, vg_txt), (tg_ids, tg_txt) = gal("val"), gal("test")
    tr_txt = {int(i): txt[int(i)] for i in np.unique(feats["train"]["sid"])}

    res = {"encoder": a.encoder, "split_mode": cfg.split_mode, "subjects": bundle.split_subjects}
    for name, shuf in (("real", False), ("shuffled_labels", True)):
        model, best = train_aligner(z(feats["train"]), feats["train"]["sid"], tr_txt,
                                    z(feats["val"]), feats["val"]["sid"], vg_ids, vg_txt, dev,
                                    epochs=a.epochs, seed=cfg.seed, shuffle_labels=shuf, verbose=not shuf)
        res[f"{name}_val_mrr"] = best
        res[f"{name}_test"] = retrieval_metrics(model, z(feats["test"]), feats["test"]["sid"], tg_ids, tg_txt, dev)
        if name == "real":
            res["noise_input_test"] = retrieval_metrics(model, z(noise_test), feats["test"]["sid"], tg_ids, tg_txt, dev)
            for d in sorted(set(feats["test"]["dataset"])):          # per-dataset breakdown
                i = feats["test"]["dataset"] == d
                gi = np.unique(feats["test"]["sid"][i])
                sel = np.isin(tg_ids, gi)
                res[f"real_test_{d}"] = retrieval_metrics(model, z(feats["test"])[i], feats["test"]["sid"][i],
                                                          tg_ids[sel], tg_txt[sel], dev)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    for k in ("real_test", "noise_input_test", "shuffled_labels_test"):
        r = res[k]; print(f"{k:22s} top1 {r['top1']:.3f} top5 {r['top5']:.3f} MRR {r['mrr']:.3f} (chance top1 {r['chance_top1']:.4f})")


if __name__ == "__main__":
    main()
