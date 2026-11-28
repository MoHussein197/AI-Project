"""All Phase 4-7 analysis on cached features:
  probes (task / length / optional label files), retrieval (ridge + contrastive, per-trial and
  subject-averaged, with controls), cross-dataset transfer, robustness to degraded EEG.

python -m src.analysis.run_analysis --feat_dir DIR --out results/analysis.json
Needs feat_<enc>_<cond>.npz for conds: clean, purenoise1 (control) and the degradations listed in --conds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.analysis.common import (length_classes, load_feats, load_texts, make_splits, mean_by_sentence,
                                 standardize)
from src.analysis.probes import eval_probe, fit_probe
from src.data.data_loader import sentence_id
from src.retrieval.align import metrics_from_sim, retrieval_metrics, train_aligner
from src.retrieval.text import embed_table

dev = "cuda" if torch.cuda.is_available() else "cpu"
TASK_Y = {"NR": 0, "TSR": 1}


# ------------------------------------------------------------------ labels
def get_labels(meta, name, tr_mask, extra):
    if name == "task":
        return np.array([TASK_Y.get(t, -1) for t in meta["task"]])
    if name == "length":
        return length_classes(meta["nwords"], tr_mask)
    lab = extra[name]                                    # {sentence_id: int}
    return np.array([lab.get(int(s), -1) for s in meta["sid"]])


def probe_names(extra):
    return ["task", "length"] + sorted(extra)


# ------------------------------------------------------------------ retrieval helpers
def ridge_fit(X, Y, lam):
    X = torch.from_numpy(X).double().to(dev)
    Y = torch.from_numpy(Y).double().to(dev)
    ym = Y.mean(0, keepdim=True)
    W = torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1], device=dev, dtype=torch.double), X.T @ (Y - ym))
    return W.float().cpu(), ym.float().cpu()


def ridge_sim(X, W, ym, G):
    P = torch.nn.functional.normalize(torch.from_numpy(X) @ W + ym, dim=-1)
    return P @ torch.nn.functional.normalize(torch.from_numpy(G), dim=-1).T


def gallery(E, sids):
    ids = np.unique(sids)
    return ids, np.stack([E[int(i)] for i in ids])


def ridge_eval(Xtr, Str, Xq, Sq, E, lam, gal_ids, gal_txt, shuffle=False, seed=0):
    Y = np.stack([E[int(s)] for s in Str])
    if shuffle:
        Y = Y[np.random.default_rng(seed).permutation(len(Y))]
    W, ym = ridge_fit(Xtr, Y, lam)
    out = {"trial": metrics_from_sim(ridge_sim(Xq, W, ym, gal_txt), Sq, gal_ids)}
    Xa, Sa = mean_by_sentence(Xq, Sq)
    out["subject_avg"] = metrics_from_sim(ridge_sim(Xa, W, ym, gal_txt), Sa, gal_ids)
    return out


def best_lambda(Xtr, Str, Xva, Sva, E, gal_ids, gal_txt):
    best, lam_best = -1, 1e3
    for lam in (1, 1e1, 1e2, 1e3, 1e4, 1e5):
        Y = np.stack([E[int(s)] for s in Str])
        W, ym = ridge_fit(Xtr, Y, lam)
        m = metrics_from_sim(ridge_sim(Xva, W, ym, gal_txt), Sva, gal_ids)["mrr"]
        if m > best:
            best, lam_best = m, lam
    return lam_best


# ------------------------------------------------------------------ sections
def section_probes(F, S, extra):
    m = F["meta"]
    out = {}
    tr, te = S["A_train"], S["A_test"]
    for name in probe_names(extra):
        y = get_labels(m, name, tr, extra)
        ok_tr, ok_te = tr & (y >= 0), te & (y >= 0)
        if len(np.unique(y[ok_tr])) < 2 or ok_te.sum() < 10:
            continue
        mod = fit_probe(F["feats"][ok_tr], y[ok_tr])
        out[name] = eval_probe(mod, F["feats"][ok_te], y[ok_te])
        if "noise_feats" in F:                           # input-noise control
            out[name]["noise_input_bal_acc"] = eval_probe(mod, F["noise_feats"][ok_te], y[ok_te])["bal_acc"]
    return out


def section_retrieval(F, S, E, contrastive=True, epochs=40):
    m = F["meta"]
    out = {}
    for proto in ("A", "B"):
        tr, va, te = S[f"{proto}_train"], S[f"{proto}_val"], S[f"{proto}_test"]
        Xtr, Xva, Xte = standardize(F["feats"][tr], F["feats"][va], F["feats"][te])
        Xnz = ((F["noise_feats"][te] - F["feats"][tr].mean(0)) / (F["feats"][tr].std(0) + 1e-6)).astype(np.float32) if "noise_feats" in F else None
        Str, Sva, Ste = m["sid"][tr], m["sid"][va], m["sid"][te]
        vg_ids, vg_txt = gallery(E, Sva)
        tg_ids, tg_txt = gallery(E, Ste)
        r = {}
        lam = best_lambda(Xtr, Str, Xva, Sva, E, vg_ids, vg_txt)
        r["ridge_lambda"] = lam
        r["ridge"] = ridge_eval(Xtr, Str, Xte, Ste, E, lam, tg_ids, tg_txt)
        r["ridge_shuffled"] = ridge_eval(Xtr, Str, Xte, Ste, E, lam, tg_ids, tg_txt, shuffle=True)
        if Xnz is not None:
            r["ridge_noise_input"] = ridge_eval(Xtr, Str, Xnz, Ste, E, lam, tg_ids, tg_txt)
        if contrastive:
            tr_txt = {int(i): E[int(i)] for i in np.unique(Str)}
            model, _ = train_aligner(Xtr, Str, tr_txt, Xva, Sva, vg_ids, vg_txt, dev, epochs=epochs, verbose=False)
            c = {"trial": retrieval_metrics(model, Xte, Ste, tg_ids, tg_txt, dev)}
            Xa, Sa = mean_by_sentence(Xte, Ste)
            c["subject_avg"] = retrieval_metrics(model, Xa, Sa, tg_ids, tg_txt, dev)
            if Xnz is not None:
                c["noise_input"] = retrieval_metrics(model, Xnz, Ste, tg_ids, tg_txt, dev)
            r["contrastive"] = c
        out[proto] = r
    return out


def section_transfer(F, S, E, extra):
    """Train on one dataset's train subjects, test on ALL subjects of the other (and in-domain reference)."""
    m = F["meta"]
    out = {}
    for src, tgt in (("zuco1", "zuco2"), ("zuco2", "zuco1")):
        r = {}
        s_tr = (m["dataset"] == src) & S["B_train"]
        s_te_in = (m["dataset"] == src) & S["B_test"]
        t_all = m["dataset"] == tgt
        if s_tr.sum() == 0 or t_all.sum() == 0:
            continue
        for name in probe_names(extra):
            y = get_labels(m, name, s_tr, extra)
            if name == "length":                          # keep edges from the source train rows
                y = length_classes(m["nwords"], s_tr)
            a, b = s_tr & (y >= 0), t_all & (y >= 0)
            if len(np.unique(y[a])) < 2 or b.sum() < 10:
                continue
            mod = fit_probe(F["feats"][a], y[a])
            r[f"probe_{name}"] = {"cross": eval_probe(mod, F["feats"][b], y[b])}
            c = s_te_in & (y >= 0)
            if c.sum() >= 10:
                r[f"probe_{name}"]["in_domain"] = eval_probe(mod, F["feats"][c], y[c])
        Xtr, Xte, Xin = standardize(F["feats"][s_tr], F["feats"][t_all], F["feats"][s_te_in])
        Str, Ste, Sin = m["sid"][s_tr], m["sid"][t_all], m["sid"][s_te_in]
        va = (m["dataset"] == src) & S["B_val"]
        Xva = ((F["feats"][va] - F["feats"][s_tr].mean(0)) / (F["feats"][s_tr].std(0) + 1e-6)).astype(np.float32)
        vg_ids, vg_txt = gallery(E, m["sid"][va])
        lam = best_lambda(Xtr, Str, Xva, m["sid"][va], E, vg_ids, vg_txt)
        tg_ids, tg_txt = gallery(E, Ste)
        r["retrieval_ridge_cross"] = ridge_eval(Xtr, Str, Xte, Ste, E, lam, tg_ids, tg_txt)
        r["retrieval_ridge_cross_shuffled"] = ridge_eval(Xtr, Str, Xte, Ste, E, lam, tg_ids, tg_txt, shuffle=True)
        ig_ids, ig_txt = gallery(E, Sin)
        r["retrieval_ridge_in_domain"] = ridge_eval(Xtr, Str, Xin, Sin, E, lam, ig_ids, ig_txt)
        out[f"{src}->{tgt}"] = r
    return out


def section_robust(base, enc, conds, S, meta, extra):
    """Clean-trained vs augmentation-trained (+quality summary) probes, tested under each degradation."""
    F = {c: load_feats(base, enc, c) for c in ["clean"] + conds}
    tr, te = S["A_train"], S["A_test"]
    out = {}
    mu, sd = F["clean"]["feats"][tr].mean(0), F["clean"]["feats"][tr].std(0) + 1e-6
    qm, qs = F["clean"]["qsum"][tr].mean(0), F["clean"]["qsum"][tr].std(0) + 1e-6
    for name in [n for n in probe_names(extra)]:
        y = get_labels(meta, name, tr, extra)
        ok_tr, ok_te = tr & (y >= 0), te & (y >= 0)
        if len(np.unique(y[ok_tr])) < 2 or ok_te.sum() < 10:
            continue
        std_mod = fit_probe(F["clean"]["feats"][ok_tr], y[ok_tr])
        Xa = np.concatenate([F[c]["feats"][ok_tr] for c in F]); ya = np.concatenate([y[ok_tr]] * len(F))
        Qa = np.concatenate([(F[c]["qsum"][ok_tr] - qm) / qs for c in F])
        aug_mod = fit_probe(Xa, ya)
        augq_mod = fit_probe(np.concatenate([(Xa - mu) / sd, Qa], 1), ya)
        res = {}
        for c in F:
            X, Q = F[c]["feats"][ok_te], (F[c]["qsum"][ok_te] - qm) / qs
            Xc = F["clean"]["feats"][ok_te]
            cos = float((((X - mu) / sd) * ((Xc - mu) / sd)).sum(1).mean() /
                        (np.linalg.norm((X - mu) / sd, axis=1) * np.linalg.norm((Xc - mu) / sd, axis=1)).mean())
            res[c] = {"std": eval_probe(std_mod, X, y[ok_te])["bal_acc"],
                      "aug": eval_probe(aug_mod, X, y[ok_te])["bal_acc"],
                      "aug_qsum": eval_probe(augq_mod, np.concatenate([(X - mu) / sd, Q], 1), y[ok_te])["bal_acc"],
                      "feature_cosine_to_clean": cos}
        out[name] = res
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoders", nargs="+", default=["cbramod", "cbramod_random", "bandpower", "ssl", "ssl_random"])
    ap.add_argument("--robust_encoders", nargs="+", default=["cbramod", "cbramod_qw", "bandpower"])
    ap.add_argument("--conds", nargs="+", default=["noise:1.0", "chdrop:0.3", "burst:0.3"])
    ap.add_argument("--labels_json", default=None, help='{"probe": {"sentence text": int_label}}')
    ap.add_argument("--no_contrastive", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    base = a.feat_dir
    texts = load_texts(base)
    E = embed_table(texts, device=dev)
    extra = {}
    if a.labels_json:
        for k, d in json.load(open(a.labels_json)).items():
            extra[k] = {sentence_id(t): int(v) for t, v in d.items()}

    res = {"probes": {}, "retrieval": {}, "transfer": {}, "robustness": {}}
    S = None
    for enc in a.encoders:
        try:
            clean = load_feats(base, enc)
        except FileNotFoundError:
            print("skip (no features):", enc)
            continue
        meta = {k: clean[k] for k in ("sid", "subject", "dataset", "task", "nwords", "vlen")}
        if S is None:
            S = make_splits(meta, a.seed)
            res["splits"] = S["subjects"]
        F = {"feats": clean["feats"], "meta": meta}
        try:
            F["noise_feats"] = load_feats(base, enc, "purenoise:1")["feats"]
        except FileNotFoundError:
            pass
        print("==", enc)
        res["probes"][enc] = section_probes(F, S, extra)
        res["retrieval"][enc] = section_retrieval(F, S, E, contrastive=not a.no_contrastive)
        res["transfer"][enc] = section_transfer(F, S, E, extra)
    for enc in a.robust_encoders:
        try:
            meta = {k: load_feats(base, enc)[k] for k in ("sid", "subject", "dataset", "task", "nwords", "vlen")}
            res["robustness"][enc] = section_robust(base, enc, a.conds, S, meta, extra)
        except FileNotFoundError as e:
            print("skip robustness:", enc, e)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
