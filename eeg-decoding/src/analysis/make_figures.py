"""Figures from results/analysis.json -> results/figs/*.png"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
r = json.load(open(res / "analysis.json"))
out = res / "figs"; out.mkdir(exist_ok=True)
ENC = ["bandpower", "ssl_random", "ssl", "cbramod_random", "cbramod"]
COL = {"bandpower": "#8c8c8c", "ssl_random": "#9ecae1", "ssl": "#2171b5", "cbramod_random": "#fdae6b", "cbramod": "#d94801"}

# 1. probes (balanced accuracy, protocol A test = unseen subjects AND sentences)
probes = ["task", "length", "sentiment", "relation"]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for a, p in zip(ax, probes):
    v = [r["probes"][e][p]["bal_acc"] for e in ENC]
    n = [r["probes"][e][p].get("noise_input_bal_acc", np.nan) for e in ENC]
    x = np.arange(len(ENC))
    a.bar(x - .2, v, .4, color=[COL[e] for e in ENC], label="real EEG")
    a.bar(x + .2, n, .4, color="white", edgecolor=[COL[e] for e in ENC], hatch="//", label="pure-noise input")
    a.axhline(r["probes"][ENC[0]][p]["chance_bal_acc"], color="k", ls="--", lw=1)
    a.set_title(p); a.set_xticks(x); a.set_xticklabels(ENC, rotation=60, ha="right", fontsize=8)
    a.set_ylim(0, 0.8)
ax[0].set_ylabel("balanced accuracy"); ax[0].legend(fontsize=7)
fig.suptitle("Linear probes on frozen features (dashed = chance)"); fig.tight_layout()
fig.savefig(out / "probes.png", dpi=150); plt.close(fig)

# 2. retrieval MRR vs chance
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for a, proto in zip(ax, "AB"):
    x = np.arange(len(ENC))
    for i, (k, lab) in enumerate([("ridge", "ridge"), ("ridge_shuffled", "ridge, shuffled labels"), ("ridge_noise_input", "ridge, noise input")]):
        a.bar(x + (i - 1) * .27, [r["retrieval"][e][proto][k]["trial"]["mrr"] for e in ENC], .27, label=lab)
    a.set_xticks(x); a.set_xticklabels(ENC, rotation=60, ha="right", fontsize=8)
    a.set_title(f"Protocol {proto} ({'subject+sentence disjoint' if proto == 'A' else 'subject disjoint'})")
ax[0].set_ylabel("MRR (trial-level)"); ax[1].legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(out / "retrieval.png", dpi=150); plt.close(fig)

# 3. robustness: task probe
conds = ["clean", "noise:1.0", "chdrop:0.3", "burst:0.3"]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for a, e in zip(ax, ["cbramod", "cbramod_qw", "bandpower"]):
    x = np.arange(len(conds))
    for i, (k, lab) in enumerate([("std", "standard probe"), ("aug", "aug-trained"), ("aug_qsum", "aug + quality vector")]):
        a.bar(x + (i - 1) * .27, [r["robustness"][e]["task"][c][k] for c in conds], .27, label=lab)
    a.axhline(.5, color="k", ls="--", lw=1); a.set_title(e)
    a.set_xticks(x); a.set_xticklabels(conds, rotation=30, ha="right", fontsize=8)
ax[0].set_ylabel("task probe, balanced acc"); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(out / "robustness.png", dpi=150); plt.close(fig)

# 4. transfer: task probe cross vs in-domain
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for a, d in zip(ax, ["zuco1->zuco2", "zuco2->zuco1"]):
    x = np.arange(len(ENC))
    a.bar(x - .2, [r["transfer"][e][d]["probe_task"]["cross"]["bal_acc"] for e in ENC], .4, label="cross-dataset")
    a.bar(x + .2, [r["transfer"][e][d]["probe_task"]["in_domain"]["bal_acc"] for e in ENC], .4, label="in-domain (unseen subjects)")
    a.axhline(.5, color="k", ls="--", lw=1); a.set_title("train " + d.replace("->", " -> test "))
    a.set_xticks(x); a.set_xticklabels(ENC, rotation=60, ha="right", fontsize=8)
ax[0].set_ylabel("task probe, balanced acc"); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(out / "transfer.png", dpi=150); plt.close(fig)
print("figures ->", out)
