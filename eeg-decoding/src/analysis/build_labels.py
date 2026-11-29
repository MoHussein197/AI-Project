"""Build extra probe labels (sentiment, relation type) from the ZuCo1 task_materials CSVs.

Output JSON: {"sentiment": {sentence text: 0/1/2}, "relation": {sentence text: class id}}
Only sentences that also occur in the cached EEG (sentences.json) are reported as matched.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.data_loader import sentence_id
from src.data.zuco_io import _clean_text


def _find(root, name):
    hits = [p for p in Path(root).rglob(name)]
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def _read(path, sent_col):
    """CSV reader tolerant to unquoted commas inside the sentence column."""
    import csv
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        text = f.read()
    first = text.split("\n", 1)[0]
    delim = ";" if first.count(";") > first.count(",") else ","
    rows = list(csv.reader(text.splitlines(), delimiter=delim))
    clean = lambda h: h.strip().strip('"').lstrip("\ufeff").strip().lower()
    k0 = next((i for i, r in enumerate(rows[:10]) if sent_col in [clean(h) for h in r]), None)
    if k0 is None:
        raise ValueError(f"{path}: no header with '{sent_col}' in first rows: {rows[:3]}")
    hdr = [clean(h) for h in rows[k0]]
    rows = rows[k0:]
    n = len(hdr)
    si = hdr.index(sent_col)
    out = []
    for r in rows[1:]:
        if len(r) > n:
            k = len(r) - n
            r = r[:si] + [",".join(r[si:si + k + 1])] + r[si + k + 1:]
        if len(r) == n:
            out.append(r)
    return pd.DataFrame(out, columns=hdr).replace("", pd.NA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zuco1_root", required=True)
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_class", type=int, default=20, help="drop relation classes with fewer sentences")
    a = ap.parse_args()

    known = {int(k) for k in json.load(open(Path(a.feat_dir) / "sentences.json"))}
    out = {}

    s = _read(_find(a.zuco1_root, "sentiment_labels_task1.csv"), "sentence")
    s["sentiment_label"] = pd.to_numeric(s["sentiment_label"], errors="coerce")
    s = s[s["sentiment_label"].notna() & s["control"].isna()]
    out["sentiment"] = {_clean_text(str(t)): int(float(v)) + 1 for t, v in zip(s["sentence"], s["sentiment_label"])}

    rel = {}
    r2 = _read(_find(a.zuco1_root, "relations_labels_task2.csv"), "sentence")
    r2 = r2[r2["control"].isna()]
    for t, v in zip(r2["sentence"], r2["relation_types"]):
        if isinstance(v, str) and "," not in v and ";" not in v:          # single-label only
            rel[_clean_text(str(t))] = v.strip()
    r3 = _read(_find(a.zuco1_root, "relations_labels_task3.csv"), "sentence")
    r3 = r3[r3["relation-type"].notna() & (r3["relation-type"] != "CONTROL")]
    for t, v in zip(r3["sentence"], r3["relation-type"]):
        if isinstance(v, str):
            rel.setdefault(_clean_text(str(t)), v.strip())
    counts = pd.Series(list(rel.values())).value_counts()
    keep = {c: i for i, c in enumerate(counts[counts >= a.min_class].index)}
    out["relation"] = {t: keep[v] for t, v in rel.items() if v in keep}
    print("relation classes:", keep)

    for k, d in out.items():
        m = sum(sentence_id(t) in known for t in d)
        print(f"{k}: {len(d)} labelled sentences, {m} found in cached EEG, classes={sorted(set(d.values()))}")
    Path(a.out).write_text(json.dumps(out))
    print("saved", a.out)


if __name__ == "__main__":
    main()
