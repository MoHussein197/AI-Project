"""Parsers for ZuCo 1.0 / 2.0.

Supported inputs
----------------
* ``results<SUBJ>_<TASK>.mat``  -- ZuCo preprocessed MATLAB files (v7.3/HDF5 or
  legacy v5) holding a ``sentenceData`` struct array with (at least) the fields
  ``content`` (sentence text) and ``rawData`` (105 ch x T samples, 500 Hz).
* ``<SUBJ>_<TASK>-epo.fif``     -- MNE Epochs, one epoch per sentence. Sentence
  text is read from ``epochs.metadata['sentence']`` or from a sidecar
  ``<SUBJ>_<TASK>_sentences.json`` (list of strings). Data are assumed to be in
  volts (MNE convention) and are converted to microvolts.

Layout assumed: any directory tree under ``data/raw/zuco1`` or ``data/raw/zuco2``
(files are found recursively).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

ZUCO_SFREQ = 500.0
ZUCO_N_CHANNELS = 105

_MAT_RE = re.compile(r"^results([A-Za-z0-9]+)_(SR|NR|TSR)\.mat$")
_FIF_RE = re.compile(r"^([A-Za-z0-9]+)_(SR|NR|TSR)-epo\.fif$")


@dataclass
class SentenceRecord:
    dataset: str          # "zuco1" | "zuco2"
    subject: str
    task: str             # "SR" | "NR" | "TSR"
    sent_idx: int
    text: str
    eeg: np.ndarray       # (C, T) float32, microvolts, at `sfreq`
    sfreq: float


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def discover_files(root: str | Path, tasks: Optional[Sequence[str]] = None
                   ) -> List[Tuple[str, str, Path]]:
    """Return sorted [(subject, task, path)], de-duplicated (.mat preferred)."""
    found = {}
    for p in sorted(Path(root).rglob("*")):
        m = _MAT_RE.match(p.name) or _FIF_RE.match(p.name)
        if not m:
            continue
        subj, task = m.group(1), m.group(2)
        if tasks is not None and task not in tasks:
            continue
        found.setdefault((subj, task), p)
    return [(s, t, p) for (s, t), p in sorted(found.items())]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _orient_ch_time(arr, n_ch: int = ZUCO_N_CHANNELS) -> Optional[np.ndarray]:
    """Return a (C, T) float32 array or None if `arr` is a missing/NaN placeholder."""
    a = np.asarray(arr, dtype=np.float64).squeeze()
    if a.ndim != 2 or a.size < 2 or not np.isfinite(a).any():
        return None
    if a.shape[0] == n_ch and a.shape[1] != n_ch:
        pass
    elif a.shape[1] == n_ch and a.shape[0] != n_ch:
        a = a.T                      # h5py returns MATLAB arrays transposed
    elif a.shape[0] > a.shape[1]:
        a = a.T                      # fallback: channels = smaller axis
    return a.astype(np.float32)


def _clean_text(s: str) -> str:
    return " ".join(s.replace("\x00", " ").split())


def _h5_text(f, ref) -> Optional[str]:
    a = np.asarray(f[ref]).ravel()
    if a.dtype.kind not in "uif" or a.size < 2:   # NaN placeholder for missing text
        return None
    return _clean_text("".join(chr(int(c)) for c in a))


def _iter_h5(path: Path) -> Iterator[Tuple[int, Optional[str], Optional[np.ndarray]]]:
    import h5py

    with h5py.File(path, "r") as f:
        sd = f["sentenceData"]
        contents = np.asarray(sd["content"]).ravel()
        raws = np.asarray(sd["rawData"]).ravel()
        for i, (cref, rref) in enumerate(zip(contents, raws)):
            yield i, _h5_text(f, cref), _orient_ch_time(np.asarray(f[rref]))


def _iter_scipy(path: Path) -> Iterator[Tuple[int, Optional[str], Optional[np.ndarray]]]:
    from scipy.io import loadmat

    m = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    for i, s in enumerate(np.atleast_1d(m["sentenceData"])):
        text = s.content if isinstance(s.content, str) else None
        yield i, (_clean_text(text) if text else None), _orient_ch_time(s.rawData)


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_mat(path: Path, dataset: str, subject: str, task: str) -> List[SentenceRecord]:
    try:
        items = list(_iter_h5(path))
    except OSError:                  # not HDF5 -> legacy MATLAB format
        items = list(_iter_scipy(path))
    recs = [
        SentenceRecord(dataset, subject, task, i, text, eeg, ZUCO_SFREQ)
        for i, text, eeg in items
        if text and eeg is not None
    ]
    return recs


def load_fif(path: Path, dataset: str, subject: str, task: str) -> List[SentenceRecord]:
    import mne

    ep = mne.read_epochs(str(path), preload=True, verbose=False)
    data = ep.get_data() * 1e6        # V -> uV, (N, C, T)
    sents = None
    if ep.metadata is not None and "sentence" in ep.metadata.columns:
        sents = [str(s) for s in ep.metadata["sentence"]]
    else:
        side = path.with_name(path.name.replace("-epo.fif", "_sentences.json"))
        if side.exists():
            sents = json.loads(side.read_text())
    if sents is None or len(sents) != len(data):
        raise ValueError(f"{path}: need one sentence per epoch (metadata['sentence'] or sidecar json)")
    sfreq = float(ep.info["sfreq"])
    return [
        SentenceRecord(dataset, subject, task, i, _clean_text(s), data[i].astype(np.float32), sfreq)
        for i, s in enumerate(sents)
    ]


def load_subject_file(path: str | Path, dataset: str, subject: str, task: str) -> List[SentenceRecord]:
    path = Path(path)
    if path.suffix == ".mat":
        return load_mat(path, dataset, subject, task)
    if path.suffix == ".fif":
        return load_fif(path, dataset, subject, task)
    raise ValueError(f"Unsupported file type: {path}")


# --------------------------------------------------------------------------- #
# Debug helper:  python -m src.data.data_loader --inspect path/to/resultsZAB_NR.mat
# --------------------------------------------------------------------------- #
def inspect_mat(path: str | Path, n: int = 3) -> None:
    path = Path(path)
    try:
        import h5py

        with h5py.File(path, "r") as f:
            print("HDF5 (v7.3). sentenceData fields:", list(f["sentenceData"].keys()))
        it = _iter_h5(path)
    except OSError:
        from scipy.io import loadmat

        m = loadmat(str(path), squeeze_me=True, struct_as_record=False)
        print("Legacy MAT. sentenceData fields:", m["sentenceData"].flat[0]._fieldnames
              if hasattr(m["sentenceData"], "flat") else m["sentenceData"]._fieldnames)
        it = _iter_scipy(path)
    for k, (i, text, eeg) in enumerate(it):
        print(f"[{i}] text={text!r} eeg={None if eeg is None else eeg.shape}")
        if k + 1 >= n:
            break
