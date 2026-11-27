"""Synthetic ZuCo-like data for testing the full pipeline without the real datasets.

Properties mimicking ZuCo:
* 105 channels @ 500 Hz, variable sentence duration (~5-7 s), uV scale.
* All subjects read the SAME sentences within a (dataset, task) -- as in ZuCo.
* EEG carries a weak sentence-dependent signal (shared mixing matrix + small
  per-subject perturbation) buried in 1/f noise, DC offsets and 50 Hz line noise,
  so cross-subject retrieval is learnable but not trivial.
* Sentences sharing words share latent structure => semantic similarity exists.
* Occasional artifacts (bad channels) to exercise the quality metrics.
"""
from __future__ import annotations

import zlib
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.data.zuco_io import SentenceRecord

_TOPICS = {
    "animals": (["dog", "cat", "horse", "eagle", "fox", "whale"],
                ["chased", "watched", "followed", "startled", "greeted"]),
    "politics": (["senator", "mayor", "voter", "minister", "candidate", "journalist"],
                 ["criticized", "praised", "questioned", "elected", "interviewed"]),
    "science": (["physicist", "chemist", "engineer", "student", "biologist", "teacher"],
                ["measured", "explained", "discovered", "tested", "described"]),
    "arts": (["painter", "singer", "actor", "author", "director", "pianist"],
             ["admired", "performed", "reviewed", "imagined", "created"]),
}
_ADJ = ["young", "famous", "quiet", "tired", "clever", "old", "brave", "careful"]
_ADV = ["yesterday", "in the morning", "with great care", "after the meeting",
        "during the winter", "without warning"]
_K = 16  # latent dimensionality


def _make_sentences(n: int, rng: np.random.Generator) -> List[str]:
    topics = list(_TOPICS)
    out: set = set()
    while len(out) < n:
        t1 = topics[rng.integers(len(topics))]
        t2 = t1 if rng.random() < 0.5 else topics[rng.integers(len(topics))]
        n1 = rng.choice(_TOPICS[t1][0])
        n2 = rng.choice(_TOPICS[t2][0])
        v = rng.choice(_TOPICS[t1][1])
        out.add(f"The {rng.choice(_ADJ)} {n1} {v} the {rng.choice(_ADJ)} {n2} {rng.choice(_ADV)}.")
    return sorted(out)


def _word_vec(word: str) -> np.ndarray:
    return np.random.default_rng(zlib.crc32(word.encode())).standard_normal(_K)


def _sentence_latent(text: str) -> np.ndarray:
    words = [w.strip(".,").lower() for w in text.split()]
    z = np.sum([_word_vec(w) for w in words], axis=0) / np.sqrt(len(words))
    return z


def _pink(c: int, t: int, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.rfftfreq(t)
    f[0] = f[1]
    spec = (rng.standard_normal((c, len(f))) + 1j * rng.standard_normal((c, len(f)))) / np.sqrt(f)
    x = np.fft.irfft(spec, n=t, axis=1)
    return x / (x.std(axis=1, keepdims=True) + 1e-12)


def mock_subject_ids(dataset: str, n: int) -> List[str]:
    prefix = "ZM" if dataset == "zuco1" else "YM"
    return [f"{prefix}{i + 1:02d}" for i in range(n)]


def generate_mock_records(
    dataset: str,
    n_subjects: int = 8,
    n_sentences: int = 60,
    tasks: Sequence[str] = ("NR", "TSR"),
    n_channels: int = 105,
    sfreq: float = 500.0,
    seed: int = 0,
) -> Dict[Tuple[str, str], List[SentenceRecord]]:
    base = 0 if dataset == "zuco1" else 1000
    g = np.random.default_rng(seed + base)
    W = g.standard_normal((n_channels, _K)) / np.sqrt(_K)           # shared mixing
    freqs = np.linspace(4.0, 35.0, _K)
    phases = g.uniform(0, 2 * np.pi, _K)

    sentences = {t: _make_sentences(n_sentences, np.random.default_rng(seed + base + 31 * (j + 1)))
                 for j, t in enumerate(tasks)}
    out: Dict[Tuple[str, str], List[SentenceRecord]] = {}

    for si, subj in enumerate(mock_subject_ids(dataset, n_subjects)):
        rs = np.random.default_rng(seed + base + 7919 * (si + 1))
        Ws = W + 0.15 * rs.standard_normal(W.shape) / np.sqrt(_K)   # subject variability
        gain = rs.lognormal(0.0, 0.3, (n_channels, 1))
        speed = rs.lognormal(0.0, 0.15)
        for task in tasks:
            recs: List[SentenceRecord] = []
            for k, text in enumerate(sentences[task]):
                n_words = len(text.split())
                T = int((2.0 + 0.4 * n_words) * speed * sfreq * rs.uniform(0.9, 1.1))
                t = np.arange(T) / sfreq
                env = np.minimum(1.0, t / 0.5)[None]
                lat = _sentence_latent(text)[:, None] * np.sin(
                    2 * np.pi * freqs[:, None] * t[None] + phases[:, None]) * env
                sig = Ws @ lat
                sig *= 6.0 / (sig.std() + 1e-9)
                x = (sig + 15.0 * gain * _pink(n_channels, T, rs)
                     + 3.0 * np.sin(2 * np.pi * 50.0 * t)[None]
                     + rs.normal(0, 50.0, (n_channels, 1)))          # DC offsets
                if rs.random() < 0.08:                               # bad channels
                    bad = rs.choice(n_channels, 3, replace=False)
                    x[bad] *= 8.0
                recs.append(SentenceRecord(dataset, subj, task, k, text, x.astype(np.float32), sfreq))
            out[(subj, task)] = recs
    return out
