"""Phase 1: ZuCo loading, on-disk caching, subject-independent splits, PyTorch DataLoaders.

Quick test (no downloads):
    python -m src.data.data_loader --mock_data
Real data (expects data/raw/zuco1 and data/raw/zuco2):
    python -m src.data.data_loader --datasets zuco1 zuco2
Cross-dataset:
    python -m src.data.data_loader --mock_data --cross_dataset zuco1 zuco2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zlib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from tqdm import tqdm

from src.data.mock_data import generate_mock_records
from src.data.preprocessing import QUALITY_FEATURES, PreprocConfig, preprocess_records
from src.data.zuco_io import discover_files, inspect_mat, load_subject_file
from src.utils.seed import set_seed

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    data_root: str = "data/raw"            # contains zuco1/ and zuco2/
    cache_dir: str = "data/cache"
    datasets: Tuple[str, ...] = ("zuco1", "zuco2")
    tasks: Optional[Tuple[str, ...]] = None  # e.g. ("NR", "TSR"); None = all found
    mock_data: bool = False
    mock_subjects: int = 8
    mock_sentences: int = 60
    split_mode: str = "subject"            # "subject" | "subject_sentence"
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    val_subjects: Tuple[str, ...] = ()     # optional explicit subject IDs
    test_subjects: Tuple[str, ...] = ()
    seed: int = 42
    batch_size: int = 32
    num_workers: int = 2
    rebuild_cache: bool = False
    stage_local: bool = False              # copy each .mat to local disk before parsing (use for Drive)
    preproc: PreprocConfig = field(default_factory=PreprocConfig)


def sentence_id(text: str) -> int:
    """Stable id; identical sentences (read by different subjects) share an id."""
    return zlib.crc32(text.lower().encode("utf-8")) & 0x7FFFFFFF


# --------------------------------------------------------------------------- #
# Cache (preprocessed arrays on disk; EEG is memory-mapped at train time)
# --------------------------------------------------------------------------- #
@dataclass
class CacheEntry:
    dataset: str
    subject: str
    task: str
    eeg_path: str
    sentences: List[str]
    sentence_ids: List[int]
    mask: np.ndarray        # (N, T) bool
    quality: np.ndarray     # (N, C, 2)

    @property
    def n(self) -> int:
        return len(self.sentences)


def _cache_tag(cfg: DataConfig) -> str:
    blob = json.dumps(asdict(cfg.preproc), sort_keys=True)
    if cfg.mock_data:
        blob += f"|mock|{cfg.mock_subjects}|{cfg.mock_sentences}|{cfg.seed}"
    return ("mock_" if cfg.mock_data else "real_") + hashlib.md5(blob.encode()).hexdigest()[:8]


def _paths(out_dir: Path, subject: str, task: str) -> Tuple[Path, Path, Path]:
    b = f"{subject}_{task}"
    return out_dir / f"{b}_eeg.npy", out_dir / f"{b}_aux.npz", out_dir / f"{b}_meta.json"


def _load_entry(out_dir: Path, dataset: str, subject: str, task: str) -> CacheEntry:
    eeg_p, aux_p, meta_p = _paths(out_dir, subject, task)
    sents = json.loads(meta_p.read_text())["sentences"]
    aux = np.load(aux_p)
    return CacheEntry(dataset, subject, task, str(eeg_p), sents,
                      [sentence_id(s) for s in sents], aux["mask"], aux["quality"])


def _process_and_store(out_dir, dataset, subject, task, records, pre) -> Optional[CacheEntry]:
    eeg, mask, qual, kept = preprocess_records(records, pre)
    if not kept:
        return None
    eeg_p, aux_p, meta_p = _paths(out_dir, subject, task)
    np.save(eeg_p, eeg)
    np.savez_compressed(aux_p, mask=mask, quality=qual)
    meta_p.write_text(json.dumps({"sentences": [r.text for r in kept],
                                  "sent_idx": [r.sent_idx for r in kept],
                                  "quality_features": QUALITY_FEATURES}))
    return _load_entry(out_dir, dataset, subject, task)


def _resolve_root(data_root: Path, dataset: str) -> Path:
    """data_root/<dataset>, matched case-insensitively (Drive folders are 'ZuCo1', 'ZuCo2')."""
    direct = data_root / dataset
    if direct.exists() or not data_root.exists():
        return direct
    for c in data_root.iterdir():
        if c.name.lower() == dataset.lower():
            return c
    return direct


def build_cache(cfg: DataConfig, dataset: str) -> List[CacheEntry]:
    """Parse + preprocess (or load from cache) every (subject, task) file of `dataset`."""
    out_dir = Path(cfg.cache_dir) / _cache_tag(cfg) / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: List[CacheEntry] = []

    if cfg.mock_data:
        existing = sorted(out_dir.glob("*_meta.json"))
        if existing and not cfg.rebuild_cache:
            for m in existing:
                subj, task = m.name[: -len("_meta.json")].rsplit("_", 1)
                entries.append(_load_entry(out_dir, dataset, subj, task))
            return entries
        tasks = cfg.tasks or ("NR", "TSR")
        groups = generate_mock_records(dataset, cfg.mock_subjects, cfg.mock_sentences,
                                       tasks=tasks, seed=cfg.seed)
        for (subj, task), recs in tqdm(groups.items(), desc=f"[mock] preprocess {dataset}"):
            e = _process_and_store(out_dir, dataset, subj, task, recs, cfg.preproc)
            if e:
                entries.append(e)
        return entries

    root = _resolve_root(Path(cfg.data_root), dataset)
    if not root.exists():
        raise FileNotFoundError(f"{root} not found. Download ZuCo there, or run with --mock_data.")
    files = discover_files(root, cfg.tasks)
    if not files:
        raise FileNotFoundError(f"No results*_<TASK>.mat / *-epo.fif files under {root}")
    for subj, task, path in tqdm(files, desc=f"preprocess {dataset}"):
        eeg_p, aux_p, meta_p = _paths(out_dir, subj, task)
        if not cfg.rebuild_cache and eeg_p.exists() and aux_p.exists() and meta_p.exists():
            entries.append(_load_entry(out_dir, dataset, subj, task))
            continue
        if cfg.stage_local:
            with tempfile.TemporaryDirectory() as td:
                local = Path(td) / path.name
                shutil.copyfile(path, local)
                recs = load_subject_file(local, dataset, subj, task)
        else:
            recs = load_subject_file(path, dataset, subj, task)
        e = _process_and_store(out_dir, dataset, subj, task, recs, cfg.preproc)
        if e:
            entries.append(e)
    return entries


# --------------------------------------------------------------------------- #
# Dataset / collate
# --------------------------------------------------------------------------- #
class ZuCoEEGDataset:
    """Sentence-level EEG samples. Items:
        eeg (C,T) float32 | mask (T,) bool | quality (C,2) float32 | text | sentence_id |
        subject | dataset | task
    `sentence_id` lets Phase 4 mask false negatives (same sentence, different subject)
    inside a contrastive batch.
    """

    def __init__(self, entries: Sequence[CacheEntry], subjects: Set[str],
                 allowed_sentence_ids: Optional[Set[int]] = None):
        self.entries = [e for e in entries if e.subject in subjects]
        self.index: List[Tuple[int, int]] = []
        for ei, e in enumerate(self.entries):
            for r, sid in enumerate(e.sentence_ids):
                if allowed_sentence_ids is None or sid in allowed_sentence_ids:
                    self.index.append((ei, r))
        self._mm: Dict[int, np.ndarray] = {}   # opened lazily (per worker)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        import torch

        ei, r = self.index[i]
        e = self.entries[ei]
        if ei not in self._mm:
            self._mm[ei] = np.load(e.eeg_path, mmap_mode="r")
        return {
            "eeg": torch.from_numpy(np.asarray(self._mm[ei][r], dtype=np.float32)),
            "mask": torch.from_numpy(e.mask[r]),
            "quality": torch.from_numpy(e.quality[r]),
            "text": e.sentences[r],
            "sentence_id": e.sentence_ids[r],
            "subject": e.subject,
            "dataset": e.dataset,
            "task": e.task,
        }

    def sentence_table(self) -> Dict[int, str]:
        """id -> text of every unique sentence in this split (retrieval gallery)."""
        return {sid: e.sentences[r] for ei, r in self.index
                for e in [self.entries[ei]] for sid in [e.sentence_ids[r]]}

    def subjects(self) -> List[str]:
        return sorted({e.subject for e in self.entries})


def collate_fn(batch: List[dict]) -> dict:
    import torch

    return {
        "eeg": torch.stack([b["eeg"] for b in batch]),          # (B, C, T)
        "mask": torch.stack([b["mask"] for b in batch]),        # (B, T)
        "quality": torch.stack([b["quality"] for b in batch]),  # (B, C, 2)
        "sentence_id": torch.tensor([b["sentence_id"] for b in batch], dtype=torch.long),
        "text": [b["text"] for b in batch],
        "subject": [b["subject"] for b in batch],
        "dataset": [b["dataset"] for b in batch],
        "task": [b["task"] for b in batch],
    }


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def split_subjects(subjects: Sequence[str], val_ratio: float, test_ratio: float, seed: int,
                   val: Sequence[str] = (), test: Sequence[str] = ()
                   ) -> Tuple[List[str], List[str], List[str]]:
    """Disjoint subject-level train/val/test split (explicit IDs override random choice)."""
    subs = sorted(subjects)
    if len(subs) < 3:
        raise ValueError(f"Need >=3 subjects for a train/val/test split, got {len(subs)}")
    rng = np.random.default_rng(seed)
    perm = [subs[i] for i in rng.permutation(len(subs))]

    te = [s for s in subs if s in set(test)] or perm[: max(1, round(test_ratio * len(subs)))]
    rest = [s for s in perm if s not in te]
    va = [s for s in subs if s in set(val) and s not in te] or rest[: max(1, round(val_ratio * len(subs)))]
    tr = [s for s in subs if s not in te and s not in va]
    if not tr:
        raise ValueError("Empty training subject set")
    return tr, sorted(va), sorted(te)


def split_sentences(entries: Sequence[CacheEntry], val_ratio: float, test_ratio: float,
                    seed: int) -> Dict[str, Set[int]]:
    ids = sorted({sid for e in entries for sid in e.sentence_ids})
    perm = np.random.default_rng(seed + 1).permutation(len(ids))
    n_te, n_va = max(1, round(test_ratio * len(ids))), max(1, round(val_ratio * len(ids)))
    pick = lambda sl: {ids[i] for i in perm[sl]}
    return {"test": pick(slice(0, n_te)), "val": pick(slice(n_te, n_te + n_va)),
            "train": pick(slice(n_te + n_va, None))}


# --------------------------------------------------------------------------- #
# DataLoaders
# --------------------------------------------------------------------------- #
@dataclass
class DataBundle:
    loaders: Dict[str, "DataLoader"]
    datasets: Dict[str, ZuCoEEGDataset]
    split_subjects: Dict[str, List[str]]
    split_sentences: Optional[Dict[str, Set[int]]] = None


def _worker_init(_):
    import torch

    np.random.seed(torch.initial_seed() % (2 ** 32))


def _make_loader(ds: ZuCoEEGDataset, cfg: DataConfig, train: bool):
    import torch
    from torch.utils.data import DataLoader

    if len(ds) == 0:
        raise ValueError("Empty dataset split")
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    return DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=train,
        drop_last=train and len(ds) >= cfg.batch_size,   # keep contrastive batches full
        num_workers=cfg.num_workers, collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0,
        generator=g if train else None, worker_init_fn=_worker_init,
    )


def build_dataloaders(cfg: DataConfig) -> DataBundle:
    entries: List[CacheEntry] = []
    split_subj: Dict[str, List[str]] = {k: [] for k in SPLITS}
    for ds in cfg.datasets:
        ents = build_cache(cfg, ds)
        entries += ents
        tr, va, te = split_subjects(sorted({e.subject for e in ents}), cfg.val_ratio, cfg.test_ratio,
                                    cfg.seed, cfg.val_subjects, cfg.test_subjects)
        split_subj["train"] += tr
        split_subj["val"] += va
        split_subj["test"] += te

    sent_split = None
    if cfg.split_mode == "subject_sentence":
        sent_split = split_sentences(entries, cfg.val_ratio, cfg.test_ratio, cfg.seed)
    elif cfg.split_mode != "subject":
        raise ValueError(f"Unknown split_mode {cfg.split_mode}")

    # Leakage guards
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                assert not set(split_subj[a]) & set(split_subj[b]), f"subject leak {a}/{b}"
                if sent_split:
                    assert not sent_split[a] & sent_split[b], f"sentence leak {a}/{b}"

    datasets = {k: ZuCoEEGDataset(entries, set(split_subj[k]),
                                  None if sent_split is None else sent_split[k]) for k in SPLITS}
    loaders = {k: _make_loader(datasets[k], cfg, train=(k == "train")) for k in SPLITS}
    return DataBundle(loaders, datasets, split_subj, sent_split)


def build_cross_dataset_loaders(cfg: DataConfig, source: str, target: str) -> DataBundle:
    """Train/val on `source` (subject-independent); 'cross_test' = ALL subjects of `target`."""
    bundle = build_dataloaders(replace(cfg, datasets=(source,)))
    tgt_entries = build_cache(cfg, target)
    tgt = ZuCoEEGDataset(tgt_entries, {e.subject for e in tgt_entries})
    bundle.datasets["cross_test"] = tgt
    bundle.loaders["cross_test"] = _make_loader(tgt, cfg, train=False)
    bundle.split_subjects["cross_test"] = tgt.subjects()
    return bundle


def summarize(bundle: DataBundle) -> None:
    print("\n=== Split summary ===")
    for k, ds in bundle.datasets.items():
        sids = {ds.entries[ei].sentence_ids[r] for ei, r in ds.index}
        print(f"{k:>10}: {len(ds):6d} samples | {len(ds.subjects()):2d} subjects "
              f"{ds.subjects()} | {len(sids)} unique sentences")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ZuCo data pipeline (Phase 1 & 2)")
    p.add_argument("--data_root", default="data/raw")
    p.add_argument("--cache_dir", default="data/cache")
    p.add_argument("--datasets", nargs="+", default=["zuco1", "zuco2"])
    p.add_argument("--tasks", nargs="+", default=None, help="subset of SR NR TSR")
    p.add_argument("--mock_data", action="store_true", help="use synthetic ZuCo-like data")
    p.add_argument("--mock_subjects", type=int, default=8)
    p.add_argument("--mock_sentences", type=int, default=60)
    p.add_argument("--split_mode", choices=["subject", "subject_sentence"], default="subject")
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--test_ratio", type=float, default=0.15)
    p.add_argument("--val_subjects", nargs="*", default=[])
    p.add_argument("--test_subjects", nargs="*", default=[])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--rebuild_cache", action="store_true")
    p.add_argument("--stage_local", action="store_true", help="copy each .mat to local disk first")
    p.add_argument("--cross_dataset", nargs=2, metavar=("SOURCE", "TARGET"), default=None)
    p.add_argument("--inspect", metavar="MAT_FILE", default=None, help="print .mat structure and exit")
    # preprocessing
    p.add_argument("--sfreq_out", type=float, default=200.0)
    p.add_argument("--max_seconds", type=float, default=10.0)
    p.add_argument("--l_freq", type=float, default=0.5)
    p.add_argument("--h_freq", type=float, default=70.0)
    p.add_argument("--notch_freq", type=float, default=50.0)
    p.add_argument("--no_avg_ref", action="store_true")
    return p


def config_from_args(a: argparse.Namespace) -> DataConfig:
    pre = PreprocConfig(sfreq_out=a.sfreq_out, l_freq=a.l_freq, h_freq=a.h_freq,
                        notch_freq=a.notch_freq or None, avg_reference=not a.no_avg_ref,
                        max_seconds=a.max_seconds)
    return DataConfig(
        data_root=a.data_root, cache_dir=a.cache_dir, datasets=tuple(a.datasets),
        tasks=tuple(a.tasks) if a.tasks else None, mock_data=a.mock_data,
        mock_subjects=a.mock_subjects, mock_sentences=a.mock_sentences,
        split_mode=a.split_mode, val_ratio=a.val_ratio, test_ratio=a.test_ratio,
        val_subjects=tuple(a.val_subjects), test_subjects=tuple(a.test_subjects),
        seed=a.seed, batch_size=a.batch_size, num_workers=a.num_workers,
        rebuild_cache=a.rebuild_cache, stage_local=a.stage_local, preproc=pre,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.inspect:
        inspect_mat(args.inspect)
        return
    cfg = config_from_args(args)
    set_seed(cfg.seed)
    bundle = (build_cross_dataset_loaders(cfg, *args.cross_dataset)
              if args.cross_dataset else build_dataloaders(cfg))
    summarize(bundle)

    import torch

    batch = next(iter(bundle.loaders["train"]))
    print("\n=== Sample train batch ===")
    for k, v in batch.items():
        print(f"{k:>12}: {tuple(v.shape) if hasattr(v, 'shape') else (len(v), type(v[0]).__name__)}")
    assert torch.isfinite(batch["eeg"]).all(), "non-finite EEG values"
    print("valid-length (s) mean:", float(batch["mask"].sum(1).float().mean() / cfg.preproc.sfreq_out))
    print("quality features:", QUALITY_FEATURES)
    print("example text:", batch["text"][0])
    print("\nOK")


if __name__ == "__main__":
    main()
