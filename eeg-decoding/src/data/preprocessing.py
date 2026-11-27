"""Phase 2: sentence-level EEG preprocessing.

Pipeline per sentence (C x T at native rate):
  NaN->0 -> crop to (max_seconds + 1 s margin) -> zero-phase Butterworth band-pass
  (MNE IIR) -> 50 Hz notch -> resample (MNE) -> average reference -> crop to
  max_seconds -> QUALITY METRICS (pre-normalisation) -> per-channel z-score + clip
  -> zero-pad to fixed length with a validity mask.

Output tensors are standardised to (C, T_fixed) so any model in Phase 3 can consume them.
Quality features (per channel) are computed *before* normalisation, because z-scoring
erases the amplitude information they depend on (needed in Phase 5).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import iirnotch, sosfiltfilt, tf2sos, welch

QUALITY_FEATURES = ("log10_var_uV2", "snr_db")   # SNR proxy: P(1-30 Hz) / P(30-70 Hz)


@dataclass(frozen=True)
class PreprocConfig:
    sfreq_out: float = 200.0        # LaBraM / BIOT convention
    l_freq: float = 0.5
    h_freq: float = 70.0
    notch_freq: Optional[float] = 50.0   # Zurich recordings -> 50 Hz mains
    avg_reference: bool = True
    max_seconds: float = 10.0       # sentences longer than this are truncated
    min_seconds: float = 1.0        # shorter ones are dropped
    clip_sd: float = 10.0
    signal_band: Tuple[float, float] = (1.0, 30.0)
    noise_band: Tuple[float, float] = (30.0, 70.0)

    @property
    def n_samples(self) -> int:
        return int(round(self.max_seconds * self.sfreq_out))


def channel_quality(x: np.ndarray, cfg: PreprocConfig) -> np.ndarray:
    """(C, T) -> (C, 2): [log10 variance, SNR proxy in dB]."""
    eps = 1e-12
    f, psd = welch(x, fs=cfg.sfreq_out, nperseg=min(256, x.shape[1]), axis=-1)

    def band(lo, hi):
        return psd[:, (f >= lo) & (f < hi)].sum(axis=1) + eps

    snr = 10.0 * np.log10(band(*cfg.signal_band) / band(*cfg.noise_band))
    logvar = np.log10(x.var(axis=1) + eps)
    return np.stack([logvar, snr], axis=1).astype(np.float32)


def preprocess_sentence(
    eeg: np.ndarray, sfreq_in: float, cfg: PreprocConfig
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return (x (C,Tfix) float32, mask (Tfix,) bool, quality (C,2)) or None if too short."""
    import mne

    x = np.nan_to_num(np.asarray(eeg, dtype=np.float64))
    if x.shape[1] < cfg.min_seconds * sfreq_in:
        return None
    x = np.ascontiguousarray(x[:, : int((cfg.max_seconds + 1.0) * sfreq_in)])

    x = mne.filter.filter_data(
        x, sfreq_in, cfg.l_freq, cfg.h_freq, method="iir",
        iir_params=dict(order=4, ftype="butter", output="sos"), verbose=False,
    )
    if cfg.notch_freq and cfg.notch_freq < sfreq_in / 2:
        b, a = iirnotch(cfg.notch_freq, Q=30.0, fs=sfreq_in)
        x = sosfiltfilt(tf2sos(b, a), x, axis=-1)
    if abs(sfreq_in - cfg.sfreq_out) > 1e-6:
        x = mne.filter.resample(x, up=cfg.sfreq_out, down=sfreq_in, axis=-1, verbose=False)
    if cfg.avg_reference:
        x = x - x.mean(axis=0, keepdims=True)

    t_valid = min(x.shape[1], cfg.n_samples)
    x = x[:, :t_valid]
    quality = channel_quality(x, cfg)

    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    x = (x - mu) / np.where(sd < 1e-6, 1.0, sd)      # flat channels -> zeros
    x = np.clip(x, -cfg.clip_sd, cfg.clip_sd)

    out = np.zeros((x.shape[0], cfg.n_samples), dtype=np.float32)
    out[:, :t_valid] = x
    mask = np.zeros(cfg.n_samples, dtype=bool)
    mask[:t_valid] = True
    return out, mask, quality


def preprocess_records(records: Sequence, cfg: PreprocConfig):
    """Process SentenceRecords -> (eeg fp16 (N,C,T), mask (N,T), quality (N,C,2), kept_records)."""
    eegs, masks, quals, kept = [], [], [], []
    for r in records:
        res = preprocess_sentence(r.eeg, r.sfreq, cfg)
        if res is None:
            continue
        eegs.append(res[0].astype(np.float16))
        masks.append(res[1])
        quals.append(res[2])
        kept.append(r)
    if not kept:
        return None, None, None, []
    return np.stack(eegs), np.stack(masks), np.stack(quals), kept
