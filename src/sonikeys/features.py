"""Log-mel spectrogram features, numpy only, so train and inference compute them identically."""

from functools import lru_cache

import numpy as np

from .config import SAMPLE_RATE, FeatureConfig


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    fmax = min(fmax, sr / 2)
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for m in range(n_mels):
        lo, mid, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bins - lo) / (mid - lo)
        down = (hi - bins) / (hi - mid)
        fb[m] = np.maximum(0, np.minimum(up, down))
    # Slaney-style normalisation so wide high bands aren't over-weighted
    fb *= (2.0 / (hz[2:] - hz[:-2]))[:, None]
    return fb


@lru_cache(maxsize=8)
def _window(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft).astype(np.float32)


def logmel(x: np.ndarray, cfg: FeatureConfig, sr: int = SAMPLE_RATE) -> np.ndarray:
    """x: (..., samples) -> (..., n_mels, frames), per-example standardised."""
    x = np.asarray(x, dtype=np.float32)
    pad = cfg.n_fft // 2
    x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, pad)], mode="reflect")
    n_frames = 1 + (x.shape[-1] - cfg.n_fft) // cfg.hop
    idx = np.arange(cfg.n_fft)[None, :] + cfg.hop * np.arange(n_frames)[:, None]
    frames = x[..., idx] * _window(cfg.n_fft)            # (..., frames, n_fft)
    power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2    # (..., frames, bins)
    fb = mel_filterbank(sr, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax)
    mel = np.einsum("...tf,mf->...mt", power, fb)
    db = 10 * np.log10(mel + 1e-10)
    mu = db.mean(axis=(-1, -2), keepdims=True)
    sd = db.std(axis=(-1, -2), keepdims=True) + 1e-5
    return ((db - mu) / sd).astype(np.float32)


def cut(audio: np.ndarray, onset: int, cfg: FeatureConfig, extra: int = 0) -> np.ndarray:
    """Window around an onset, zero-padded at recording edges. `extra` adds margin on both
    sides for random-shift augmentation."""
    start = onset - cfg.pre - extra
    end = onset + cfg.post + extra
    out = np.zeros(end - start, dtype=np.float32)
    s, e = max(start, 0), min(end, len(audio))
    if e > s:
        out[s - start : e - start] = audio[s:e]
    return out
