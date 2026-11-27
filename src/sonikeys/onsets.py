"""Streaming keystroke onset detector.

The exact same class is used offline (when building the training set, by pushing a whole recording
through it in chunks) and live, so training windows line up with inference windows.
"""

import numpy as np
from scipy import signal

from .config import SAMPLE_RATE, DetectorConfig


class OnsetDetector:
    def __init__(self, cfg: DetectorConfig | None = None, sample_rate: int = SAMPLE_RATE):
        self.cfg = cfg or DetectorConfig()
        self.sr = sample_rate
        self.sos = signal.butter(2, self.cfg.highpass_hz, "highpass", fs=sample_rate, output="sos")
        self.reset()

    def reset(self):
        self.zi = signal.sosfilt_zi(self.sos) * 0.0
        self.pending = np.zeros(0, dtype=np.float32)
        self.pos = 0                  # absolute sample index of the start of `pending`
        self.floor = None
        self.last_onset = -(10**12)
        self.above = False
        # Recent per-frame values, for plotting (absolute frame start index, energy dB, floor dB)
        self.history: list[tuple[int, float, float]] = []

    def push(self, x: np.ndarray) -> list[int]:
        """Feed raw mono samples; returns absolute sample indices of newly detected onsets."""
        y, self.zi = signal.sosfilt(self.sos, x.astype(np.float64), zi=self.zi)
        buf = np.concatenate([self.pending, y.astype(np.float32)])
        hop = self.cfg.hop
        n = len(buf) // hop
        if n == 0:
            self.pending = buf
            return []
        frames = buf[: n * hop].reshape(n, hop)
        energy_db = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
        self.pending = buf[n * hop :]

        c = self.cfg
        refractory = int(self.sr * c.refractory_ms / 1000)
        onsets = []
        floor = self.floor if self.floor is not None else float(energy_db[0])
        for i, e in enumerate(energy_db):
            idx = self.pos + i * hop
            over = e - floor > c.threshold_db
            if over and not self.above and idx - self.last_onset >= refractory:
                onsets.append(idx)
                self.last_onset = idx
            self.above = over
            floor += (c.floor_down if e < floor else c.floor_up) * (e - floor)
            self.history.append((idx, float(e), floor))
        self.floor = floor
        self.pos += n * hop
        if len(self.history) > 20_000:
            del self.history[:-10_000]
        return onsets


def detect_all(audio: np.ndarray, cfg: DetectorConfig | None = None, sr: int = SAMPLE_RATE,
               chunk: int = 4800) -> np.ndarray:
    det = OnsetDetector(cfg, sr)
    out = []
    for s in range(0, len(audio), chunk):
        out.extend(det.push(audio[s : s + chunk]))
        det.history.clear()
    return np.asarray(out, dtype=np.int64)
