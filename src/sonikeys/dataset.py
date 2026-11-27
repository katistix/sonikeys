"""Turn recorded sessions into labelled keystroke windows.

Every recording goes through the same OnsetDetector the listener uses; each detected onset is
then labelled from the logged key events:
    onset matched to a key press   -> that key
    onset matched to a key release -> <rel>
    onset far from any key event   -> <noise>
Software key timestamps lag the sound by a roughly constant amount (audio buffering, event loop),
so that lag is estimated per session first and removed before matching.
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import KEYS, NOISE, RELEASE, Config
from .features import cut
from .onsets import detect_all

CLASSES = KEYS + [RELEASE, NOISE]


@dataclass
class SessionStats:
    name: str
    seconds: float
    presses: int
    matched_presses: int
    releases_matched: int
    noise: int
    lag_ms: float
    onsets: int


@dataclass
class Dataset:
    windows: np.ndarray                    # (N, L + 2*extra) raw audio
    labels: np.ndarray                     # (N,) class index into CLASSES
    session: np.ndarray                    # (N,) session index
    extra: int
    stats: list[SessionStats] = field(default_factory=list)


def read_events(path: Path) -> list[tuple[str, str, int]]:
    with open(path) as fh:
        return [(r["kind"], r["key"], int(r["sample"])) for r in csv.DictReader(fh)]


def label_session(audio: np.ndarray, events: list[tuple[str, str, int]], cfg: Config,
                  tol_ms: float = 30.0, noise_gap_ms: float = 120.0):
    """Returns (onset_samples, labels, stats_dict)."""
    sr = cfg.sample_rate
    onsets = detect_all(audio, cfg.detector, sr)
    press = np.array([s for k, _, s in events if k == "press"], dtype=np.int64)

    # 1. Global lag between key event timestamps and the sound
    lag = 0
    if len(onsets) and len(press):
        idx = np.clip(np.searchsorted(onsets, press), 1, len(onsets) - 1)
        near = np.where(np.abs(onsets[idx] - press) < np.abs(onsets[idx - 1] - press),
                        onsets[idx], onsets[idx - 1])
        d = near - press
        d = d[np.abs(d) < 0.2 * sr]
        if len(d):
            # mode of a histogram is more robust than the median when releases are nearby
            hist, edges = np.histogram(d, bins=np.arange(-0.2 * sr, 0.2 * sr + 1, 0.005 * sr))
            c = np.argmax(hist)
            sel = d[(d >= edges[c] - 0.01 * sr) & (d <= edges[c + 1] + 0.01 * sr)]
            lag = int(np.median(sel))

    # 2. Greedy one-to-one matching of (lag-corrected) events to onsets
    tol = int(tol_ms / 1000 * sr)
    pairs = []
    for ei, (kind, key, s) in enumerate(events):
        if key not in KEYS:
            continue
        t = s + lag
        lo, hi = np.searchsorted(onsets, [t - tol, t + tol + 1])
        for oj in range(lo, hi):
            pairs.append((abs(int(onsets[oj]) - t), ei, oj))
    pairs.sort()
    used_e, used_o = set(), {}
    for _, ei, oj in pairs:
        if ei in used_e or oj in used_o:
            continue
        used_e.add(ei)
        kind, key, _ = events[ei]
        used_o[oj] = key if kind == "press" else RELEASE

    # 3. Unmatched onsets far from every event are background noise
    ev_t = np.sort(np.array([s + lag for _, _, s in events], dtype=np.int64))
    gap = int(noise_gap_ms / 1000 * sr)
    labels = {}
    for oj, o in enumerate(onsets):
        if oj in used_o:
            labels[oj] = used_o[oj]
        elif len(ev_t) == 0 or np.min(np.abs(ev_t - o)) > gap:
            labels[oj] = NOISE
    keep = sorted(labels)
    lab = [labels[j] for j in keep]
    stats = dict(
        seconds=len(audio) / sr, presses=int(len(press)),
        matched_presses=sum(1 for l in lab if l in KEYS),
        releases_matched=lab.count(RELEASE), noise=lab.count(NOISE),
        lag_ms=lag / sr * 1000, onsets=int(len(onsets)),
    )
    return onsets[keep], lab, stats


def session_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if (p / "audio.wav").exists() and (p / "events.csv").exists())


def build(root: Path, cfg: Config, extra_ms: float = 6.0, log=print) -> Dataset:
    extra = int(extra_ms / 1000 * cfg.sample_rate)
    W, Y, S, stats = [], [], [], []
    dirs = session_dirs(root)
    if not dirs:
        raise SystemExit(f"No sessions in {root}. Record some with `uv run sonikeys-collect`.")
    for si, d in enumerate(dirs):
        audio, sr = sf.read(str(d / "audio.wav"), dtype="float32", always_2d=True)
        audio = audio[:, 0]
        assert sr == cfg.sample_rate, f"{d}: {sr} Hz"
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        on, lab, st = label_session(audio, read_events(d / "events.csv"), cfg)
        for o, l in zip(on, lab):
            W.append(cut(audio, int(o), cfg.features, extra))
            Y.append(CLASSES.index(l))
            S.append(si)
        s = SessionStats(name=d.name, **st)
        stats.append(s)
        pct = s.matched_presses / max(1, s.presses)
        log(f"{d.name}: {s.seconds:6.0f}s  presses {s.presses:5d}  matched {pct:5.1%}  "
            f"releases {s.releases_matched:5d}  noise {s.noise:4d}  lag {s.lag_ms:+6.1f} ms"
            f"  [{meta.get('device', '?')}]")
    return Dataset(np.stack(W), np.array(Y), np.array(S), extra, stats)
