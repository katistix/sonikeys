"""Shared constants. Anything that affects features must be identical at train and inference time,
so it's saved inside the model checkpoint and reloaded from there by the listener."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "sessions"
MODEL_DIR = ROOT / "models"

SAMPLE_RATE = 48_000

# Keys we learn. Names are layout-independent (derived from Qt key codes, not typed text).
LETTERS = [chr(c) for c in range(ord("a"), ord("z") + 1)]
KEYS = LETTERS + ["space", "enter", "backspace", "shift", ",", "."]

# Pseudo-classes: the sound of a key coming back up, and transients that weren't a keystroke.
RELEASE = "<rel>"
NOISE = "<noise>"

PRINTABLE = {"space": " ", ",": ",", ".": "."} | {k: k for k in LETTERS}


@dataclass
class DetectorConfig:
    hop: int = 96                 # 2 ms frames at 48 kHz
    highpass_hz: float = 800.0    # ignore rumble/fan hum for detection only
    threshold_db: float = 14.0    # energy above the tracked noise floor needed to trigger
    refractory_ms: float = 35.0   # min gap between two onsets
    floor_down: float = 0.2       # noise floor follows quiet quickly...
    floor_up: float = 0.002       # ...and loud slowly, so keystrokes don't raise it


@dataclass
class FeatureConfig:
    pre_ms: float = 15.0          # window starts this long before the onset
    post_ms: float = 135.0        # and ends this long after
    n_fft: int = 512
    hop: int = 96
    n_mels: int = 64
    fmin: float = 50.0
    fmax: float = 20_000.0

    @property
    def pre(self) -> int:
        return int(SAMPLE_RATE * self.pre_ms / 1000)

    @property
    def post(self) -> int:
        return int(SAMPLE_RATE * self.post_ms / 1000)

    @property
    def length(self) -> int:
        return self.pre + self.post


@dataclass
class Config:
    sample_rate: int = SAMPLE_RATE
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(
            sample_rate=d["sample_rate"],
            detector=DetectorConfig(**d["detector"]),
            features=FeatureConfig(**d["features"]),
        )
