from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import Config
from .features import cut, logmel


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class KeyNet(nn.Module):
    """Small CNN over a (mel, time) log-spectrogram of one keystroke."""

    def __init__(self, n_classes: int, width: int = 32, dropout: float = 0.3):
        super().__init__()
        w = width
        self.features = nn.Sequential(_block(1, w), _block(w, 2 * w), _block(2 * w, 4 * w),
                                      _block(4 * w, 4 * w))
        self.pool = nn.AdaptiveAvgPool2d((2, 4))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(4 * w * 8, n_classes))

    def forward(self, x):  # x: (B, mels, frames)
        return self.head(self.pool(self.features(x.unsqueeze(1))))


def best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save(path: Path, model: KeyNet, classes: list[str], cfg: Config, info: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()},
                "classes": classes, "config": cfg.to_dict(), "width": model.features[0][0].out_channels,
                "info": info}, path)


class Predictor:
    """Loads a checkpoint and classifies raw-audio keystroke windows."""

    def __init__(self, path: Path, device: torch.device | None = None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.classes: list[str] = ck["classes"]
        self.cfg = Config.from_dict(ck["config"])
        self.info = ck.get("info", {})
        self.device = device or torch.device("cpu")  # single windows: CPU has lower latency
        self.model = KeyNet(len(self.classes), width=ck.get("width", 32))
        self.model.load_state_dict(ck["state"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_windows(self, windows: np.ndarray) -> np.ndarray:
        feats = torch.from_numpy(logmel(windows, self.cfg.features, self.cfg.sample_rate))
        logits = self.model(feats.to(self.device))
        return torch.softmax(logits, -1).cpu().numpy()

    def predict_at(self, audio: np.ndarray, onsets: list[int]) -> np.ndarray:
        w = np.stack([cut(audio, o, self.cfg.features) for o in onsets])
        return self.predict_windows(w)
