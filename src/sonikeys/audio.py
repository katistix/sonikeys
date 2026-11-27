"""Audio input: live microphone or a WAV file replayed in real time (handy for testing the
listener on a recorded session). Both expose the same interface."""

import queue
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from .config import SAMPLE_RATE


class _Source:
    def __init__(self, sr: int):
        self.sr = sr
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.total = 0                       # samples delivered by the driver so far
        self._clock = (time.perf_counter(), 0)
        self._lock = threading.Lock()
        self.status_msgs: list[str] = []

    def _deliver(self, chunk: np.ndarray):
        now = time.perf_counter()
        with self._lock:
            self.total += len(chunk)
            self._clock = (now, self.total)
        self.q.put(chunk.copy())

    def sample_at(self, t: float | None = None) -> int:
        """Map a perf_counter() timestamp to an (approximate) absolute sample index.
        A constant latency offset remains; dataset building estimates and removes it."""
        t = time.perf_counter() if t is None else t
        with self._lock:
            ct, cs = self._clock
        return int(cs + (t - ct) * self.sr)

    def drain(self) -> np.ndarray:
        parts = []
        while True:
            try:
                parts.append(self.q.get_nowait())
            except queue.Empty:
                break
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class MicSource(_Source):
    def __init__(self, sr: int = SAMPLE_RATE, device=None, blocksize: int = 480):
        super().__init__(sr)
        self.device = device
        self.stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32",
                                     device=device, blocksize=blocksize, callback=self._cb)
        info = sd.query_devices(self.stream.device)
        self.name = info["name"]

    def _cb(self, indata, frames, time_info, status):
        if status:
            self.status_msgs.append(str(status))
        self._deliver(indata[:, 0])

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()


class FileSource(_Source):
    def __init__(self, path: str | Path, sr: int = SAMPLE_RATE, blocksize: int = 480,
                 speed: float = 1.0):
        super().__init__(sr)
        audio, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        if file_sr != sr:
            raise ValueError(f"{path} is {file_sr} Hz, expected {sr} Hz")
        self.audio = audio[:, 0]
        self.blocksize = blocksize
        self.speed = speed
        self.name = Path(path).name
        self._stop = threading.Event()
        self.finished = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        t0 = time.perf_counter()
        for i, s in enumerate(range(0, len(self.audio), self.blocksize)):
            if self._stop.is_set():
                return
            self._deliver(self.audio[s : s + self.blocksize])
            target = t0 + (i + 1) * self.blocksize / self.sr / self.speed
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        self.finished = True

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()


def list_input_devices() -> list[tuple[int, str]]:
    return [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
