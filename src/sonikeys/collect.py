"""Typing test that records microphone audio + timestamped key events for training.

    uv run sonikeys-collect
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime

import numpy as np
import soundfile as sf
from PySide6 import QtCore, QtGui, QtWidgets

from . import text
from .audio import MicSource
from .config import DATA_DIR, KEYS, PRINTABLE, Config
from .onsets import OnsetDetector
from .widgets import (ACCENT, MUTED, PRESS, KeyboardView, LiveScope, apply_dark_theme,
                      qt_key_name)

TARGET_PER_KEY = 80


def load_counts() -> dict[str, int]:
    counts = {k: 0 for k in KEYS}
    for f in DATA_DIR.glob("*/events.csv"):
        with open(f) as fh:
            for row in csv.DictReader(fh):
                if row["kind"] == "press" and row["key"] in counts:
                    counts[row["key"]] += 1
    return counts


class Session:
    """One recording on disk: audio.wav + events.csv + meta.json. Sample indices in events.csv
    are relative to the first sample of audio.wav."""

    def __init__(self, cfg: Config, device_name: str, start_abs: int):
        self.dir = DATA_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.start_abs = start_abs
        self.wav = sf.SoundFile(str(self.dir / "audio.wav"), "w", samplerate=cfg.sample_rate,
                                channels=1, subtype="FLOAT")
        self.ev_fh = open(self.dir / "events.csv", "w", newline="")
        self.ev = csv.writer(self.ev_fh)
        self.ev.writerow(["kind", "key", "sample", "t"])
        self.meta = {"device": device_name, "started": datetime.now().isoformat(),
                     "config": cfg.to_dict()}
        self.n_samples = 0
        self.n_press = 0

    def write_audio(self, x: np.ndarray):
        self.wav.write(x)
        self.n_samples += len(x)

    def write_event(self, kind: str, key: str, abs_sample: int, t: float):
        self.ev.writerow([kind, key, abs_sample - self.start_abs, f"{t:.6f}"])
        self.n_press += kind == "press"

    def close(self):
        self.wav.close()
        self.ev_fh.close()
        self.meta["seconds"] = self.n_samples / self.meta["config"]["sample_rate"]
        self.meta["presses"] = self.n_press
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))


class PromptView(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.setWordWrap(True)
        self.setMinimumHeight(90)
        self.setFont(QtGui.QFont("Menlo", 22))
        self.setTextFormat(QtCore.Qt.RichText)
        self.setStyleSheet("background:#1a1d27; border-radius:10px; padding:14px;")

    def render(self, target: str, typed: str):
        out = []
        for i, ch in enumerate(target):
            c = ch if ch != " " else "&nbsp;"
            if i < len(typed):
                color = "#7ae582" if typed[i] == ch else "#ff5d73"
                out.append(f"<span style='color:{color}'>{c}</span>")
            elif i == len(typed):
                out.append(f"<span style='background:{ACCENT}; color:#111'>{c}</span>")
            else:
                out.append(f"<span style='color:{MUTED}'>{c}</span>")
        extra = typed[len(target):]
        if extra:
            out.append(f"<span style='color:#ff5d73'>{extra.replace(' ', '&nbsp;')}</span>")
        self.setText("".join(out))


class CollectWindow(QtWidgets.QMainWindow):
    def __init__(self, device=None):
        super().__init__()
        self.setWindowTitle("sonikeys · collect")
        self.cfg = Config()
        self.audio = MicSource(self.cfg.sample_rate, device=device)
        self.detector = OnsetDetector(self.cfg.detector, self.cfg.sample_rate)
        self.counts = load_counts()
        self.session: Session | None = None
        self.consumed = 0                   # absolute index of next sample to drain
        self.events: list[tuple[int, str, str]] = []   # (abs sample, kind, key) for display
        self.onsets: list[int] = []
        self.lag_samples: list[int] = []    # onset - key event, for the live alignment stat
        self.checked_upto = 0

        self.mode = "Mixed"
        self.target = text.make_prompt(self.mode, self.counts)
        self.typed = ""

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        # Controls
        bar = QtWidgets.QHBoxLayout()
        self.rec_btn = QtWidgets.QPushButton("● Record")
        self.rec_btn.setCheckable(True)
        self.rec_btn.toggled.connect(self.toggle_record)
        self.mode_box = QtWidgets.QComboBox()
        self.mode_box.addItems(["Mixed", "Sentences", "Drill"])
        self.mode_box.currentTextChanged.connect(self.set_mode)
        skip = QtWidgets.QPushButton("Next prompt ⇥")
        skip.clicked.connect(self.next_prompt)
        quit_btn = QtWidgets.QPushButton("Save && Quit")
        quit_btn.clicked.connect(self.close)
        for w in (self.rec_btn, self.mode_box, skip, quit_btn):
            w.setFocusPolicy(QtCore.Qt.NoFocus)
        bar.addWidget(self.rec_btn)
        bar.addWidget(QtWidgets.QLabel("prompts:"))
        bar.addWidget(self.mode_box)
        bar.addWidget(skip)
        bar.addWidget(quit_btn)
        bar.addStretch()
        self.stat = QtWidgets.QLabel()
        self.stat.setObjectName("stat")
        bar.addWidget(self.stat)
        root.addLayout(bar)

        self.hint = QtWidgets.QLabel(
            f"Device: <b>{self.audio.name}</b>. Press Record, then type the prompt. "
            "Typos are fine (labels come from the keys you actually press). "
            "Keep the laptop and room setup the same as when you'll use the listener. "
            "Quit any time with Esc, ⌘W, ⌘Q or the close button; the recording is saved first.")
        self.hint.setWordWrap(True)
        self.hint.setObjectName("stat")
        root.addWidget(self.hint)

        self.prompt = PromptView()
        root.addWidget(self.prompt)

        self.scope = LiveScope(seconds=4.0)
        root.addWidget(self.scope, stretch=3)

        self.kb = KeyboardView(f"recorded presses per key (all sessions) — target {TARGET_PER_KEY}")
        root.addWidget(self.kb, stretch=1)

        self.resize(1200, 900)
        self.refresh_prompt()
        self.refresh_kb()

        for seq in (QtGui.QKeySequence.Close, QtGui.QKeySequence.Quit):
            QtGui.QShortcut(seq, self, activated=self.close)
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.audio.start()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

    # ------------------------------------------------------------------ recording
    def toggle_record(self, on: bool):
        if on:
            self.session = Session(self.cfg, self.audio.name, self.consumed)
            self.rec_btn.setText("■ Stop")
        elif self.session:
            # flush whatever audio is still queued, so trailing key events have audio
            self.tick()
            self.session.close()
            self.statusBar().showMessage(f"Saved {self.session.dir}", 8000)
            self.session = None
            self.rec_btn.setText("● Record")

    def eventFilter(self, obj, ev):
        if ev.type() in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
            if ev.key() == QtCore.Qt.Key_Escape:
                if ev.type() == QtCore.QEvent.KeyPress:
                    self.close()
                return True
            if ev.modifiers() & (QtCore.Qt.MetaModifier | QtCore.Qt.ControlModifier):
                return False      # let Cmd/Ctrl shortcuts through untouched
            self.on_key(ev, ev.type() == QtCore.QEvent.KeyPress)
            return True
        return False

    def on_key(self, ev: QtGui.QKeyEvent, pressed: bool):
        if ev.isAutoRepeat():
            return
        t = time.perf_counter()
        name = qt_key_name(ev)
        if name is None:
            return
        abs_s = self.audio.sample_at(t)
        kind = "press" if pressed else "release"
        self.events.append((abs_s, kind, name))
        if self.session:
            self.session.write_event(kind, name, abs_s, t)
            if pressed:
                self.counts[name] += 1
                self.refresh_kb()
        if pressed:
            self.kb.flash(name)
            self.handle_typing(name)

    def handle_typing(self, name: str):
        if name == "backspace":
            self.typed = self.typed[:-1]
        elif name == "enter":
            if len(self.typed) >= len(self.target) - 1:
                self.next_prompt()
                return
        elif name in PRINTABLE:
            self.typed += PRINTABLE[name]
            if len(self.typed) >= len(self.target) and self.typed[-1] == self.target[-1]:
                QtCore.QTimer.singleShot(250, self.next_prompt)
        self.refresh_prompt()

    def set_mode(self, m: str):
        self.mode = m
        self.next_prompt()

    def next_prompt(self):
        self.target = text.make_prompt(self.mode, self.counts)
        self.typed = ""
        self.refresh_prompt()

    def refresh_prompt(self):
        self.prompt.render(self.target, self.typed)

    def refresh_kb(self):
        vals = {k: min(1.0, c / TARGET_PER_KEY) for k, c in self.counts.items()}
        self.kb.set_values(vals, {k: str(c) for k, c in self.counts.items()})

    # ------------------------------------------------------------------ realtime loop
    def tick(self):
        x = self.audio.drain()
        if len(x):
            if self.session:
                self.session.write_audio(x)
            self.consumed += len(x)
            self.scope.push(x)
            self.onsets.extend(self.detector.push(x))
        self.update_alignment_stat()
        sc = self.scope
        ev = sc.visible(self.events)
        presses = [e for e in ev if e[1] == "press"]
        rels = [e for e in ev if e[1] == "release"]
        sc.press_m.set([sc.rel(e[0]) for e in presses], [e[2] if len(e[2]) == 1 else e[2][:3] for e in presses])
        sc.rel_m.set([sc.rel(e[0]) for e in rels])
        sc.onset_m.set([sc.rel(o) for o in sc.visible(self.onsets, key=lambda o: o)])
        sc.redraw(self.detector)
        self.kb.decay()
        self.trim()
        self.update_stat()

    def update_alignment_stat(self):
        """Match presses (old enough to have audio) to detected onsets, to show the user
        whether the detector is catching their keystrokes."""
        horizon = self.consumed - int(0.2 * self.cfg.sample_rate)
        win = int(0.15 * self.cfg.sample_rate)
        on = np.asarray(self.onsets)
        for s, kind, _ in self.events:
            if kind != "press" or s <= self.checked_upto or s > horizon:
                continue
            self.checked_upto = s
            if len(on):
                d = on - s
                d = d[np.abs(d) < win]
                self.lag_samples.append(int(d[np.argmin(np.abs(d))]) if len(d) else 10**9)
        self.lag_samples = self.lag_samples[-200:]

    def update_stat(self):
        parts = []
        if self.session:
            secs = self.session.n_samples / self.cfg.sample_rate
            parts.append(f"<span style='color:{PRESS}'>REC {int(secs // 60)}:{int(secs % 60):02d}</span>"
                         f" · {self.session.n_press} presses")
        ok = [v for v in self.lag_samples if v != 10**9]
        if len(self.lag_samples) >= 10:
            lag = np.median(ok) if ok else 0
            hit = np.mean([abs(v - lag) < 0.03 * self.cfg.sample_rate for v in self.lag_samples])
            color = "#7ae582" if hit > 0.9 else "#ffd166" if hit > 0.7 else "#ff5d73"
            parts.append(f"detector catches <b style='color:{color}'>{hit:.0%}</b> of presses"
                         f" (latency {lag / self.cfg.sample_rate * 1000:+.0f} ms)")
        total = sum(self.counts.values())
        parts.append(f"total {total} · min key {min(self.counts.values())}")
        self.stat.setText(" · ".join(parts))
        self.stat.setTextFormat(QtCore.Qt.RichText)

    def trim(self):
        lo = self.consumed - 10 * self.cfg.sample_rate
        if len(self.events) > 500:
            self.events = [e for e in self.events if e[0] > lo]
        if len(self.onsets) > 500:
            self.onsets = [o for o in self.onsets if o > lo]

    def closeEvent(self, e):
        self.timer.stop()
        if self.session:
            self.rec_btn.setChecked(False)   # stops + saves via toggle_record
            if self.session:
                self.toggle_record(False)
        try:
            self.audio.stop()
        except Exception:
            pass
        QtWidgets.QApplication.instance().removeEventFilter(self)
        super().closeEvent(e)
        QtWidgets.QApplication.instance().quit()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default=None, help="input device index or name")
    a = ap.parse_args()
    dev = int(a.device) if a.device and a.device.isdigit() else a.device
    app = QtWidgets.QApplication(sys.argv)
    apply_dark_theme(app)
    w = CollectWindow(device=dev)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
