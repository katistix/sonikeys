"""Realtime keystroke recognition from the microphone, using only a trained model.

    uv run sonikeys-listen                               # live mic
    uv run sonikeys-listen --file data/sessions/<id>     # replay a recorded session (with ground truth)
"""

import argparse
import html
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6 import QtCore, QtGui, QtWidgets

from .audio import FileSource, MicSource
from .config import KEYS, MODEL_DIR, NOISE, PRINTABLE, RELEASE
from .dataset import label_session, read_events
from .model import Predictor
from .onsets import OnsetDetector
from .widgets import (ACCENT, MUTED, LABELS, KeyboardView, LiveScope, ProbBars,
                      apply_dark_theme, qt_key_name)


class TextLog(QtWidgets.QTextEdit):
    """Predicted text, each character tinted by model confidence."""

    def __init__(self, title: str):
        super().__init__()
        self.setReadOnly(True)
        self.setFont(QtGui.QFont("Menlo", 20))
        self.setFocusPolicy(QtCore.Qt.NoFocus)
        self.setMinimumHeight(80)
        self.title = title
        self.chars: list[tuple[str, float, str]] = []   # (char, confidence, color override)
        self.render_()

    def add(self, key: str, conf: float = 1.0, color: str = ""):
        if key == "backspace":
            if self.chars:
                self.chars.pop()
        elif key == "enter":
            self.chars.append(("\n", conf, color))
        elif key in PRINTABLE:
            self.chars.append((PRINTABLE[key], conf, color))
        self.render_()

    def clear_(self):
        self.chars.clear()
        self.render_()

    def text(self) -> str:
        return "".join(c for c, _, _ in self.chars)

    def render_(self):
        out = [f"<span style='color:{MUTED}; font-size:12px'>{self.title}</span><br>"]
        for ch, conf, color in self.chars[-600:]:
            if ch == "\n":
                out.append("<br>")
                continue
            c = html.escape(ch).replace(" ", "&nbsp;")
            if color:
                out.append(f"<span style='color:{color}'>{c}</span>")
            else:
                a = 0.35 + 0.65 * conf
                out.append(f"<span style='color:rgba(230,230,235,{a:.2f})'>{c}</span>")
        out.append(f"<span style='background:{ACCENT}'>&nbsp;</span>")
        self.setHtml("".join(out))
        self.moveCursor(QtGui.QTextCursor.End)


class ListenWindow(QtWidgets.QMainWindow):
    def __init__(self, model_path: Path, file: Path | None, device=None, speed: float = 1.0):
        super().__init__()
        self.pred = Predictor(model_path)
        self.cfg = self.pred.cfg
        self.fc = self.cfg.features
        self.key_idx = [i for i, c in enumerate(self.pred.classes) if c in KEYS]
        self.setWindowTitle("sonikeys · listen")

        # Ground truth when replaying a recorded session
        self.gt: dict[int, str] = {}
        if file is not None:
            file = Path(file)
            wav = file / "audio.wav" if file.is_dir() else file
            ev = wav.parent / "events.csv"
            if ev.exists():
                audio, _ = sf.read(str(wav), dtype="float32", always_2d=True)
                on, lab, _ = label_session(audio[:, 0], read_events(ev), self.cfg)
                self.gt = dict(zip(on.tolist(), lab))
            self.audio = FileSource(wav, self.cfg.sample_rate, speed=speed)
        else:
            self.audio = MicSource(self.cfg.sample_rate, device=device)
        self.detector = OnsetDetector(self.cfg.detector, self.cfg.sample_rate)
        self.pending: list[int] = []
        self.marks: list[tuple[int, str, bool]] = []   # (onset, label, is_key)
        self.n_keys = 0
        self.n_gt = 0
        self.n_correct = 0
        self.n_top3 = 0
        self.typed_marks: list[int] = []

        c = QtWidgets.QWidget()
        self.setCentralWidget(c)
        root = QtWidgets.QVBoxLayout(c)

        bar = QtWidgets.QHBoxLayout()
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self.clear)
        bar.addWidget(clear)
        bar.addWidget(QtWidgets.QLabel("min confidence"))
        self.conf = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.conf.setRange(0, 95)
        self.conf.setValue(0)
        self.conf.setFixedWidth(140)
        self.conf_lbl = QtWidgets.QLabel("0.00")
        self.conf.valueChanged.connect(lambda v: self.conf_lbl.setText(f"{v / 100:.2f}"))
        bar.addWidget(self.conf)
        bar.addWidget(self.conf_lbl)
        bar.addSpacing(20)
        bar.addWidget(QtWidgets.QLabel("detector threshold dB"))
        self.thr = QtWidgets.QDoubleSpinBox()
        self.thr.setRange(3, 40)
        self.thr.setValue(self.cfg.detector.threshold_db)
        self.thr.valueChanged.connect(lambda v: setattr(self.detector.cfg, "threshold_db", v))
        bar.addWidget(self.thr)
        for w in (clear, self.conf, self.thr):
            w.setFocusPolicy(QtCore.Qt.ClickFocus)
        bar.addStretch()
        self.stat = QtWidgets.QLabel()
        self.stat.setObjectName("stat")
        self.stat.setTextFormat(QtCore.Qt.RichText)
        bar.addWidget(self.stat)
        root.addLayout(bar)

        info = self.pred.info
        src = f"replaying <b>{self.audio.name}</b>" if file else f"mic <b>{self.audio.name}</b>"
        note = QtWidgets.QLabel(
            f"{src} · model val key accuracy {info.get('val_key_acc', 0):.1%} "
            f"(top-3 {info.get('val_key_top3', 0):.1%}), trained on {len(info.get('sessions', []))} sessions. "
            + ("" if file else "Type anywhere; if this window has focus, what you really typed is shown underneath for comparison."))
        note.setObjectName("stat")
        note.setWordWrap(True)
        root.addWidget(note)

        self.text = TextLog("predicted from sound")
        root.addWidget(self.text, stretch=2)
        self.truth = TextLog("ground truth" if file else "actually typed (only when this window has focus)")
        self.truth.setMaximumHeight(110)
        root.addWidget(self.truth)

        mid = QtWidgets.QHBoxLayout()
        self.scope = LiveScope(seconds=3.0)
        mid.addWidget(self.scope, stretch=3)
        right = QtWidgets.QVBoxLayout()
        self.bars = ProbBars(8)
        right.addWidget(self.bars, stretch=1)
        self.kb = KeyboardView("probability of each key for the last keystroke", cmap="inferno")
        right.addWidget(self.kb, stretch=1)
        mid.addLayout(right, stretch=2)
        root.addLayout(mid, stretch=5)

        self.resize(1400, 950)
        for seq in (QtGui.QKeySequence.Close, QtGui.QKeySequence.Quit):
            QtGui.QShortcut(seq, self, activated=self.close)
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.audio.start()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(30)

    def clear(self):
        self.text.clear_()
        self.truth.clear_()
        self.n_keys = self.n_gt = self.n_correct = self.n_top3 = 0

    def eventFilter(self, obj, ev):
        # In mic mode, keys typed into this window give a live ground-truth line
        if ev.type() == QtCore.QEvent.KeyPress and ev.key() == QtCore.Qt.Key_Escape:
            self.close()
            return True
        if ev.type() == QtCore.QEvent.KeyPress and not self.gt and not ev.isAutoRepeat():
            if isinstance(obj, QtWidgets.QAbstractSpinBox):
                return False
            name = qt_key_name(ev)
            if name:
                self.truth.add(name)
                self.typed_marks.append(self.audio.sample_at())
            return True
        return False

    def tick(self):
        x = self.audio.drain()
        if len(x):
            self.scope.push(x)
            self.pending.extend(self.detector.push(x))
        ready = [o for o in self.pending if o + self.fc.post <= self.scope.ring.end]
        if ready:
            self.pending = [o for o in self.pending if o not in ready]
            wins = []
            for o in ready:
                w = self.scope.ring.get(o - self.fc.pre, o + self.fc.post)
                wins.append(w if w is not None else np.zeros(self.fc.length, np.float32))
            probs = self.pred.predict_windows(np.stack(wins))
            for o, p in zip(ready, probs):
                self.handle(o, p)
        sc = self.scope
        vis = sc.visible(self.marks)
        keys = [m for m in vis if m[2]]
        other = [m for m in vis if not m[2]]
        sc.pred_m.set([sc.rel(m[0]) for m in keys], [m[1] for m in keys])
        sc.onset_m.set([sc.rel(m[0]) for m in other])
        sc.press_m.set([sc.rel(s) for s in sc.visible(self.typed_marks, key=lambda s: s)])
        sc.redraw(self.detector)
        self.kb.decay(0.97)
        if len(self.marks) > 400:
            self.marks = self.marks[-200:]
            self.typed_marks = self.typed_marks[-200:]
        if isinstance(self.audio, FileSource) and self.audio.finished and not self.pending:
            self.timer.setInterval(200)

    def handle(self, onset: int, p: np.ndarray):
        classes = self.pred.classes
        top = int(np.argmax(p))
        label = classes[top]
        truth = self.gt.get(onset)
        if label in (RELEASE, NOISE):
            self.marks.append((onset, "", False))
            if truth in KEYS:          # missed a real keystroke
                self.n_gt += 1
                self.truth.add(truth)
            return
        conf = float(p[top])
        self.marks.append((onset, LABELS.get(label, label), True))
        kp = p[self.key_idx] / max(p[self.key_idx].sum(), 1e-9)
        self.bars.set_probs([classes[i] for i in self.key_idx], kp)
        self.kb.set_values({classes[i]: float(v) ** 0.5 for i, v in zip(self.key_idx, kp)})
        self.kb.flash(label)
        if conf * 100 < self.conf.value():
            return
        self.n_keys += 1
        color = ""
        if truth is not None:
            if truth in KEYS:
                self.n_gt += 1
                ok = truth == label
                self.n_correct += ok
                self.n_top3 += truth in [classes[i] for i in np.argsort(p)[-3:]]
                color = "#7ae582" if ok else "#ff5d73"
                self.truth.add(truth)
            else:
                color = "#ffd166"      # model said key, truth says release/noise
        self.text.add(label, conf, color)
        msg = f"{self.n_keys} keystrokes"
        if self.n_gt:
            msg += (f" · accuracy <b style='color:#7ae582'>{self.n_correct / self.n_gt:.1%}</b>"
                    f" (top-3 {self.n_top3 / self.n_gt:.1%}) on {self.n_gt} true presses")
        self.stat.setText(msg)

    def closeEvent(self, e):
        self.timer.stop()
        try:
            self.audio.stop()
        except Exception:
            pass
        QtWidgets.QApplication.instance().removeEventFilter(self)
        super().closeEvent(e)
        QtWidgets.QApplication.instance().quit()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=MODEL_DIR / "model.pt")
    ap.add_argument("--file", type=Path, default=None, help="session dir or WAV to replay instead of the mic")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed for --file")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if not a.model.exists():
        sys.exit(f"No model at {a.model}. Train one with `uv run sonikeys-train`.")
    dev = int(a.device) if a.device and a.device.isdigit() else a.device
    app = QtWidgets.QApplication(sys.argv)
    apply_dark_theme(app)
    w = ListenWindow(a.model, a.file, dev, a.speed)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
