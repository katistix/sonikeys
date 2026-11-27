"""Reusable realtime widgets (PySide6 + pyqtgraph)."""

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .config import KEYS, SAMPLE_RATE

ACCENT = "#4cc9f0"
PRESS = "#f72585"
RELEASE_C = "#7209b7"
ONSET = "#ffd166"
BG = "#11131a"
PANEL = "#1a1d27"
TEXT = "#e6e6eb"
MUTED = "#8b8fa3"


def apply_dark_theme(app: QtWidgets.QApplication):
    app.setStyle("Fusion")
    p = QtGui.QPalette()
    for role, c in [
        (QtGui.QPalette.Window, BG), (QtGui.QPalette.WindowText, TEXT),
        (QtGui.QPalette.Base, PANEL), (QtGui.QPalette.AlternateBase, BG),
        (QtGui.QPalette.Text, TEXT), (QtGui.QPalette.Button, PANEL),
        (QtGui.QPalette.ButtonText, TEXT), (QtGui.QPalette.Highlight, ACCENT),
        (QtGui.QPalette.HighlightedText, BG), (QtGui.QPalette.ToolTipBase, PANEL),
        (QtGui.QPalette.ToolTipText, TEXT),
    ]:
        p.setColor(role, QtGui.QColor(c))
    app.setPalette(p)
    app.setStyleSheet(f"""
        QWidget {{ font-size: 13px; }}
        QGroupBox {{ border: 1px solid #2a2e3d; border-radius: 8px; margin-top: 14px; padding: 6px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {MUTED}; }}
        QPushButton {{ background: #262a38; border: 1px solid #343a4f; border-radius: 6px; padding: 6px 14px; }}
        QPushButton:hover {{ background: #30354a; }}
        QPushButton:checked {{ background: {PRESS}; color: white; border-color: {PRESS}; }}
        QLabel#stat {{ color: {MUTED}; }}
    """)
    pg.setConfigOptions(antialias=True, background=PANEL, foreground=MUTED)


class Ring:
    """Fixed-size ring buffer of the most recent samples, tracking the absolute sample index."""

    def __init__(self, n: int):
        self.buf = np.zeros(n, dtype=np.float32)
        self.end = 0  # absolute index one past the newest sample

    def push(self, x: np.ndarray):
        n = len(self.buf)
        if len(x) >= n:
            self.buf[:] = x[-n:]
        else:
            self.buf = np.roll(self.buf, -len(x))
            self.buf[-len(x):] = x
        self.end += len(x)

    def get(self, start_abs: int, end_abs: int) -> np.ndarray | None:
        n = len(self.buf)
        s = start_abs - (self.end - n)
        e = end_abs - (self.end - n)
        if s < 0 or e > n:
            return None
        return self.buf[s:e]


class Markers:
    """Vertical marker lines with labels on a plot, positioned in seconds relative to 'now'."""

    def __init__(self, plot: pg.PlotItem, color: str, y0: float, y1: float, label_y: float,
                 width: float = 1.5, pool: int = 60, anchor=(0.5, 0.0)):
        self.plot = plot
        self.y0, self.y1, self.label_y = y0, y1, label_y
        line_c = QtGui.QColor(color)
        line_c.setAlpha(150)
        self.lines = pg.PlotDataItem(pen=pg.mkPen(line_c, width=width, style=QtCore.Qt.DashLine),
                                     connect="pairs")
        plot.addItem(self.lines)
        self.texts = []
        for _ in range(pool):
            t = pg.TextItem(color=color, anchor=anchor)
            t.setFont(QtGui.QFont("Menlo", 11, QtGui.QFont.Bold))
            t.hide()
            plot.addItem(t)
            self.texts.append(t)

    def set(self, xs: list[float], labels: list[str] | None = None):
        if xs:
            x = np.repeat(np.asarray(xs, dtype=float), 2)
            y = np.tile([self.y0, self.y1], len(xs))
            self.lines.setData(x, y)
        else:
            self.lines.setData([], [])
        labels = labels or []
        for i, t in enumerate(self.texts):
            if i < len(labels) and i < len(xs) and labels[i]:
                t.setText(labels[i])
                t.setPos(xs[i], self.label_y)
                t.show()
            else:
                t.hide()


class LiveScope(QtWidgets.QWidget):
    """Waveform + detector energy + scrolling spectrogram, all sharing a 'seconds ago' x-axis."""

    def __init__(self, seconds: float = 4.0, sr: int = SAMPLE_RATE, parent=None):
        super().__init__(parent)
        self.sr = sr
        self.seconds = seconds
        self.ring = Ring(int(sr * seconds))
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.glw)

        # Waveform
        self.wave = self.glw.addPlot(row=0, col=0)
        self.wave.setLabel("left", "amplitude")
        self.wave.setXRange(-seconds, 0, padding=0)
        self.wave.setYRange(-1, 1, padding=0)
        self.wave.hideButtons()
        self.wave.setMouseEnabled(False, False)
        self.wave_curve = self.wave.plot(pen=pg.mkPen(ACCENT, width=1))
        self.wave_curve.setDownsampling(auto=True, method="peak")
        self.wave_curve.setClipToView(True)
        self.gain = 1.0

        # Detector energy vs floor+threshold
        self.energy = self.glw.addPlot(row=1, col=0)
        self.energy.setLabel("left", "energy dB")
        self.energy.setXLink(self.wave)
        self.energy.hideButtons()
        self.energy.setMouseEnabled(False, False)
        self.energy.setYRange(-100, -10)
        self.e_curve = self.energy.plot(pen=pg.mkPen("#a0e7a0", width=1.2))
        self.t_curve = self.energy.plot(pen=pg.mkPen(ONSET, width=1, style=QtCore.Qt.DashLine))

        # Spectrogram
        self.spec = self.glw.addPlot(row=2, col=0)
        self.spec.setLabel("left", "kHz")
        self.spec.setLabel("bottom", "seconds ago")
        self.spec.setXLink(self.wave)
        self.spec.hideButtons()
        self.spec.setMouseEnabled(False, False)
        self.n_fft, self.s_hop = 1024, 480
        self.cols = int(seconds * sr / self.s_hop)
        self.n_bins = self.n_fft // 2 + 1
        self.spec_img = np.full((self.cols, self.n_bins), -110.0, dtype=np.float32)
        self.img = pg.ImageItem(axisOrder="col-major")
        self.img.setLookupTable(pg.colormap.get("inferno").getLookupTable(nPts=256))
        self.img.setLevels([-110, -30])
        self.spec.addItem(self.img)
        self.img.setImage(self.spec_img, autoLevels=False, levels=(-110, -50))
        self.img.setRect(QtCore.QRectF(-seconds, 0, seconds, sr / 2000))  # needs image size set
        self.spec.setYRange(0, 20)
        self._spec_pending = np.zeros(0, dtype=np.float32)
        self._win = np.hanning(self.n_fft).astype(np.float32)

        for plot, (y0, y1) in ((self.wave, (-1, 1)), (self.energy, (-100, -10)), (self.spec, (0, 20))):
            plot.disableAutoRange()
            plot.setXRange(-seconds, 0, padding=0)
            plot.setYRange(y0, y1, padding=0)

        self.glw.ci.layout.setRowStretchFactor(0, 3)
        self.glw.ci.layout.setRowStretchFactor(1, 2)
        self.glw.ci.layout.setRowStretchFactor(2, 3)

        self.press_m = Markers(self.wave, PRESS, -1, 1, 1.0)
        self.rel_m = Markers(self.wave, RELEASE_C, -0.6, 0.6, -0.6, width=1, anchor=(0.5, 1.0))
        self.onset_m = Markers(self.energy, ONSET, -100, -10, -10, width=1)
        self.pred_m = Markers(self.spec, "#ffffff", 0, 20, 20, width=1.2)
        self.levels = np.array([-110.0, -50.0])

    def push(self, x: np.ndarray):
        if len(x) == 0:
            return
        self.ring.push(x)
        # Incremental spectrogram columns
        buf = np.concatenate([self._spec_pending, x])
        n_new = max(0, (len(buf) - self.n_fft) // self.s_hop + 1)
        if n_new:
            idx = np.arange(self.n_fft)[None, :] + self.s_hop * np.arange(n_new)[:, None]
            frames = buf[idx] * self._win
            db = 10 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-12)
            db = db.astype(np.float32)
            if n_new >= self.cols:
                self.spec_img[:] = db[-self.cols:]
            else:
                self.spec_img = np.roll(self.spec_img, -n_new, axis=0)
                self.spec_img[-n_new:] = db
            buf = buf[n_new * self.s_hop :]
        self._spec_pending = buf

    def rel(self, abs_sample: int) -> float:
        return (abs_sample - self.ring.end) / self.sr

    def visible(self, items, key=lambda it: it[0]):
        lo = self.ring.end - len(self.ring.buf)
        return [it for it in items if lo <= key(it) <= self.ring.end]

    def redraw(self, detector=None):
        y = self.ring.buf
        peak = float(np.max(np.abs(y[-self.sr :]))) if len(y) else 0.0
        # gentle auto-gain so quiet laptop mics are still visible
        target = 1.0 / max(peak * 1.2, 0.02)
        self.gain += 0.1 * (min(target, 50) - self.gain)
        t = (np.arange(len(y)) - len(y)) / self.sr
        self.wave_curve.setData(t, np.clip(y * self.gain, -1, 1))
        # adaptive colour levels: background (median) maps to black, 45 dB of range above it
        lo = float(np.percentile(self.spec_img[::4, 4:], 50)) + 3
        self.levels += 0.05 * (np.array([lo, lo + 45]) - self.levels)
        self.img.setImage(self.spec_img, autoLevels=False, levels=tuple(self.levels))
        if detector is not None and detector.history:
            h = np.asarray(detector.history[-int(self.seconds * self.sr / detector.cfg.hop):])
            ht = (h[:, 0] - self.ring.end) / self.sr
            self.e_curve.setData(ht, h[:, 1])
            self.t_curve.setData(ht, h[:, 2] + detector.cfg.threshold_db)


# --------------------------------------------------------------------------- keyboard heatmap

ROWS = [
    (0.0, list("qwertyuiop")),
    (0.25, list("asdfghjkl")),
    (0.75, list("zxcvbnm") + [",", "."]),
]
LABELS = {"space": "space", "enter": "⏎", "backspace": "⌫", "shift": "⇧"}


def keyboard_layout() -> dict[str, QtCore.QRectF]:
    """Key -> rect in key units (1 unit = one letter key)."""
    r: dict[str, QtCore.QRectF] = {}
    for row, (offset, keys) in enumerate(ROWS):
        for i, k in enumerate(keys):
            r[k] = QtCore.QRectF(offset + i + 0.75, row, 0.92, 0.92)
    r["backspace"] = QtCore.QRectF(10.75, 0, 1.4, 0.92)
    r["enter"] = QtCore.QRectF(10.0, 1, 2.15, 0.92)
    r["shift"] = QtCore.QRectF(0.0, 2, 1.42, 0.92)
    r["space"] = QtCore.QRectF(3.25, 3, 5.5, 0.92)
    return r


class KeyboardView(QtWidgets.QWidget):
    """Draws a keyboard, each key filled by a value in [0, 1] with an optional caption."""

    def __init__(self, title: str = "", cmap: "str | pg.ColorMap" = "viridis", parent=None):
        super().__init__(parent)
        self.layout_rects = keyboard_layout()
        self.values: dict[str, float] = {}
        self.captions: dict[str, str] = {}
        self.highlight: dict[str, float] = {}   # key -> glow strength (decays)
        self.title = title
        cm = pg.colormap.get(cmap) if isinstance(cmap, str) else cmap
        self.lut = cm.getLookupTable(nPts=256, alpha=False)
        self.setMinimumHeight(170)

    def set_values(self, values: dict[str, float], captions: dict[str, str] | None = None):
        self.values = values
        self.captions = captions or {}
        self.update()

    def flash(self, key: str, strength: float = 1.0):
        self.highlight[key] = strength
        self.update()

    def decay(self, f: float = 0.85):
        if self.highlight:
            self.highlight = {k: v * f for k, v in self.highlight.items() if v * f > 0.03}
            self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor(PANEL))
        top = 22 if self.title else 6
        if self.title:
            p.setPen(QtGui.QColor(MUTED))
            p.drawText(10, 16, self.title)
        u = min((self.width() - 20) / 12.25, (self.height() - top - 8) / 4.0)
        ox = (self.width() - 12.25 * u) / 2
        for k, r in self.layout_rects.items():
            rect = QtCore.QRectF(ox + r.x() * u, top + r.y() * u, r.width() * u, r.height() * u)
            v = self.values.get(k)
            if v is None:
                fill = QtGui.QColor("#262a38")
            else:
                c = self.lut[int(np.clip(v, 0, 1) * 255)]
                fill = QtGui.QColor(int(c[0]), int(c[1]), int(c[2]))
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(fill)
            p.drawRoundedRect(rect, 6, 6)
            g = self.highlight.get(k, 0)
            if g > 0:
                glow = QtGui.QColor(PRESS)
                glow.setAlphaF(min(1.0, g))
                p.setPen(QtGui.QPen(glow, 3))
                p.setBrush(QtCore.Qt.NoBrush)
                p.drawRoundedRect(rect.adjusted(-2, -2, 2, 2), 7, 7)
            lum = 0.3 * fill.redF() + 0.6 * fill.greenF() + 0.1 * fill.blueF()
            p.setPen(QtGui.QColor("#111" if lum > 0.55 else TEXT))
            f = p.font()
            f.setPointSizeF(max(8, u * 0.3))
            f.setBold(True)
            p.setFont(f)
            cap = self.captions.get(k)
            label = LABELS.get(k, k.upper())
            if cap:
                p.drawText(rect.adjusted(0, 2, 0, -rect.height() * 0.35), QtCore.Qt.AlignCenter, label)
                f.setPointSizeF(max(7, u * 0.2))
                f.setBold(False)
                p.setFont(f)
                p.drawText(rect.adjusted(0, rect.height() * 0.45, 0, 0), QtCore.Qt.AlignCenter, cap)
            else:
                p.drawText(rect, QtCore.Qt.AlignCenter, label)
        p.end()


class ProbBars(pg.PlotWidget):
    """Top-k class probabilities for the latest keystroke."""

    def __init__(self, k: int = 8, parent=None):
        super().__init__(parent)
        self.k = k
        self.setMouseEnabled(False, False)
        self.hideButtons()
        self.setYRange(0, 1)
        self.setXRange(-0.6, k - 0.4)
        self.setLabel("left", "p")
        self.bars = pg.BarGraphItem(x=np.arange(k), height=np.zeros(k), width=0.7, brush=ACCENT)
        self.addItem(self.bars)
        self.getAxis("bottom").setStyle(tickFont=QtGui.QFont("Menlo", 11))

    def set_probs(self, classes: list[str], probs: np.ndarray):
        order = np.argsort(probs)[::-1][: self.k]
        h = probs[order]
        brushes = [PRESS if i == 0 else ACCENT for i in range(len(order))]
        self.bars.setOpts(height=h, brushes=brushes)
        ticks = [(i, LABELS.get(classes[j], classes[j])) for i, j in enumerate(order)]
        self.getAxis("bottom").setTicks([ticks])


RED_GREEN = pg.ColorMap([0.0, 0.5, 0.8, 1.0], ["#7a1f2b", "#d9822b", "#e9d758", "#3fb950"])


def qt_key_name(event: QtGui.QKeyEvent) -> str | None:
    """Layout-independent name for a Qt key event, or None if it's not one we model."""
    k = event.key()
    if QtCore.Qt.Key_A <= k <= QtCore.Qt.Key_Z:
        return chr(ord("a") + k - QtCore.Qt.Key_A)
    return {
        QtCore.Qt.Key_Space: "space", QtCore.Qt.Key_Return: "enter", QtCore.Qt.Key_Enter: "enter",
        QtCore.Qt.Key_Backspace: "backspace", QtCore.Qt.Key_Shift: "shift",
        QtCore.Qt.Key_Comma: ",", QtCore.Qt.Key_Period: ".",
        QtCore.Qt.Key_Less: ",", QtCore.Qt.Key_Greater: ".",
    }.get(k)


assert set(keyboard_layout()) == set(KEYS)
