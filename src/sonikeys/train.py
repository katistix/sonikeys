"""Train the keystroke classifier on recorded sessions, with a live training dashboard.

    uv run sonikeys-train                 # dashboard
    uv run sonikeys-train --no-gui        # terminal only
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import DATA_DIR, KEYS, MODEL_DIR, Config
from .dataset import CLASSES, Dataset, build
from .features import logmel
from .model import KeyNet, best_device, save

KEY_IDX = np.array([CLASSES.index(k) for k in KEYS])


class Trainer:
    def __init__(self, ds: Dataset, cfg: Config, epochs: int = 60, batch: int = 128,
                 lr: float = 2e-3, val_frac: float = 0.15, holdout_last: bool = False,
                 seed: int = 0, out: Path = MODEL_DIR / "model.pt", log=print):
        self.ds, self.cfg, self.epochs, self.batch, self.out, self.log = ds, cfg, epochs, batch, out, log
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        n = len(ds.labels)
        if holdout_last and ds.session.max() > 0:
            val = ds.session == ds.session.max()
        else:  # stratified random split
            val = np.zeros(n, bool)
            for c in np.unique(ds.labels):
                idx = self.rng.permutation(np.flatnonzero(ds.labels == c))
                val[idx[: int(round(len(idx) * val_frac))]] = True
        self.tr, self.va = np.flatnonzero(~val), np.flatnonzero(val)
        self.device = best_device()
        self.model = KeyNet(len(CLASSES)).to(self.device)
        counts = np.bincount(ds.labels[self.tr], minlength=len(CLASSES)).astype(float)
        w = 1 / np.sqrt(np.maximum(counts, 1))
        w = w / w[counts > 0].mean()
        self.loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=self.device),
                                           label_smoothing=0.05)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-3)
        steps = epochs * int(np.ceil(len(self.tr) / batch))
        self.sched = torch.optim.lr_scheduler.OneCycleLR(self.opt, max_lr=lr, total_steps=max(steps, 1))
        self.stop = False
        self.log(f"train {len(self.tr)} / val {len(self.va)} windows · {len(CLASSES)} classes · device {self.device}")

    # ---------------------------------------------------------------- augmentation
    def _windows(self, idx: np.ndarray, augment: bool) -> np.ndarray:
        W, e, L = self.ds.windows, self.ds.extra, self.cfg.features.length
        if not augment:
            return W[idx, e : e + L]
        offs = self.rng.integers(0, 2 * e + 1, len(idx))
        x = np.stack([W[i, o : o + L] for i, o in zip(idx, offs)])
        sr = self.cfg.sample_rate
        for b in range(len(x)):
            if self.rng.random() < 0.25:  # tail of the next keystroke overlapping (fast typing)
                j = self.rng.choice(self.tr)
                sh = self.rng.integers(int(0.05 * sr), int(0.13 * sr))
                x[b, sh:] += W[j, e : e + L - sh] * self.rng.uniform(0.2, 1.0)
            if self.rng.random() < 0.5:   # background noise at a random SNR
                rms = np.sqrt(np.mean(x[b] ** 2)) + 1e-8
                snr = self.rng.uniform(10, 40)
                x[b] += self.rng.normal(0, rms / 10 ** (snr / 20), L).astype(np.float32)
        return x

    def _feats(self, idx, augment):
        f = logmel(self._windows(idx, augment), self.cfg.features, self.cfg.sample_rate)
        if augment:  # SpecAugment
            B, M, T = f.shape
            for b in range(B):
                if self.rng.random() < 0.5:
                    m0 = self.rng.integers(0, M - 8); f[b, m0 : m0 + self.rng.integers(1, 9)] = 0
                if self.rng.random() < 0.5:
                    t0 = self.rng.integers(0, T - 6); f[b, :, t0 : t0 + self.rng.integers(1, 7)] = 0
        return torch.from_numpy(f).to(self.device)

    # ---------------------------------------------------------------- loop
    def evaluate(self):
        self.model.eval()
        probs, losses = [], []
        with torch.no_grad():
            for s in range(0, len(self.va), 256):
                idx = self.va[s : s + 256]
                y = torch.from_numpy(self.ds.labels[idx]).to(self.device)
                logits = self.model(self._feats(idx, False))
                losses.append(self.loss_fn(logits, y).item() * len(idx))
                probs.append(torch.softmax(logits, -1).cpu().numpy())
        p = np.concatenate(probs) if probs else np.zeros((0, len(CLASSES)))
        y = self.ds.labels[self.va]
        pred = p.argmax(1)
        n = len(CLASSES)
        cm = np.bincount(y * n + pred, minlength=n * n).reshape(n, n)
        key = np.isin(y, KEY_IDX)
        top3 = np.mean([yy in np.argsort(pp)[-3:] for yy, pp in zip(y[key], p[key])]) if key.any() else 0
        return dict(val_loss=sum(losses) / max(1, len(self.va)), val_acc=float(np.mean(pred == y)) if len(y) else 0,
                    val_key_acc=float(np.mean(pred[key] == y[key])) if key.any() else 0,
                    val_key_top3=float(top3), cm=cm)

    def run(self, on_epoch=None):
        best, hist = -1.0, []
        for ep in range(1, self.epochs + 1):
            if self.stop:
                break
            self.model.train()
            t0 = time.time()
            perm = self.rng.permutation(self.tr)
            tl, tc, tn = 0.0, 0, 0
            for s in range(0, len(perm), self.batch):
                idx = perm[s : s + self.batch]
                if len(idx) < 2:
                    continue
                y = torch.from_numpy(self.ds.labels[idx]).to(self.device)
                logits = self.model(self._feats(idx, True))
                loss = self.loss_fn(logits, y)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                self.sched.step()
                tl += loss.item() * len(idx)
                tc += (logits.argmax(1) == y).sum().item()
                tn += len(idx)
            m = self.evaluate()
            m.update(epoch=ep, train_loss=tl / max(tn, 1), train_acc=tc / max(tn, 1),
                     lr=self.sched.get_last_lr()[0], secs=time.time() - t0)
            hist.append({k: v for k, v in m.items() if k != "cm"})
            if m["val_key_acc"] > best:
                best = m["val_key_acc"]
                m["saved"] = True
                save(self.out, self.model, CLASSES, self.cfg,
                     {"epoch": ep, "val_key_acc": best, "val_key_top3": m["val_key_top3"],
                      "n_train": len(self.tr), "sessions": [s.name for s in self.ds.stats]})
            self.log(f"ep {ep:3d}  loss {m['train_loss']:.3f}/{m['val_loss']:.3f}  "
                     f"acc {m['train_acc']:.1%}/{m['val_acc']:.1%}  key acc {m['val_key_acc']:.1%} "
                     f"(top3 {m['val_key_top3']:.1%}){'  ✓ saved' if m.get('saved') else ''}")
            if on_epoch:
                on_epoch(m)
        self.log(f"best val key accuracy {best:.1%} → {self.out}")
        return hist


def per_class_acc(cm: np.ndarray) -> np.ndarray:
    return np.diag(cm) / np.maximum(cm.sum(1), 1)


# ==================================================================== dashboard
def run_gui(trainer: Trainer, ds: Dataset):
    import pyqtgraph as pg
    from PySide6 import QtCore, QtGui, QtWidgets

    from .widgets import ACCENT, LABELS, PRESS, RED_GREEN, KeyboardView, apply_dark_theme

    class Worker(QtCore.QThread):
        epoch = QtCore.Signal(dict)
        line = QtCore.Signal(str)

        def run(self):
            trainer.log = self.line.emit
            trainer.run(self.epoch.emit)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    apply_dark_theme(app)
    win = QtWidgets.QMainWindow()
    win.setWindowTitle("sonikeys · train")
    c = QtWidgets.QWidget()
    win.setCentralWidget(c)
    grid = QtWidgets.QGridLayout(c)

    glw = pg.GraphicsLayoutWidget()
    lp = glw.addPlot(row=0, col=0, title="loss")
    lp.addLegend(offset=(-10, 10))
    tr_l = lp.plot(pen=pg.mkPen(ACCENT, width=2), name="train")
    va_l = lp.plot(pen=pg.mkPen(PRESS, width=2), name="val")
    ap = glw.addPlot(row=1, col=0, title="accuracy")
    ap.addLegend(offset=(-10, -10))
    ap.setYRange(0, 1)
    tr_a = ap.plot(pen=pg.mkPen(ACCENT, width=2), name="train (all classes)")
    va_a = ap.plot(pen=pg.mkPen(PRESS, width=2), name="val keys top-1")
    va_3 = ap.plot(pen=pg.mkPen("#ffd166", width=2, style=QtCore.Qt.DashLine), name="val keys top-3")
    ap.setLabel("bottom", "epoch")
    grid.addWidget(glw, 0, 0)

    # Confusion matrix
    cmw = pg.GraphicsLayoutWidget()
    cmp_ = cmw.addPlot(title="validation confusion (row = true key, normalised)")
    img = pg.ImageItem(axisOrder="row-major")
    img.setLookupTable(pg.colormap.get("magma").getLookupTable(nPts=256))
    cmp_.addItem(img)
    cmp_.invertY(True)
    cmp_.setAspectLocked(True)
    names = [LABELS.get(k, k) for k in CLASSES]
    ticks = [(i + 0.5, n if len(n) < 4 else n[:3]) for i, n in enumerate(names)]
    for ax in ("bottom", "left"):
        cmp_.getAxis(ax).setTicks([ticks])
        cmp_.getAxis(ax).setStyle(tickFont=QtGui.QFont("Menlo", 8))
    cmp_.setLabel("bottom", "predicted")
    grid.addWidget(cmw, 0, 1, 2, 1)

    kb = KeyboardView("per-key validation accuracy", cmap=RED_GREEN)
    grid.addWidget(kb, 1, 0)

    logbox = QtWidgets.QPlainTextEdit()
    logbox.setReadOnly(True)
    logbox.setFont(QtGui.QFont("Menlo", 11))
    logbox.setMaximumHeight(170)
    grid.addWidget(logbox, 2, 0, 1, 2)
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 1)
    grid.setRowStretch(0, 3)
    grid.setRowStretch(1, 2)

    for s in ds.stats:
        logbox.appendPlainText(f"{s.name}: {s.seconds:.0f}s, {s.presses} presses, "
                               f"{s.matched_presses / max(1, s.presses):.0%} matched, lag {s.lag_ms:+.1f} ms")
    counts = np.bincount(ds.labels, minlength=len(CLASSES))
    logbox.appendPlainText("windows per class: " + ", ".join(f"{LABELS.get(k, k)}={n}" for k, n in zip(CLASSES, counts)))

    H = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_key_acc", "val_key_top3")}

    def on_epoch(m):
        for k in H:
            H[k].append(m[k])
        x = np.arange(1, len(H["train_loss"]) + 1)
        tr_l.setData(x, H["train_loss"]); va_l.setData(x, H["val_loss"])
        tr_a.setData(x, H["train_acc"]); va_a.setData(x, H["val_key_acc"]); va_3.setData(x, H["val_key_top3"])
        cm = m["cm"].astype(float)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        img.setImage(cmn, levels=(0, 1))
        img.setRect(QtCore.QRectF(0, 0, len(CLASSES), len(CLASSES)))
        acc = per_class_acc(m["cm"])
        support = m["cm"].sum(1)
        kb.set_values({k: float(acc[i]) for i, k in enumerate(CLASSES) if k in KEYS and support[i]},
                      {k: f"{acc[i]:.0%}" for i, k in enumerate(CLASSES) if k in KEYS and support[i]})
        win.setWindowTitle(f"sonikeys · train · epoch {m['epoch']}/{trainer.epochs} · "
                           f"val key acc {m['val_key_acc']:.1%}")

    worker = Worker()
    worker.epoch.connect(on_epoch)
    worker.line.connect(logbox.appendPlainText)
    win.resize(1400, 900)
    win.show()
    worker.start()
    app.aboutToQuit.connect(lambda: (setattr(trainer, "stop", True), worker.wait()))
    return app, win, worker


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, default=MODEL_DIR / "model.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--holdout-last", action="store_true",
                    help="validate on the most recent session instead of a random split")
    ap.add_argument("--no-gui", action="store_true")
    a = ap.parse_args()

    cfg = Config()
    ds = build(a.data, cfg)
    counts = np.bincount(ds.labels, minlength=len(CLASSES))
    low = [k for k, n in zip(CLASSES, counts) if k in KEYS and n < 20]
    if low:
        print(f"warning: few examples for {', '.join(low)} — record more drills for these keys")
    trainer = Trainer(ds, cfg, epochs=a.epochs, batch=a.batch, lr=a.lr,
                      holdout_last=a.holdout_last, out=a.out)
    if a.no_gui:
        trainer.run()
    else:
        app, _win, _worker = run_gui(trainer, ds)
        sys.exit(app.exec())


if __name__ == "__main__":
    main()
