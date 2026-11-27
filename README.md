# sonikeys 🎙️⌨️

**Figure out what you typed just from the sound of your keyboard.**

Every key on a keyboard sounds slightly different. sonikeys records you typing, trains a small neural network on
those sounds, then listens through the microphone and guesses each key you press, live.

Built and tested on a MacBook Air (built-in keyboard + built-in mic).

![Training dashboard](docs/train.webp)
*Training: loss/accuracy curves, confusion matrix, and per-key accuracy. About 80% top-1 and 91% top-3 on held-out
keystrokes, after ~10 minutes of typing data.*

![Live prediction](docs/listen.webp)
*Listening live: the text guessed from sound (top) vs. what was actually typed (bottom), with the waveform,
spectrogram and the model's guesses for the last key.*

## How it works

1. **Record.** Type prompts while the app records the mic and logs each key you press.
2. **Find keystrokes.** An onset detector finds the clicks in the audio, and each click is matched to the key logged at that moment.
3. **Train.** Each click becomes a 150 ms spectrogram, and a CNN (PyTorch) learns which key made it.
4. **Listen.** The same detector and model run live on the microphone.

## Quick start

You need macOS (or Linux), Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/katistix/sonikeys.git
cd sonikeys
uv sync
```

**1. Record some typing** (aim for ~20 minutes in total; several short sessions is fine)

```bash
uv run sonikeys-collect
```

Click **Record** and type the prompts. Typos don't matter. Quit with **Esc**; your session is saved.
The keyboard at the bottom shows how many samples each key has so far.

**2. Train**

```bash
uv run sonikeys-train
```

This trains on all your recordings and saves the best model to `models/model.pt`.

**3. Listen**

```bash
uv run sonikeys-listen
```

Type anywhere and watch the predictions appear.

> macOS will ask for microphone access the first time. Allow it for your terminal app.

## Tips

- **Don't move anything.** Record and listen with the laptop in the same place, in the same room.
- **More data = better.** Accuracy goes up a lot with each extra session.
- **Live is harder than the test set.** Fast typing makes key sounds overlap, so slow, deliberate typing gets the best results.
- `uv run sonikeys-train --holdout-last` tests the model on your newest recording only, which is a more honest score.
- `uv run sonikeys-listen --file data/sessions/<id>` replays a recording and scores the model against what you really typed.

## Project layout

```
src/sonikeys/
  collect.py   typing test + recorder
  train.py     training + dashboard
  listen.py    live prediction
  onsets.py    finds keystrokes in audio
  dataset.py   matches keystrokes to key labels
  features.py  audio → spectrogram
  model.py     the CNN
  widgets.py   live plots
```

## Why this matters

This is a known security risk called an *acoustic side-channel attack*. A
[2023 study](https://arxiv.org/abs/2308.01074) reached ~95% accuracy on MacBook keystrokes recorded with a nearby
phone. Be mindful of open mics (video calls, recordings) when typing passwords.

Only use this on your own keyboard and recordings.

## License

MIT
