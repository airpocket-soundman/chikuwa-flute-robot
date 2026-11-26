"""Key practice: after a play, a small network moves the key of the next play of the same song (step8p3 on).

The memory's key can be wrong; then the song is moved too high or too low, its top or bottom notes are pushed to
the edge of the flute's range (the melody flattened there) or the flute cannot quite reach them.  A player
who hears that plays the next time in a key that fits.  The network reads, after every play:

  the score:  the share of notes that the key moved above / below the range, and how far (the moved pitch
              before the range's clamp: the memory's whistle pitch + the key)
  the play:   in 8 bands of the score's pitch across the range, how far the flute was from the score (heard or,
              in the simulator, played) and how often within 50 cent, and how much of the score is in the band

and gives a correction of the key in cents (added to the key of the next play; the corrections add up play
after play).  Trained in the simulator on keys made wrong on purpose (scripts/yamabiko_key_practice_train.py).
``features`` (NumPy, the rig) and ``features_torch`` (training) are the same sums.
"""
from __future__ import annotations

import numpy as np

BANDS = 8
FEATURES = 6 + 3 * BANDS
SCALE = 100.0                    # the network's output in 100 cents


def _features(xp, pitch, valid, cents, voice, moved, inside, low, high):
    """(B, FEATURES) from (B, T) arrays: ``pitch`` heard / played, ``valid`` heard, ``cents`` the score played
    (clamped), ``voice`` its notes, ``moved`` the score before the clamp, ``inside`` the song's instants."""
    f = lambda a: a.astype(np.float64) if xp is np else a.float()                       # noqa: E731
    v = f(voice & inside)
    n = v.sum(-1) + 1e-6
    relu = (lambda a: np.maximum(a, 0)) if xp is np else (lambda a: a.clamp(min=0))
    above, below = f(moved > high) * v, f(moved < low) * v
    feats = [above.sum(-1) / n, below.sum(-1) / n,
             (relu(moved - high) * v).sum(-1) / n / SCALE, (relu(low - moved) * v).sum(-1) / n / SCALE]
    big = 1e9
    if xp is np:
        top = np.where(v > 0, moved, -big).max(-1); bot = np.where(v > 0, moved, big).min(-1)
    else:
        top = xp.where(v > 0, moved, xp.full_like(moved, -big)).amax(-1); bot = xp.where(v > 0, moved, xp.full_like(moved, big)).amin(-1)
    clip = (lambda a: np.clip(a, -10, 10)) if xp is np else (lambda a: a.clamp(-10, 10))
    feats += [clip((top - high) / SCALE), clip((low - bot) / SCALE)]
    ok = v * f(valid)
    err = (pitch - cents) / SCALE
    err = np.clip(err, -3, 3) if xp is np else err.clamp(-3, 3)
    edges = np.linspace(low, high, BANDS + 1)
    for b in range(BANDS):
        lo_, hi_ = edges[b], edges[b + 1] + (1e-3 if b == BANDS - 1 else 0)
        band = f((cents >= lo_) & (cents < hi_)) * ok
        m = band.sum(-1)
        feats += [(err * band).sum(-1) / (m + 1e-6), (f((pitch - cents).__abs__() < 50) * band).sum(-1) / (m + 1e-6),
                  m / n]
    return xp.stack(feats, -1)


def features(pitch, valid, cents, voice, moved, inside, low, high):
    """NumPy (the rig): 1-D arrays of one play -> (FEATURES,)."""
    a = [np.asarray(x)[None] for x in (pitch, valid, cents, voice, moved, inside)]
    a[1], a[3], a[5] = a[1].astype(bool), a[3].astype(bool), a[5].astype(bool)
    return _features(np, *a, low, high)[0].astype(np.float32)


def features_torch(pitch, cents, voice, moved, inside, low, high):
    """PyTorch (the simulator: the played pitch is always 'heard')."""
    import torch
    return _features(torch, pitch, torch.ones_like(voice, dtype=torch.bool), cents, voice, moved, inside, low, high).float()


def torch_model():
    from torch import nn
    return nn.Sequential(nn.Linear(FEATURES, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))


def export(model) -> dict:
    return {f"kp.{i}.{k}": getattr(layer, "weight" if k == "w" else "bias").detach().cpu().numpy().astype(np.float32)
            for i, layer in enumerate(model) if hasattr(layer, "weight") for k in ("w", "b")}


class KeyPractice:
    """NumPy: ``correction(features)`` -> cents to add to the key of the next play."""

    def __init__(self, arrays):
        self.a = {k: np.asarray(v) for k, v in arrays.items()}
        self.layers = sorted({int(k.split(".")[1]) for k in self.a if k.startswith("kp.")})

    def correction(self, x):
        x = np.asarray(x, np.float32)
        for j, i in enumerate(self.layers):
            x = self.a[f"kp.{i}.w"] @ x + self.a[f"kp.{i}.b"]
            if j < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        return float(x[0]) * SCALE
