"""The ear as a network (step3): 20 ms of raw microphone samples to the flute's pitch and whether it sounds.

It replaces YIN (flute_rl/pitch.py) in front of the performers.  A small 1-D convolutional network reads the
320 samples (normalised by their RMS) the rig hears every 10 ms and scores 96 pitch bins of 25 cent from
-600 to +1800 cent re A4 (about 310..1250 Hz) plus a voicing logit; the pitch is the probability-weighted
mean of the bins around the best one.  Trained on the rig's own recordings (scripts/yamabiko_ear_train.py),
labels found offline with more time and context (scripts/yamabiko_ear_data.py).  The NumPy version below has
no torch, for the UNO Q.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

BIN_CENTS, LOW_CENTS, BINS = 25.0, -600.0, 96      # step3's ear (ear_01): the flute only
FRAME = 320
# step5's common ear: the flute and a whistle, about 310 Hz .. 4 kHz (-600 .. +3825 cent re A4)
WIDE_BINS = 178


def bin_cents(low_cents: float = LOW_CENTS, bins: int = BINS):
    return low_cents + BIN_CENTS * np.arange(bins)


@dataclass(frozen=True)
class EarConfig:
    channels: tuple = (24, 32, 48)
    hidden: int = 128
    low_cents: float = LOW_CENTS        # centre of the first bin
    bins: int = BINS                    # 25-cent bins
    level: bool = False                 # also feed the frame's level (the input is normalised, so it is lost)

    @classmethod
    def wide(cls, **kw):
        return cls(bins=WIDE_BINS, **kw)


def level_feature(rms):
    """The frame's level as the network sees it: (dBFS + 40) / 20, about -1 for the room, +2 for a loud note."""
    return (20.0 * np.log10(np.maximum(rms, 1e-6)) + 40.0) / 20.0


def torch_model(config: EarConfig = EarConfig()):
    import torch
    from torch import nn

    class EarNet(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            c1, c2, c3 = cfg.channels
            self.conv = nn.Sequential(nn.Conv1d(1, c1, 32, stride=4), nn.ReLU(),       # 320 -> 73
                                      nn.Conv1d(c1, c2, 8, stride=2), nn.ReLU(),       # 73 -> 33
                                      nn.Conv1d(c2, c3, 5, stride=2), nn.ReLU())       # 33 -> 15
            self.fc = nn.Sequential(nn.Linear(c3 * 15 + int(cfg.level), cfg.hidden), nn.ReLU(),
                                    nn.Linear(cfg.hidden, cfg.bins + 1))

        @staticmethod
        def normalize(x):
            x = x - x.mean(1, keepdim=True)
            return x / (x.pow(2).mean(1, keepdim=True).sqrt() + 1e-4)

        def embed(self, x):
            """The ear's own code of a frame: the hidden layer before the pitch bins (B, hidden).  step6's score
            memory writes this, not the pitch."""
            z = self.conv(self.normalize(x)[:, None]).flatten(1)
            if self.config.level:
                rms = (x - x.mean(1, keepdim=True)).pow(2).mean(1, keepdim=True).sqrt()
                z = torch.cat([z, (20.0 * torch.log10(rms.clamp_min(1e-6)) + 40.0) / 20.0], 1)
            return self.fc[1](self.fc[0](z))

        def forward(self, x):
            """x: (B, 320) float samples in [-1, 1).  Returns (pitch logits (B, bins), voicing logit (B,))."""
            out = self.fc[2](self.embed(x))
            return out[:, :self.config.bins], out[:, self.config.bins]

        def checkpoint(self, **metadata):
            return {"format": "yamabiko-ear-v1", "config": asdict(self.config), "state_dict": self.state_dict(),
                    **metadata}

    return EarNet(config)


def decode(logits, voiced_logit, low_cents: float = LOW_CENTS):
    """(cents, voiced probability) from the network's outputs (NumPy or torch arrays of one frame or many).
    The number of bins is the logits' width; ``low_cents`` is the first bin's centre."""
    logits = np.asarray(logits, np.float64)
    single = logits.ndim == 1
    logits = np.atleast_2d(logits)
    bins = logits.shape[1]
    best = logits.argmax(1)
    cents = np.empty(len(logits))
    centres = bin_cents(low_cents, bins)
    for i, b in enumerate(best):
        lo, hi = max(0, b - 2), min(bins, b + 3)
        p = np.exp(logits[i, lo:hi] - logits[i, lo:hi].max())
        cents[i] = (p * centres[lo:hi]).sum() / p.sum()
    voiced = 1.0 / (1.0 + np.exp(-np.asarray(voiced_logit, np.float64)))
    return (cents[0], float(np.atleast_1d(voiced)[0])) if single else (cents, voiced)


def export(model):
    arrays = {"ear.low_cents": np.array(float(model.config.low_cents)), "ear.bins": np.array(int(model.config.bins)),
              "ear.level": np.array(int(model.config.level))}
    for i, layer in enumerate(model.conv):
        if hasattr(layer, "weight"):
            arrays[f"ear.conv{i}.w"] = layer.weight.detach().cpu().numpy().astype(np.float32)
            arrays[f"ear.conv{i}.b"] = layer.bias.detach().cpu().numpy().astype(np.float32)
            arrays[f"ear.conv{i}.stride"] = np.array(layer.stride[0])
    for i, layer in enumerate(model.fc):
        if hasattr(layer, "weight"):
            arrays[f"ear.fc{i}.w"] = layer.weight.detach().cpu().numpy().astype(np.float32)
            arrays[f"ear.fc{i}.b"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    return arrays


class Ear:
    """The ear network on NumPy: ``hear(samples)`` -> (cents or NaN, voiced probability); ``track(pcm)`` hears a
    whole recording every 10 ms (the whistle, step5)."""

    def __init__(self, arrays, voiced_threshold: float = .5):
        self.a = {k: np.asarray(v) for k, v in arrays.items()}
        self.low_cents = float(self.a.get("ear.low_cents", LOW_CENTS))     # files before step5 have neither
        self.bins = int(self.a.get("ear.bins", BINS))
        self.level = bool(self.a.get("ear.level", 0))
        self.convs = sorted({k.split(".")[1] for k in self.a if k.startswith("ear.conv")}, key=lambda s: int(s[4:]))
        self.fcs = sorted({k.split(".")[1] for k in self.a if k.startswith("ear.fc")}, key=lambda s: int(s[2:]))
        self.threshold = voiced_threshold
        # every convolution as one matrix product: (out, in * kernel) @ the gathered columns (in * kernel, n)
        self.flat = {name: np.ascontiguousarray(self.a[f"ear.{name}.w"].reshape(self.a[f"ear.{name}.w"].shape[0], -1))
                     for name in self.convs}
        self.gather = {}

    def forward(self, x):
        return self._run(x)[0]

    def embed(self, x):
        """The hidden layer before the pitch bins (the ear's own code of the frame, for step6's memory)."""
        return self._run(x)[1]

    def _run(self, x):
        x = np.asarray(x, np.float32)
        x = x - x.mean()
        rms = float(np.sqrt(np.mean(x * x)))
        x = x / (rms + 1e-4)
        h = x[None, :]                                           # (channels, length)
        for name in self.convs:
            w, b, s = self.a[f"ear.{name}.w"], self.a[f"ear.{name}.b"], int(self.a[f"ear.{name}.stride"])
            k = w.shape[2]
            n = (h.shape[1] - k) // s + 1
            take = self.gather.get((name, h.shape))
            if take is None:                                                 # where each column's samples lie in h
                idx = np.arange(k)[:, None] + s * np.arange(n)[None, :]      # (k, n)
                take = (np.arange(h.shape[0])[:, None, None] * h.shape[1] + idx[None]).reshape(-1, n)
                self.gather[(name, h.shape)] = take
            cols = h.ravel().take(take)                                      # (cin * k, n)
            h = np.maximum(self.flat[name] @ cols + b[:, None], 0.0)
        z = h.reshape(-1)
        if self.level:
            z = np.append(z, np.float32(level_feature(rms)))
        hidden = None
        for i, name in enumerate(self.fcs):
            z = self.a[f"ear.{name}.w"] @ z + self.a[f"ear.{name}.b"]
            if i < len(self.fcs) - 1:
                z = np.maximum(z, 0.0)
                hidden = z
        return (z[:self.bins], z[self.bins]), hidden

    def hear(self, samples):
        """samples: the last 320 samples as floats in [-1, 1) (or int16)."""
        x = np.asarray(samples)
        if x.dtype.kind in "iu":
            x = x / 32768.0
        logits, v = self.forward(x)
        cents, voiced = decode(logits, v, self.low_cents)
        return (cents if voiced >= self.threshold else float("nan")), voiced

    def track(self, pcm, sr: int = 16000, hop_s: float = .01):
        """Pitch of a recording every 10 ms, in cents re A4 (NaN where nothing sounds), each from the last 20 ms
        as on the rig.  ``sr`` must be the microphone's 16 kHz (the frame is 320 samples)."""
        if sr != 16000:
            raise ValueError("the ear hears 16 kHz")
        x = np.asarray(pcm)
        x = x / 32768.0 if x.dtype.kind in "iu" else x.astype(np.float64)
        hop = int(round(sr * hop_s))
        out = []
        for end in range(FRAME, len(x) + 1, hop):
            out.append(self.hear(x[end - FRAME:end])[0])
        return np.array(out)
