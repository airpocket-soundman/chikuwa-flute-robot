"""The fair copy: a small network that reads the whole song as the memory recalled it and writes it clean.

The score memory (score_memory.py) keeps the song in a matrix and reads every instant back through a bump about
1 / max_hz wide, so the recalled pitch wavers inside a note (about twice the rule score's step-to-step change)
and the note changes are blurred over some 70 ms; the voice (sound or rest) is soft at the edges too.  step8
reads the whole song back before it plays anyway, so a network that sees all of it, before and after every
instant, can put the notes straight: flat inside a note, the changes sharp, the rests where they belong.

Input per instant: the recalled whistle pitch (before the key, in 1000 cents around RAW_MID), the voice logit
and the bump's mass (how much was written near it).  A stack of residual 1-D convolutions, dilated 1, 2, 4, ...
(not causal: it looks about 0.6 s either way), gives a correction of the pitch (in 100 cents) and a new voice
logit; the correction's median over the sounding instants is taken off (the key is the memory's: key2).  Taught on the rule's score
(scripts/yamabiko_score_clean_train.py).  ``torch_model`` for training, ``CleanRuntime`` the NumPy version for the
UNO Q (the same sums).
"""
from __future__ import annotations

import numpy as np

from .score_memory import RAW_MID

DILATIONS = (1, 2, 4, 8, 16, 32)


def inputs(raw, vlog, mass, xp=np):
    """(…, L) arrays -> (…, 3, L) features."""
    stack = np.stack if xp is np else xp.stack
    m = xp.log1p(xp.clip(mass, 0, None)) if xp is np else xp.log1p(mass.clamp_min(0))
    vl = xp.clip(vlog, -8, 8) if xp is np else vlog.clamp(-8, 8)
    return stack([(raw - RAW_MID) / 1000.0, vl / 4.0, m], -2)


def torch_model(width: int = 64, dilations=DILATIONS):
    import torch
    from torch import nn

    class FairCopy(nn.Module):
        def __init__(self):
            super().__init__()
            self.width, self.dilations = width, tuple(dilations)
            self.inp = nn.Conv1d(3, width, 1)
            self.convs = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d, padding=d) for d in self.dilations)
            self.mix = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in self.dilations)
            self.out = nn.Conv1d(width, 2, 1)
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

        def forward(self, raw, vlog, mass, mask=None):
            """(B, L) each -> (clean raw pitch (B, L), voice logit (B, L)).  The pitch's correction has a median of
            0 over the song's sounding instants (``mask`` the instants listened to): the notes' shape is put
            straight, the key is left to the memory (key2)."""
            h = self.inp(inputs(raw, vlog, mass, torch))
            for conv, mix in zip(self.convs, self.mix):
                h = h + mix(torch.nn.functional.gelu(conv(h)))
            o = self.out(torch.nn.functional.gelu(h))
            corr = 100.0 * o[:, 0]
            on = (vlog > 0) & (mask > 0 if mask is not None else torch.ones_like(vlog, dtype=torch.bool))
            mid = torch.stack([c[m].median() if m.any() else c.new_zeros(()) for c, m in zip(corr, on)])
            return raw + corr - mid[:, None], vlog + 4.0 * o[:, 1]

    return FairCopy()


def export(model) -> dict:
    a = {"clean.dilations": np.array(model.dilations, np.int64)}
    for name, p in model.state_dict().items():
        a["clean." + name] = p.detach().cpu().numpy().astype(np.float32)
    return a


def _gelu(x):
    return .5 * x * (1 + np.tanh(.7978845608 * (x + .044715 * x ** 3)))


class CleanRuntime:
    """NumPy: ``clean(raw, vlog, mass)`` (L,) each -> (raw, vlog) (L,)."""

    def __init__(self, arrays):
        self.a = {k: np.asarray(v) for k, v in arrays.items() if k.startswith("clean.")}
        self.dilations = [int(d) for d in self.a["clean.dilations"]]

    def _conv(self, h, name, d=1):
        w, b = self.a[f"clean.{name}.weight"], self.a[f"clean.{name}.bias"]
        if w.shape[2] == 1:
            return w[:, :, 0] @ h + b[:, None]
        L = h.shape[1]
        p = np.pad(h, ((0, 0), (d, d)))
        return w[:, :, 0] @ p[:, 0:L] + w[:, :, 1] @ p[:, d:d + L] + w[:, :, 2] @ p[:, 2 * d:2 * d + L] + b[:, None]

    def clean(self, raw, vlog, mass):
        raw, vlog, mass = (np.asarray(x, np.float32) for x in (raw, vlog, mass))
        h = self._conv(inputs(raw, vlog, mass).astype(np.float32), "inp")
        for i, d in enumerate(self.dilations):
            h = h + self._conv(_gelu(self._conv(h, f"convs.{i}", d)), f"mix.{i}")
        o = self._conv(_gelu(h), "out")
        corr = 100.0 * o[0]
        on = vlog > 0
        mid = float(np.median(corr[on])) if on.any() else 0.0
        return raw + corr - mid, vlog + 4.0 * o[1]
