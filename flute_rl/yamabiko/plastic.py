"""step9, research B': hand-built parts of the recalled score replaced by homogeneous networks (PyTorch only).

step8r4 reads the memory back through two hand-built structures: the key from the recalled song's weighted
quantiles (a sort, then a small network on the quantiles: ``Recall.key``), and the pitch held through the rests by
a gated cell (``Recall.held``: h = g raw + (1 - g) h, g from the voice probability).  Here each can be replaced by
a network with no such structure, drawn at random, to see whether it grows under end-to-end learning and whether
what grows is the same mechanism:

* ``PlasticKey``: every listened instant's (recalled pitch, voice probability) through an MLP, pooled over the
  song by attention (a learned score per instant, only the listened instants) and by the mean, then an MLP to the
  key.  No sort, no quantiles, no rule's guess; the gradient of every instant's pitch reaches it (the key is
  added to every instant of the score).
* ``PlasticHold``: a GRU over (recalled pitch, voice probability) whose output is added to the recalled pitch
  (its last layer starts at zero: at first the held pitch is the recalled pitch itself, rests included).

``PlasticRecall`` is ``scripts/yamabiko_step8_e2e.py``'s ``Recall`` with either or both in place; it keeps what the
old structures give on the same song (``last``) so the two can be compared.  No NumPy runtime and no ONNX graph
for these yet: a version with a plastic part cannot be written to models/ or played by the simulator.
"""
from __future__ import annotations

import torch
from torch import nn

PITCH_SCALE = 1000.0     # cents: the recalled pitch (around the range's middle) and the key are of this order
HOLD_SCALE = 100.0       # cents per unit of the hold network's output


class PlasticKey(nn.Module):
    """(B, L) recalled pitch and voice probability, (B, L) listened mask -> (B,) key in cents, and the attention."""

    def __init__(self, mid: float, hidden: int = 32):
        super().__init__()
        self.mid = float(mid)
        self.enc = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.score = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, raw, p, mask):
        m = mask.to(raw.dtype)
        h = self.enc(torch.stack([(raw - self.mid) / PITCH_SCALE, p], -1))          # (B, L, H)
        s = self.score(h)[..., 0].masked_fill(m <= 0, float("-inf"))
        a = torch.softmax(s, 1)                                                     # (B, L), 0 outside the song
        a = torch.nan_to_num(a)                                                     # a song of no instants
        pooled = torch.cat([(a[..., None] * h).sum(1),
                            (m[..., None] * h).sum(1) / m.sum(1, keepdim=True).clamp_min(1)], -1)
        return PITCH_SCALE * self.head(pooled)[..., 0], a


class PlasticHold(nn.Module):
    """(B, L) recalled pitch and voice probability -> (B, L) held pitch (before the key), and the GRU's states."""

    def __init__(self, mid: float, hidden: int = 16):
        super().__init__()
        self.mid = float(mid)
        self.gru = nn.GRU(2, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)              # at first: the recalled pitch

    def forward(self, raw, p):
        h, _ = self.gru(torch.stack([(raw - self.mid) / PITCH_SCALE, p], -1))
        return raw + HOLD_SCALE * self.out(h)[..., 0], h


def plastic_recall(recall, plastic, key_hidden: int = 32, hold_hidden: int = 16, seed: int = 0, leak: float = 0.0):
    """``recall`` (a ``Recall``) with the parts named in ``plastic`` ("key", "hold") replaced.  The object returned
    is the same ``Recall`` (its memory, key network and hold cell stay, for the comparison) given the plastic
    modules and this module's forward.  ``leak``: the score is cut to the flute's range as in ``Recall``, which
    passes no gradient where it cuts - with a random key most of the score is cut; ``leak`` > 0 keeps that share
    of the part cut off (0: exactly ``Recall``'s cut)."""
    unknown = set(plastic) - {"key", "hold"}
    if unknown:
        raise ValueError(f"unknown plastic part {sorted(unknown)} (key, hold)")
    torch.manual_seed(seed)
    mid = (recall.low + recall.high) / 2
    device = next(recall.parameters()).device
    recall.pkey = PlasticKey(mid, key_hidden).to(device) if "key" in plastic else None
    recall.phold = PlasticHold(mid, hold_hidden).to(device) if "hold" in plastic else None
    recall.last, recall.leak = {}, float(leak)
    recall.__class__ = _plastic_class(type(recall))
    return recall


_CLASSES = {}


def _plastic_class(base):
    if base in _CLASSES:
        return _CLASSES[base]

    class PlasticRecall(base):
        def forward(self, ear, mask):
            """As ``Recall.forward``; ``self.last`` keeps the key, the held pitch and the states of both the plastic
            and the old structures on this batch (the old ones without a gradient when replaced)."""
            W, G = self.memory.write(ear, mask)
            raw, vlog = self.memory.read_raw(W, G, torch.arange(ear.shape[1], device=ear.device))
            p = torch.sigmoid(vlog)
            n = mask.sum(1).long()
            last = {"raw": raw.detach(), "p": p.detach()}

            def old_key():
                return torch.stack([base.key(self, raw[b, :n[b]], p[b, :n[b]]) for b in range(len(n))])

            if self.pkey is not None:
                shift, attention = self.pkey(raw, p, mask)
                with torch.no_grad():
                    last["key_old"] = old_key()
                last["attention"] = attention.detach()
            else:
                shift = old_key()
            if self.phold is not None:
                held, states = self.phold(raw, p)
                with torch.no_grad():
                    last["held_old"] = base.held(self, raw, p)
                last["hold_states"] = states.detach()
            else:
                held = base.held(self, raw, p)
            last["key"], last["held"] = shift.detach(), held.detach()
            self.last = last
            score = held + shift[:, None]
            cents = torch.clamp(score, self.low, self.high)
            if self.leak:                              # a little of what is cut off the range kept: a key far off
                cents = cents + self.leak * (score - cents)   # (a random one) still gets a gradient through the cut
            return cents, p, raw, vlog

    _CLASSES[base] = PlasticRecall
    return PlasticRecall
