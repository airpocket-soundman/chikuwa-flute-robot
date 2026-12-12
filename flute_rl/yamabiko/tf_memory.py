"""A score memory built as a Transformer (step9; PyTorch only, not exported yet).

score_memory.ScoreMemory sums every instant's values under a fixed code of its time into one matrix of a fixed
size and reads an instant back with that code: attention without a softmax, its keys the time alone, and a song
of 60 s crowds the matrix (mem_r5_c3: within 25 cent 0.96 at 10 s, 0.75 at 60 s).  Here the song stays a row of
tokens, one per instant heard:

* writing: the ear's code of the instant and the code of its time, then ``layers`` pre-LN blocks of self-attention
  (each instant sees the instants of its own block of ``block`` and of the blocks before and after: a rest is a
  dip against its neighbours, a note's pitch is steadier over its length) and an MLP;
* every attention head starts near its own instant (a bump of a learned width added to its scores);
* reading the instant t: a stream that starts as the code of t, ``read_layers`` pre-LN blocks of cross-attention
  into the whole song's tokens and an MLP, and a linear readout of the stream: the whistle's pitch before the key
  and the voice logit, as ScoreMemory.read_raw gives them.

The key is the rule's sum on the recalled song (``key_pct``), as mem_18 on.  The class has ScoreMemory's methods
(``write`` -> (the tokens and their mask, None), ``read_raw``, ``shift2``, ``read_song``), so
scripts/yamabiko_memory_train.py --arch tf teaches it as the other memories were taught (the part's own bench)
and the play can stand on it.  ``hidden`` keeps the stream before the readout (what a later part can read
straight, step9's shortcut).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .score_memory import RAW_HALF, RAW_MID, key_from_raw


@dataclass(frozen=True)
class TFMemoryConfig:
    ear_dim: int = 128
    d: int = 128                 # the stream's width
    heads: int = 4
    layers: int = 2              # self-attention blocks over the song when it is written
    read_layers: int = 2         # cross-attention blocks when an instant is read
    block: int = 64              # instants per block of the writing's attention (its own block and both neighbours)
    widths: tuple = (1.0, 2.0, 5.0, 25.0)   # how near its own instant every head looks at the start, in instants
    hidden: int = 256            # the MLPs' width
    keys: int = 128              # frequencies of the code of time
    max_hz: float = 15.0
    seed: int = 0
    low: float = -10.0
    high: float = 1200.0
    key_pct: float = 0.8
    key2_bins: int = 1           # (the training script's sign that read_song is the reader)
    step_s: float = 0.02
    context: int = 0             # a token also gets the ear's codes of this many instants before
    embed: int = 0               # > 0: the ear's codes enter through an MLP of this width (0: one linear layer)
    arch: str = "tf"


def torch_model(config: TFMemoryConfig = TFMemoryConfig()):
    import torch
    import torch.nn.functional as F
    from torch import nn

    class Attention(nn.Module):
        def __init__(self, d, heads, widths):
            super().__init__()
            self.heads = heads
            self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            w = [widths[i % len(widths)] for i in range(heads)]
            self.log_width = nn.Parameter(torch.log(torch.tensor(w, dtype=torch.float32)))

        def split(self, x):
            return x.unflatten(-1, (self.heads, -1)).transpose(-2, -3)          # (..., heads, n, d / heads)

        def forward(self, x, memory, keep, lag):
            """x (..., n, d) reads memory (..., m, d) where keep (..., m); lag (n, m) the instants between them:
            every head starts near its own instant (a bump of its width in instants, learned) - without it the
            reading never found the instant asked for among thousands (mem_tf_01: a constant after 7500 steps)."""
            near = -.5 * (lag[None] / torch.exp(self.log_width)[:, None, None]) ** 2            # (heads, n, m)
            mask = near + torch.zeros(keep.shape, device=x.device).masked_fill(~keep, float("-inf"))[..., None, None, :]
            y = F.scaled_dot_product_attention(self.split(self.q(x)), self.split(self.k(memory)),
                                               self.split(self.v(memory)), attn_mask=mask)
            return self.o(y.transpose(-2, -3).flatten(-2))

    class Block(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(cfg.d), nn.LayerNorm(cfg.d)
            self.att = Attention(cfg.d, cfg.heads, cfg.widths)
            self.mlp = nn.Sequential(nn.Linear(cfg.d, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.d))

    class Read(Block):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.nm = nn.LayerNorm(cfg.d)

        def forward(self, x, memory, keep, lag):
            x = x + self.att(self.n1(x), self.nm(memory), keep, lag)
            return x + self.mlp(self.n2(x))

    class Write(Block):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.block = cfg.block

        def forward(self, x, keep):
            """x (B, L, d), keep (B, L); L a multiple of the block."""
            B, L, d = x.shape
            n = L // self.block
            h = self.n1(x)
            q = h.view(B, n, self.block, d)
            pad = F.pad(h, (0, 0, self.block, self.block)).view(B, n + 2, self.block, d)
            m = torch.cat([pad[:, :-2], pad[:, 1:-1], pad[:, 2:]], 2)            # (B, n, 3 block, d)
            kp = F.pad(keep, (self.block, self.block)).view(B, n + 2, self.block)
            km = torch.cat([kp[:, :-2], kp[:, 1:-1], kp[:, 2:]], 2)
            km = km | ~km.any(-1, keepdim=True)                                  # an empty block: no nan
            at = torch.arange(self.block, device=x.device)
            lag = (torch.arange(3 * self.block, device=x.device)[None] - self.block - at[:, None]).float()
            x = x + self.att(q, m, km, lag).reshape(B, L, d)
            return x + self.mlp(self.n2(x))

    class TFMemory(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            freqs = np.random.default_rng(cfg.seed).uniform(0.0, cfg.max_hz, cfg.keys)
            self.register_buffer("freqs", torch.tensor(freqs, dtype=torch.float32))
            wide = cfg.ear_dim * (1 + cfg.context)
            self.inp = (nn.Sequential(nn.Linear(wide, cfg.embed), nn.ReLU(), nn.Linear(cfg.embed, cfg.d)) if cfg.embed
                        else nn.Linear(wide, cfg.d))
            self.at_w, self.at_r = nn.Linear(2 * cfg.keys, cfg.d), nn.Linear(2 * cfg.keys, cfg.d)
            self.writes = nn.ModuleList(Write(cfg) for _ in range(cfg.layers))
            self.reads = nn.ModuleList(Read(cfg) for _ in range(cfg.read_layers))
            self.norm = nn.LayerNorm(cfg.d)
            self.out = nn.Linear(cfg.d, 2)
            self.hidden = None

        def code(self, steps):
            angle = 2 * torch.pi * steps[:, None].float() * self.config.step_s * self.freqs[None]
            return torch.cat([torch.cos(angle), torch.sin(angle)], 1) / len(self.freqs) ** .5 * 8.0

        def write(self, ear, mask):
            """ear (B, L, ear_dim) codes heard, mask (B, L) the instants listened to -> ((tokens, mask), None)."""
            B, L, _ = ear.shape
            keep = mask > 0
            if self.config.context:
                ear = torch.cat([ear] + [F.pad(ear, (0, 0, j, 0))[:, :L] for j in range(1, self.config.context + 1)], 2)
            x = self.inp(ear) + self.at_w(self.code(torch.arange(L, device=ear.device)))[None]
            extra = -L % self.config.block
            x, kp = F.pad(x, (0, 0, 0, extra)), F.pad(keep, (0, extra))
            for layer in self.writes:
                x = layer(x, kp)
            return (x[:, :L], keep), None

        def stream(self, W, steps, chunk=1024):
            """The reading stream before the readout, (B, T, d), at the instants ``steps`` (T,)."""
            tokens, keep = W
            out = []
            for i in range(0, len(steps), chunk):
                x = self.at_r(self.code(steps[i:i + chunk]))[None].expand(len(tokens), -1, -1)
                lag = (torch.arange(tokens.shape[1], device=tokens.device)[None] - steps[i:i + chunk, None]).float()
                for layer in self.reads:
                    x = layer(x, tokens, keep, lag)
                out.append(self.norm(x))
            return torch.cat(out, 1)

        def read_raw(self, W, G, steps):
            """-> (the whistle's own pitch (B, T) before the key, voice logit (B, T))."""
            self.hidden = self.stream(W, steps)
            out = self.out(self.hidden)
            return RAW_MID + RAW_HALF * out[..., 0], out[..., 1]

        def shift2(self, raw, voice_p):
            return torch.stack([key_from_raw(r, v, self.config, xp=torch) for r, v in zip(raw, voice_p)])

        def read_song(self, W, G, mask):
            raw, vlog = self.read_raw(W, G, torch.arange(mask.shape[1], device=mask.device))
            shift = self.shift2(raw, torch.sigmoid(vlog) * mask)
            return torch.clamp(raw + shift[:, None], self.config.low, self.config.high), vlog

        def checkpoint(self, **metadata):
            return {"format": "yamabiko-tf-memory-v1", "config": asdict(self.config),
                    "state_dict": self.state_dict(), **metadata}

    return TFMemory(config)
