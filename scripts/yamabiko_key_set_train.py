"""PC: the song's key by a network that reads the recalled song itself (no hand-made features), and a memory file
that carries it.

    python scripts/yamabiko_key_set_train.py --memory runs/tick20/mem_t20_02.pt --out runs/tick20/mem_t20_02s

The rule (score_memory.key_from_raw) puts the middle of the recalled whistle's 2nd and 98th percentile at the middle
of the flute's range.  Here a set network does it inside the network: every recalled instant's pitch goes through
the same small MLP (phi), the results are averaged weighted by the instant's voice probability, and a second MLP
(rho) gives the key from that average and how much sounded (Deep Sets: the order of the instants does not matter
to a key).  Nothing is computed outside the networks but the memory's read itself.  It is taught the key of the
true score (teacher_shift) on songs the memory recalls (synthetic 3 to 60 s, the rig's and the archive's whistles),
each also moved by random amounts (a whistle moved by d needs the key moved by -d).

Writes ``<out>_runtime.npz`` (the memory's arrays plus ``mem.keyset.*``: score_memory.MemoryRuntime then takes the
key from it), ``<out>.json`` (key error against the true key, the network's and the rule's) and ``<out>.pt``.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko.score_memory import (KEYSET_HALF, KEYSET_MID, KEYSET_SCALE, MemoryConfig, RAW_MID, export,  # noqa: E402
                                            key_from_raw, keyset_key, torch_model)
from yamabiko_key_net_train import HOLDOUT, recalled  # noqa: E402
from yamabiko_memory_train import at_tick, load_ear, make, real_items  # noqa: E402


class KeySet(nn.Module):
    """Deep Sets with the move built in: the voice-weighted mean pitch m is taken first (a pooling layer), every
    instant's pitch relative to it goes through phi, pooled two ways (the weighted mean, and a soft maximum that
    keeps the range's ends: log of the weighted mean of exp), and rho gives how far the key is from the one that
    puts m at the middle of the flute's range.  A whistle moved by d gives a key moved by -d by construction."""

    def __init__(self, hidden=64, mid=595.0):
        super().__init__()
        self.mid = mid
        self.phi = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, raw, w):
        """raw (B, L) recalled pitch, w (B, L) voice probability (0 past a song's end) -> key (B,) cents."""
        mass = w.sum(1, keepdim=True)
        m = (raw * w).sum(1, keepdim=True) / mass.clamp_min(1e-3)
        h = self.phi(((raw - m) / KEYSET_SCALE)[..., None])                       # (B, L, H)
        mean = (h * w[..., None]).sum(1) / mass.clamp_min(1e-3)
        soft_max = torch.logsumexp(h + torch.log(w.clamp_min(1e-12))[..., None], 1) - torch.log(mass.clamp_min(1e-3))
        out = self.rho(torch.cat([mean, soft_max, torch.log1p(mass) / 5.0], 1))[:, 0]
        return self.mid - m[:, 0] + KEYSET_HALF * out


def padded(rows, device, moves=None, rng=None):
    """(raw, w, key) tensors of rows (each moved by a random amount when ``moves``)."""
    L = max(n for *_, n in rows)
    raw = np.zeros((len(rows), L), np.float32); w = np.zeros((len(rows), L), np.float32); key = np.zeros(len(rows), np.float32)
    for i, (r, v, shift, n) in enumerate(rows):
        d = float(rng.uniform(-500, 500)) if moves else 0.0
        raw[i, :n] = r + d; w[i, :n] = v; key[i] = shift - d
    t = lambda a: torch.tensor(a, device=device)      # noqa: E731
    return t(raw), t(w), t(key)


def errors(net, rows, cfg, device):
    raw, w, key = padded(rows, device)
    with torch.no_grad():
        pred = torch.cat([net(raw[i:i + 32], w[i:i + 32]) for i in range(0, len(rows), 32)]).cpu().numpy()
    k = key.cpu().numpy()
    rule = np.array([key_from_raw(r, v, cfg) for r, v, _, _ in rows])
    e_net, e_rule = np.abs(pred - k), np.abs(rule - k)
    return {"net_mean": float(e_net.mean()), "rule_mean": float(e_rule.mean()),
            "net_within_25": float(np.mean(e_net <= 25)), "rule_within_25": float(np.mean(e_rule <= 25)), "songs": len(rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", required=True)
    ap.add_argument("--ear", default="runs/ear/ear_08.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--songs", type=int, default=1500)
    ap.add_argument("--long-songs", type=int, default=500, help="more synthetic songs of 30 to 60 s")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--extra", nargs="*", default=["runs/archive/mlend_whistles"])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    started = time.time()
    ck = torch.load(args.memory, map_location=dev, weights_only=False)
    cfg = MemoryConfig(**ck["config"])
    memory = torch_model(cfg).to(dev).eval(); memory.load_state_dict(ck["state_dict"])
    tick = int(round(cfg.step_s / .01))
    ear = load_ear(args.ear, dev)
    rng = np.random.default_rng(args.seed)
    train = at_tick(make(rng, args.songs, (3.0, 60.0), ear, cfg, dev), tick)
    train += at_tick(make(rng, args.long_songs, (30.0, 60.0), ear, cfg, dev), tick)
    tests = {s: at_tick(make(np.random.default_rng(args.seed + 100 + s), 48, float(s), ear, cfg, dev), tick)
             for s in (5, 10, 20, 30, 45, 60)}
    real_train, real_test = real_items(args.real, HOLDOUT, ear, cfg, dev, np.random.default_rng(args.seed + 7), crops=8)
    extra_train, extra_test = real_items(args.extra, ["_test"], ear, cfg, dev, np.random.default_rng(args.seed + 9), crops=2)
    train += at_tick(real_train, tick) + at_tick(extra_train, tick)
    rows = recalled(memory, train, dev)
    test_rows = {f"{s}s": recalled(memory, items, dev) for s, items in tests.items()}
    test_rows["real_holdout"] = recalled(memory, at_tick(real_test, tick), dev)
    test_rows["extra_holdout"] = recalled(memory, at_tick(extra_test, tick), dev)
    print(f"data: {len(rows)} songs  {time.time() - started:.0f}s", flush=True)

    net = KeySet(mid=(cfg.low + cfg.high) / 2).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-5)
    for step in range(1, args.steps + 1):
        chosen = [rows[i] for i in rng.choice(len(rows), args.batch)]
        raw, w, key = padded(chosen, dev, moves=True, rng=rng)
        loss = F.smooth_l1_loss(net(raw, w) / 100, key / 100, beta=.25)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 1000 == 0:
            net.eval(); r = errors(net, test_rows["real_holdout"], cfg, dev); net.train()
            print(f"step {step} loss {float(loss):.4f}  rig held out: net {r['net_mean']:.1f} rule {r['rule_mean']:.1f} cent"
                  f"  {time.time() - started:.0f}s", flush=True)
    net.eval()
    report = {"memory": args.memory, "key_error": {k: errors(net, v, cfg, dev) for k, v in test_rows.items()}}
    print(json.dumps(report, indent=2), flush=True)
    arrays = export(memory)
    arrays["mem.keyset.mid"] = np.array(net.mid)
    for part in ("phi", "rho"):
        for i, layer in enumerate(getattr(net, part)):
            if hasattr(layer, "weight"):
                arrays[f"mem.keyset.{part}{i}.w"] = layer.weight.detach().cpu().numpy().astype(np.float32)
                arrays[f"mem.keyset.{part}{i}.b"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    r0, v0, _, n0 = test_rows["real_holdout"][0]           # the NumPy runtime gives the same key
    with torch.no_grad():
        k_torch = float(net(torch.tensor(r0[None], device=dev, dtype=torch.float32),
                            torch.tensor(v0[None], device=dev, dtype=torch.float32))[0])
    assert abs(keyset_key(arrays, r0, v0) - k_torch) < .5, (keyset_key(arrays, r0, v0), k_torch)
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + "_runtime.npz", **arrays)
    torch.save({"keyset": net.state_dict(), "report": report}, str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {out}_runtime.npz, .pt and .json")


if __name__ == "__main__":
    main()
