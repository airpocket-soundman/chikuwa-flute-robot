"""PC: the song's key (the cents added to the recalled whistle to play it on the flute) by a network instead of the
rule, and a memory file that carries it.

    python scripts/yamabiko_key_net_train.py --memory runs/tick20/mem_t20_02.pt --out runs/tick20/mem_t20_02k

Until now (mem_18 on, ``key_pct``) step8 took the key by the rule's own sum: the middle of the flute's range minus
the middle of the recalled whistle pitch's 2nd and 98th percentile (score_memory.key_from_raw).  Here a small MLP
reads the recalled song as the same kind of numbers, but more of them: the voice-weighted quantiles of the recalled
pitch (``LEVELS``, 1 % to 99 %, relative to their median) and how much was voiced, and gives the key relative to
the rule's guess from the median (the network can be the rule: mid - (q2 + q98) / 2 is linear in them).  It is taught
the key of the true score (teacher_shift, the rule on the whistle itself) on songs the memory recalls: synthetic
whistles of 3 to 60 s, the rig's whistles and the archive's, every one also moved by a random amount (a whistle
moved by d needs the key moved by -d).  The memory itself is not changed.

Writes ``<out>_runtime.npz`` (the memory's arrays plus ``mem.keynet*``: score_memory.MemoryRuntime then takes the
key from the network), ``<out>.json`` (key error against the true key, network and rule, by song length and on the
held-out recordings) and ``<out>.pt``.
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
from flute_rl.yamabiko.score_memory import (KEY_LEVELS, MemoryConfig, export, key_features, key_from_raw,  # noqa: E402
                                            torch_model)
from yamabiko_memory_train import at_tick, batch, load_ear, make, real_items  # noqa: E402

HOLDOUT = ["20261124_111404", "20261124_111830", "20261125_115203", "20261126_103658", "20261126_104537", "20261126_105453"]


def recalled(memory, items, device):
    """Per item: (recalled whistle pitch before the key, voice probability, true key)."""
    out = []
    with torch.no_grad():
        for i in range(0, len(items), 16):
            ear, target, _, mask = batch(items[i:i + 16], device)
            W, G = memory.write(ear, mask)
            raw, vlog = memory.read_raw(W, G, torch.arange(ear.shape[1], device=device))
            for j, (c, t, _) in enumerate(items[i:i + 16]):
                n = len(c)
                out.append((raw[j, :n].double().cpu().numpy(), torch.sigmoid(vlog[j, :n]).double().cpu().numpy(),
                            float(getattr(t, "shift", 0.0)), n))
    return out


FULL = False          # --full: the network gives the whole key (mem.keynet_full), no guess added


def table(rows, cfg, moves, rng):
    """(features, target, what the network's answer is added to, true key) of every row moved by ``moves``:
    the target relative to the median guess, or with --full the key itself (added to 0)."""
    X, y, base, key = [], [], [], []
    for raw, voice, shift, _ in rows:
        for _ in range(moves):
            d = float(rng.uniform(-500, 500)) if moves > 1 else 0.0
            f, guess = key_features(raw + d, voice, cfg, full=FULL)
            if f is None:
                continue
            if FULL:
                guess = 0.0
            X.append(f); y.append(shift - d - guess); base.append(guess); key.append(shift - d)
    return (np.array(X, np.float32), np.array(y, np.float32), np.array(base), np.array(key))


class KeyNet(nn.Module):
    def __init__(self, inputs, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)[:, 0] * 100.0           # cents relative to the median guess (--full: the key)


def errors(net, rows, cfg, device):
    """|key error| (cents) of the network and of the rule, per song."""
    X, y, base, key = table(rows, cfg, 1, None)
    with torch.no_grad():
        pred = net(torch.tensor(X, device=device)).cpu().numpy() + base
    rule = np.array([key_from_raw(raw, voice, cfg) for raw, voice, _, _ in rows
                     if key_features(raw, voice, cfg, full=FULL)[0] is not None])
    e_net, e_rule = np.abs(pred - key), np.abs(rule - key)
    return {"net_mean": float(e_net.mean()), "rule_mean": float(e_rule.mean()),
            "net_within_25": float(np.mean(e_net <= 25)), "rule_within_25": float(np.mean(e_rule <= 25)),
            "songs": int(len(key))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", required=True, help="the memory checkpoint (.pt) whose recall the key is read from")
    ap.add_argument("--ear", default="runs/ear/ear_08.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--songs", type=int, default=1500)
    ap.add_argument("--long-songs", type=int, default=0, help="more synthetic songs, of 30 to 60 s")
    ap.add_argument("--moves", type=int, default=8, help="random moves of every training song (key equivariance)")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--extra", nargs="*", default=["runs/archive/mlend_whistles"])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--full", action="store_true",
                    help="the network gives the whole key, reading the median too: no rule's guess added (mem.keynet_full)")
    ap.add_argument("--base-runtime", default=None,
                    help="write the key network into a copy of this memory runtime (e.g. one with the hold head) "
                         "instead of the memory's own arrays")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    global FULL
    FULL = args.full
    started = time.time()
    ck = torch.load(args.memory, map_location=dev, weights_only=False)
    cfg = MemoryConfig(**ck["config"])
    memory = torch_model(cfg).to(dev).eval(); memory.load_state_dict(ck["state_dict"])
    tick = int(round(cfg.step_s / .01))
    ear = load_ear(args.ear, dev)
    rng = np.random.default_rng(args.seed)
    train = at_tick(make(rng, args.songs, (3.0, 60.0), ear, cfg, dev), tick)
    if args.long_songs:                                # long songs recall noisier: their key is the hard part
        train += at_tick(make(rng, args.long_songs, (30.0, 60.0), ear, cfg, dev), tick)
    tests = {s: at_tick(make(np.random.default_rng(args.seed + 100 + s), 48, float(s), ear, cfg, dev), tick)
             for s in (5, 10, 20, 30, 45, 60)}
    real_train, real_test = real_items(args.real, HOLDOUT, ear, cfg, dev, np.random.default_rng(args.seed + 7), crops=8)
    extra_train, extra_test = real_items(args.extra, ["_test"], ear, cfg, dev, np.random.default_rng(args.seed + 9), crops=2)
    train += at_tick(real_train, tick) + at_tick(extra_train, tick)
    real_test, extra_test = at_tick(real_test, tick), at_tick(extra_test, tick)
    print(f"data: {len(train)} songs; held out {len(real_test)} rig, {len(extra_test)} archive  {time.time() - started:.0f}s",
          flush=True)
    rows = recalled(memory, train, dev)
    X, y, _, _ = table(rows, cfg, args.moves, rng)
    print(f"key table: {len(y)} rows  {time.time() - started:.0f}s", flush=True)
    test_rows = {f"{s}s": recalled(memory, items, dev) for s, items in tests.items()}
    test_rows["real_holdout"] = recalled(memory, real_test, dev)
    test_rows["extra_holdout"] = recalled(memory, extra_test, dev)

    net = KeyNet(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-5)
    Xt, yt = torch.tensor(X, device=dev), torch.tensor(y, device=dev)
    gen = torch.Generator(dev).manual_seed(args.seed)
    for step in range(1, args.steps + 1):
        i = torch.randint(0, len(yt), (512,), device=dev, generator=gen)
        loss = F.smooth_l1_loss(net(Xt[i]) / 100, yt[i] / 100, beta=.25)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 1000 == 0:
            net.eval()
            r = errors(net, test_rows["real_holdout"], cfg, dev)
            net.train()
            print(f"step {step} loss {float(loss):.4f}  rig held out: net {r['net_mean']:.1f} rule {r['rule_mean']:.1f} cent"
                  f"  {time.time() - started:.0f}s", flush=True)
    net.eval()
    report = {"memory": args.memory, "levels": list(KEY_LEVELS), "full": FULL,
              "key_error": {k: errors(net, v, cfg, dev) for k, v in test_rows.items()}}
    print(json.dumps(report, indent=2), flush=True)
    if args.base_runtime:
        arrays = {k: v for k, v in np.load(args.base_runtime).items() if not k.startswith("mem.keynet")}
    else:
        arrays = export(memory)
    if FULL:
        arrays["mem.keynet_full"] = np.array(1, np.int64)
    for i, layer in enumerate(net.net):
        if hasattr(layer, "weight"):
            arrays[f"mem.keynet{i}.w"] = layer.weight.detach().cpu().numpy().astype(np.float32)
            arrays[f"mem.keynet{i}.b"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + "_runtime.npz", **arrays)
    torch.save({"keynet": net.state_dict(), "memory": args.memory, "report": report}, str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {out}_runtime.npz, .pt and .json")


if __name__ == "__main__":
    main()
