"""PC: the song's key chosen by a network for how well the flute plays the melody there (not by a rule).

    python scripts/yamabiko_key_play_train.py --memory runs/tick20/mem_t20_02.pt \
        --actuator runs/tick20/nn_f80_t20_ilc_01.pt --out runs/tick20/mem_t20_02p

The key so far was the rule's: the whistle's 2nd and 98th percentile put around the middle of the flute's range
(score_memory.key_from_raw), and a network taught that same key could not do better than the rule itself.  Here the
key is what plays best.  For every song the memory recalls, the recalled melody is played on the twin by the
actuator network at ``GRID`` keys around the median's guess (the middle of the flute's range minus the recalled
pitch's median), on a few rigs around the twin; each key gets the share of settled note time within 25 cent of the
whistle's melody after the play's median offset (the melody right, wherever it sits: the key itself is free).  A
small MLP reads the recalled pitch's quantiles (score_memory.key_features) and gives a probability per key of
the grid, taught the softmax of those shares; step8 plays at the probability-weighted key.

Writes ``<out>_table.npz`` (features and the shares of every song, reused with --table), ``<out>_runtime.npz``
(the memory's arrays plus ``mem.keynet*`` and ``mem.keynet_grid``), ``<out>.json`` (on held-out songs: the share
at the network's key, at the rule's key and at the best key of the grid) and ``<out>.pt``.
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
from flute_rl.yamabiko.features import ticks  # noqa: E402
from flute_rl.yamabiko.nn_performer import NNTwinPerformer  # noqa: E402
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig  # noqa: E402
from flute_rl.yamabiko.score_memory import MemoryConfig, export, key_features, key_from_raw, torch_model  # noqa: E402
from flute_rl.yamabiko.step8 import LEAD_STEPS, TAIL_STEPS  # noqa: E402
from yamabiko_key_net_train import HOLDOUT, recalled  # noqa: E402
from yamabiko_memory_train import at_tick, load_ear, make, real_items  # noqa: E402
from yamabiko_twin_finetune import load_twin, rigs_around  # noqa: E402

GRID = np.arange(-600.0, 601.0, 50.0)          # keys tried, relative to the median's guess (cents)


def held(c, v):
    """Rests at the previous note's pitch, before the first note at the first note's (as step8's Recalled)."""
    out = c.copy()
    on = np.flatnonzero(v)
    if not len(on):
        return out
    out[:on[0]] = c[on[0]]
    for i in range(on[0] + 1, len(c)):
        if not v[i]:
            out[i] = out[i - 1]
    return out


def settled(c, v, tick):
    """Note time 0.3 s into a note and not in a glide (moved < 50 cent in 0.15 s), in steps of ``tick``."""
    keep = np.zeros(len(c), bool); run = 0
    first, back = 30 // tick, 15 // tick
    for i in range(len(c)):
        run = run + 1 if v[i] else 0
        keep[i] = run > first and abs(c[i] - c[max(0, i - back)]) < 50
    return keep


def key_curve(performer, plant, rigs_of, raw, voice, whistle, wvoice, cfg, tick, device, generator):
    """The share of settled note time within 25 cent in key, per key of GRID (mean over the rigs)."""
    f, guess = key_features(raw, voice, cfg)
    if f is None:
        return None, None, None
    lead, tail = ticks(LEAD_STEPS, tick), ticks(TAIL_STEPS, tick)
    v = voice >= .5
    melody = held(raw, v)
    c = np.r_[np.full(lead, melody[0]), melody, np.full(tail, melody[-1])]
    vv = np.r_[np.zeros(lead, bool), v, np.zeros(tail, bool)]
    ref = np.r_[np.full(lead, np.nan), whistle, np.full(tail, np.nan)]
    keep = np.r_[np.zeros(lead, bool), settled(whistle, wvoice, tick), np.zeros(tail, bool)]
    if keep.sum() < 10:
        return None, None, None
    R = rigs_of.torque_gain.shape[0]
    shifts = guess + GRID
    cents = np.clip(c[None] + shifts[:, None], cfg.low, cfg.high)                      # (K, T)
    cents_t = torch.tensor(np.repeat(cents, R, 0), device=device, dtype=torch.float32)  # (K * R, T)
    voice_t = torch.tensor(np.repeat(vv[None], len(GRID) * R, 0), device=device)
    rig_idx = torch.arange(R, device=device).repeat(len(GRID))
    rigs = type(rigs_of)(**{k: (x[rig_idx] if torch.is_tensor(x) else x) for k, x in vars(rigs_of).items()})
    twin = type(rigs_of)(**{k: (x[:1].expand(len(rig_idx)).clone() if torch.is_tensor(x) else x)
                            for k, x in vars(performer.twin_row).items()})
    with torch.no_grad():
        played = performer.perform(plant, cents_t, voice_t, rigs, twin, generator)["pitch_cents"].cpu().numpy()
    err = played[:, keep] - (ref[keep][None] + np.repeat(shifts, R)[:, None])
    err = err - np.median(err, 1, keepdims=True)
    share = (np.abs(err) <= 25).mean(1).reshape(len(GRID), R).mean(1)
    return f, guess, share


class KeyPlayNet(nn.Module):
    def __init__(self, inputs, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, len(GRID)))

    def forward(self, x):
        return self.net(x)


def chosen_share(curves, keys):
    """The share at the key ``keys`` (cents relative to the guess), linear between the grid's keys."""
    return np.array([np.interp(k, GRID, c) for c, k in zip(curves, keys)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", required=True)
    ap.add_argument("--actuator", required=True, help="the actuator network that plays (NNTwinPerformer .pt)")
    ap.add_argument("--twin", default="runs/real/twin_y1f80_04.json")
    ap.add_argument("--ear", default="runs/ear/ear_08.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", default=None, help="a table written before (skip the plays)")
    ap.add_argument("--songs", type=int, default=500)
    ap.add_argument("--rigs", type=int, default=2)
    ap.add_argument("--tau", type=float, default=.02, help="softness of the target over the grid (share units)")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--extra", nargs="*", default=["runs/archive/mlend_whistles"])
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    started = time.time()
    ck = torch.load(args.memory, map_location=dev, weights_only=False)
    cfg = MemoryConfig(**ck["config"])
    memory = torch_model(cfg).to(dev).eval(); memory.load_state_dict(ck["state_dict"])
    tick = int(round(cfg.step_s / .01))
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)

    if args.table:
        t = np.load(args.table)
        tables = {k[2:]: (t[f"f_{k[2:]}"], t[f"g_{k[2:]}"], t[f"c_{k[2:]}"], t[f"r_{k[2:]}"]) for k in t.files if k.startswith("f_")}
    else:
        twin, temp_c, plant_name = load_twin(args.twin, dev)
        plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, **({"temp_c": temp_c} if temp_c else {})))
        performer = NNTwinPerformer.from_checkpoint(torch.load(args.actuator, map_location=dev, weights_only=False),
                                                    plant, dev).eval()
        if performer.config.tick != tick:
            raise SystemExit(f"the actuator runs every {performer.config.tick} steps, the memory every {tick}")
        performer.twin_row = twin
        ear = load_ear(args.ear, dev)
        rng = np.random.default_rng(args.seed)
        sets = {"train": at_tick(make(rng, args.songs, (3.0, 60.0), ear, cfg, dev), tick),
                "synth_test": at_tick(make(np.random.default_rng(args.seed + 1), 60, (3.0, 60.0), ear, cfg, dev), tick)}
        real_train, real_test = real_items(args.real, HOLDOUT, ear, cfg, dev, np.random.default_rng(args.seed + 7), crops=3)
        extra_train, _ = real_items(args.extra, ["_test"], ear, cfg, dev, np.random.default_rng(args.seed + 9), crops=1)
        sets["train"] += at_tick(real_train, tick) + at_tick(extra_train, tick)
        sets["real_test"] = at_tick(real_test, tick)
        print(f"songs: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()) + f"  {time.time() - started:.0f}s", flush=True)
        tables, save = {}, {}
        for name, items in sets.items():
            rows = recalled(memory, items, dev)
            F_, G_, C_, R_ = [], [], [], []
            for i, ((raw, voice, shift, n), (_, target, wv)) in enumerate(zip(rows, items)):
                whistle = target.numpy().astype(np.float64) - shift        # the whistle's own melody (tick steps)
                g = torch.Generator(dev).manual_seed(1000 + i)
                rigs_of = rigs_around(twin, args.rigs, .12, g)
                f, guess, share = key_curve(performer, plant, rigs_of, raw, voice, whistle, wv.numpy().astype(bool),
                                            cfg, tick, dev, g)
                if f is None:
                    continue
                F_.append(f); G_.append(guess); C_.append(share); R_.append(key_from_raw(raw, voice, cfg) - guess)
                if (i + 1) % 50 == 0:
                    print(f"{name}: {i + 1} / {len(items)}  {time.time() - started:.0f}s", flush=True)
            tables[name] = (np.array(F_), np.array(G_), np.array(C_), np.array(R_))
            for k, a in zip("fgcr", tables[name]):
                save[f"{k}_{name}"] = a
        np.savez(str(out) + "_table.npz", **save)

    Xf, _, Cc, _ = tables["train"]
    X = torch.tensor(Xf, device=dev, dtype=torch.float32)
    target = torch.softmax(torch.tensor(Cc, device=dev, dtype=torch.float32) / args.tau, 1)
    net = KeyPlayNet(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    gen = torch.Generator(dev).manual_seed(args.seed)
    for step in range(1, args.steps + 1):
        i = torch.randint(0, len(X), (256,), device=dev, generator=gen)
        loss = -(target[i] * torch.log_softmax(net(X[i]), 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()

    def report_of(name):
        f, _, c, r = tables[name]
        with torch.no_grad():
            p = torch.softmax(net(torch.tensor(f, device=dev, dtype=torch.float32)), 1).cpu().numpy()
        k_net = p @ GRID
        return {"net": float(chosen_share(c, k_net).mean()), "rule": float(chosen_share(c, r).mean()),
                "guess": float(c[:, len(GRID) // 2].mean()), "best_of_grid": float(c.max(1).mean()),
                "net_minus_rule_key_cents": float(np.mean(k_net - r)), "songs": int(len(c))}

    report = {"memory": args.memory, "actuator": args.actuator, "grid": GRID.tolist(),
              "share_in_key": {k: report_of(k) for k in tables}}
    print(json.dumps(report, indent=2), flush=True)
    arrays = export(memory)
    for i, layer in enumerate(net.net):
        if hasattr(layer, "weight"):
            arrays[f"mem.keynet{i}.w"] = layer.weight.detach().cpu().numpy().astype(np.float32)
            arrays[f"mem.keynet{i}.b"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    arrays["mem.keynet_grid"] = GRID
    np.savez(str(out) + "_runtime.npz", **arrays)
    torch.save({"keynet": net.state_dict(), "report": report}, str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {out}_runtime.npz, _table.npz, .pt and .json")


if __name__ == "__main__":
    main()
