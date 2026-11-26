"""PC: the key practice network — the 2nd and 3rd plays put a wrong key right (flute_rl/yamabiko/key_practice.py).

    python scripts/yamabiko_key_practice_train.py --memory runs/memory/mem_14.pt --out models/step8p3/key_practice

A song is recalled by the memory as the whistle's own pitch (no key); a key with an error (small, or up to
+-300 cent) moves it into the flute's range (notes beyond it pushed to the edge), and the actuator network of
step8p plays it on 128 simulated rigs around the twin.  From that play (and the score's notes pushed to the
edges), the network is taught the correction of the key (minus the error).  Scored by playing three times on
held-out whistles, the key corrected after each play, against keeping the key: the key's error and the share of
settled note time within 25 cent in the song's own key (the melody, whatever key it is in).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko.key_practice import FEATURES, export, features_torch, torch_model  # noqa: E402
from flute_rl.yamabiko.nn_performer import NNTwinPerformer  # noqa: E402
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig  # noqa: E402
from flute_rl.yamabiko.score_memory import MemoryConfig, torch_model as memory_model  # noqa: E402
from flute_rl.yamabiko.step8 import LEAD_STEPS, TAIL_STEPS  # noqa: E402
from yamabiko_key2_train import recalled  # noqa: E402
from yamabiko_memory_train import load_ear, make, real_items  # noqa: E402
from yamabiko_step8b_train import settled  # noqa: E402
from yamabiko_twin_finetune import load_twin, repeat, rigs_around  # noqa: E402


def laid(rows, key, low, high, device, max_steps):
    """Scores of the rows (raw pitch, voice probability, -, rule's shift) moved by the rule's shift + ``key``
    error, in the player's time: (cents (B, T), voice (B, T), reference in its own key (B, T), the moved but
    unclamped pitch (B, T), mask (B, T))."""
    B = len(rows); n = [min(len(r[0]), max_steps) for r in rows]; T = LEAD_STEPS + max(n) + TAIL_STEPS
    raw = torch.zeros(B, T, device=device); vp = torch.zeros(B, T, device=device); inside = torch.zeros(B, T, dtype=torch.bool, device=device)
    for i, r in enumerate(rows):
        idx = torch.clamp(torch.arange(T) - LEAD_STEPS, 0, n[i] - 1)
        raw[i] = r[0][idx].to(device); vp[i] = r[1][idx].to(device)
        inside[i, LEAD_STEPS:LEAD_STEPS + n[i]] = True
    rule = torch.tensor([r[3] for r in rows], device=device)
    moved = raw + (rule + key)[:, None]
    voice = (vp >= .5) & inside
    return torch.clamp(moved, low, high), voice, torch.clamp(raw + rule[:, None], low, high), moved, inside


def in_key_hit(pitch, ref_c, ref_v):
    """Per song: (within 25 cent of the rule's score, the same in the song's own key)."""
    keep = settled(ref_c, ref_v).bool()
    out = []
    for b in range(len(pitch)):
        k = keep[b]
        if k.sum() < 10:
            out.append((float("nan"), float("nan"))); continue
        e = pitch[b][k] - ref_c[b][k]
        out.append((float((e.abs() <= 25).float().mean()), float(((e - e.median()).abs() <= 25).float().mean())))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", default="runs/memory/mem_14.pt")
    ap.add_argument("--ear", default="runs/ear/ear_08.pt")
    ap.add_argument("--actuator", default="models/step8p2/nn_f80_t7_ilc_01.pt")
    ap.add_argument("--twin", default="runs/real/twin_y1f80_05.json")
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--real-holdout", nargs="*", default=["20261124_111404", "20261124_111830", "20261125_115203",
                                                          "20261126_103658", "20261126_104537", "20261126_105453"])
    ap.add_argument("--songs", type=int, default=600)
    ap.add_argument("--batches", type=int, default=24, help="batches of 128 plays to learn from")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--max-steps", type=int, default=1200, help="at most this many instants of a song (12 s)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    started = time.time()
    ck = torch.load(args.memory, map_location=dev, weights_only=False)
    cfg = MemoryConfig(**ck["config"])
    memory = memory_model(cfg).to(dev).eval(); memory.load_state_dict(ck["state_dict"])
    ear = load_ear(args.ear, dev)
    twin, temp_c, plant_name = load_twin(args.twin, dev)
    plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, **({"temp_c": temp_c} if temp_c else {})))
    performer = NNTwinPerformer.from_checkpoint(torch.load(args.actuator, map_location=dev, weights_only=False), plant, dev).eval()
    synth = make(rng, args.songs, (4.0, 12.0), ear, cfg, dev)
    real_train, real_test = real_items(args.real, args.real_holdout, ear, cfg, dev, np.random.default_rng(args.seed + 7), seconds=(4.0, 12.0))
    rows_train = recalled(memory, synth, dev) + recalled(memory, real_train, dev)
    rows_test = recalled(memory, real_test, dev)
    print(f"data: {len(rows_train)} songs to play, {len(rows_test)} held out  {time.time() - started:.0f}s", flush=True)

    def play(rows, key, gen):
        cents, voice, ref, moved, inside = laid(rows, key, cfg.low, cfg.high, dev, args.max_steps)
        rigs = rigs_around(twin, len(rows), .12, gen)
        with torch.no_grad():
            pitch = performer.perform(plant, cents, voice, rigs, repeat(twin, len(rows)), gen)["pitch_cents"]
        return pitch, cents, voice, ref, moved, inside

    # the plays to learn from: a key error, the play, the features, the correction wanted
    X, Y = [], []
    gen = torch.Generator(dev).manual_seed(args.seed)
    for b in range(args.batches):
        rows = [rows_train[i] for i in rng.choice(len(rows_train), 128)]
        err = np.where(rng.random(128) < .5, rng.normal(0, 40, 128), rng.uniform(-300, 300, 128))
        key = torch.tensor(err, dtype=torch.float32, device=dev)
        pitch, cents, voice, ref, moved, inside = play(rows, key, gen)
        X.append(features_torch(pitch, cents, voice, moved, inside, cfg.low, cfg.high).cpu()); Y.append(-key.cpu())
        if b % 6 == 5:
            print(f"  plays {(b + 1) * 128}  {time.time() - started:.0f}s", flush=True)
    X, Y = torch.cat(X).to(dev), torch.cat(Y).to(dev)
    model = torch_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for step in range(args.steps):
        i = torch.randint(0, len(Y), (256,), device=dev)
        loss = F.smooth_l1_loss(model(X[i])[:, 0] * 100, Y[i] / 1 * 1, beta=10.0) / 100
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"trained: loss {loss.item():.4f}  {time.time() - started:.0f}s", flush=True)

    # three plays on the held-out whistles, the key corrected after each (and kept, for comparison)
    report = {"config": vars(args)}
    for name, errs in (("small errors", None), ("large errors", 250.0)):
        r2 = np.random.default_rng(77)
        e0 = r2.normal(0, 40, len(rows_test)) if errs is None else r2.choice([-1, 1], len(rows_test)) * r2.uniform(150, errs, len(rows_test))
        for practise in (False, True):
            key = torch.tensor(e0, dtype=torch.float32, device=dev); res = []
            for play_n in range(3):
                g = torch.Generator(dev).manual_seed(1000 + play_n)
                pitch, cents, voice, ref, moved, inside = play(rows_test, key, g)
                hit = in_key_hit(pitch, ref, voice)
                res.append({"key_error": round(float(key.abs().mean()), 1), "hit": round(float(np.nanmean(hit[:, 0])), 3),
                            "hit_in_key": round(float(np.nanmean(hit[:, 1])), 3)})
                if practise:
                    with torch.no_grad():
                        key = key + 100 * model(features_torch(pitch, cents, voice, moved, inside, cfg.low, cfg.high))[:, 0]
            report[f"{name}, {'practice' if practise else 'kept key'}"] = res
            print(f"{name:13s} {'practice' if practise else 'kept key':9s} " + "  ".join(
                f"play {i + 1}: key {r['key_error']:.0f} cent, hit {r['hit']:.3f} (in key {r['hit_in_key']:.3f})" for i, r in enumerate(res)), flush=True)
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "report": report}, str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(str(out) + ".npz", **export(model))
    print(f"saved {out}.pt, .json and .npz")


if __name__ == "__main__":
    main()
