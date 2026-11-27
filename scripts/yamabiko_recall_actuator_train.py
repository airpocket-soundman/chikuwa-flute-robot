"""PC: teach the actuator network to play the score as the memory recalls it (step8 fine-tuning, 8b: the player).

    python scripts/yamabiko_recall_actuator_train.py --out runs/nn/nn_f80_t7_recall_01

The actuator network of step8p2 learned on clean scores (the rule's notes).  In step8 it plays the score the
memory recalls instead: the same melody, but the pitch wavers inside a note (about twice the rule's step to
step change) and the note changes are blurred (the memory's reads mix about 70 ms).  Here the network plays the
recalled score of a whistle and is scored against the whistle's own clean score (the rule's notes, moved to the
recalled score's key: the key is the memory's business, and key practice's), on 128 simulated rigs around the
twin.  Some batches play the clean score itself, so the network does not forget it.  Whistles: synthetic ones
and stretches cut from the rig's recordings (the held-out takes only for the test).  The memory (mem_14) is not
changed.  Both scores are moved together by up to +-600 cent (as far as the notes stay in the flute's range),
so the network plays the whole range, not only where the whistles sit.

Scored on the held-out takes (yamabiko_memory_train.play_scores' measure: within 25 cent of the clean score,
settled note time, and the same in the key it played in), for the recalled and the clean score, against the
network it starts from; the weights are kept at the best score.  Writes <out>.pt, .json and _runtime.npz.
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

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko.nn_performer import NNTwinPerformer  # noqa: E402
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig  # noqa: E402
from flute_rl.yamabiko.residual_numpy import export_nn  # noqa: E402
from flute_rl.yamabiko.step8 import LEAD_STEPS, TAIL_STEPS  # noqa: E402
from yamabiko_memory_compare import load_memory  # noqa: E402
from yamabiko_memory_train import load_ear, make, real_items, recall  # noqa: E402
from yamabiko_twin_finetune import load_twin, repeat, rigs_around  # noqa: E402


def pairs(memory, items, device, low, high):
    """Per item: (recalled cents, recalled voice, clean cents moved to the recalled key, clean voice), NumPy."""
    out = []
    for (c, t, v), (rc, rv) in zip(items, recall(memory, items, device)):
        t, v = t.numpy().astype(np.float32), v.numpy().astype(bool)
        both = v & (rv >= .5)
        d = float(np.median(rc[both] - t[both])) if both.sum() > 10 else 0.0
        out.append((rc.astype(np.float32), rv >= .5, np.clip(t + d, low, high).astype(np.float32), v))
    return out


def framed(c, v):
    return (np.r_[np.full(LEAD_STEPS, c[0]), c, np.full(TAIL_STEPS, c[-1])].astype(np.float32),
            np.r_[np.zeros(LEAD_STEPS, bool), v, np.zeros(TAIL_STEPS, bool)])


def settled(c, v):
    """Voiced steps 0.3 s or more into their voiced run, not in a glide (as yamabiko_memory_train.play_scores)."""
    keep = np.zeros(len(c), bool)
    run = 0
    for i in range(len(c)):
        run = run + 1 if v[i] else 0
        keep[i] = run > 30 and abs(c[i] - c[max(0, i - 15)]) < 50
    return keep


def batch_of(rows, rng, max_steps, clean_share, device, low=None, high=None, transpose=0.0):
    """A batch: the input score (recalled, or the clean one for ``clean_share`` of the rows), the clean score
    and its voice, and the loss mask (the clean notes), (B, T) each, cropped to ``max_steps``.  ``transpose``:
    both scores moved together by up to this many cents (as far as their notes stay inside low..high), so the
    network plays every part of the flute's range, not only where the whistles happen to sit."""
    B = len(rows)
    crops = []
    for r in rows:
        n = len(r[0]); s = int(rng.integers(0, max(1, n - max_steps + 1))); e = min(n, s + max_steps)
        clean = rng.random() < clean_share
        ic, iv = (r[2][s:e], r[3][s:e]) if clean else (r[0][s:e], r[1][s:e])
        tc, tv = r[2][s:e], r[3][s:e]
        if transpose and (tv.any() or iv.any()):
            notes = np.r_[tc[tv], ic[iv]]
            lo, hi = max(-transpose, low - notes.min()), min(transpose, high - notes.max())
            if hi > lo:
                k = float(rng.uniform(lo, hi))
                ic, tc = ic + k, tc + k
        crops.append((framed(ic, iv), framed(tc, tv)))
    T = max(len(a[0]) for a, _ in crops)
    ic = np.zeros((B, T), np.float32); iv = np.zeros((B, T), bool); rc = np.zeros((B, T), np.float32); rv = np.zeros((B, T), bool)
    for b, ((c1, v1), (c2, v2)) in enumerate(crops):
        n = len(c1)
        ic[b, :n], iv[b, :n], rc[b, :n], rv[b, :n] = c1, v1, c2, v2
        ic[b, n:], rc[b, n:] = c1[-1], c2[-1]
    t = lambda a: torch.tensor(a, device=device)                                     # noqa: E731
    return t(ic), t(iv), t(rc), t(rv)


def evaluate(performer, plant, rows, twin, device, rigs=16):
    """Mean over songs of within-25-cent (and in the key played) of settled clean notes, playing the recalled
    and the clean score (every song on the same ``rigs`` rigs, all in one batch)."""
    rig1 = rigs_around(twin, rigs, .12, torch.Generator(device).manual_seed(7777))
    songs = [(framed(rc, rv), framed(tc, tv)) for rc, rv, tc, tv in rows]
    keeps = [settled(*ref) for _, ref in songs]
    songs = [s_ for s_, k in zip(songs, keeps) if k.any()]; keeps = [k for k in keeps if k.any()]
    S, T = len(songs), max(len(r[0]) for _, r in songs)
    out = {}
    for name, pick in (("memory", 0), ("rule", 1)):
        cents = np.zeros((S, T), np.float32); voice = np.zeros((S, T), bool)
        for i, s_ in enumerate(songs):
            c, v = s_[pick]; n = len(c)
            cents[i, :n], voice[i, :n], cents[i, n:] = c, v, c[-1]
        cents = torch.tensor(cents, device=device).repeat_interleave(rigs, 0)
        voice = torch.tensor(voice, device=device).repeat_interleave(rigs, 0)
        params = type(rig1)(**{k: (v.repeat(S, *([1] * (v.dim() - 1))) if torch.is_tensor(v) else v)
                               for k, v in vars(rig1).items()})
        with torch.no_grad():
            pitch = performer.perform(plant, cents, voice, params, repeat(twin, S * rigs),
                                      torch.Generator(device).manual_seed(0))["pitch_cents"].cpu().numpy()
        hit, hit_k = [], []
        for i, ((_, (ref_c, _)), keep) in enumerate(zip(songs, keeps)):
            err = pitch[i * rigs:(i + 1) * rigs, :len(ref_c)] - ref_c[None]
            hit.append(float((np.abs(err)[:, keep] <= 25).mean()))
            key = np.median(err[:, keep], axis=1, keepdims=True)
            hit_k.append(float((np.abs(err - key)[:, keep] <= 25).mean()))
        out[name], out[name + "_in_key"] = round(float(np.mean(hit)), 4), round(float(np.mean(hit_k)), 4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", default="models/step8p3/mem_14.pt")
    ap.add_argument("--ear", default="models/step8p3/ear_08.pt")
    ap.add_argument("--actuator", default="models/step8p3/nn_f80_t7_ilc_01.pt")
    ap.add_argument("--twin", default="models/step8p3/twin_y1f80_05.json")
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--real-holdout", nargs="*", default=["20261124_111404", "20261124_111830", "20261125_115203",
                                                          "20261126_103658", "20261126_104537", "20261126_105453"])
    ap.add_argument("--songs", type=int, default=800, help="synthetic whistles")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=500, help="instants of a song per training play (5 s)")
    ap.add_argument("--clean-share", type=float, default=.25, help="share of plays of the clean score")
    ap.add_argument("--transpose", type=float, default=600.0,
                    help="both scores moved together by up to this many cents (inside the range); 0: off")
    ap.add_argument("--plays", type=int, default=2, help="the same songs played again (the network's practice)")
    ap.add_argument("--smooth", type=float, default=.3)
    ap.add_argument("--spread", type=float, default=.12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    started = time.time()
    memory, cfg = load_memory(args.memory, dev)
    ear = load_ear(args.ear, dev)
    twin, temp_c, plant_name = load_twin(args.twin, dev)
    plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, **({"temp_c": temp_c} if temp_c else {})))
    model = NNTwinPerformer.from_checkpoint(torch.load(args.actuator, map_location=dev, weights_only=False), plant, dev)
    synth = make(rng, args.songs, (4.0, 12.0), ear, cfg, dev)
    real_train, real_test = real_items(args.real, args.real_holdout, ear, cfg, dev, np.random.default_rng(7),
                                       seconds=(4.0, 12.0))
    train = pairs(memory, synth, dev, cfg.low, cfg.high) + pairs(memory, real_train, dev, cfg.low, cfg.high)
    test = pairs(memory, real_test, dev, cfg.low, cfg.high)
    print(f"data: {len(train)} songs to learn from ({len(real_train)} real), {len(test)} held out  "
          f"{time.time() - started:.0f}s", flush=True)

    model.eval()
    before = evaluate(model, plant, test, twin, dev)
    print(f"start: {before}  {time.time() - started:.0f}s", flush=True)
    value = lambda r: r["memory"] + r["memory_in_key"] + .5 * (r["rule"] + r["rule_in_key"])                    # noqa: E731
    best = {"step": 0, **before, "value": value(before)}
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history = [{"step": 0, **before}]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    warm = max(1, args.steps // 10)                   # a slow start: the first steps of Adam move every weight alike
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm)
                                              * (.05 + .95 * .5 * (1 + np.cos(np.pi * min(i, args.steps) / args.steps))))
    gen = torch.Generator(dev).manual_seed(args.seed)
    batch_twin = repeat(twin, args.batch)
    weights = np.linspace(.3, 1.0, args.plays) if args.plays > 1 else np.ones(1)
    model.train()
    for step in range(1, args.steps + 1):
        rows = [train[i] for i in rng.choice(len(train), args.batch)]
        ic, iv, rc, rv = batch_of(rows, rng, args.max_steps, args.clean_share, dev,
                                  cfg.low, cfg.high, args.transpose)
        rigs = rigs_around(twin, args.batch, args.spread, gen)
        song, loss = None, 0.0
        for w in weights:
            result = model.perform(plant, ic, iv, rigs, batch_twin, gen, song=song)
            song = result.get("song")
            err = result["pitch_cents"] - rc
            tv = (result["pwm"][:, 1:] - result["pwm"][:, :-1]).abs().mean()
            loss = loss + float(w) * (F.smooth_l1_loss(err[rv] / 100, torch.zeros_like(err[rv]), beta=.2) + args.smooth * tv)
        loss = loss / float(weights.sum())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step == 1 or step % 10 == 0:
            print(f"step {step:4d} loss {float(loss):.4f} MAE {float(err[rv].detach().abs().mean()):6.1f} |dPWM| {float(tv):.3f}"
                  f"  {time.time() - started:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            r = evaluate(model, plant, test, twin, dev)
            model.train()
            history.append({"step": step, **r})
            print(f"eval {step}: {r}  {time.time() - started:.0f}s", flush=True)
            if value(r) > best["value"]:
                best = {"step": step, **r, "value": value(r)}
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.checkpoint(best=best, twin=args.twin, teacher=args.actuator), str(out) + ".pt")
    report = {"before": before, "kept": best, "history": history, **vars(args)}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(str(out) + "_runtime.npz", **export_nn(model, twin, 0))
    print(f"kept step {best['step']}: {best}\nsaved {out}.pt, .json and _runtime.npz")


if __name__ == "__main__":
    main()
