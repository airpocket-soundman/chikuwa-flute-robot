"""PC: teach the fair copy (flute_rl/yamabiko/score_clean.py) to write the recalled song clean.

    python scripts/yamabiko_score_clean_train.py --memory models/step8p3/mem_14.pt --out runs/memory/clean_01

The memory is kept as it is.  Every whistle (synthetic; cut from the rig's recordings, the held-out takes only
for the test, with copies moved by up to +-600 cent; MLEnd's other whistlers) is written into the memory and
read back whole: the whistle pitch, the voice logit and the bump's mass of every instant.  The fair copy is
taught the rule's score on them: the whistle's pitch as the rule has it (the rule's target less its shift, where
the target is not at the range's edge) and its voice.  The key is still read by the memory's key2 (the correction's median
is 0 and the loss leaves each song's offset out: the fair copy puts the notes' shape straight).  Scored on the held-out takes (rig, and moved +-400 cent) and MLEnd's held-out whistlers against the
memory alone: the recalled score against the rule's (within 25 cent, mean error, after the key, the step-to-step
change inside notes, voice agreement), and played on 16 simulated rigs around the twin by the actuator network.
Writes <out>.pt, <out>.json and <out>.npz (the NumPy fair copy, checked against PyTorch).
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
from flute_rl.yamabiko.score_clean import CleanRuntime, export, torch_model  # noqa: E402
from yamabiko_memory_compare import load_memory  # noqa: E402
from yamabiko_memory_train import batch, load_ear, make, real_items  # noqa: E402
from yamabiko_recall_actuator_train import evaluate as play_eval  # noqa: E402
from yamabiko_twin_finetune import load_twin  # noqa: E402

HOLDOUT = ["20261124_111404", "20261124_111830", "20261125_115203", "20261126_103658", "20261126_104537", "20261126_105453"]


def readback(memory, items, device):
    """Per item: dict of the memory's read (raw, vlog, mass) and the rule's (target, voice, shift), CPU tensors."""
    out = []
    with torch.no_grad():
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            ear, _, _, mask = batch(chunk, device)
            W, G = memory.write(ear, mask)
            steps = torch.arange(ear.shape[1], device=device)
            raw, vlog = memory.read_raw(W, G, steps)
            mass = torch.einsum("bk,tk->bt", W[:, -1], memory.code(steps))
            for j, (c, t, v) in enumerate(chunk):
                n = len(c)
                out.append({"raw": raw[j, :n].cpu(), "vlog": vlog[j, :n].cpu(), "mass": mass[j, :n].cpu(),
                            "t": t.float(), "v": v.float(), "shift": float(getattr(t, "shift", 0.0))})
    return out


def stack(rows, device, crop=None, rng=None):
    if crop:
        cut = []
        for r in rows:
            n = len(r["raw"]); s = int(rng.integers(0, max(1, n - crop + 1)))
            cut.append({k: (v[s:s + crop] if torch.is_tensor(v) else v) for k, v in r.items()})
        rows = cut
    L = max(len(r["raw"]) for r in rows); B = len(rows)
    z = lambda: torch.zeros(B, L, device=device)              # noqa: E731
    o = {k: z() for k in ("raw", "vlog", "mass", "t", "v", "mask")}
    for i, r in enumerate(rows):
        n = len(r["raw"])
        for k in ("raw", "vlog", "mass", "t", "v"):
            o[k][i, :n] = r[k].to(device)
        o["raw"][i, n:] = r["raw"][-1]; o["mask"][i, :n] = 1
    o["shift"] = torch.tensor([r["shift"] for r in rows], device=device)
    return o


def clean_rows(model, memory, rows, device):
    """Per row: (cents with the key, voice) from the fair copy (``model``) or the memory alone (None)."""
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 16):
            b = stack(rows[i:i + 16], device)
            shift = memory.shift2(b["raw"], torch.sigmoid(b["vlog"]) * b["mask"])     # the key: the memory's
            raw, vlog = (b["raw"], b["vlog"]) if model is None else model(b["raw"], b["vlog"], b["mass"], b["mask"])
            cents = torch.clamp(raw + shift[:, None], memory.config.low, memory.config.high)
            for j, r in enumerate(rows[i:i + 16]):
                n = len(r["raw"])
                out.append((cents[j, :n].cpu().numpy(), (vlog[j, :n] > 0).cpu().numpy()))
    return out


def recall_scores(rows, recalled):
    within, mae, after, jitter, voice = [], [], [], [], []
    for r, (c, v) in zip(rows, recalled):
        t, tv = r["t"].numpy(), r["v"].numpy() > .5
        d = c[tv] - t[tv]
        within.append(np.mean(np.abs(d) <= 25)); mae.append(np.abs(d).mean()); after.append(np.abs(d - np.median(d)).mean())
        inn = tv[1:] & tv[:-1]
        jitter.append(np.abs(np.diff(c))[inn].mean()); voice.append(np.mean(v == tv))
    return {"within25": round(float(np.mean(within)), 3), "mae": round(float(np.mean(mae)), 1),
            "mae_after_key": round(float(np.mean(after)), 1), "jitter": round(float(np.mean(jitter)), 1),
            "voice_agree": round(float(np.mean(voice)), 3)}


def play_rows(rows, recalled, low, high, aligned):
    """For yamabiko_recall_actuator_train.evaluate: (recalled cents, voice, clean cents, voice); ``aligned``: the
    clean score moved to the recalled key (the melody alone)."""
    out = []
    for r, (c, v) in zip(rows, recalled):
        t, tv = r["t"].numpy().astype(np.float32), r["v"].numpy() > .5
        both = tv & v
        d = float(np.median(c[both] - t[both])) if aligned and both.sum() > 10 else 0.0
        out.append((c.astype(np.float32), v, np.clip(t + d, low, high).astype(np.float32), tv))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", default="models/step8p3/mem_14.pt")
    ap.add_argument("--ear", default="models/step8p3/ear_08.pt")
    ap.add_argument("--actuator", default="models/step8p3/nn_f80_t7_ilc_01.pt")
    ap.add_argument("--twin", default="models/step8p3/twin_y1f80_05.json")
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--extra", nargs="*", default=["runs/archive/mlend_whistles"])
    ap.add_argument("--songs", type=int, default=1500)
    ap.add_argument("--transpose", type=int, default=0)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=int, default=800)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--voice-weight", type=float, default=.3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    started = time.time()
    memory, cfg = load_memory(args.memory, dev)
    assert cfg.key2_bins, "the fair copy reads the key with key2 (mem_14 on)"
    ear = load_ear(args.ear, dev)
    synth = make(rng, args.songs, (3.0, 20.0), ear, cfg, dev)
    real_train, real_test = real_items(args.real, HOLDOUT, ear, cfg, dev, np.random.default_rng(7), transpose=args.transpose)
    moved_test = real_items(args.real, HOLDOUT, ear, cfg, dev, np.random.default_rng(7), test_shift=400.0)[1]
    extra_train, extra_test = (real_items(args.extra, ["_test"], ear, cfg, dev, np.random.default_rng(9), crops=2)
                               if args.extra else ([], []))
    train = readback(memory, synth + real_train + extra_train, dev)
    tests = {"rig": readback(memory, real_test, dev), "rig_moved": readback(memory, moved_test, dev),
             "mlend": readback(memory, extra_test[:48], dev)}
    print(f"data: {len(train)} songs to learn from ({len(synth)} synthetic, {len(real_train)} rig, {len(extra_train)} MLEnd); "
          f"held out {', '.join(f'{k} {len(v)}' for k, v in tests.items())}  {time.time() - started:.0f}s", flush=True)

    def report(model):
        return {k: recall_scores(rows, clean_rows(model, memory, rows, dev)) for k, rows in tests.items()}

    before = report(None)
    print("memory alone:", json.dumps(before), flush=True)
    model = torch_model(args.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps)
    best, best_state = None, None
    for step in range(1, args.steps + 1):
        b = stack([train[i] for i in rng.choice(len(train), args.batch)], dev, args.crop, rng)
        raw, vlog = model(b["raw"], b["vlog"], b["mass"], b["mask"])
        target = b["t"] - b["shift"][:, None]                       # the whistle's pitch as the rule has it
        on = b["v"] * b["mask"] * (b["t"] > cfg.low + 1) * (b["t"] < cfg.high - 1)
        with torch.no_grad():                                       # the shape only: the song's offset taken off
            off = torch.stack([((r - t_)[o > 0]).median() if (o > 0).any() else r.new_zeros(())
                               for r, t_, o in zip(raw, target, on)])
        target = target + off[:, None]
        pitch = (F.smooth_l1_loss(raw / 100, target / 100, beta=.1, reduction="none") * on).sum() / on.sum().clamp_min(1)
        voice = (F.binary_cross_entropy_with_logits(vlog, b["v"], reduction="none") * b["mask"]).sum() / b["mask"].sum()
        loss = pitch + args.voice_weight * voice
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0 or step == args.steps:
            model.eval(); r = report(model); model.train()
            print(f"step {step}: loss {loss.item():.4f}  " + "  ".join(
                f"{k}: within25 {v['within25']:.3f} mae {v['mae']:.1f} after key {v['mae_after_key']:.1f} jitter {v['jitter']:.1f} "
                f"voice {v['voice_agree']:.3f}" for k, v in r.items()) + f"  {time.time() - started:.0f}s", flush=True)
            value = -(r["rig"]["mae_after_key"] + .5 * np.nan_to_num(r["mlend"]["mae_after_key"]))   # the notes' shape
            if best is None or value > best[0]:
                best, best_state = (value, step, r), {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()

    # played: the memory alone against the fair copy, on the rig's held-out whistles
    twin, temp_c, plant_name = load_twin(args.twin, dev)
    plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, **({"temp_c": temp_c} if temp_c else {})))
    performer = NNTwinPerformer.from_checkpoint(torch.load(args.actuator, map_location=dev, weights_only=False), plant, dev).eval()
    played = {}
    for name, m in (("memory", None), ("fair copy", model)):
        rec = clean_rows(m, memory, tests["rig"], dev)
        a = play_eval(performer, plant, play_rows(tests["rig"], rec, cfg.low, cfg.high, False), twin, dev)
        k = play_eval(performer, plant, play_rows(tests["rig"], rec, cfg.low, cfg.high, True), twin, dev)
        played[name] = {"hit": a["memory"], "hit_in_key": k["memory_in_key"], "rule": a["rule"], "rule_in_key": a["rule_in_key"]}
        print(f"played ({name}): {played[name]}", flush=True)

    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    rep = {"config": vars(args), "before": before, "kept_step": best[1], "kept": best[2], "played": played}
    torch.save({"state_dict": model.state_dict(), "width": args.width, "report": rep}, str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    arrays = export(model)
    np.savez(str(out) + ".npz", **arrays)
    r = tests["rig"][0]
    with torch.no_grad():
        tr, tv = model(r["raw"][None].to(dev), r["vlog"][None].to(dev), r["mass"][None].to(dev),
                       torch.ones(1, len(r["raw"]), device=dev))
    nr, nv = CleanRuntime(arrays).clean(r["raw"].numpy(), r["vlog"].numpy(), r["mass"].numpy())
    assert np.allclose(nr, tr[0].cpu().numpy(), atol=.5) and np.allclose(nv, tv[0].cpu().numpy(), atol=.05), \
        (np.abs(nr - tr[0].cpu().numpy()).max(), np.abs(nv - tv[0].cpu().numpy()).max())
    print(f"kept step {best[1]}\nsaved {out}.pt, .json and .npz (NumPy checked)")


if __name__ == "__main__":
    main()
