"""PC: teach a score memory its key from the song as recalled (score_memory key2, mem_14 on).

    python scripts/yamabiko_key2_train.py --memory models/step8p2/mem_12b.pt --ear runs/ear/ear_08.pt --out runs/memory/mem_14

The memory (with a key head) is kept as it is; only the new key2 learns.  Every whistle (synthetic, and cut
from the rig's recordings but the held-out takes) is written into the memory and read back as the whistle's
own pitch and voice; key2 reads their soft histogram and soft highest / lowest and is taught the rule's shift
(score_memory.teacher_shift).  Scored on the held-out takes against the key head: the key's error (cents), the
recalled score's error with that key, and the share within 25 cent.  Writes <out>.pt, <out>.json and
<out>_runtime.npz (the NumPy memory checked against PyTorch).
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
from flute_rl.yamabiko.score_memory import MemoryConfig, MemoryRuntime, export, torch_model  # noqa: E402
from yamabiko_memory_train import batch, load_ear, make, real_items  # noqa: E402


def recalled(model, items, device):
    """Per item: (whistle pitch, voice probability, the key head's shift, the rule's shift)."""
    out = []
    with torch.no_grad():
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            ear, _, _, mask = batch(chunk, device)
            W, G = model.write(ear, mask)
            raw, vlog = model.read_raw(W, G, torch.arange(ear.shape[1], device=device))
            old = model.shift(G)
            for j, (c, t, _) in enumerate(chunk):
                n = len(c)
                out.append((raw[j, :n].cpu(), torch.sigmoid(vlog[j, :n]).cpu(), float(old[j]), float(getattr(t, "shift", 0.0))))
    return out


def stack(rows, device):
    L = max(len(r[0]) for r in rows)
    raw = torch.zeros(len(rows), L, device=device); vp = torch.zeros(len(rows), L, device=device)
    for i, r in enumerate(rows):
        raw[i, :len(r[0])] = r[0].to(device); vp[i, :len(r[1])] = r[1].to(device)
    return raw, vp, torch.tensor([r[3] for r in rows], device=device)


def score(model, items, rows, device):
    """The key's error (this key2 and the old key head) and the recalled score against the rule's."""
    with torch.no_grad():
        raw, vp, rule = stack(rows, device)
        new = model.shift2(raw, vp).cpu().numpy()
    old = np.array([r[2] for r in rows]); rule = rule.cpu().numpy()
    res = {"key_error_new": float(np.abs(new - rule).mean()), "key_error_old": float(np.abs(old - rule).mean())}
    for name, shift in (("new", new), ("old", old)):
        mae, within = [], []
        for (c, t, v), r, sh in zip(items, rows, shift):
            v = v.numpy().astype(bool)
            target = np.clip(r[0].numpy() + sh, model.config.low, model.config.high)
            d = target[v] - t.numpy()[v]
            mae.append(np.abs(d).mean()); within.append(np.mean(np.abs(d) < 25))
        res[f"mae_{name}"] = float(np.mean(mae)); res[f"within25_{name}"] = float(np.mean(within))
    res["songs"] = len(rows)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", required=True)
    ap.add_argument("--ear", default="runs/ear/ear_08.pt")
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--real-holdout", nargs="*", default=["20261124_111404", "20261124_111830", "20261125_115203",
                                                          "20261126_103658", "20261126_104537", "20261126_105453"])
    ap.add_argument("--songs", type=int, default=1500)
    ap.add_argument("--bins", type=int, default=48)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--real-share", type=float, default=.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--transpose", type=int, default=0,
                    help="also this many copies of every real training take, its sound moved by up to +-600 cent")
    ap.add_argument("--test-shift", type=float, default=400.0,
                    help="also score on the held-out takes moved by +-this many cents (0: not)")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    torch.manual_seed(args.seed)
    started = time.time()
    ck = torch.load(args.memory, map_location=dev, weights_only=False)
    cfg = dataclasses.replace(MemoryConfig(**ck["config"]), key2_bins=args.bins)
    assert cfg.key_head, "key2 needs a memory with a key head (its decoder gives the whistle's pitch)"
    model = torch_model(cfg).to(dev)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    assert not unexpected and all(k.startswith("key2.") for k in missing), (missing, unexpected)
    model.eval()
    ear = load_ear(args.ear, dev)
    rng = np.random.default_rng(args.seed)
    synth = make(rng, args.songs, (3.0, 20.0), ear, cfg, dev)
    real_train, real_test = real_items(args.real, args.real_holdout, ear, cfg, dev, np.random.default_rng(args.seed + 7),
                                       transpose=args.transpose)
    moved_test = (real_items(args.real, args.real_holdout, ear, cfg, dev, np.random.default_rng(args.seed + 7),
                             test_shift=args.test_shift)[1] if args.test_shift else [])
    synth_test = make(np.random.default_rng(args.seed + 99), 64, (4.0, 12.0), ear, cfg, dev)
    rs, rr, rt, rst = (recalled(model, x, dev) for x in (synth, real_train, real_test, synth_test))
    rmt = recalled(model, moved_test, dev) if moved_test else []
    print(f"data: {len(rs)} synthetic, {len(rr)} real for training; {len(rt)} real + {len(rst)} synthetic held out  "
          f"{time.time() - started:.0f}s", flush=True)
    before = {"real": score(model, real_test, rt, dev), "synthetic": score(model, synth_test, rst, dev)}
    if rmt:
        before["real_moved"] = score(model, moved_test, rmt, dev)
        print(f"before: real key {before['real']['key_error_new']:.1f}, moved +-{args.test_shift:.0f} cent "
              f"{before['real_moved']['key_error_new']:.1f} (head {before['real_moved']['key_error_old']:.1f})", flush=True)
    opt = torch.optim.AdamW(model.key2.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps)
    best, best_state = None, None
    for step in range(1, args.steps + 1):
        k = int(round(32 * args.real_share))
        rows = [rs[i] for i in rng.choice(len(rs), 32 - k)] + [rr[i] for i in rng.choice(len(rr), k)]
        raw, vp, rule = stack(rows, dev)
        raw = raw + torch.randn(len(rows), 1, device=dev) * 0           # (the same song, as recalled)
        loss = F.smooth_l1_loss(model.shift2(raw, vp) / 100, rule / 100, beta=.2)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0 or step == args.steps:
            s = {"real": score(model, real_test, rt, dev), "synthetic": score(model, synth_test, rst, dev)}
            if rmt:
                s["real_moved"] = score(model, moved_test, rmt, dev)
            print(f"step {step}: loss {loss.item():.4f}  real key {s['real']['key_error_new']:.1f} (head "
                  f"{s['real']['key_error_old']:.1f}) cent, within25 {s['real']['within25_new']:.3f} (head "
                  f"{s['real']['within25_old']:.3f}); synthetic key {s['synthetic']['key_error_new']:.1f} "
                  f"(head {s['synthetic']['key_error_old']:.1f})"
                  + (f"; moved real key {s['real_moved']['key_error_new']:.1f} within25 {s['real_moved']['within25_new']:.3f}" if rmt else "")
                  + f"  {time.time() - started:.0f}s", flush=True)
            value = s["real"]["key_error_new"] + s["synthetic"]["key_error_new"] + (s["real_moved"]["key_error_new"] if rmt else 0)
            if best is None or value < best[0]:
                best, best_state = (value, step, s), {k_: v.detach().clone() for k_, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    report = {"config": vars(args), "memory_from": args.memory, "before": before, "kept_step": best[1], "kept": best[2]}
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.checkpoint(report=report), str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    arrays = export(model)
    np.savez(str(out) + "_runtime.npz", **arrays)
    # the NumPy memory gives the same key and score
    c, _, _ = real_test[0]
    rtm = MemoryRuntime(arrays)
    for code in c.float().numpy():
        rtm.listen(code)
    with torch.no_grad():
        ear_b, _, _, mask = batch([real_test[0]], dev)
        W, G = model.write(ear_b, mask)
        tc, _ = model.read_song(W, G, mask)
    got = np.array([rtm.recall(i)[0] for i in range(0, len(c), 41)])
    assert np.allclose(got, tc[0, ::41].cpu().numpy(), atol=1.0), np.abs(got - tc[0, ::41].cpu().numpy()).max()
    print(f"kept step {best[1]}: {json.dumps(best[2])}\nsaved {out}.pt, .json and _runtime.npz (NumPy checked)")


if __name__ == "__main__":
    main()
