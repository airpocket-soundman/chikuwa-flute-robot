"""PC: songs as step8's actuator gets them from the memory, for training it (yamabiko_nn_train --recall-songs).

    python scripts/yamabiko_recall_songs.py --memory runs/tick20/mem_t20_02.pt --out runs/tick20/recall_songs.npz

Synthetic whistles and the rig's (not the held-out takes) are heard by the ear and written into the memory, and
read back as step8 reads them: the recalled pitch moved by the key (the rule's, score_memory.key_from_raw) into
the flute's range, voice where its probability is 0.5 or more (and the probability itself, ``prob``), and in the rests the pitch the memory gives there
(no rule holding the note).  Cut into stretches of ``--ticks`` steps of the memory (with at least 10 % voiced).
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko.score_memory import MemoryConfig, key_from_raw, torch_model  # noqa: E402
from yamabiko_key_net_train import HOLDOUT, recalled  # noqa: E402
from yamabiko_memory_train import at_tick, load_ear, make, real_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", required=True)
    ap.add_argument("--ear", default="runs/ear/ear_08.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--songs", type=int, default=800)
    ap.add_argument("--ticks", type=int, default=250, help="length of a stretch in the memory's steps")
    ap.add_argument("--crops", type=int, default=3, help="stretches cut per song")
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--runtime", default=None,
                    help="a memory runtime .npz (e.g. models/step8p9/mem_t20_02kh_runtime.npz): its key network for the "
                         "key and its hold head for the rests' pitch, as step8 reads them, instead of the rule's key and "
                         "the raw pitch in the rests")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    started = time.time()
    ck = torch.load(args.memory, map_location=dev, weights_only=False)
    cfg = MemoryConfig(**ck["config"])
    memory = torch_model(cfg).to(dev).eval(); memory.load_state_dict(ck["state_dict"])
    tick = int(round(cfg.step_s / .01))
    ear = load_ear(args.ear, dev)
    rng = np.random.default_rng(args.seed)
    items = at_tick(make(rng, args.songs, (4.0, 40.0), ear, cfg, dev), tick)
    real_train, _ = real_items(args.real, HOLDOUT, ear, cfg, dev, np.random.default_rng(args.seed + 7), crops=4)
    items += at_tick(real_train, tick)
    cents, voice, probs = [], [], []
    rt = None
    if args.runtime:
        from flute_rl.yamabiko.score_memory import MemoryRuntime, hold_pitch
        rt = MemoryRuntime(dict(np.load(args.runtime)))
    for raw, prob, _, n in recalled(memory, items, dev):
        on = prob >= .5
        if on.sum() < 10:
            continue
        if rt is None:
            c = np.clip(raw + key_from_raw(raw, prob, cfg), cfg.low, cfg.high)
        else:
            key = rt.shift_from_raw(raw, prob)
            c = np.clip(hold_pitch(rt.a, raw, prob) + key if "mem.hold.0.w" in rt.a else raw + key, cfg.low, cfg.high)
        for _ in range(args.crops):
            if n <= args.ticks:
                a = 0
            else:
                a = int(rng.integers(0, n - args.ticks))
            cc, vv, pp = c[a:a + args.ticks], on[a:a + args.ticks], prob[a:a + args.ticks]
            if len(cc) < args.ticks:                 # a short song: its last pitch held, silent
                pad = args.ticks - len(cc)
                cc, vv = np.r_[cc, np.full(pad, cc[-1])], np.r_[vv, np.zeros(pad, bool)]
                pp = np.r_[pp, np.zeros(pad)]
            if vv.mean() < .1:
                continue
            cents.append(cc.astype(np.float32)); voice.append(vv); probs.append(np.asarray(pp, np.float32))
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, cents=np.stack(cents), voice=np.stack(voice), prob=np.stack(probs), tick=tick)
    print(f"saved {out}: {len(cents)} stretches of {args.ticks} steps of {tick * 10} ms from {len(items)} songs  "
          f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
