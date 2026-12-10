"""PC: how well a step8 / step9 version tongues, on the twin - are the score's rests kept as silences?

    python scripts/yamabiko_tonguing_eval.py                                  # step8r4
    python scripts/yamabiko_tonguing_eval.py --init runs/step9/s9a_01.pt       # a step9 run's kept state

Plays the held-out whistles (the cache of yamabiko_step9_train.py) as that script's evaluation does and compares
the air (the valve's open probability after its delay, >= .5: the flute sounds) with the rule's score:

* rests kept: of the score's rests between two notes, the share in which the air stopped at all (any tick shut
  inside the rest, the valve's delay allowed for by +-``--slack`` ticks), by the rest's length - a rest not kept
  is two notes joined;
* silence in rests: the share of the rests' time the air is shut; sound in notes: the share of the notes' time
  the air flows; onset / offset: the air's edge against the note's, mean absolute, in ms.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko import physical_plant as pp  # noqa: E402
from yamabiko_step9_train import Step9  # noqa: E402
from yamabiko_twin_finetune import rigs_around  # noqa: E402

BINS = ((0, 60), (60, 120), (120, 250), (250, 500), (500, 10 ** 6))     # ms


def runs(mask):
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def tonguing(air, ref_v, inside, tick_ms, slack):
    """One song's numbers: air, ref_v, inside (T,) bool."""
    out = {"rests": [], "rest_time": 0, "rest_shut": 0, "note_time": 0, "note_open": 0, "onset": [], "offset": []}
    notes = runs(ref_v & inside)
    for (a0, b0), (a1, b1) in zip(notes[:-1], notes[1:]):
        lo, hi = max(b0 - slack, 0), min(a1 + slack, len(air))
        out["rests"].append(((a1 - b0) * tick_ms, bool((~air[lo:hi]).any())))
        out["rest_time"] += a1 - b0; out["rest_shut"] += int((~air[b0:a1]).sum())
    edges_on = np.flatnonzero(np.diff(np.r_[0, air.astype(int)]) == 1)
    edges_off = np.flatnonzero(np.diff(np.r_[air.astype(int), 0]) == -1) + 1
    for a, b in notes:
        out["note_time"] += b - a; out["note_open"] += int(air[a:b].sum())
        if len(edges_on):
            out["onset"].append(float(np.abs(edges_on - a).min()) * tick_ms)
        if len(edges_off):
            out["offset"].append(float(np.abs(edges_off - b).min()) * tick_ms)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="step8r4")
    ap.add_argument("--memory", default="runs/tick20/mem_t20_02.pt")
    ap.add_argument("--actuator", default="runs/step8r/nn_f80_t20_ear_03h.pt")
    ap.add_argument("--valve", default="runs/step8r/valve_t20_ear_02h.pt")
    ap.add_argument("--ear", default="runs/ear/ear_08.pt")
    ap.add_argument("--noise-bank", default="runs/step8r/noise_bank.npy")
    ap.add_argument("--twin", default="runs/real/twin_y1f80_04.json")
    ap.add_argument("--data", default="runs/e2e8/data40.pt")
    ap.add_argument("--init", default=None, help="a yamabiko_step9_train.py run's .pt (its kept state)")
    ap.add_argument("--soft-deadband", type=float, default=.05)
    ap.add_argument("--spread", type=float, default=.12)
    ap.add_argument("--slack", type=int, default=3, help="ticks around a rest in which a shut valve still counts")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    from flute_rl.yamabiko.ear_hearing import ear_listener_factory
    pp.LISTENER = ear_listener_factory(args.ear, args.noise_bank or None, dev, soft=True)
    model = Step9(args, dev)
    if args.init:
        model.load(torch.load(args.init, map_location=dev, weights_only=False)["state"])
    data = torch.load(args.data, weights_only=False)
    tick_ms = 10 * model.k
    report = {}
    for kind in ("test", "real_test"):
        songs = []
        with torch.no_grad():
            for i in range(0, len(data[kind]), args.chunk):
                part = data[kind][i:i + args.chunk]
                rigs = rigs_around(model.twin, len(part), args.spread, torch.Generator(dev).manual_seed(7777 + i))
                _, _, _, air, ref_v, inside, _, _ = model.play(part, rigs, torch.Generator(dev).manual_seed(i), model.eval_plant)
                for b in range(len(part)):
                    songs.append(tonguing((air[b] >= .5).cpu().numpy(), ref_v[b].cpu().numpy(), inside[b].cpu().numpy(),
                                          tick_ms, args.slack))
        rests = [r for s in songs for r in s["rests"]]
        row = {"rests": len(rests), "rests_kept": float(np.mean([k for _, k in rests])),
               "by_length_ms": {f"{a}-{b if b < 10 ** 6 else ''}": [int(sum(a <= ms < b for ms, _ in rests)),
                                                                   float(np.mean([k for ms, k in rests if a <= ms < b] or [np.nan]))]
                                for a, b in BINS},
               "silence_in_rests": sum(s["rest_shut"] for s in songs) / max(sum(s["rest_time"] for s in songs), 1),
               "sound_in_notes": sum(s["note_open"] for s in songs) / max(sum(s["note_time"] for s in songs), 1),
               "onset_ms": float(np.mean([x for s in songs for x in s["onset"]])),
               "offset_ms": float(np.mean([x for s in songs for x in s["offset"]]))}
        report[kind] = row
        print(kind, json.dumps(row), flush=True)
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps({"config": vars(args), **report}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
