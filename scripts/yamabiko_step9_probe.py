"""PC: step9's measuring tools on one model, or two versions of it side by side (flute_rl/yamabiko/probes.py).

    python scripts/yamabiko_step9_probe.py --model step8r4 --ref step8r3 --out runs/step9/probe/r4_vs_r3

For each model: every part's own yardstick (the ear's pitch and voicing against the whistle's truth, the memory's
recall in the song's key and its voice, the key's error, the hold through the rests, the actuator's pitch and the
valve's timing playing the rule's score on a rig around the twin), linear probes of what each boundary carries
(pitch, voice, position), and the holographic memory's diagnostics (signal against cross-talk by distance, the
written values, recall error by song length, a second song written over the first).  With --ref: the same songs
through both, each boundary compared (linear CKA, ridge R^2 both ways), so a changed protocol shows as a low
CKA / R^2 at that boundary while the part's yardstick may stay the same.

Writes ``<out>.json``.  NumPy runtimes only (no ONNX), seeded.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flute_rl.yamabiko import probes as P  # noqa: E402


def measure(model, songs, holo=True):
    t0 = time.time()
    summary, rows, recs = P.yardsticks(model, songs)
    S, targets = P.signals(recs)
    out = {"yardsticks": summary, "per_song": rows, "probes": P.probes(S, targets)}
    if holo:
        sel = [P.holo_selectivity(r["listen"]) for r in recs]
        val = [P.holo_values(r["listen"]) for r in recs]
        out["holo"] = {"selectivity": {k: float(np.mean([s[k] for s in sel])) for k in sel[0]},
                       "values": {k: float(np.mean([s[k] for s in val])) for k in val[0]},
                       "capacity": P.holo_capacity(model), "interference": P.holo_interference(model)}
    out["seconds"] = time.time() - t0
    return out, S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="step8r4")
    ap.add_argument("--ref", default=None, help="a second model to compare with on the same songs")
    ap.add_argument("--synth", type=int, default=8, help="synthetic songs")
    ap.add_argument("--real", type=int, default=2, help="pieces per held-out rig take")
    ap.add_argument("--seconds", type=float, nargs=2, default=(4.0, 12.0))
    ap.add_argument("--no-holo", action="store_true")
    ap.add_argument("--out", default="runs/step9/probe/probe")
    args = ap.parse_args()
    songs = P.synthetic_songs(args.synth, tuple(args.seconds)) + P.real_songs(args.real, tuple(args.seconds))
    report = {"songs": [s[0] for s in songs], "args": vars(args)}
    a, SA = measure(P.Model(args.model), songs, not args.no_holo)
    report[args.model] = a
    print(args.model, json.dumps(a["yardsticks"], indent=1), flush=True)
    if args.ref:
        b, SB = measure(P.Model(args.ref), songs, not args.no_holo)
        report[args.ref] = b
        report["compare"] = P.compare(SA, SB)
        print(args.ref, json.dumps(b["yardsticks"], indent=1))
        print("compare", json.dumps(report["compare"], indent=1))
    out = pathlib.Path(args.out).with_suffix(".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
