"""PC: how good is the evaluation's own ear?  The rule's score of a whistle (whistle.whistle_track: YIN on 40 ms
frames with a -55 dB gate, then whistle.clean_track) against whistles whose pitch is known, and the pitch the
rig's plays were scored with (the NN ear on the UNO Q) against YIN on the same recordings.

    python scripts/yamabiko_truth_check.py --out runs/step9/truth_check.json

1. Synthetic whistles (ear_synth.phrase: the pitch, the notes and the rests are known), with the room's noise:
   the pitch error where both sound, the voicing agreement, every note's onset and offset against the truth's
   (signed, ms), and how many of the true rests survive as a rest, by the rest's length - in the raw track and
   after clean_track as the teacher uses it ({"max_gap_steps": 2}).
2. The rig's recorded plays (runs/real/eval/*_step8_rig/*.npz: the flute's sound, and the pitch and voicing the
   server's ear gave, which the rig evaluation scores): YIN on the recording (300-1300 Hz) against the ear's.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flute_rl.yamabiko.ear_synth import phrase  # noqa: E402
from flute_rl.yamabiko.whistle import _runs, clean_track, whistle_track  # noqa: E402

BINS = ((0, 60), (60, 120), (120, 250), (250, 10 ** 6))


def best_lag(a, b, span=6):
    """The shift of b (frames) that makes its voicing agree most with a's."""
    def agree(k):
        x, y = (a[k:], b[:len(b) - k]) if k >= 0 else (a[:k], b[-k:])
        n = min(len(x), len(y))
        return np.mean(x[:n] == y[:n])
    return max(range(-span, span + 1), key=agree)


def shifted(x, k, fill):
    out = np.full(len(x), fill, dtype=x.dtype)
    if k >= 0:
        out[k:] = x[:len(x) - k]
    else:
        out[:k] = x[-k:]
    return out


def synthetic(count, seed, gate_db):
    rng = np.random.default_rng(seed)
    rows = {"raw": [], "clean": []}
    err, agree, onset, offset, lags = [], [], [], [], []
    for _ in range(count):
        x, cents, _ = phrase(rng, float(rng.uniform(4, 12)))
        x = x + rng.normal(0, 10 ** (rng.uniform(-75, -60) / 20), len(x)).astype(np.float32)
        track = whistle_track(x, 16000, gate_db=gate_db)
        n = min(len(track), len(cents))
        truth, track = np.asarray(cents[:n], np.float64), track[:n]
        tv = np.isfinite(truth)
        lag = best_lag(tv, np.isfinite(track)); lags.append(lag)
        track = shifted(track, lag, np.nan)
        clean = clean_track(track, max_gap_steps=2)
        for name, est in (("raw", track), ("clean", clean)):
            ev = np.isfinite(est)
            for a, b in _runs(~tv)[1:-1]:
                rows[name].append(((b - a) * 10, bool((~ev[max(a - 2, 0):b + 2]).any())))
        ev = np.isfinite(clean)
        both = tv & ev
        err += list(np.abs(clean[both] - truth[both])); agree.append(np.mean(tv == ev))
        on = np.flatnonzero(np.diff(np.r_[0, ev.astype(int)]) == 1); off = np.flatnonzero(np.diff(np.r_[ev.astype(int), 0]) == -1) + 1
        for a, b in _runs(tv):
            if len(on):
                onset.append(float(on[np.abs(on - a).argmin()] - a) * 10)
            if len(off):
                offset.append(float(off[np.abs(off - b).argmin()] - b) * 10)
    err, onset, offset = np.array(err), np.array(onset), np.array(offset)
    near = lambda x: x[np.abs(x) <= 150]   # noqa: E731  (an edge matched to another note's is not a timing error)
    out = {"songs": count, "lag_frames": float(np.median(lags)),
           "pitch_err_cent": {"median": float(np.median(err)), "p90": float(np.percentile(err, 90)),
                              "within10": float(np.mean(err <= 10)), "within25": float(np.mean(err <= 25)),
                              "beyond100": float(np.mean(err > 100))},
           "voicing_agreement": float(np.mean(agree)),
           "onset_ms": {"mean": float(near(onset).mean()), "abs": float(np.abs(near(onset)).mean()), "matched": float(np.mean(np.abs(onset) <= 150))},
           "offset_ms": {"mean": float(near(offset).mean()), "abs": float(np.abs(near(offset)).mean()), "matched": float(np.mean(np.abs(offset) <= 150))}}
    for name in rows:
        out[f"rests_seen_{name}"] = {f"{a}-{b if b < 10 ** 6 else ''}": [int(sum(a <= ms < b for ms, _ in rows[name])),
                                                                       float(np.mean([k for ms, k in rows[name] if a <= ms < b] or [np.nan]))]
                                     for a, b in BINS}
    return out


def rig(folders):
    diff, agree, n_files, octave = [], [], 0, 0
    per = {}
    for folder in folders:
        for path in sorted(pathlib.Path(folder).glob("*_play*.npz")):
            d = np.load(path)
            if "0/pcm" not in d.files:
                continue
            h, v = d["0/heard"][0].astype(np.float64), d["0/valid"][0].astype(bool)
            k = max(1, int(round(len(d["0/pcm"]) / float(d["sr"]) / len(h) / .01)))
            y = whistle_track(d["0/pcm"], int(d["sr"]), fmin=300.0, fmax=1300.0)[::k]
            n = min(len(y), len(h)); y, h, v = y[:n], h[:n], v[:n]
            yv = np.isfinite(y)
            lag = best_lag(v, yv, 8 // k + 2)
            y = shifted(y, lag, np.nan); yv = np.isfinite(y)
            both = v & yv
            if both.sum() < 20:
                continue
            e = h[both] - y[both]
            step = path.stem.split("_")[2] if len(path.stem.split("_")) > 2 else "?"
            step = next((s for s in ("step8r4", "step9a", "step9b_valve", "classic_ear2") if s in path.stem), step)
            per.setdefault(step, {"diff": [], "agree": []})
            per[step]["diff"] += list(e); per[step]["agree"].append(float(np.mean(v == yv)))
            diff += list(e); agree.append(float(np.mean(v == yv))); n_files += 1
    def summary(e, a):
        e = np.array(e); ok = np.abs(e) < 300
        return {"frames": int(len(e)), "median_abs": float(np.median(np.abs(e[ok]))), "p90_abs": float(np.percentile(np.abs(e[ok]), 90)),
                "bias": float(np.median(e[ok])), "within10": float(np.mean(np.abs(e) <= 10)), "within25": float(np.mean(np.abs(e) <= 25)),
                "beyond300": float(np.mean(~ok)), "voicing_agreement": float(np.mean(a))}
    return {"plays": n_files, "all": summary(diff, agree), **{s: summary(x["diff"], x["agree"]) for s, x in per.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--songs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--rig", nargs="*", default=sorted(str(p) for p in (ROOT / "runs/real/eval").glob("20261210_*_step8_rig")))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    report = {"synthetic": {f"gate{g}": synthetic(args.songs, args.seed, g) for g in (-55.0,)}, "rig": rig(args.rig)}
    print(json.dumps(report, indent=1))
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
