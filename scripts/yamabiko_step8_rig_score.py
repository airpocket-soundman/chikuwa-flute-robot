"""PC: the plays of scripts/yamabiko_step8_rig.py scored over the whole song, as the simulator scores the twin's.

    YAMABIKO_REFERENCE=1 python scripts/yamabiko_step8_rig_score.py runs/real/eval/<stamp>_step8_rig

The score is the reference ear's of the same stretches (the rig script's own choice of them, so its arguments are
given again: --holdout, --crops, --seconds); the flute is heard twice: by the step's own ear on the rig (the
play's record) and by the reference ear on the play's recording (the same ear for every version).  For each:
``yamabiko_step8_sim.musical`` - within 25 cent over the notes from 80 ms in, sounding in the notes, silent in
the rests, the rests kept by their length.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko.profiles import load_profiles  # noqa: E402
from flute_rl.yamabiko.reference_ear import reference_track  # noqa: E402
from flute_rl.yamabiko.score_memory import MemoryConfig, teacher  # noqa: E402
from flute_rl.yamabiko.step8 import LEAD_STEPS, TAIL_STEPS  # noqa: E402
from yamabiko_step8_rig import WHISTLE, stretches  # noqa: E402
from yamabiko_step8_sim import REST_BINS, musical  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--whistles", nargs="+", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--holdout", nargs="*", default=["20261124_111404", "20261124_111830", "20261125_115203"])
    ap.add_argument("--crops", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--lag", type=int, default=None, help="10 ms steps the recording is behind the score (default: found per play)")
    args = ap.parse_args()
    work = pathlib.Path(args.work)
    profiles = load_profiles()
    songs = {name.replace("#", "_"): track for name, _, track in stretches(args.whistles, args.holdout, args.crops, args.seconds)}
    rows = []
    for path in sorted(work.glob("*_play*.npz")):
        stem = path.stem.split("_", 2)[2]                          # <step>_<song>_play<k>
        step = next(s for s in sorted(profiles, key=len, reverse=True) if stem.startswith(s + "_"))
        song, play = stem[len(step) + 1:].rsplit("_play", 1)
        p = profiles[step]
        t = teacher(songs[song].astype(np.float64), MemoryConfig(low=p.get("low_cents", -10.0), high=p.get("high_cents", 1200.0)), WHISTLE)
        ref_c = np.r_[np.full(LEAD_STEPS, t[0][0]), t[0], np.full(TAIL_STEPS, t[0][-1])]
        ref_v = np.r_[np.zeros(LEAD_STEPS, bool), t[1], np.zeros(TAIL_STEPS, bool)]
        d = np.load(path)
        h, v = d["0/heard"][0].astype(np.float64), d["0/valid"][0].astype(bool)
        k = max(1, int(round(len(d["0/pcm"]) / float(d["sr"]) / len(h) / .01)))
        own = musical(np.repeat(h, k), np.repeat(v, k), ref_c, ref_v)
        track = reference_track(d["0/pcm"], int(d["sr"]), 380.0, 1900.0)      # the flute: 437 .. 880 Hz and above it
        sound = np.isfinite(track)
        lags = range(0, 16) if args.lag is None else [args.lag]    # the sound is behind the command
        best = max(lags, key=lambda g: np.mean(sound[g:g + len(ref_v)][:len(ref_v)] == ref_v[:len(sound[g:g + len(ref_v)])]))
        tr = track[best:]
        ref = musical(np.where(np.isfinite(tr), tr, 0.0), np.isfinite(tr), ref_c, ref_v)
        rows.append({"step": step, "song": song, "play": int(play), "lag": int(best),
                     **{f"own_{q}": own[q] for q in own}, **{f"ref_{q}": ref[q] for q in ref}})
    summary = {}
    for step in sorted({r["step"] for r in rows}):
        r = [x for x in rows if x["step"] == step]
        s = {"plays": len(r), "lag": float(np.mean([x["lag"] for x in r]))}
        for who in ("own", "ref"):
            for q in ("note_hit", "note_hit_in_key", "sound_in_notes", "silence_in_rests"):
                s[f"{who}_{q}"] = round(float(np.nanmean([x[f"{who}_{q}"] for x in r])), 3)
            rests = [y for x in r for y in x[f"{who}_rests"]]
            s[f"{who}_rests_kept"] = {f"{a}-{b if b < 10 ** 6 else ''}": [int(sum(a <= ms < b for ms, _ in rests)),
                                                                        round(float(np.mean([kk for ms, kk in rests if a <= ms < b] or [np.nan])), 2)]
                                      for a, b in REST_BINS}
        summary[step] = s
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    (work.parent / (work.name + "_musical.json")).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
