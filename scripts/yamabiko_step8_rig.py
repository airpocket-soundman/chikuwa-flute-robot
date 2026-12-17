"""PC: step8 versions on the rig, from a recorded whistle to the flute, with practice ("again").

    python scripts/yamabiko_step8_rig.py --steps step8p step8p2 --plays 3

The whistles are the rig's held-out recordings (not trained on): from each, ``--crops`` stretches of
``--seconds`` with the most whistling.  For every version and stretch: one calibration per version (the
flute sounds ~10 s), then the server's step8 listens to the stretch in place of the microphone
(``step8_start(clip_pcm16_b64=...)``), plays what it heard and stops by itself; then ``--plays`` - 1 times
"again" (practice).  Every play's heard pitch is compared with the rule's score of the same stretch
(score_memory.teacher on YIN, moved by the calibration's shift, the player's lead and tail), on the settled note
time: hit within 25 cent, in key (after the median offset), and the stop time against the score's end.
A version without step8's heads (e.g. step7_practice) plays the rule's score of the stretch itself, as an array
(the server's play, with practice): the baseline of a score kept outside the networks.
The flute sounds all through.  Writes runs/real/eval/<stamp>_step8_rig.json.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flute_rl.yamabiko.profiles import load_profiles  # noqa: E402
from flute_rl.yamabiko.remote import Remote  # noqa: E402
from flute_rl.yamabiko.score_memory import MemoryConfig, teacher  # noqa: E402
from flute_rl.yamabiko.step8 import LEAD_STEPS, TAIL_STEPS  # noqa: E402
from flute_rl.yamabiko.whistle import whistle_track  # noqa: E402

UNOQ_ROOT = "/home/arduino/yamabiko"
HOP, FRAME, SR = 160, 320, 16000
WHISTLE = {"max_gap_steps": 2}


def remote_path(profile, key):
    path = pathlib.Path(profile[key]).resolve()                  # models/<step>/... (the graph is in onnx/)
    return f"{UNOQ_ROOT}/{path.relative_to(ROOT).as_posix()}"


def stretches(folders, holdout, crops, seconds):
    """(name, pcm int16, YIN cents per 10 ms frame) of the stretches with the most whistling."""
    out = []
    for stem in holdout:
        path = next(iter(sorted(q for f in folders for q in pathlib.Path(f).glob(f"{stem}*.npz")
                                if "_play" not in q.stem)), None)
        if path is None:
            print(f"no recording {stem}", flush=True); continue
        pcm = np.load(path)["pcm"].astype(np.int16)
        track = np.r_[np.nan, whistle_track(pcm, SR)]            # frame i ends at sample 320 + 160 i
        n = int(seconds * 100)
        voiced = np.isfinite(track).astype(float)
        score = np.convolve(voiced, np.ones(n), "valid")
        taken = []
        for _ in range(crops):
            order = np.argsort(-score)
            start = next((int(s) for s in order if all(abs(int(s) - t) >= n for t in taken)), None)
            if start is None:
                break
            taken.append(start)
            seg = pcm[start * HOP:start * HOP + FRAME + (n - 1) * HOP]
            out.append((f"{stem}#{len(taken)}", seg, track[start:start + n]))
    return out


def settled(c, v, k=1):
    keep = np.zeros(len(c), bool); run = 0
    for i in range(len(c)):
        run = run + 1 if v[i] else 0
        keep[i] = run > 30 // k and abs(c[i] - c[max(0, i - -(-15 // k))]) < 50
    return keep


ADB = os.environ.get("YAMABIKO_ADB")      # the adb binary, when the rig is reached over USB and not the LAN


def fetch(path, into):
    local = into / pathlib.Path(path).name
    if ADB:                               # USB: scp wants ssh, which needs the rig on the network (2026-12-17)
        env = dict(os.environ, MSYS_NO_PATHCONV="1")       # or Git Bash turns /home/... into a Windows path
        subprocess.run([ADB, "pull", "-q", path, str(local)], check=True, env=env,
                       stdout=subprocess.DEVNULL)
    else:
        subprocess.run(["scp", "-q", f"unoq:{path}", str(local)], check=True)
    return local


def measure(npz, ref_c, ref_v, shift, end_should):
    d = np.load(npz)
    h, v = d["0/heard"][0], d["0/valid"][0].astype(bool)
    k = max(1, int(round(len(d["0/pcm"]) / float(d["sr"]) / len(h) / .01)))   # the play's tick in 10 ms steps
    ref_c, ref_v = ref_c[::k], ref_v[::k]                # the score at the play's ticks (a tick-20 step: every 2nd)
    n = min(len(h), len(ref_c))
    keep = settled(ref_c, ref_v, k)[:n] & v[:n]
    if keep.sum() < 10:
        return {"hit": None, "hit_in_key": None, "steps": int(len(h))}
    err = h[:n][keep] - (ref_c[:n][keep] + shift)
    return {"hit": round(float(np.mean(np.abs(err) <= 25)), 3),
            "hit_in_key": round(float(np.mean(np.abs(err - np.median(err)) <= 25)), 3),
            "mae_in_key": round(float(np.abs(err - np.median(err)).mean()), 1),
            "end_s": round((len(h) * k - end_should) / 100, 2), "steps": int(len(h))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["step8p", "step8p2"])
    ap.add_argument("--host", default="192.168.50.160")
    ap.add_argument("--whistles", nargs="+", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--holdout", nargs="*", default=["20261124_111404", "20261124_111830", "20261125_115203"])
    ap.add_argument("--crops", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--plays", type=int, default=3)
    ap.add_argument("--shuffle", type=int, default=None, help="the versions and stretches played in an order drawn "
                    "with this seed (every version calibrated first), not version by version")
    args = ap.parse_args()
    profiles = load_profiles()
    songs = stretches(args.whistles, args.holdout, args.crops, args.seconds)
    print(f"{len(songs)} stretches: {[s[0] for s in songs]}", flush=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    work = ROOT / "runs" / "real" / "eval" / f"{stamp}_step8_rig"; work.mkdir(parents=True, exist_ok=True)
    rig = Remote(args.host, forward=False, timeout=30)
    rows = []
    cal = {}
    for step in args.steps:                          # every version calibrated first, once
        p = profiles[step]
        step8 = bool(p.get("heads_path"))
        keys = ("ear_runtime", "memory_runtime", "runtime", "valve_runtime", "heads", "key_practice", "graph") if step8             else ("ear_runtime", "runtime", "valve_runtime")
        paths = {k: remote_path(p, k + "_path") for k in keys if p.get(k + "_path")}
        if p.get("valve_us"):                        # the valve's open / closed pulse, as the play page sets it (the
            rig.call("valve_positions", open=int(p["valve_us"][0]), closed=int(p["valve_us"][1]), move_ms=20)   # MCU forgets on reset)
        tune = rig.call("tune", timeout=60, runtime=None if p.get("sound_only") else paths["runtime"],   # no twin in a sound-only step
                         fan=p.get("fan", .8), ear="nn",
                        ear_runtime=paths["ear_runtime"])
        shift = float(tune["shift_cents"]) if p.get("shift", True) is not False else 0.0   # see the profile
        cal[step] = (p, step8, paths, shift)
        print(f"{step}: calibrated, home {tune['home_cents']:.0f} cent, shift {shift:+.0f}", flush=True)
    units = [(step, song) for step in args.steps for song in songs]
    if args.shuffle is not None:                     # the versions and stretches in a drawn order: the rig drifts
        order = np.random.default_rng(args.shuffle).permutation(len(units))     # (the motor warms and wears) and a
        units = [units[i] for i in order]            # version played last would carry all of it
    for at, (step, (name, pcm, track)) in enumerate(units):
        p, step8, paths, shift = cal[step]
        cfg = MemoryConfig(low=p.get("low_cents", -10.0), high=p.get("high_cents", 1200.0))
        if p.get("valve_us"):
            rig.call("valve_positions", open=int(p["valve_us"][0]), closed=int(p["valve_us"][1]), move_ms=20)
        if True:
            t = teacher(track.astype(np.float64), cfg, WHISTLE)
            if t is None:
                continue
            ref_c = np.r_[np.full(LEAD_STEPS, t[0][0]), t[0], np.full(TAIL_STEPS, t[0][-1])]
            ref_v = np.r_[np.zeros(LEAD_STEPS, bool), t[1], np.zeros(TAIL_STEPS, bool)]
            end_should = LEAD_STEPS + int(np.flatnonzero(t[1])[-1]) + 1 + TAIL_STEPS
            target = None
            if not step8:                              # the rule's score as an array, on the UNO Q
                local = work / f"target_{name.replace('#', '_')}.npz"
                np.savez(local, cents=ref_c.astype(np.float32), voice=ref_v)
                target = f"{UNOQ_ROOT}/runs/real/eval/{stamp}_{local.name}"
                subprocess.run(["scp", "-q", str(local), f"unoq:{target}"], check=True)
            for play in range(1, args.plays + 1):
                out = f"{UNOQ_ROOT}/runs/real/eval/{stamp}_{step}_{name.replace('#', '_')}_play{play}.npz"
                if step8:
                    extra = {"clip_pcm16_b64": base64.b64encode(pcm.astype("<i2").tobytes()).decode()} if play == 1 else {}
                    rig.call("step8_start", start="listen" if play == 1 else "again", shift_cents=shift, out=out,
                             max_seconds=90, **paths, **extra)
                    while True:
                        st = rig.call("step8_status")
                        if not st["active"]:
                            result = st["result"] or {}
                            break
                        time.sleep(.2)
                else:
                    r = rig.call("play", timeout=120, runtime=paths["runtime"], valve_runtime=paths.get("valve_runtime"),
                                 target=target, ear="nn", ear_runtime=paths["ear_runtime"], fan=p.get("fan", .8),
                                 shift_cents=shift, practice=True, out=out)
                    result = {"played": True, "stopped": r.get("stopped")}
                if not result.get("played"):
                    print(f"  {step} {name} play {play}: nothing played ({result})", flush=True)
                    break
                m = measure(fetch(out, work), ref_c, ref_v, shift, end_should)
                rows.append({"step": step, "song": name, "play": play, "order": at, **m, "stopped": result.get("stopped")})
                print(f"  [{at + 1}/{len(units)}] {step} {name} play {play}: {m}", flush=True)
                (work.parent / f"{stamp}_step8_rig_rows.json").write_text(json.dumps(rows), encoding="utf-8")
                time.sleep(1.0)
    summary = {}
    for step in args.steps:
        for play in range(1, args.plays + 1):
            r = [x for x in rows if x["step"] == step and x["play"] == play and x["hit"] is not None]
            if r:
                summary[f"{step} play {play}"] = {k: round(float(np.mean([x[k] for x in r])), 3)
                                                  for k in ("hit", "hit_in_key", "mae_in_key", "end_s")} | {"songs": len(r)}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    (work.parent / f"{stamp}_step8_rig.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2,
                                                                    ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
