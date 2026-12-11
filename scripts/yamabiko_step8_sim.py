"""PC or UNO Q: whole step8 episodes in the NumPy simulator, against step7c playing the rule's score.

    python scripts/yamabiko_step8_sim.py --step models/step8 --songs 8 --rigs 8
    python scripts/yamabiko_step8_sim.py --step step8p --baseline step7_practice --plays 3   # practice

One episode: 0.5 s idle (room noise) -> the button -> a whistle (synthetic, or cut from the rig's held-out
recordings with --real) heard through the ear into the memory -> the button -> step8 plays it on a simulated
rig (its fan spin-up and homing, then the actuator and valve networks reading the memory) -> step8 stops by
itself.  The simulator gives the pitch while playing (the ear hears the whistle only), as
scripts/yamabiko_compare_sim.py; with ``--hear sound`` it renders the flute's sound instead and step8's ear hears it
(nothing but sound reaches the networks).

Per episode, against the rule pipeline's score of the same whistle (score_memory.teacher, with the player's
lead and tail):
  hit / hit_in_key   share of settled note time within 25 cent (in key: after the median offset)
  end_s              when step8 stopped minus when the score ends (s; negative = too early)
and the same hits for step7c playing the rule's score itself (the array score, today's step7c), and step7c
playing the score recalled from the memory as one array (score_from_recording, today's step6/7 copy).
With ``--plays N`` the song is played N times on the same rig: the first by the button, then after a short idle
by a double press (practice: step8p keeps its actuator and the record of the play before), and the baseline
plays its scores N times keeping its song memory (as the server's practice); the hits are given per play.
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flute_rl.yamabiko.ear_nn import FRAME, Ear, decode  # noqa: E402
from flute_rl.yamabiko.ear_synth import phrase  # noqa: E402
from flute_rl.yamabiko.profiles import load_profiles  # noqa: E402
from flute_rl.yamabiko.residual_numpy import WithValve, runtime_for  # noqa: E402
from flute_rl.yamabiko.score_memory import MemoryConfig, teacher  # noqa: E402
from flute_rl.yamabiko.sim_numpy import play, rig_arrays, rigs_around  # noqa: E402
from flute_rl.yamabiko.step8 import (HOMING_STEPS, LEAD_STEPS, PLAY, TAIL_STEPS, WARM_STEPS, Step8)  # noqa: E402

HOP = 160
WHISTLE = {"max_gap_steps": 2}


def frames_of(x):
    x = np.round(np.asarray(x, np.float64) * 32767) / 32768.0
    return [x[e - FRAME:e] for e in range(FRAME, len(x) + 1, HOP)]


def settled(c, v):
    keep = np.zeros(len(c), bool); run = 0
    for i in range(len(c)):
        run = run + 1 if v[i] else 0
        keep[i] = run > 30 and abs(c[i] - c[max(0, i - 15)]) < 50
    return keep


REST_BINS = ((0, 60), (60, 120), (120, 250), (250, 10 ** 6))     # ms


def musical(emitted, sounded, ref_c, ref_v, onset=8, slack=6, edge=6):
    """The whole song, not only its settled notes.  ``note_hit``: of the score's sounding steps from ``onset``
    steps (80 ms) into each note, the share where the flute sounds within 25 cent (silent counts as a miss);
    ``note_hit_in_key`` the same after the play's median error; ``sound_in_notes`` and ``silence_in_rests``: the
    share of the notes' time the flute sounds and of the rests' (between two notes) it is silent; ``rests``:
    (length ms, kept) of every rest between two notes - kept when the flute was silent at some step of it,
    +-``slack`` steps; ``rest_sound``: the share of the rests' time the flute sounds in their first ``edge`` steps
    (the note before runs on), in their middle and in their last ``edge`` steps (the next note starts early)."""
    n = min(len(emitted), len(ref_c))
    e = np.full(len(ref_c), np.nan); e[:n] = emitted[:n]
    s = np.zeros(len(ref_c), bool); s[:n] = np.asarray(sounded[:n], bool)
    s &= np.isfinite(e)
    edges = np.diff(np.r_[0, ref_v.astype(int), 0])
    notes = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    late = np.zeros(len(ref_c), bool)
    for a, b in notes:
        late[a + onset:b] = True
    err = e - ref_c
    med = np.median(err[late & s]) if (late & s).any() else 0.0
    rests = [(int(a1 - b0) * 10, bool((~s[max(b0 - slack, 0):a1 + slack]).any())) for (_, b0), (a1, _) in zip(notes[:-1], notes[1:])]
    inner = np.zeros(len(ref_c), bool)
    where = np.zeros(3)                                            # sounding steps in the rests: head, middle, tail
    for (_, b0), (a1, _) in zip(notes[:-1], notes[1:]):
        inner[b0:a1] = True
        h = min(edge, (a1 - b0) // 2)
        where += s[b0:b0 + h].sum(), s[b0 + h:a1 - h].sum(), s[a1 - h:a1].sum()
    return {"note_hit": float(np.mean(s[late] & (np.abs(err[late]) <= 25))) if late.any() else 0.0,
            "note_hit_in_key": float(np.mean(s[late] & (np.abs(err[late] - med) <= 25))) if late.any() else 0.0,
            "sound_in_notes": float(s[ref_v].mean()) if ref_v.any() else 0.0,
            "silence_in_rests": float((~s[inner]).mean()) if inner.any() else float("nan"),
            "rest_sound": (where / max(inner.sum(), 1)).tolist(), "rests": rests}


def framed(c, v):
    return (np.r_[np.full(LEAD_STEPS, c[0]), c, np.full(TAIL_STEPS, c[-1])],
            np.r_[np.zeros(LEAD_STEPS, bool), v, np.zeros(TAIL_STEPS, bool)])


def hits(emitted, ref_c, keep):
    """(within 25 cent, within 25 cent of the key, mean |error| in cent, the same in the key played in)."""
    n = min(len(emitted), len(ref_c))
    e = np.full(len(ref_c), np.nan); e[:n] = emitted[:n]
    k = keep & np.isfinite(e)
    if not k.any():
        return 0.0, 0.0, float("nan"), float("nan")
    err = e[k] - ref_c[k]
    return (float(np.mean(np.abs(err) <= 25)), float(np.mean(np.abs(err - np.median(err)) <= 25)),
            float(np.mean(np.abs(err))), float(np.mean(np.abs(err - np.median(err)))))


def whistles(args, rng):
    """(name, samples float, cents per frame) of the whistles to copy."""
    out = []
    if args.real:
        from flute_rl.yamabiko.whistle import whistle_track
        for path in sorted(p for folder in args.real for p in pathlib.Path(folder).glob("*.npz")):
            if not any(h in path.stem for h in args.real_holdout):
                continue
            d = np.load(path)
            if "pcm" not in d.files or ("kind" in d.files and str(d["kind"]) != "whistle"):
                continue
            pcm = d["pcm"]
            track = np.r_[np.nan, whistle_track(pcm, 16000)]
            for k in range(args.songs):
                sec = rng.uniform(*args.seconds)
                start = int(rng.integers(0, max(1, len(pcm) - int(sec * 16000))))
                seg = pcm[start:start + int(sec * 16000)]
                f0 = start // HOP
                out.append((f"{path.stem}#{k}", seg / 32768.0, track[f0:f0 + len(frames_of(seg))]))
    else:
        for k in range(args.songs):
            x, cents, _ = phrase(rng, float(rng.uniform(*args.seconds)))
            x = x + rng.normal(0, 10 ** (rng.uniform(-75, -60) / 20), len(x)).astype(np.float32)
            out.append((f"synth#{k}", x, cents))
    return out


class FluteSound:
    """What the microphone hears of the simulated flute (``--hear sound``): the pitch the rig emitted, after the
    rig's hearing delay, as a waveform (e2e_audio.RawSelfAudio: harmonics, onset envelope, breath noise, and with
    ``domain`` > 0 echo, hum, filtering, gain and clipping) at the level the rig's microphone gets the flute, over
    the rig's own background (``bank``: fan, motor and room cut from the rig's eval recordings where the valve was
    shut, scripts/yamabiko_noise_bank.py).  Step8's ear hears it, so what the actuator gets back comes from sound
    alone.  Without a bank: broadband noise while the motor runs past the deadband instead."""

    def __init__(self, rig, rng, domain=.5, bank=None, level=None, motor_db=(-40.0, -22.0)):
        from flute_rl.yamabiko.e2e_audio import RawSelfAudio
        self.rig, self.rng = rig, rng
        self.audio = RawSelfAudio(1, rng, domain)
        self.bank, self.at = bank, int(rng.integers(0, len(bank))) if bank is not None else 0
        if level is not None:                       # the flute's rms: drawn between the rig's 10th and 90th percentile
            lo, hi = level
            rms = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            h = self.audio.harm[0]
            self.audio.gain[:] = rms / (.25 * np.sqrt((h ** 2).sum() / 2))
        self.motor = 10 ** (rng.uniform(*motor_db) / 20)

    def frame(self):
        return self.audio.buf[0].copy()

    def push(self, pwm):
        cents, sounding = self.rig.emitted[0]
        self.audio.push(np.array([cents]), np.array([sounding]))
        if self.bank is not None:
            if self.at + HOP > len(self.bank):
                self.at = 0
            self.audio.buf[0, -HOP:] += self.bank[self.at:self.at + HOP]
            self.at += HOP
            return
        band = self.rig.t["deadband"] if self.rig.c["deadband"] > 0 else 0.0
        if abs(pwm) > band:
            noise = self.motor * min(abs(pwm), 1.0) * self.rng.standard_normal(HOP).astype(np.float32)
            self.audio.buf[0, -HOP:] += noise


def episode(step8, frames, rig, room_rng, plays=1, sound=None):
    """Listen to ``frames`` then play on ``rig`` until step8 stops, ``plays`` times (the first by the button, the
    others by a double press after 0.3 s idle): [(emitted pitch per actuator step, end step)] per play.
    ``sound`` (a FluteSound on ``rig``): step8 hears the flute through its ear instead of being given the pitch."""
    s8 = copy.deepcopy(step8)
    s8.reset()
    for _ in range(50):                                        # idle with the room
        s8.tick(room_rng.normal(0, 3e-4, FRAME))
    for i, f in enumerate(frames):
        out = s8.tick(f, button=1 if i == 0 else 0)
    assert out["mode"] == "listen", out
    rig.reset(rig.rng.uniform(0, .8))
    results = []
    for p in range(plays):
        if p:
            for _ in range(30):                                # idle, then the double press
                s8.tick(room_rng.normal(0, 3e-4, FRAME))
        emitted, heard, end_at, s8_last_t = {}, None, None, 0
        sounded = {}
        cur, sub = None, 0                     # networks of a longer step: the 10 ms steps of their step t
        extra = s8.lead * s8.k - LEAD_STEPS    # a longer lead (an actuator that homes itself): scored from the score's
        for k in range(WARM_STEPS + HOMING_STEPS + 60 * 100):
            press = k == 0
            out = s8.tick(None if sound is None else sound.frame(), button=1 if press and p == 0 else 0,
                          double=1 if press and p else 0, heard=heard if sound is None else None)
            if out["mode"] != "play":
                end_at = s8_last_t
                break
            c, sounding, h, valid = rig.step(out["pwm"], out["valve"])
            heard = (h, valid)
            if sound is not None:
                sound.push(out["pwm"])
            if "t" in out:                     # the pitch per 10 ms step, as the score (t * k + the call between)
                cur, sub = out["t"], 0
                emitted[cur * s8.k - extra] = c
                s8_last_t = cur * s8.k - extra
                sounded[cur * s8.k - extra] = sounding
            elif cur is not None and sub + 1 < s8.k:
                sub += 1
                emitted[cur * s8.k + sub - extra] = c
                sounded[cur * s8.k + sub - extra] = sounding
            elif k >= WARM_STEPS + HOMING_STEPS:
                s8_last_t = k
        emitted = {t: c for t, c in emitted.items() if t >= 0}
        t_max = max(emitted) + 1 if emitted else 0
        em = np.full(t_max, np.nan)
        snd = np.zeros(t_max, bool)
        for t, c in emitted.items():
            em[t] = c
            snd[t] = bool(sounded.get(t, False))
        results.append((em, end_at, snd))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default="step8")
    ap.add_argument("--baseline", default="step7c")
    ap.add_argument("--songs", type=int, default=8)
    ap.add_argument("--rigs", type=int, default=8)
    ap.add_argument("--real", nargs="*", default=None, help="folders of rig recordings: cut whistles from the held-out takes")
    ap.add_argument("--real-holdout", nargs="*", default=["20261124_111404", "20261124_111830"])
    ap.add_argument("--seconds", type=float, nargs=2, default=(4.0, 12.0), help="shortest and longest song (s)")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--json", default=None)
    ap.add_argument("--plays", type=int, default=1, help="times the song is played (practice from the second)")
    ap.add_argument("--hear", choices=("pitch", "sound"), default="pitch",
                    help="while playing: the simulator gives the pitch heard (pitch), or the flute's sound goes "
                         "through step8's own ear (sound)")
    ap.add_argument("--twin", default=None, help="the rigs' twin (a twin runtime .npz, e.g. runs/real/twin_y1f80_04_runtime.npz); "
                                                 "default: the profile's twin_runtime, else the one stored with its actuator")
    ap.add_argument("--noise-bank", default="runs/step8r/noise_bank.npy",
                    help="--hear sound: the rig's background (and the flute's level in its .json); empty for none")
    ap.add_argument("--graph", default=None,
                    help="play with this step8 ONNX graph (scripts/export_step8_run_onnx.py; step8_onnx.Step8Graph), the "
                         "integrated network as the rig runs it, instead of the NumPy step8 of --step")
    ap.add_argument("--no-top-cut", action="store_true",
                    help="hand the actuator every pitch the ear hears, not only those below the score's top + 250 cent")
    ap.add_argument("--domain", type=float, default=.5, help="--hear sound: strength of the microphone's nuisances")
    args = ap.parse_args()
    profiles = load_profiles()
    p8, base = profiles[args.step], profiles[args.baseline]
    step8 = Step8.from_profile(p8)
    if args.no_top_cut:
        step8.max_cents_above = float("inf")
    player = step8
    if args.graph:
        from flute_rl.yamabiko.step8_onnx import Step8Graph
        player = Step8Graph(args.graph)
    constants, twin = rig_arrays(args.twin or (p8["twin_runtime_path"] if "twin_runtime_path" in p8 else p8["runtime_path"]))
    rng = np.random.default_rng(args.seed)
    cfg = MemoryConfig(low=p8.get("low_cents", -10.0), high=p8.get("high_cents", 1200.0))
    bank = level = None
    if args.hear == "sound" and args.noise_bank:
        bank = np.load(args.noise_bank)
        info = json.loads(pathlib.Path(args.noise_bank).with_suffix(".json").read_text())
        level = tuple(info["rms_open_p10_p90"])
    rows = []
    for name, x, cents in whistles(args, rng):
        frames = frames_of(x)
        t = teacher(np.asarray(cents[:len(frames)], np.float64), cfg, WHISTLE)
        if t is None or t[1].sum() < 50:
            continue
        ref_c, ref_v = framed(*t)
        keep = settled(ref_c, ref_v)
        should_end = LEAD_STEPS + int(np.flatnonzero(t[1])[-1]) + 1 + TAIL_STEPS
        # the memory recalled as one array (step6/7's copy) from the same listening
        listened = copy.deepcopy(step8); listened.reset()
        ear_p, ear_run = [], listened.ear._run                    # what the ear said at each of its steps

        def spy(x):
            out = ear_run(x)
            ear_p.append(float(np.ravel(decode(*out[0], listened.ear.low_cents)[1])[0]))
            return out
        listened.ear._run = spy
        for i, f in enumerate(frames):
            listened.tick(f, button=1 if i == 0 else 0)
        mem = listened.memory
        rec = np.repeat(np.array([mem.recall(i) for i in range(mem.n)]), step8.k, 0)   # in 10 ms steps
        arr_c, arr_v = framed(rec[:, 0], rec[:, 1] >= .5)
        ear_v = np.repeat(np.array(ear_p) >= .5, step8.k)[:len(t[1])]
        ear_v = framed(t[0], np.r_[ear_v, np.zeros(len(t[1]) - len(ear_v), bool)])[1]
        ear_m = musical(ref_c, ear_v, ref_c, ref_v)               # the ear's voicing alone: which rests it hears
        seed = 900 + len(rows)
        for r, rig in enumerate(rigs_around(constants, twin, args.rigs, seed=seed)):
            sound = FluteSound(rig, np.random.default_rng(seed * 100 + r), args.domain, bank, level)                 if args.hear == "sound" else None
            runs = episode(player, frames, rig, np.random.default_rng(r), args.plays, sound)
            outs = {}
            for label, (c, v) in (("rule", (ref_c, ref_v)), ("memory_array", (arr_c, arr_v))):
                runtime = runtime_for(dict(np.load(base["runtime_path"])))
                if base.get("valve_runtime_path"):                 # classic / classic_ear*: its own valve
                    runtime = WithValve(runtime, dict(np.load(base["valve_runtime_path"])))
                rig2 = rigs_around(constants, twin, args.rigs, seed=seed)[r]
                played = [play(runtime, rig2, c, v, keep_song_memory=k > 0) for k in range(args.plays)]
                outs[label] = [hits(q["emitted"], ref_c, keep) for q in played]
                if label == "rule":
                    rule_m = [musical(np.asarray(q["emitted"], np.float64), q["sounding"], ref_c, ref_v) for q in played]
            arr_m = musical(arr_c, arr_v, ref_c, ref_v)           # the recalled score itself: which rests it holds
            for k, (em, end_at, snd) in enumerate(runs):
                h8 = hits(em, ref_c, keep)
                m8 = musical(em, snd, ref_c, ref_v)
                rows.append({"song": name, "rig": r, "play": k + 1, "step8_hit": h8[0], "step8_in_key": h8[1],
                             "step8_mae": h8[2], "step8_mae_in_key": h8[3],
                             "rule_hit": outs["rule"][k][0], "rule_in_key": outs["rule"][k][1],
                             "rule_mae": outs["rule"][k][2], "rule_mae_in_key": outs["rule"][k][3],
                             "array_hit": outs["memory_array"][k][0], "array_in_key": outs["memory_array"][k][1],
                             "end_s": None if end_at is None else (end_at - should_end) / 100,
                             **{f"step8_{q}": m8[q] for q in m8}, **{f"rule_{q}": rule_m[k][q] for q in rule_m[k]},
                             **{f"array_{q}": arr_m[q] for q in arr_m}, **{f"ear_{q}": ear_m[q] for q in ear_m}})
        last = rows[-1]
        print(f"{name}: step8 {last['step8_hit']:.2f}/{last['step8_in_key']:.2f}  rule {last['rule_hit']:.2f}/"
              f"{last['rule_in_key']:.2f}  array {last['array_hit']:.2f}/{last['array_in_key']:.2f}  end {last['end_s']}",
              flush=True)
    keys = ["step8_hit", "step8_in_key", "step8_mae", "step8_mae_in_key", "array_hit", "array_in_key",
            "rule_hit", "rule_in_key", "rule_mae", "rule_mae_in_key"]
    ends = np.array([r["end_s"] for r in rows if r["end_s"] is not None])
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    if args.plays > 1:
        summary["per_play"] = {str(n): {k: float(np.mean([r[k] for r in rows if r["play"] == n])) for k in keys}
                               for n in range(1, args.plays + 1)}
    for who in ("step8", "rule", "array", "ear"):
        for q in ("note_hit", "note_hit_in_key", "sound_in_notes", "silence_in_rests"):
            summary[f"{who}_{q}"] = float(np.nanmean([r[f"{who}_{q}"] for r in rows]))
        summary[f"{who}_rest_sound"] = np.mean([r[f"{who}_rest_sound"] for r in rows], 0).tolist()
        rests = [x for r in rows for x in r[f"{who}_rests"]]
        summary[f"{who}_rests_kept"] = {f"{a}-{b if b < 10 ** 6 else ''}": [int(sum(a <= ms < b for ms, _ in rests)),
                                                                          float(np.mean([k for ms, k in rests if a <= ms < b] or [np.nan]))]
                                        for a, b in REST_BINS}
    summary.update(episodes=len(rows), ended=len(ends), end_mean_s=float(ends.mean()) if len(ends) else None,
                   end_abs_mean_s=float(np.abs(ends).mean()) if len(ends) else None)
    print(json.dumps(summary, indent=2))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
