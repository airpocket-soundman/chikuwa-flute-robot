"""PC: step9's swap test and correct-value insertion (research A: has the protocol between parts changed, has a
part taken over another's work).

    python scripts/yamabiko_step9_swap.py --a step8r4 --b step9a --out runs/step9/swap/r4_vs_s9a
    python scripts/yamabiko_step9_swap.py --a step8r4 --b step8r3 --quick --out runs/step9/swap/r4_vs_r3_quick

Both versions are played as yamabiko_step8_sim.py plays them (the NumPy Step8, no ONNX graph, hearing the flute's
sound through the ear on rigs around the twin, the held-out rig whistles; the short setting by default: 12 pieces
per take, 2 plays, seed 41), on the same songs and rigs, in these versions:

* swap: every mix of the memory (with its key and hold networks: one memory runtime), the actuator and the
  valve from A or B (the ear, the conductor and the end network from A).  If B's parts agree on a protocol of
  their own, B's memory with A's actuator (and the reverse) plays worse than either whole version.
* key inserted: the rule's key (``teacher_shift`` of the whistle's own pitch track) in place of the key network's.
  If B's actuator absorbed its key network's error, the correct key hurts B (or helps it less than A).
* score inserted: the rule's score itself (``teacher``: pitch, rests held, voice) in place of what the memory
  recalls, so only the actuator and the valve are measured.

The swapped versions are profiles in memory (A's profile with B's runtime paths), not model folders: nothing is
written under models/.  Hearing: a mixed version hears with the soft voicing probability (``soft_hearing``) when
its actuator was trained so, and its valve reads the memory's voice probability (``soft_valve``) when its valve was.
Writes <out>.json and <out>.md.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko import score_memory, step8 as step8_mod  # noqa: E402
from flute_rl.yamabiko.profiles import load_profiles  # noqa: E402
from flute_rl.yamabiko.score_memory import MemoryConfig, teacher, teacher_shift  # noqa: E402
from flute_rl.yamabiko.sim_numpy import rig_arrays, rigs_around  # noqa: E402
from flute_rl.yamabiko.step8 import LEAD_STEPS, Step8  # noqa: E402

HOLDOUT = ["20261124_111404", "20261124_111830", "20261125_115203", "20261126_103658", "20261126_105453"]
REAL = ["runs/real/whistle_data", "runs/real/whistle"]
PARTS = ("memory", "actuator", "valve")
KEYS = {"memory": "memory_runtime_path", "actuator": "runtime_path", "valve": "valve_runtime_path"}

# the correct values a play is given (set per song in the worker; None: the networks' own)
ORACLE = {"shift": None, "score": None, "k": 1}


def _shift_from_raw(self, raw, voice, _orig=score_memory.MemoryRuntime.shift_from_raw):
    if ORACLE["shift"] is None:
        return _orig(self, raw, voice)
    self._song_shift = (self.n, ORACLE["shift"])
    return ORACLE["shift"]


def _one(self, t, _orig=step8_mod.Recalled._one):
    if ORACLE["score"] is None:
        return _orig(self, t)
    c, v = ORACLE["score"]                       # the rule's score per 10 ms frame; instant i is frame i * k
    u = int(t) - self.lead
    i = min(max(u, 0), self.n - 1)
    j = min(i * ORACLE["k"], len(c) - 1)
    if self.field == "cents":
        return float(c[j])
    if self.field == "voice_p":
        return float(v[j]) if 0 <= u < self.n else 0.0
    return bool(0 <= u < self.n and v[j])


score_memory.MemoryRuntime.shift_from_raw = _shift_from_raw
step8_mod.Recalled._one = _one


def mixed(profiles, a, b, spec):
    """A's profile with the parts ``spec`` names (part -> "A"/"B") taken from B."""
    pa, pb = profiles[a], profiles[b]
    p = dict(pa)
    src = {"A": pa, "B": pb}
    for part in PARTS:
        p[KEYS[part]] = src[spec[part]][KEYS[part]]
    p["soft_hearing"] = bool(src[spec["actuator"]].get("soft_hearing"))
    p["soft_valve"] = bool(src[spec["valve"]].get("soft_valve"))
    p["soft_voice"] = bool(src[spec["actuator"]].get("soft_voice"))
    return p


def songs(args):
    """The held-out rig whistles as yamabiko_step8_sim.py cuts them (same seed: the same pieces)."""
    import yamabiko_step8_sim as sim
    ns = argparse.Namespace(real=REAL, real_holdout=HOLDOUT, songs=args.songs, seconds=tuple(args.seconds))
    return sim.whistles(ns, np.random.default_rng(args.seed))


def run(job):
    """One version (profile) under one insertion over every song: rows of hits."""
    import yamabiko_step8_sim as sim
    name, profile, insert, args = job
    step8 = Step8.from_profile(profile)
    constants, twin = rig_arrays(profile.get("twin_runtime_path") or profile["runtime_path"])
    cfg = MemoryConfig(low=profile.get("low_cents", -10.0), high=profile.get("high_cents", 1200.0))
    bank = np.load(args.noise_bank)
    info = json.loads(pathlib.Path(args.noise_bank).with_suffix(".json").read_text())
    level = tuple(info["rms_open_p10_p90"])
    ORACLE["k"] = step8.k
    rows, n = [], 0
    for song, x, cents in songs(args):
        frames = sim.frames_of(x)
        track = np.asarray(cents[:len(frames)], np.float64)
        t = teacher(track, cfg, sim.WHISTLE)
        if t is None or t[1].sum() < 50:
            continue
        ref_c, ref_v = sim.framed(*t)
        keep = sim.settled(ref_c, ref_v)
        ORACLE["shift"] = teacher_shift(track, cfg, sim.WHISTLE) if insert in ("key", "score") else None
        ORACLE["score"] = (t[0], t[1] > .5) if insert == "score" else None
        seed = 900 + n * args.plays                    # as yamabiko_step8_sim.py: one rig per song
        n += 1
        rig = rigs_around(constants, twin, 1, seed=seed)[0]
        sound = sim.FluteSound(rig, np.random.default_rng(seed * 100), args.domain, bank, level)
        for k, (em, _) in enumerate(sim.episode(step8, frames, rig, np.random.default_rng(0), args.plays, sound)):
            h = sim.hits(em, ref_c, keep)
            rows.append({"song": song, "play": k + 1, "hit": h[0], "in_key": h[1], "mae": h[2]})
    ORACLE["shift"] = ORACLE["score"] = None
    return name, insert, rows


def summary(rows):
    return {"hit": float(np.mean([r["hit"] for r in rows])), "in_key": float(np.mean([r["in_key"] for r in rows])),
            "mae": float(np.nanmean([r["mae"] for r in rows])), "plays": len(rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="step8r4")
    ap.add_argument("--b", required=True)
    ap.add_argument("--songs", type=int, default=12, help="pieces per held-out take")
    ap.add_argument("--plays", type=int, default=2)
    ap.add_argument("--seconds", type=float, nargs=2, default=(4.0, 12.0))
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--quick", action="store_true", help="3 pieces per take, 1 play")
    ap.add_argument("--no-swap", action="store_true")
    ap.add_argument("--no-insert", action="store_true")
    ap.add_argument("--domain", type=float, default=.5)
    ap.add_argument("--noise-bank", default="runs/step8r/noise_bank.npy")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.quick:
        args.songs, args.plays = 3, 1
    profiles = load_profiles()
    jobs = []
    if not args.no_swap:
        for combo in itertools.product("AB", repeat=3):
            spec = dict(zip(PARTS, combo))
            name = "mem" + spec["memory"] + "_act" + spec["actuator"] + "_valve" + spec["valve"]
            jobs.append((name, mixed(profiles, args.a, args.b, spec), "none", args))
    if not args.no_insert:
        for v, p in (("A", profiles[args.a]), ("B", profiles[args.b])):
            for insert in ("none", "key", "score"):
                if insert == "none" and not args.no_swap:
                    continue                        # the whole versions are in the swap grid
                jobs.append((f"mem{v}_act{v}_valve{v}", p, insert, args))
    started = time.time()
    results = {}
    with ProcessPoolExecutor(min(args.workers, len(jobs))) as pool:
        for name, insert, rows in pool.map(run, jobs):
            results.setdefault(name, {})[insert] = {"summary": summary(rows), "rows": rows}
            print(f"{name} {insert}: {summary(rows)}  {time.time() - started:.0f}s", flush=True)
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(args).items()}
    out.with_suffix(".json").write_text(json.dumps({"config": cfg, "results": results}, indent=1), encoding="utf-8")
    lines = [f"# swap / insertion: A = {args.a}, B = {args.b}", "",
             f"held-out rig whistles, {args.songs} pieces per take, {args.plays} plays, seed {args.seed}; "
             "within 25 cent of the rule's score on settled notes (in key: after the song's median error)", "",
             "| memory | actuator | valve | inserted | hit | in key | mae (cent) |", "|---|---|---|---|---|---|---|"]
    for name in sorted(results):
        m, a, v = (x[-1] for x in name.split("_"))
        for insert in ("none", "key", "score"):
            if insert in results[name]:
                s = results[name][insert]["summary"]
                lines.append(f"| {m} | {a} | {v} | {insert} | {s['hit']:.3f} | {s['in_key']:.3f} | {s['mae']:.1f} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
