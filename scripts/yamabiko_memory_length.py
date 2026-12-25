"""PC: how the song memory fades with the song's length, in the twin (no weights change).

    YAMABIKO_REFERENCE=1 python scripts/yamabiko_memory_length.py --steps step8r6 step9route --seconds 30 \
        --songs 12 --rigs 2 --json runs/memlen/s30.json
    python scripts/yamabiko_memory_length.py --table runs/memlen/s*.json --plot docs/img/memory_length.png

Synthetic whistles of exactly ``--seconds`` (the same songs for every version), scored against the rule's score
of the whistle on the settled note time, after the song's median offset (in key):

  memory        the score the memory recalls by itself (the NumPy listening of yamabiko_step8_sim.py, the limit of
                60 s lifted so that longer songs can be written)
  memory_local  the same values read with the position codes' kernel cut to +-1 s: what the decoder says without
                the cross-talk of the rest of the song (the capacity's share of the loss)
  crosstalk     rms of (full read - local read) over rms of the local read, of the values the decoder reads
  play          the version's graph playing in the twin, hearing its own sound (songs up to 58 s: step8 listens
                60 s at most)
  rule_play     the baseline playing the rule's score on the same rig (no memory: the playing side alone)
  array_play    the baseline playing the memory's recalled score

each also by the third of the song (start, middle, end; the offset removed is the whole song's)."""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

LOCAL_S = 1.0


def scores(c, ref_c, keep, v=None, ref_v=None):
    """In-key hits of ``c`` against ``ref_c`` on ``keep``: whole song and by thirds of the kept span."""
    n = min(len(c), len(ref_c))
    e = np.full(len(ref_c), np.nan); e[:n] = c[:n]
    k = keep & np.isfinite(e)
    out = {"hit": 0.0, "in_key": 0.0, "mae_in_key": float("nan"), "offset": float("nan"), "thirds": [float("nan")] * 3,
           "thirds_mae": [float("nan")] * 3, "covered": float(k.sum() / max(keep.sum(), 1))}
    if not k.any():
        return out
    err = e - ref_c
    med = float(np.median(err[k]))
    at = np.flatnonzero(keep)
    lo, hi = at[0], at[-1] + 1
    edges = np.linspace(lo, hi, 4).astype(int)
    pos = np.arange(len(ref_c))
    thirds, thirds_mae = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = keep & (pos >= a) & (pos < b)                     # a step with no pitch (the play stopped early) is a miss
        ok = m & np.isfinite(e)
        thirds.append(float((np.abs(err[ok] - med) <= 25).sum() / max(m.sum(), 1)))
        thirds_mae.append(float(np.mean(np.abs(err[ok] - med))) if ok.any() else float("nan"))
    out.update(hit=float((np.abs(err[k]) <= 25).sum() / keep.sum()), in_key=float((np.abs(err[k] - med) <= 25).sum() / keep.sum()),
               mae_in_key=float(np.mean(np.abs(err[k] - med))), offset=med, thirds=thirds, thirds_mae=thirds_mae)
    if v is not None:
        m = min(len(v), len(ref_v))
        out["voice"] = float(np.mean(np.asarray(v[:m], bool) == ref_v[:m]))
    return out


def measure(args):
    from flute_rl.yamabiko.ear_synth import phrase
    from flute_rl.yamabiko.profiles import load_profiles
    from flute_rl.yamabiko.residual_numpy import WithValve, runtime_for
    from flute_rl.yamabiko.score_memory import MemoryConfig, teacher
    from flute_rl.yamabiko.sim_numpy import play, rig_arrays, rigs_around
    from flute_rl.yamabiko.step8 import Step8
    from flute_rl.yamabiko.step8_onnx import Step8Graph
    import yamabiko_step8_sim as sim

    profiles = load_profiles()
    sec = float(args.seconds)
    rng = np.random.default_rng([args.seed, int(sec * 10)])
    songs = []
    for k in range(args.songs):
        x, cents, _ = phrase(rng, sec)
        x = x + rng.normal(0, 10 ** (rng.uniform(-75, -60) / 20), len(x)).astype(np.float32)
        songs.append((x, cents))
    base = profiles[args.baseline]
    bank = np.load(args.noise_bank)
    level = tuple(json.loads(pathlib.Path(args.noise_bank).with_suffix(".json").read_text())["rms_open_p10_p90"])
    do_play = args.rigs > 0 and sec <= 58
    rows = []
    for name in args.steps:
        p8 = profiles[name]
        step8 = Step8.from_profile(p8)
        step8.max_listen = 10 ** 9
        if args.freqs == "even":                           # the same count and range, equally spaced (no weights change)
            f = np.asarray(step8.memory_arrays["mem.freqs"])
            top = float(np.ceil(f.max()))
            step8.memory_arrays = {**step8.memory_arrays, "mem.freqs": ((np.arange(len(f)) + .5) * top / len(f)).astype(f.dtype)}
        graph = None
        if do_play:                                        # the graph holds its own frequencies: NumPy plays the changed ones
            graph = step8 if args.player == "numpy" else Step8Graph(str(ROOT / "models" / name / "onnx" / "step8_run.onnx"))
        constants, twin = rig_arrays(p8["twin_runtime_path"] if "twin_runtime_path" in p8 else p8["runtime_path"])
        cfg = MemoryConfig(low=p8.get("low_cents", -10.0), high=p8.get("high_cents", 1200.0))
        for j, (x, cents) in enumerate(songs):
            frames = sim.frames_of(x)
            t = teacher(np.asarray(cents[:len(frames)], np.float64), cfg, sim.WHISTLE)
            if t is None or t[1].sum() < 50:
                continue
            ref_c, ref_v = sim.framed(*t)
            keep = sim.settled(ref_c, ref_v)
            s8 = copy.deepcopy(step8); s8.reset()
            for i, f in enumerate(frames):
                s8.tick(f, button=1 if i == 0 else 0)
            mem = s8.memory
            n, k = mem.n, step8.k
            full = np.array([r[:2] for r in mem.read_many(np.arange(n))])
            V = np.stack(mem._V).astype(np.float64)
            w = int(round(LOCAL_S / mem.step_s))
            g = mem.kernel(np.arange(-w, w + 1))
            local_r = np.stack([np.convolve(V[:, c], g, "same") for c in range(V.shape[1])], 1)
            all_r = mem.reads_from_kernel(mem.kernel(mem.kernel_lags(n)), n).astype(np.float64)
            cross = float(np.sqrt(np.mean((all_r[:, :-1] - local_r[:, :-1]) ** 2) / np.mean(local_r[:, :-1] ** 2)))
            local = np.array([mem._decode(r.astype(np.float32))[:2] for r in local_r])
            row = {"step": name, "seconds": sec, "song": j, "written": int(n), "crosstalk": cross}
            arr = {}
            for label, rec in (("memory", full), ("memory_local", local)):
                rec = np.repeat(rec, k, 0)
                c, v = sim.framed(rec[:, 0], rec[:, 1] >= .5)
                arr[label] = (c, v)
                row[label] = scores(np.where(v, c, np.nan), ref_c, keep, v, ref_v)
                row[label + "_any"] = scores(c, ref_c, keep)       # the pitch recalled, whatever its voice says
            if do_play:
                plays = {"play": [], "rule_play": [], "array_play": []}
                seed = 900 + j
                for r, rig in enumerate(rigs_around(constants, twin, args.rigs, seed=seed)):
                    sound = sim.FluteSound(rig, np.random.default_rng(seed * 100 + r), .5, bank, level)
                    em, end_at, snd = sim.episode(graph, frames, rig, np.random.default_rng(r), 1, sound)[0]
                    plays["play"].append(scores(em, ref_c, keep))
                    for label, (c, v) in (("rule_play", (ref_c, ref_v)), ("array_play", arr["memory"])):
                        runtime = runtime_for(dict(np.load(base["runtime_path"])))
                        if base.get("valve_runtime_path"):
                            runtime = WithValve(runtime, dict(np.load(base["valve_runtime_path"])))
                        rig2 = rigs_around(constants, twin, args.rigs, seed=seed)[r]
                        q = play(runtime, rig2, c, v)
                        plays[label].append(scores(np.asarray(q["emitted"], np.float64), ref_c, keep))
                for label, got in plays.items():
                    row[label] = {key: (np.nanmean([s[key] for s in got], 0).tolist() if isinstance(got[0][key], list)
                                        else float(np.nanmean([s[key] for s in got]))) for key in got[0]}
            rows.append(row)
            print(name, sec, j, "memory %.3f local %.3f crosstalk %.3f" % (row["memory"]["in_key"], row["memory_local"]["in_key"], cross),
                  ("play %.3f rule %.3f array %.3f" % (row["play"]["in_key"], row["rule_play"]["in_key"], row["array_play"]["in_key"]))
                  if do_play else "", flush=True)
    pathlib.Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.json).write_text(json.dumps(rows), encoding="utf-8")


WHAT = ("memory", "memory_local", "play", "rule_play", "array_play")


def table(args):
    rows = [r for path in args.table for r in json.loads(pathlib.Path(path).read_text(encoding="utf-8"))]
    steps = sorted({r["step"] for r in rows})
    lengths = sorted({r["seconds"] for r in rows})
    out = {}
    for s in steps:
        for L in lengths:
            got = [r for r in rows if r["step"] == s and r["seconds"] == L]
            if not got:
                continue
            cell = {"songs": len(got), "crosstalk": float(np.mean([r["crosstalk"] for r in got]))}
            for w in WHAT:
                have = [r[w] for r in got if w in r]
                if not have:
                    continue
                x = np.array([h["in_key"] for h in have])
                cell[w] = {"in_key": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                           "se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0,
                           "min": float(x.min()), "mae": float(np.nanmean([h["mae_in_key"] for h in have])),
                           "thirds": np.nanmean([h["thirds"] for h in have], 0).tolist(),
                           "voice": float(np.mean([h["voice"] for h in have])) if "voice" in have[0] else None}
            out[(s, L)] = cell
    for s in steps:
        print(f"\n{s}")
        print("  s  songs  crosstalk | " + " | ".join(f"{w:>24}" for w in WHAT))
        for L in lengths:
            c = out.get((s, L))
            if c is None:
                continue
            cells = []
            for w in WHAT:
                if w in c:
                    q = c[w]
                    cells.append("%.3f+-%.3f %4.1fc %s" % (q["in_key"], q["se"], q["mae"], "/".join("%.2f" % t for t in q["thirds"])))
                else:
                    cells.append(" " * 24)
            print("%4g %5d %9.3f | " % (L, c["songs"], c["crosstalk"]) + " | ".join(f"{x:>24}" for x in cells))
    if args.summary:
        pathlib.Path(args.summary).write_text(json.dumps([{"step": s, "seconds": L, **c} for (s, L), c in out.items()], indent=1), encoding="utf-8")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colours = {"memory": "#2a78d6", "memory_local": "#8fb8ea", "play": "#d9622b", "rule_play": "#6b7280", "array_play": "#3f9b6c"}
        names = {"memory": "memory's recalled score", "memory_local": "the same, read within +-1 s only",
                 "play": "the version playing in the twin", "rule_play": "baseline playing the rule's score",
                 "array_play": "baseline playing the recalled score"}
        fig, axes = plt.subplots(1, len(steps), figsize=(6.2 * len(steps), 4.2), sharey=True, squeeze=False)
        for ax, s in zip(axes[0], steps):
            for w in WHAT:
                pts = [(L, out[(s, L)][w]) for L in lengths if (s, L) in out and w in out[(s, L)]]
                if not pts:
                    continue
                xs = [p[0] for p in pts]; ys = np.array([p[1]["in_key"] for p in pts]); se = np.array([p[1]["se"] for p in pts])
                ax.plot(xs, ys, "-o", ms=4, lw=2, color=colours[w], label=names[w], ls="--" if w == "memory_local" else "-")
                ax.fill_between(xs, ys - se, ys + se, color=colours[w], alpha=.15, lw=0)
            ax.axvline(60, color="#9ca3af", lw=1, ls=":")
            ax.set_title(s); ax.set_xlabel("song length (s)"); ax.set_ylim(0, 1.02); ax.grid(alpha=.25)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[0][0].set_ylabel("settled note time within 25 cent, in key")
        axes[0][-1].legend(frameon=False, fontsize=8, loc="lower left")
        fig.tight_layout()
        pathlib.Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["step8r6"])
    ap.add_argument("--baseline", default="classic_ear2")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--songs", type=int, default=12)
    ap.add_argument("--rigs", type=int, default=2, help="twin rigs per song for the plays (0: the memory alone)")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--noise-bank", default="runs/step8r/noise_bank.npy")
    ap.add_argument("--freqs", choices=("own", "even"), default="own", help="the memory's position code frequencies")
    ap.add_argument("--player", choices=("graph", "numpy"), default="graph")
    ap.add_argument("--json", default=None)
    ap.add_argument("--table", nargs="+", default=None, help="print the table of these result files instead")
    ap.add_argument("--summary", default=None)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()
    if args.table:
        table(args)
    else:
        measure(args)


if __name__ == "__main__":
    main()
