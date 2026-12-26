"""PC: the models' scores read against what the body allows, and song by song.

    python scripts/yamabiko_step9_compare.py --dir runs/step9r6/eval --base step8r6 --bound bound_model \
        --models step8r6 s10longe_e s11hc_r10d --pairs s11h_r10d:s11hc_r10d

Reads yamabiko_step9_bound.py's files (every held-out song's own numbers; the same songs on the same rigs in every
file).  Prints, for synthetic / real songs:

- each model's share within 25 and within 10 cent (the song's own key taken out, and as played) and how much of
  the way from ``--base`` to ``--bound`` it has gone: (model - base) / (bound - base);
- ``--pairs a:b``: the mean of the songs' own differences a - b with its standard error (the songs' spread, 0.03
  to 0.05 a mean, cancels in the pair), and how many songs are better / worse;
- the same numbers on the faster half of the songs (note changes a second) and on the rigs furthest from the twin.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

SETS = ("synthetic", "real")
MEASURES = ("in_key", "hit", "in_key10", "hit10")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--bound", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = pathlib.Path(args.dir)
    load = lambda n: json.loads((d / f"{n}.json").read_text(encoding="utf-8"))["songs"]     # noqa: E731
    base, bound = load(args.base), load(args.bound)

    def col(rows, s, q, pick=None):
        v = np.array([r[q] for r in rows[s]])
        return v if pick is None else v[pick[s]]

    def halves(q):
        """The songs above the median of ``q`` (the bound file's: the same songs and rigs in every file)."""
        return {s: col(bound, s, q) > np.median(col(bound, s, q)) for s in SETS}

    picks = {"all": None, "faster half": halves("notes_s"), "odder rigs": halves("rig")}
    report = {"models": {}, "pairs": {}, "bound": {}, "splits": {s: {k: float(np.median(col(bound, s, k))) for k in ("notes_s", "rig")}
                                                               for s in SETS}}
    for name, pick in picks.items():
        if pick is not None and not all(pick[s].any() for s in SETS):
            continue                                    # nothing to split by (the same value for every song)
        print(f"\n== {name} ==  (synthetic / real)")
        top = {q: [col(bound, s, q, pick).mean() for s in SETS] for q in MEASURES}
        low = {q: [col(base, s, q, pick).mean() for s in SETS] for q in MEASURES}
        report["bound"][name] = top
        print(f"{'':16s}" + "".join(f"{q:>16s}" for q in MEASURES) + "    attained: " + " ".join(MEASURES))
        print(f"{'bound':16s}" + "".join(f"   {top[q][0]:.3f} / {top[q][1]:.3f}" for q in MEASURES))
        for m in args.models:
            rows = load(m)
            mean = {q: [col(rows, s, q, pick).mean() for s in SETS] for q in MEASURES}
            got = {q: [(mean[q][i] - low[q][i]) / (top[q][i] - low[q][i]) for i in (0, 1)] for q in MEASURES}
            report["models"].setdefault(m, {})[name] = {"mean": mean, "attained": got}
            print(f"{m:16s}" + "".join(f"   {mean[q][0]:.3f} / {mean[q][1]:.3f}" for q in MEASURES)
                  + "    " + "  ".join(f"{got[q][0] * 100:3.0f}% / {got[q][1] * 100:3.0f}%" for q in MEASURES))
        for pair in args.pairs:
            a, b = pair.split(":")
            ra, rb = load(a), load(b)
            line, kept = f"{pair:28s}", {}
            for q in MEASURES:
                cell = []
                for s in SETS:
                    diff = col(ra, s, q, pick) - col(rb, s, q, pick)
                    se = diff.std(ddof=1) / np.sqrt(len(diff))
                    cell.append((float(diff.mean()), float(se), int((diff > 0).sum()), int((diff < 0).sum()), len(diff)))
                kept[q] = cell
                line += f"  {q} " + " / ".join(f"{c[0]:+.3f}±{c[1]:.3f} ({c[2]}:{c[3]})" for c in cell)
            report["pairs"].setdefault(pair, {})[name] = kept
            print(line)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
