"""Grow the small Yamabiko's L2 part across runs of L1 (docs/layers-lab.md).

    python scripts/lab_l2_meta.py --rounds 12 --parallel 2 --out runs/lab/l2meta
    python scripts/lab_l2_meta.py --rounds 10 --parallel 4 --group 2 --interval 100 --lr .05 --out runs/lab/l2pair

Inside one run the L2 part makes only ~48 decisions, too few for its policy to grow (``--mode l2p``).  Here its
network is carried from run to run: every round starts ``--parallel`` runs of L1 from fresh random weights (seeds
100, 101, ...) with the current L2 part fixed, records its decisions, and then trains it by REINFORCE on all of
them.  The reward for a decision is how far the whole-loop loss on the probe whistles falls (in log) from that
decision to the end of the run - the near target added up to the run's end, so the part is not drawn to what helps
only over the next 25 steps.  It never sees the score on the held-out whistles (that would be L3's measure).
The grown part is then tried on seeds 0 and 1 with ``scripts/lab_t1.py --mode l2p --l2-init <out>/reg.pt
--l2-fixed``.
"""
from __future__ import annotations

import argparse
import json
import random
import pathlib
import subprocess
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flute_rl.yamabiko.lab_l2 import WeightRegulator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--play-steps", type=int, default=1200)
    ap.add_argument("--interval", type=int, default=25, help="training steps between the L2 part's decisions")
    ap.add_argument("--group", type=int, default=1,
                    help="runs per L1 seed that differ only in the L2 part's choices; >1: the baseline is the "
                         "group's mean return (paired comparison) instead of a running mean")
    ap.add_argument("--lr", type=float, default=.02)
    ap.add_argument("--entropy", type=float, default=.01)
    ap.add_argument("--mode", default="l2p", choices=["l2p", "l2a", "l2f", "l2r"],
                    help="l2a: L2 also sets the actuator's plasticity; l2f: no part targets, L2 only stops or opens "
                         "each part; l2r: no part targets, L2 sets each part's learning rate (x0, .3, 1, 3)")
    ap.add_argument("--wall-gradient", action="store_true", help="lab_t1.py --wall-gradient (the twin's end stops "
                    "pass the gradient on)")
    ap.add_argument("--keep-adam", action="store_true", help="lab_t1.py --keep-adam")
    ap.add_argument("--flip", action="store_true",
                    help="with --group 2: the two runs of a pair share the L2 part's random stream and differ in one "
                         "decision only (drawn at random); only that decision is learnt from")
    ap.add_argument("--init", default="", help="continue from this L2 network (reg.pt of an earlier run)")
    ap.add_argument("--first-round", type=int, default=0, help="round number to start from (the L2 part's seeds)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "l2r":
        reg = WeightRegulator(levels=(0.0,), plastic=True, lr=args.lr, entropy=args.entropy, seed=0,
                              plastic_parts=("ear", "memory", "actuator"), plastic_levels=(0.0, .3, 1.0, 3.0))
    elif args.mode == "l2f":
        reg = WeightRegulator(levels=(0.0,), plastic=True, lr=args.lr, entropy=args.entropy, seed=0,
                              plastic_parts=("ear", "memory", "actuator"), plastic_levels=(0.0, 1.0))
    else:
        reg = WeightRegulator(plastic=True, lr=args.lr, entropy=args.entropy, seed=0,
                              plastic_parts=("ear", "memory", "actuator") if args.mode == "l2a" else None)
    if args.init:
        reg.net.load_state_dict(torch.load(args.init))
    baseline, log, t0, seed = None, [], time.time(), args.first_seed
    for r in range(args.first_round, args.first_round + args.rounds):
        net = out / "reg.pt"
        torch.save(reg.net.state_dict(), net)
        torch.save(reg.net.state_dict(), out / f"reg_r{r:02d}.pt")
        procs, names, flips = [], [], []
        rng = random.Random(1000 + r)
        for i in range(args.parallel):
            if i and i % args.group == 0:
                seed += 1
            name = out / f"run_s{seed}_{i % args.group}"
            if args.flip and i % args.group == 0:
                flips.append(rng.randrange(args.play_steps // args.interval))
            extra = (["--l2-seed", str(1000 * r + i // args.group), "--l2-flip", str(flips[-1]),
                      "--l2-flip-seed", str(77 * r + i)] if args.flip else ["--l2-seed", str(1000 * r + i)])
            names.append(name)
            procs.append(subprocess.Popen(
                [sys.executable, "scripts/lab_t1.py", "--mode", args.mode, "--seed", str(seed), "--l2-init", str(net),
                 "--l2-fixed", *extra, "--interval", str(args.interval),
                 "--play-steps", str(args.play_steps), "--eval-every", str(args.play_steps),
                 *(["--wall-gradient"] if args.wall_gradient else []), *(["--keep-adam"] if args.keep_adam else []),
                 "--out", str(name)], stdout=open(name.with_suffix(".log"), "w"), stderr=subprocess.STDOUT))
        seed += 1
        for p in procs:
            p.wait()
        runs, scores = [], []
        for name in names:
            curve = json.loads(name.with_suffix(".json").read_text())["curve"]
            decisions = [c for c in curve if "decisions" in c][0]["decisions"]
            ret = 0.0
            for d in reversed(decisions):
                ret += d["logdrop"]
                d["ret"] = ret
            runs.append(decisions)
            scores.append([c for c in curve if "score" in c][-1]["score"])
        T = min(len(d) for d in runs)
        runs = [d[:T] for d in runs]
        mean = [sum(run[t]["ret"] for run in runs) / len(runs) for t in range(T)]
        if args.flip:
            for k in range(0, len(runs), args.group):
                t = flips[k // args.group]
                grp = [[run[t]] for run in runs[k:k + args.group]]
                reg.learn_runs(grp, [sum(g[0]["ret"] for g in grp) / len(grp)])
        elif args.group > 1:
            for k in range(0, len(runs), args.group):
                grp = runs[k:k + args.group]
                base = [sum(run[t]["ret"] for run in grp) / len(grp) for t in range(T)]
                reg.learn_runs(grp, base)
        else:
            baseline = mean if baseline is None else [.7 * b + .3 * m for b, m in zip(baseline, mean)]
            reg.learn_runs(runs, baseline)
        half = T // 2

        def avg(key, part):
            vals = [(d[key] if key in ("ear", "memory") else d["plasticity"][key[2:]]) for run in runs for d in part(run)]
            return round(sum(vals) / len(vals), 2)
        shown = ("ear", "memory", "p_ear", "p_memory") + (("p_actuator",) if args.mode == "l2a" else ())
        row = {"round": r, "scores": [round(s, 3) for s in scores], "return": round(mean[0], 3),
               "first": {k: avg(k, lambda run: run[:half]) for k in shown},
               "second": {k: avg(k, lambda run: run[half:]) for k in shown},
               "seconds": round(time.time() - t0)}
        log.append(row)
        print(json.dumps(row), flush=True)
        (out / "meta.json").write_text(json.dumps({"args": vars(args), "rounds": log}, indent=1))
    torch.save(reg.net.state_dict(), out / "reg.pt")


if __name__ == "__main__":
    main()
