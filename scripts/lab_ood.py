"""Do the decoders of a trained small Yamabiko's memory carry over to phrases of another kind?

A probe (a small read-out on the frozen memory, to the target pitch) is trained on ordinary phrases and measured on
phrases it never saw of other kinds: faster or slower notes, notes off the scale, a narrower or wider span.  If the
memory's code is general, the same decoder recovers the new phrases about as well as a decoder trained on them.
The play's score on each kind is reported too.

    python scripts/lab_ood.py runs/lab/t1_staged_s0 runs/lab/t1_wall_E0_s0
"""
from __future__ import annotations

import dataclasses
import glob
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flute_rl.yamabiko.lab import FLUTE_MID, FLUTE_SCALE, Agent, LabTask, synth_batch, time_keys  # noqa: E402
from scripts.lab_probe import DEVICE, probe, score  # noqa: E402

KINDS = {
    "ordinary": {},
    "fast notes (3-12)": {"notes": (3, 12)},
    "slow notes (40-90)": {"notes": (40, 90)},
    "off the scale": {"free_pitch": True},
    "narrow span (200)": {"span": 200.0},
    "wide span (520)": {"span": 520.0},
}


def main():
    names = [p for a in sys.argv[1:] for p in sorted(glob.glob(a if a.endswith(".pt") else a + ".pt"))]
    base = LabTask()
    target = lambda b: (b[3] - FLUTE_MID) / FLUTE_SCALE
    sets = {}
    for i, (kind, kw) in enumerate(KINDS.items()):
        task = dataclasses.replace(base, **kw)
        g = torch.Generator(DEVICE).manual_seed(900 + i)
        sets[kind] = (task, [synth_batch(task, 64, g, DEVICE) for _ in range(12)])   # 8 to train, 4 to measure
    for name in names:
        agent = Agent().to(DEVICE)
        agent.load_state_dict(torch.load(name))
        agent.eval()
        for q in agent.parameters():
            q.requires_grad_(False)
        keys = time_keys(base.steps, agent.cfg.keys, DEVICE)
        mem = lambda f: agent.reads(agent.hear(f), keys)
        train = sets["ordinary"][1][:8]
        print(f"\n{pathlib.Path(name).stem}: decoder trained on ordinary phrases / on the same kind | play score")
        for kind, (task, bs) in sets.items():
            test = bs[8:]
            same = probe(mem, lambda i: train[i % 8], test, target, FLUTE_SCALE)
            own = probe(mem, lambda i: bs[i % 8], test, target, FLUTE_SCALE)
            s = score(agent, task, test, keys)["score"]
            print(f"  {kind:20s} {same:5.0f} c / {own:5.0f} c | {s:.3f}", flush=True)


if __name__ == "__main__":
    main()
