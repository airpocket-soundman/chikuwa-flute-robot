"""What does each part of a trained small Yamabiko carry?  Two checks on saved agents (lab_t1.py --out ...pt):

* probe: with the agent frozen, train a fresh small read-out on the ear's code (to the whistle's pitch) and on the
  memory's reads (to the target pitch at t), and report its error in cent on held-out phrases.  E2E never trains
  ear_head / recall_head, so their own error says nothing; a probe asks whether the information is there at all.
* swap: play with one part's output taken from another phrase of the batch (same distribution, wrong content)
  and report how far the score falls: whether the actuator actually uses that part.

    python scripts/lab_probe.py runs/lab/t1_staged_s0 runs/lab/t1_wall_E0_s* --random 0
"""
from __future__ import annotations

import argparse
import glob
import pathlib
import sys

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flute_rl.yamabiko.lab import (FLUTE_MID, FLUTE_SCALE, WHISTLE_MID, WHISTLE_SCALE, Agent, LabTask,  # noqa: E402
                                   episode, synth_batch, time_keys)

DEVICE = "cuda"


def probe(features, batches, test, target_of, scale, steps=400):
    """Train a small MLP from features(frames) to target_of(batch) on the voiced frames; error in cent on test."""
    with torch.no_grad():
        dim = features(batches(0)[0]).shape[-1]
    head = nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Linear(64, 1)).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), 3e-3)
    for i in range(steps):
        b = batches(i)
        with torch.no_grad():
            x = features(b[0])
        y, v = target_of(b), b[2]
        loss = F.smooth_l1_loss(head(x)[..., 0][v], y[v], beta=.02)
        opt.zero_grad(); loss.backward(); opt.step()
    err, n = 0.0, 0
    with torch.no_grad():
        for b in test:
            v = b[2]
            err += float(((head(features(b[0]))[..., 0] - target_of(b)).abs() * scale)[v].sum()); n += int(v.sum())
    return err / max(n, 1)


def score(agent, task, bank, keys, swap=None):
    """The mean score on the evaluation set; ``swap``: "ear" or "memory", that part's output from another phrase."""
    hear, reads = agent.hear, agent.reads
    perm = lambda x: x.roll(1, 0)                                     # every phrase gets its neighbour's
    if swap == "ear":
        agent.hear = lambda frames: perm(hear(frames))
    if swap == "memory":
        agent.reads = lambda code, k: perm(reads(code, k))
    total = {}
    with torch.no_grad():
        for i, b in enumerate(bank):
            out = episode(agent, task, b, torch.Generator(DEVICE).manual_seed(10_000 + i), keys=keys, device=DEVICE)
            for k in ("score", "score100", "cents"):
                total[k] = total.get(k, 0.0) + float(out[k]) / len(bank)
    agent.hear, agent.reads = hear, reads
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--random", type=int, nargs="*", default=[], help="also an untrained agent with these seeds")
    args = ap.parse_args()
    task = LabTask()
    bank_g = torch.Generator(DEVICE).manual_seed(777)
    bank = [synth_batch(task, 64, bank_g, DEVICE) for _ in range(4)]
    train_g = torch.Generator(DEVICE).manual_seed(31337)
    pool = [synth_batch(task, 64, train_g, DEVICE) for _ in range(16)]
    batches = lambda i: pool[i % len(pool)]
    whistle = lambda b: (b[1] - WHISTLE_MID) / WHISTLE_SCALE
    target = lambda b: (b[3] - FLUTE_MID) / FLUTE_SCALE
    agents = [(pathlib.Path(p).stem, p) for a in args.runs for p in sorted(glob.glob(a if a.endswith(".pt") else a + ".pt"))]
    agents += [(f"random_s{s}", s) for s in args.random]
    print(f"{'run':24s} {'ear->whistle':>12s} {'mem->target':>12s} | {'score':>6s} {'ear swap':>8s} {'mem swap':>8s}")
    for name, src in agents:
        if isinstance(src, int):
            torch.manual_seed(src)
            agent = Agent().to(DEVICE)
        else:
            agent = Agent().to(DEVICE)
            agent.load_state_dict(torch.load(src))
        agent.eval()
        for q in agent.parameters():
            q.requires_grad_(False)
        keys = time_keys(task.steps, agent.cfg.keys, DEVICE)
        ear = probe(agent.hear, batches, bank, whistle, WHISTLE_SCALE)
        mem = probe(lambda f: agent.reads(agent.hear(f), keys), batches, bank, target, FLUTE_SCALE)
        s0, se, sm = (score(agent, task, bank, keys, sw)["score"] for sw in (None, "ear", "memory"))
        print(f"{name:24s} {ear:10.0f} c {mem:10.0f} c | {s0:6.3f} {se:8.3f} {sm:8.3f}", flush=True)


if __name__ == "__main__":
    main()
