"""Where does a trained small Yamabiko miss?  Plays the fixed evaluation set and sorts every voiced target frame
by how long ago the target last changed (a new note, or the first note after a rest), then reports per bin the
share within 25 / 100 cent and how the frames that are more than 100 cent off fail (valve shut, overblown, or
sounding at the wrong pitch).

    python scripts/lab_where.py runs/lab/t1_10k_E0_s0 runs/lab/t1_wall_E0_s0
"""
from __future__ import annotations

import argparse
import glob
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flute_rl.yamabiko.lab import Agent, LabTask, episode, synth_batch, time_keys  # noqa: E402
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute  # noqa: E402
from flute_rl.yamabiko.lab import plant_config  # noqa: E402

DEVICE = "cuda"
BINS = ((0, 3), (3, 6), (6, 10), (10, 20), (20, 40), (40, 10_000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    task = LabTask()
    bank_g = torch.Generator(DEVICE).manual_seed(777)
    bank = [synth_batch(task, 64, bank_g, DEVICE) for _ in range(4)]
    for path in [p for a in args.runs for p in sorted(glob.glob(a if a.endswith(".pt") else a + ".pt"))]:
        agent = Agent().to(DEVICE)
        agent.load_state_dict(torch.load(path))
        agent.eval()
        keys = time_keys(task.steps, agent.cfg.keys, DEVICE)
        plant = DifferentiableMotorFlute(plant_config())
        rec = []
        flute = plant.flute

        def spy(state, p, params):
            c, s = flute(state, p, params)
            rec.append((c, p))
            return c, s
        plant.flute = spy
        stats = {b: torch.zeros(6) for b in BINS}       # frames, <=25, <=100, >100: shut, overblown, wrong pitch
        with torch.no_grad():
            for i, b in enumerate(bank):
                rec.clear()
                episode(agent, task, b, torch.Generator(DEVICE).manual_seed(10_000 + i), plant=plant, keys=keys,
                        device=DEVICE)
                played = torch.stack([r[0] for r in rec], 1)
                probs = torch.stack([r[1] for r in rec], 1)
                _, _, voiced, target = b
                B, T = target.shape
                # frames since the target last changed (a voiced frame whose target differs from the frame before,
                # or that follows a rest)
                since = torch.zeros(B, T, device=DEVICE)
                for t in range(1, T):
                    change = voiced[:, t] & (~voiced[:, t - 1] | ((target[:, t] - target[:, t - 1]).abs() > 1))
                    since[:, t] = torch.where(change, torch.zeros_like(since[:, t]), since[:, t - 1] + 1)
                err = (played - torch.where(voiced, target, played)).abs()
                shut = probs < .5
                over = played > plant.config.overblow_cents
                ok = ~shut & ~over
                for lo, hi in BINS:
                    m = voiced & (since >= lo) & (since < hi)
                    far = m & ~(ok & (err <= 100))
                    stats[(lo, hi)] += torch.tensor([
                        m.sum(), (m & ok & (err <= 25)).sum(), (m & ok & (err <= 100)).sum(),
                        (far & shut).sum(), (far & ~shut & over).sum(), (far & ok).sum()]).float().cpu()
        total = sum(s[0] for s in stats.values())
        print(f"\n{pathlib.Path(path).stem}")
        print(f"  {'frames since change':>20s} {'share':>6s} {'25c':>6s} {'100c':>6s} | {'>100c: shut':>11s} {'overblown':>9s} {'wrong':>6s}")
        for (lo, hi), s in stats.items():
            n = s[0].clamp_min(1)
            far = (s[3] + s[4] + s[5]).clamp_min(1)
            print(f"  {f'{lo}-{hi - 1 if hi < 10_000 else chr(8734)}':>20s} {s[0] / total:6.2f} {s[1] / n:6.3f} {s[2] / n:6.3f} | "
                  f"{s[3] / far:11.2f} {s[4] / far:9.2f} {s[5] / far:6.2f}")


if __name__ == "__main__":
    main()
