"""Score saved agents of the small Yamabiko (lab_t1.py --out ...pt) on the fixed evaluation set, with every
measure: the share within 25 / 50 / 100 cent and the mean and root-mean-square error.

    python scripts/lab_eval.py runs/lab/t1_staged_s0 runs/lab/t1_e2e_E1_s*
"""
from __future__ import annotations

import glob
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flute_rl.yamabiko.lab import Agent, LabTask, episode, synth_batch, time_keys  # noqa: E402


def main():
    device = "cuda"
    task = LabTask()
    bank_g = torch.Generator(device).manual_seed(777)       # the same set as lab_t1.py's evaluation
    bank = [synth_batch(task, 64, bank_g, device) for _ in range(4)]
    names = [p for a in sys.argv[1:] for p in sorted(glob.glob(a if a.endswith(".pt") else a + ".pt"))]
    print(f"{'run':28s} {'25c':>6s} {'50c':>6s} {'100c':>6s} {'mean':>6s} {'rms':>6s}")
    for name in names:
        agent = Agent().to(device)
        agent.load_state_dict(torch.load(name))
        agent.eval()
        keys = time_keys(task.steps, agent.cfg.keys, device)
        sums = {}
        with torch.no_grad():
            for i, b in enumerate(bank):
                out = episode(agent, task, b, torch.Generator(device).manual_seed(10_000 + i), keys=keys, device=device)
                for k, v in out.items():
                    sums[k] = sums.get(k, 0.0) + float(v) / len(bank)
        print(f"{pathlib.Path(name).stem:28s} {sums['score']:6.3f} {sums['score50']:6.3f} {sums['score100']:6.3f} "
              f"{sums['cents']:6.0f} {sums['rms_cents']:6.0f}")


if __name__ == "__main__":
    main()
