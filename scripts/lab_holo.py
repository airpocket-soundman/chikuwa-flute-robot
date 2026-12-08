"""Is the model whistle stored holographically in the memory of a trained small Yamabiko?

The memory writes every frame as an outer product v_t (value channels) x k_t (fixed time keys: a constant, then
bumps in time) into one matrix W and reads W k.  Along time it is local by construction (the keys are bumps); how
the pitch is spread over the value channels is learnt.  Lesions of W, with a probe (a small read-out trained on the
intact memory, frozen) and with the play itself:

* each value channel alone set to 0: how the damage is spread over channels (participation ratio: 1 = all the
  damage in one channel, V = spread evenly over all V);
* a random share of the value channels set to 0 (1/8 .. 3/4): graceful or abrupt;
* a block of time keys set to 0: where in the phrase the reading breaks.

    python scripts/lab_holo.py runs/lab/t1_staged_s0 runs/lab/t1_wall_E0_s0 --random 0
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
from flute_rl.yamabiko.lab import (FLUTE_MID, FLUTE_SCALE, Agent, LabTask, episode, synth_batch,  # noqa: E402
                                   time_keys)

DEVICE = "cuda"


def lesioned_reads(agent, vmask, kmask):
    """agent.reads with W's value channels multiplied by vmask (V,) and its key columns by kmask (K,)."""
    cfg = agent.cfg

    def reads(code, keys):
        B, T, _ = code.shape
        v = agent.value(code)
        W = torch.einsum("btv,tk->bvk", v, keys)
        W = torch.cat([W[..., :1] / T, W[..., 1:]], 2)
        W = W * vmask[None, :, None] * kmask[None, None, :]
        idx = [torch.arange(T, device=code.device).add(h).clamp(max=T - 1) for h in cfg.look]
        r = [torch.einsum("bvk,tk->btv", W, keys[i]) for i in idx]
        mean = W[..., 0][:, None].expand(B, T, -1)
        return torch.cat(r + [mean], 2)
    return reads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--random", type=int, nargs="*", default=[])
    ap.add_argument("--no-play", action="store_true", help="probe only (faster)")
    args = ap.parse_args()
    task = LabTask()
    bank_g = torch.Generator(DEVICE).manual_seed(777)
    bank = [synth_batch(task, 64, bank_g, DEVICE) for _ in range(4)]
    train_g = torch.Generator(DEVICE).manual_seed(31337)
    pool = [synth_batch(task, 64, train_g, DEVICE) for _ in range(16)]
    target = lambda b: (b[3] - FLUTE_MID) / FLUTE_SCALE
    agents = [(pathlib.Path(p).stem, p) for a in args.runs for p in sorted(glob.glob(a if a.endswith(".pt") else a + ".pt"))]
    agents += [(f"random_s{s}", s) for s in args.random]
    for name, src in agents:
        torch.manual_seed(src if isinstance(src, int) else 0)
        agent = Agent().to(DEVICE)
        if not isinstance(src, int):
            agent.load_state_dict(torch.load(src))
        agent.eval()
        for q in agent.parameters():
            q.requires_grad_(False)
        keys = time_keys(task.steps, agent.cfg.keys, DEVICE)
        V, K, T = agent.cfg.value, agent.cfg.keys, task.steps
        ones_v, ones_k = torch.ones(V, device=DEVICE), torch.ones(K, device=DEVICE)
        intact = agent.reads

        # a probe on the intact memory: reads at t -> the target pitch at t
        dim = intact(agent.hear(pool[0][0]), keys).shape[-1]
        head = nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Linear(64, 1)).to(DEVICE)
        opt = torch.optim.Adam(head.parameters(), 3e-3)
        for i in range(400):
            b = pool[i % len(pool)]
            with torch.no_grad():
                x = intact(agent.hear(b[0]), keys)
            loss = F.smooth_l1_loss(head(x)[..., 0][b[2]], target(b)[b[2]], beta=.02)
            opt.zero_grad(); loss.backward(); opt.step()

        def probe_err(vmask, kmask, per_t=False):
            rd = lesioned_reads(agent, vmask, kmask)
            err, n = torch.zeros(T, device=DEVICE), torch.zeros(T, device=DEVICE)
            with torch.no_grad():
                for b in bank:
                    e = (head(rd(agent.hear(b[0]), keys))[..., 0] - target(b)).abs() * FLUTE_SCALE
                    err += torch.where(b[2], e, torch.zeros_like(e)).sum(0); n += b[2].float().sum(0)
            return err / n.clamp_min(1) if per_t else float(err.sum() / n.sum())

        def play(vmask, kmask):
            agent.reads = lesioned_reads(agent, vmask, kmask)
            s = 0.0
            with torch.no_grad():
                for i, b in enumerate(bank):
                    s += float(episode(agent, task, b, torch.Generator(DEVICE).manual_seed(10_000 + i), keys=keys,
                                       device=DEVICE)["score"]) / len(bank)
            agent.reads = intact
            return s

        base_e = probe_err(ones_v, ones_k)
        base_s = 0.0 if args.no_play else play(ones_v, ones_k)
        # 1. each value channel alone
        dmg = []
        for c in range(V):
            m = ones_v.clone(); m[c] = 0
            dmg.append(max(probe_err(m, ones_k) - base_e, 0.0))
        d = torch.tensor(dmg)
        pr = float(d.sum() ** 2 / (d.pow(2).sum() + 1e-9))
        top = sorted(dmg, reverse=True)
        print(f"\n{name}: intact probe {base_e:.0f} c, score {base_s:.3f}")
        print(f"  one channel off: damage mean {d.mean():.1f} c, largest {top[0]:.1f} / {top[1]:.1f} / {top[2]:.1f} c, "
              f"participation {pr:.1f} of {V}")
        # 2. a random share of the channels
        g = torch.Generator().manual_seed(5)
        line = []
        for frac in (.125, .25, .5, .75):
            es, ss = [], []
            for _ in range(3):
                m = ones_v.clone(); m[torch.randperm(V, generator=g)[:int(V * frac)].to(DEVICE)] = 0
                es.append(probe_err(m, ones_k))
                if not args.no_play:
                    ss.append(play(m, ones_k))
            line.append(f"{frac:.3g}: {sum(es) / 3:.0f} c" + ("" if args.no_play else f" / {sum(ss) / 3:.3f}"))
        print("  random share of channels off (probe / score): " + ", ".join(line))
        # 3. a block of 10 time keys around the middle of the phrase
        centres = torch.linspace(0, T - 1, K - 1)
        lo, hi = 60, 70
        m = ones_k.clone(); m[1 + lo:1 + hi] = 0
        span = (float(centres[lo]), float(centres[hi - 1]))
        e = probe_err(ones_v, m, per_t=True) - probe_err(ones_v, ones_k, per_t=True)
        t = torch.arange(T, device=DEVICE).float()
        inside = (t >= span[0]) & (t <= span[1])
        near = ((t >= span[0] - 10) & (t < span[0])) | ((t > span[1]) & (t <= span[1] + 10))
        far = ~(inside | near)
        print(f"  time keys {lo}-{hi - 1} off (frames {span[0]:.0f}-{span[1]:.0f}): damage inside {e[inside].mean():.0f} c, "
              f"within 10 frames {e[near].mean():.0f} c, elsewhere {e[far].mean():.0f} c")


if __name__ == "__main__":
    main()
