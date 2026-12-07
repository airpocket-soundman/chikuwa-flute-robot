"""L2 for the small Yamabiko (docs/layers-lab.md): a part that sets how L1 learns, grown the way L1's parts were
grown - with a near target that can be measured inside one run.

``WeightRegulator`` chooses, every ``interval`` training steps, the weight of each part target the designer
supplies (the ear's pitch, the memory's recall: plan イ) from a few levels.  It is a small network trained during
the run by policy gradient; its reward is the near target "how much the whole-loop loss fell over the interval",
measured on a fixed probe batch.  Nothing in it knows what the parts are for or when a part should be let go:
the designer's schedule (staged, scaffold) is what it has to find for itself.  The designer still plays L3
(choosing the near target, the levels, the interval) and L4 (the parts and their targets).
"""
from __future__ import annotations

import math

import torch
from torch import nn

LEVELS = (0.0, .3, 1.0, 3.0)


class WeightRegulator(nn.Module):
    def __init__(self, parts=("ear", "memory"), levels=LEVELS, hidden=16, lr=.05, entropy=.01, seed=0):
        super().__init__()
        self.parts, self.levels = tuple(parts), torch.tensor(levels)
        n = len(self.parts)
        self.features = 3 + 2 * n
        self.net = nn.Sequential(nn.Linear(self.features, hidden), nn.Tanh(), nn.Linear(hidden, n * len(levels)))
        with torch.no_grad():
            self.net[-1].weight.mul_(.1); self.net[-1].bias.zero_()
        self.opt = torch.optim.Adam(self.net.parameters(), lr)
        self.entropy = entropy
        self.g = torch.Generator().manual_seed(seed)
        self.baseline, self.pending = None, None
        self.weights = {p: 1.0 for p in self.parts}

    def state(self, frac, whole, progress, part_losses):
        x = [math.log(max(whole, 1e-4)), frac, progress * 10]
        x += [math.log(max(part_losses[p], 1e-4)) / 3 for p in self.parts]
        x += [self.weights[p] / 3 for p in self.parts]
        return torch.tensor(x, dtype=torch.float32)

    def decide(self, x):
        logits = self.net(x).view(len(self.parts), len(self.levels))
        dist = torch.distributions.Categorical(logits=logits)
        choice = torch.multinomial(dist.probs, 1, generator=self.g)[:, 0]
        self.pending = (dist.log_prob(choice).sum(), dist.entropy().sum())
        self.weights = {p: float(self.levels[c]) for p, c in zip(self.parts, choice)}
        return dict(self.weights)

    def learn(self, reward):
        """REINFORCE on the last decision with a running baseline."""
        if self.pending is None:
            return
        logp, ent = self.pending
        if self.baseline is None:
            self.baseline = reward
        advantage = reward - self.baseline
        self.baseline = .8 * self.baseline + .2 * reward
        loss = -(advantage * logp) - self.entropy * ent
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.pending = None
