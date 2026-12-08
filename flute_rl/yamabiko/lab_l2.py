"""L2 for the small Yamabiko (docs/layers-lab.md): a part that sets how L1 learns, grown the way L1's parts were
grown - with a near target that can be measured inside one run.

With ``plastic=True`` it also opens and shuts each part's plasticity against the whole-loop gradient (0, 0.1 or 1
of the gradient from downstream reaches the ear / the memory), as neuromodulation and critical periods open and
shut plasticity region by region; staged training is the case where the designer shuts it by hand.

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
PLASTICITY = (0.0, .1, 1.0)     # how much of the whole-loop gradient reaches the part


class WeightRegulator(nn.Module):
    def __init__(self, parts=("ear", "memory"), levels=LEVELS, hidden=16, lr=.05, entropy=.01, seed=0, plastic=False,
                 plastic_parts=None, plastic_levels=PLASTICITY):
        """``plastic_parts``: the parts whose plasticity it picks (default: the parts with targets); add
        ``"actuator"`` to let it also slow or stop the actuator's learning."""
        super().__init__()
        self.parts, self.levels = tuple(parts), torch.tensor(levels)
        self.plastic_levels = torch.tensor(plastic_levels) if plastic else None
        self.plastic_parts = tuple(plastic_parts or parts) if plastic else ()
        n, m = len(self.parts), len(self.plastic_parts)
        self.features = 3 + 2 * n + m
        outs = n * len(levels) + m * len(plastic_levels)
        self.net = nn.Sequential(nn.Linear(self.features, hidden), nn.Tanh(), nn.Linear(hidden, outs))
        with torch.no_grad():
            self.net[-1].weight.mul_(.1); self.net[-1].bias.zero_()
        self.opt = torch.optim.Adam(self.net.parameters(), lr)
        self.entropy = entropy
        self.g = torch.Generator().manual_seed(seed)
        self.baseline, self.pending = None, None
        self.weights = {p: 1.0 for p in self.parts}
        self.plasticity = {p: 1.0 for p in (self.plastic_parts or self.parts)}

    def state(self, frac, whole, progress, part_losses):
        x = [math.log(max(whole, 1e-4)), frac, progress * 10]
        x += [math.log(max(part_losses[p], 1e-4)) / 3 for p in self.parts]
        x += [self.weights[p] / 3 for p in self.parts]
        if self.plastic_levels is not None:
            x += [self.plasticity[p] for p in self.plastic_parts]
        return torch.tensor(x, dtype=torch.float32)

    def decide(self, x, generator=None):
        g = generator if generator is not None else self.g
        n, k = len(self.parts), len(self.levels)
        out = self.net(x)
        dist = torch.distributions.Categorical(logits=out[:n * k].view(n, k))
        choice = torch.multinomial(dist.probs, 1, generator=g)[:, 0]
        logp, ent = dist.log_prob(choice).sum(), dist.entropy().sum()
        self.weights = {p: float(self.levels[c]) for p, c in zip(self.parts, choice)}
        if self.plastic_levels is not None:
            m = len(self.plastic_levels)
            pd = torch.distributions.Categorical(logits=out[n * k:].view(len(self.plastic_parts), m))
            pc = torch.multinomial(pd.probs, 1, generator=g)[:, 0]
            logp, ent = logp + pd.log_prob(pc).sum(), ent + pd.entropy().sum()
            self.plasticity = {p: float(self.plastic_levels[c]) for p, c in zip(self.plastic_parts, pc)}
        self.pending = (logp, ent)
        self.last = {"x": [round(float(v), 5) for v in x], "choice": choice.tolist(),
                     "pchoice": pc.tolist() if self.plastic_levels is not None else []}
        return dict(self.weights)

    def log_prob(self, x, choice, pchoice):
        """log-probability and entropy of a recorded decision under the current network (learning across runs)."""
        n, k = len(self.parts), len(self.levels)
        out = self.net(x)
        dist = torch.distributions.Categorical(logits=out[:n * k].view(n, k))
        logp, ent = dist.log_prob(choice).sum(), dist.entropy().sum()
        if self.plastic_levels is not None:
            pd = torch.distributions.Categorical(
                logits=out[n * k:].view(len(self.plastic_parts), len(self.plastic_levels)))
            logp, ent = logp + pd.log_prob(pchoice).sum(), ent + pd.entropy().sum()
        return logp, ent

    def learn_runs(self, runs, baseline):
        """REINFORCE over whole runs of L1 (L2's policy carried across runs).  ``runs`` is a list of recorded
        decisions (dicts with x, choice, pchoice and ``ret``: how far the whole-loop loss falls in log from the
        decision to the end of the run); ``baseline[t]`` is the running mean return at decision t."""
        loss = 0.0
        count = 0
        for run in runs:
            for t, d in enumerate(run):
                logp, ent = self.log_prob(torch.tensor(d["x"]), torch.tensor(d["choice"]),
                                          torch.tensor(d["pchoice"], dtype=torch.long))
                adv = d["ret"] - baseline[t]
                loss = loss - adv * logp - self.entropy * ent
                count += 1
        self.opt.zero_grad(); (loss / count).backward(); self.opt.step()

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
