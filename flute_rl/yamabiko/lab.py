"""A small Yamabiko for the layer experiments (docs/layers-lab.md): T1 (learning as one), T2/T3 (the layer that
regulates learning, and optimising it across runs) and T4 (structure grown from uniform blocks).

One episode: the robot listens to a synthetic whistle (16 kHz, 20 ms frames every 10 ms), then plays it back on the
differentiable twin (PhysicalPlantConfig.yamabiko1) at the same timing, transposed so that the mean of its notes
sits in the middle of the flute.  The parts have the roles of step8's (ear, write-in memory, actuator with valve),
but are small enough that a whole training run takes minutes on one GPU, so that many runs can be compared.

* ``synth_batch``: whistles made on the GPU, with the true pitch and voicing of every frame and the target score.
* ``Agent``: ear (conv on the frame) -> code; memory W = mean_t v(code_t) k_t^T with fixed time keys; reads
  W k_{t+h} for a few look-aheads and W e0 (the phrase's mean); a GRU actuator reads them with the pitch it hears
  and gives PWM and a valve probability.  Local heads (ear pitch, memory recall) give the parts' own targets
  for staged training and scaffolding; the whole-loop loss uses none of them.
* ``episode``: listen and play; returns the whole-loop loss ("did it match the model whistle"), the local losses
  and the score (share of voiced target frames played within 25 cent).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import nn
import torch.nn.functional as F

from flute_rl.yamabiko.physical_plant import AudibleListener, DifferentiableMotorFlute, PhysicalPlantConfig

SR, HOP, FRAME = 16000, 160, 320
FLUTE_MID = 220.0          # cents re A4: the middle of the yamabiko1 target range (-40..480)
FLUTE_SCALE = 260.0
WHISTLE_MID, WHISTLE_SCALE = 1500.0, 1000.0


def plant_config(**kw):
    return PhysicalPlantConfig.yamabiko1(soft_deadband=.15, **kw)


@dataclass
class LabTask:
    steps: int = 250              # 10 ms frames listened to, and steps played
    span: float = 440.0           # cents: the widest phrase (the flute plays about 520)
    rest: float = .25             # chance of a rest after a note
    lead: int = 30                # silent frames at the start (the plunger starts at home)
    spread: float = .12           # rig spread around the twin


def synth_batch(task: LabTask, batch: int, generator: torch.Generator, device="cuda"):
    """Returns frames (B, T, 320), whistle cents (B, T), voiced (B, T) bool, target cents (B, T)."""
    T = task.steps
    g = generator
    cpu = torch.Generator().manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=g, device=g.device)))
    # notes per frame (CPU, small)
    cents = torch.full((batch, T), float("nan"))
    scale = torch.tensor([0, 200, 400, 500, 700, 900, 1100, 1200], dtype=torch.float32)
    for b in range(batch):
        centre = 300 + 2300 * torch.rand(1, generator=cpu).item()
        lo = centre - task.span / 2
        t = task.lead + int(torch.randint(0, 10, (1,), generator=cpu))
        while t < T:
            length = int(torch.randint(8, 45, (1,), generator=cpu))
            step = scale[torch.randint(0, len(scale), (1,), generator=cpu)].item()
            pitch = lo + (step % (task.span + 1)) if step <= task.span else lo + task.span * torch.rand(1, generator=cpu).item()
            cents[b, t:t + length] = pitch
            t += length
            if torch.rand(1, generator=cpu).item() < task.rest:
                t += int(torch.randint(3, 15, (1,), generator=cpu))
    voiced = ~torch.isnan(cents)
    # target: the phrase moved so that the mean of its notes (per frame) sits in the middle of the flute, then
    # nudged back inside the flute's range if a note would fall outside it
    mean = torch.where(voiced, cents, torch.zeros_like(cents)).sum(1) / voiced.sum(1).clamp_min(1)
    lo_n = torch.where(voiced, cents, torch.full_like(cents, 1e9)).min(1).values
    hi_n = torch.where(voiced, cents, torch.full_like(cents, -1e9)).max(1).values
    shift = FLUTE_MID - mean
    shift = shift - (hi_n + shift - 470).clamp_min(0) + (-30 - (lo_n + shift)).clamp_min(0)
    target = cents + shift[:, None]
    cents, voiced, target = cents.to(device), voiced.to(device), target.to(device)
    # audio on the device
    filled = cents.clone()
    for t in range(1, T):
        filled[:, t] = torch.where(torch.isnan(filled[:, t]), filled[:, t - 1], filled[:, t])
    first = torch.where(voiced.any(1), filled[torch.arange(batch), voiced.float().argmax(1)], torch.full((batch,), 1500., device=device))
    filled = torch.where(torch.isnan(filled), first[:, None], filled)
    n = (T + 1) * HOP
    f_frames = torch.cat([filled[:, :1], filled], 1)                   # (B, T+1): frame t covers samples t*HOP..
    f = F.interpolate(f_frames[:, None], size=n, mode="linear", align_corners=False)[:, 0]
    tt = torch.arange(n, device=device) / SR
    rate = 4 + 3 * torch.rand(batch, 1, device=device, generator=g)
    depth = 25 * torch.rand(batch, 1, device=device, generator=g)
    f = f + depth * torch.sin(2 * math.pi * rate * tt)
    hz = 440.0 * torch.pow(2.0, f / 1200)
    phase = torch.cumsum(2 * math.pi * hz / SR, 1)
    on = torch.cat([voiced[:, :1], voiced], 1).float()
    env = F.interpolate(on[:, None], size=n, mode="linear", align_corners=False)[:, 0]
    env = F.avg_pool1d(env[:, None], 81, 1, 40)[:, 0]                  # 5 ms attack and release
    level = 10 ** (-(6 + 24 * torch.rand(batch, 1, device=device, generator=g)) / 20)
    h2 = .15 * torch.rand(batch, 1, device=device, generator=g)
    noise = 10 ** (-(40 + 20 * torch.rand(batch, 1, device=device, generator=g)) / 20)
    x = level * env * (torch.sin(phase) + h2 * torch.sin(2 * phase))
    x = x + noise * torch.randn(x.shape, device=device, generator=g)
    frames = x.unfold(1, FRAME, HOP)[:, :T]                           # frame t: samples t*HOP .. t*HOP+320
    return frames, cents, voiced, target


def time_keys(T: int, dims: int = 126, device="cuda"):
    """Fixed keys for the memory (T, dims): a constant (the phrase's mean), then bumps in time, one every
    T / (dims - 1) frames, like place cells.  Neighbouring times share a key in part, distant times not at all,
    so the read W k_t is a local average of what was written around t."""
    t = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    centres = torch.linspace(0, T - 1, dims - 1, device=device)
    width = (T - 1) / (dims - 2)
    bumps = torch.exp(-.5 * ((t - centres) / width) ** 2)
    bumps = bumps / bumps.pow(2).sum(1, keepdim=True).sqrt()
    const = torch.full((T, 1), 1.0, device=device)
    return torch.cat([const, bumps], 1)


@dataclass
class AgentConfig:
    code: int = 64
    value: int = 32
    keys: int = 126
    hidden: int = 96
    look: tuple = (0, 3, 6, 10, 16)


class Agent(nn.Module):
    def __init__(self, cfg: AgentConfig = AgentConfig()):
        super().__init__()
        self.cfg = cfg
        self.ear = nn.Sequential(nn.Conv1d(1, 16, 32, stride=4), nn.ReLU(), nn.Conv1d(16, 32, 8, stride=2), nn.ReLU(),
                                 nn.Conv1d(32, 32, 5, stride=2), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 15 + 1, cfg.code),
                                 nn.ReLU())
        self.ear_head = nn.Linear(cfg.code, 2)                 # local: whistle pitch (normalised), voiced logit
        self.value = nn.Sequential(nn.Linear(cfg.code, cfg.value * 2), nn.Tanh(), nn.Linear(cfg.value * 2, cfg.value))
        reads = cfg.value * (len(cfg.look) + 1)
        self.recall_head = nn.Linear(reads, 2)                 # local: target pitch at t (normalised), voiced logit
        self.gru = nn.GRUCell(reads + 3, cfg.hidden)
        self.out = nn.Linear(cfg.hidden, 2)                    # pwm, valve logit

    def groups(self):
        """The parameters by part, for staged training and per-part regulation."""
        return {"ear": list(self.ear.parameters()) + list(self.ear_head.parameters()),
                "memory": list(self.value.parameters()) + list(self.recall_head.parameters()),
                "actuator": list(self.gru.parameters()) + list(self.out.parameters())}

    def hear(self, frames):
        B, T, _ = frames.shape
        x = frames.reshape(B * T, FRAME)
        x = x - x.mean(1, keepdim=True)
        rms = x.pow(2).mean(1, keepdim=True).sqrt()
        level = (20 * torch.log10(rms.clamp_min(1e-6)) + 40) / 20
        conv = self.ear[:7]((x / (rms + 1e-4))[:, None])
        code = self.ear[8](self.ear[7](torch.cat([conv, level], 1)))
        return code.reshape(B, T, -1)

    def reads(self, code, keys):
        """Write every frame, then read at t + look for every t, and the mean (B, T, reads)."""
        B, T, _ = code.shape
        v = self.value(code)                                     # (B, T, V)
        W = torch.einsum("btv,tk->bvk", v, keys)
        W = torch.cat([W[..., :1] / T, W[..., 1:]], 2)          # the mean, and the bumps
        idx = [torch.arange(T, device=code.device).add(h).clamp(max=T - 1) for h in self.cfg.look]
        r = [torch.einsum("bvk,tk->btv", W, keys[i]) for i in idx]
        e0 = torch.zeros(keys.shape[1], device=code.device); e0[0] = 1.0
        mean = torch.einsum("bvk,k->bv", W, e0)[:, None].expand(B, T, -1)
        return torch.cat(r + [mean], 2)


def episode(agent: Agent, task: LabTask, batch, generator, plant=None, keys=None, device="cuda", detach_parts=()):
    """Listen to a batch of whistles and play them on rigs drawn around the twin.

    ``detach_parts``: parts whose output is cut from the whole-loop gradient (staged training: "ear", "memory").
    Returns a dict of losses and scores (torch scalars)."""
    frames, cents, voiced, target = batch
    B, T = cents.shape
    plant = plant or DifferentiableMotorFlute(plant_config())
    keys = time_keys(T, agent.cfg.keys, device) if keys is None else keys
    code = agent.hear(frames)
    ear_out = agent.ear_head(code)
    if "ear" in detach_parts:
        code = code.detach()
    reads = agent.reads(code, keys)
    recall = agent.recall_head(reads)
    if "memory" in detach_parts:
        reads = reads.detach()
    # local losses
    wn = torch.where(voiced, (cents - WHISTLE_MID) / WHISTLE_SCALE, torch.zeros_like(cents))
    tn = torch.where(voiced, (target - FLUTE_MID) / FLUTE_SCALE, torch.zeros_like(target))
    vf = voiced.float()
    ear_loss = (vf * F.smooth_l1_loss(ear_out[..., 0], wn, reduction="none", beta=.02)).sum() / vf.sum().clamp_min(1) + \
        F.binary_cross_entropy_with_logits(ear_out[..., 1], vf)
    recall_loss = (vf * F.smooth_l1_loss(recall[..., 0], tn, reduction="none", beta=.02)).sum() / vf.sum().clamp_min(1) + \
        F.binary_cross_entropy_with_logits(recall[..., 1], vf)
    # play
    params = plant.parameters(B, device, spread=task.spread, generator=generator)
    listener = AudibleListener(plant.config)
    state = plant.initial_state(B, device)
    lstate = listener.initial_state(B, device)
    lstate.last_cents.fill_(plant.config.home_cents)
    h = torch.zeros(B, agent.cfg.hidden, device=device)
    pwm = torch.zeros(B, device=device)
    heard = torch.full((B,), plant.config.home_cents, device=device)
    valid = torch.zeros(B, device=device)
    played, probs, pwms = [], [], []
    for t in range(T):
        x = torch.cat([reads[:, t], ((heard - FLUTE_MID) / FLUTE_SCALE)[:, None], valid[:, None], pwm[:, None]], 1)
        h = agent.gru(x, h)
        o = agent.out(h)
        pwm = torch.tanh(o[:, 0])
        p = torch.sigmoid(o[:, 1])
        state = plant.step(state, pwm, params)
        c, sounding = plant.flute(state, p, params)
        heard, v, lstate = listener.step(c, sounding, params, lstate, generator)
        valid = v.float()
        played.append(c); probs.append(p); pwms.append(pwm)
    played = torch.stack(played, 1); probs = torch.stack(probs, 1); pwms = torch.stack(pwms, 1)
    err = (played - torch.where(voiced, target, played)).abs()
    pitch_cost = F.smooth_l1_loss(err / 100, torch.zeros_like(err), reduction="none", beta=.25)
    # the pitch the plunger is at counts on every voiced frame, open or closed; the valve: open on notes, shut on rests
    loss = (vf * (pitch_cost + (1 - probs)) + (1 - vf) * probs).mean()
    loss = loss + .02 * (pwms[:, 1:] - pwms[:, :-1]).abs().mean()
    with torch.no_grad():
        good = voiced & (probs >= .5) & (err <= 25) & (played <= plant.config.overblow_cents)
        score = good.float().sum() / vf.sum().clamp_min(1)
        cents_err = (err * vf).sum() / vf.sum().clamp_min(1)
        ear_err = ((ear_out[..., 0] - wn).abs() * WHISTLE_SCALE * vf).sum() / vf.sum().clamp_min(1)
        recall_err = ((recall[..., 0] - tn).abs() * FLUTE_SCALE * vf).sum() / vf.sum().clamp_min(1)
    return {"loss": loss, "ear_loss": ear_loss, "recall_loss": recall_loss, "score": score, "cents": cents_err,
            "ear_cents": ear_err, "recall_cents": recall_err}
