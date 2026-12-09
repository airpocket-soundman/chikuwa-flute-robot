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
  and the score (share of voiced target frames played within 25 cent; ``score50`` / ``score100`` with wider bands,
  ``cents`` / ``rms_cents`` the mean and root-mean-square error over them).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import nn
import torch.nn.functional as F

from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig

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
    notes: tuple = (8, 45)        # frames per note (low inclusive, high exclusive)
    free_pitch: bool = False      # notes anywhere in the span instead of on a major scale (tests of other phrases)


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
            length = int(torch.randint(task.notes[0], task.notes[1], (1,), generator=cpu))
            step = scale[torch.randint(0, len(scale), (1,), generator=cpu)].item()
            if task.free_pitch:
                step = task.span * torch.rand(1, generator=cpu).item()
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
    oracle: bool = False           # a control only: the actuator is also given the true target pitch at t
    ear_act: str = "relu"          # "leaky": LeakyReLU(.1) in the ear, whose units cannot die at large learning rates
    actuator: str = "gru"          # "blocks": uniform recurrent blocks with learnt wiring (BlockActuator)
    blocks: int = 16
    block_dim: int = 16
    lam: float = 0.0               # blocks: the cost of the wiring (times the mean gate), reached after lam_warm steps
    lam_warm: int = 2000
    density: float = 1.0           # blocks: the share of possible connections there at the start (a random graph)
    rewire: bool = False           # blocks: connections are cut and grown during training (BlockActuator.rewire)


class Agent(nn.Module):
    def __init__(self, cfg: AgentConfig = AgentConfig()):
        super().__init__()
        self.cfg = cfg
        act = (lambda: nn.LeakyReLU(.1)) if cfg.ear_act == "leaky" else nn.ReLU
        self.ear = nn.Sequential(nn.Conv1d(1, 16, 32, stride=4), act(), nn.Conv1d(16, 32, 8, stride=2), act(),
                                 nn.Conv1d(32, 32, 5, stride=2), act(), nn.Flatten(), nn.Linear(32 * 15 + 1, cfg.code),
                                 act())
        self.ear_head = nn.Linear(cfg.code, 2)                 # local: whistle pitch (normalised), voiced logit
        self.value = nn.Sequential(nn.Linear(cfg.code, cfg.value * 2), nn.Tanh(), nn.Linear(cfg.value * 2, cfg.value))
        reads = cfg.value * (len(cfg.look) + 1)
        self.recall_head = nn.Linear(reads, 2)                 # local: target pitch at t (normalised), voiced logit
        if cfg.actuator == "blocks":
            self.gru = BlockActuator(cfg)
            self.out = BlockHead(self.gru)
            self.state_size = cfg.blocks * cfg.block_dim
        else:
            self.gru = nn.GRUCell(reads + 3 + int(cfg.oracle), cfg.hidden)
            self.out = nn.Linear(cfg.hidden, 2)                # pwm, valve logit
            self.state_size = cfg.hidden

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
        mean = W[..., 0][:, None].expand(B, T, -1)            # the read with the constant key
        return torch.cat(r + [mean], 2)


def gate(x, p):
    """Forward x unchanged; let only the fraction p of the gradient through (the part's plasticity).
    ``p`` is a float or a 0-d tensor (a tensor keeps the CUDA graph the same for every value)."""
    if not torch.is_tensor(p) and p == 1.0:
        return x
    return p * x + (1.0 - p) * x.detach()


GATE_SCALE = 10.0   # gate logit = GATE_SCALE * parameter: with Adam, the wiring moves 10 times faster than the weights


class BlockActuator(nn.Module):
    """The actuator as uniform recurrent blocks with learnt wiring: emergent-structure's BlockNet run in time.

    N blocks, each a small GRU of the same shape (own weights).  The input is split into sources: one per memory
    read (t + look, and the mean) and one for the feedback (heard pitch, heard-valid, last pwm), each projected to
    the block width by a stem.  A connection is there if its mask is 1; a connection that is there has a gate
    sigmoid(logit) and a strength tanh(w) (signed, bounded): sources -> blocks (in), blocks at t-1 -> blocks (bb, no
    self loops: a block keeps its own state anyway), blocks -> the head (out), and whether a block is used (use).
    The cost of the wiring is lam times the mean gate of the connections there, ramped up over lam_warm steps.

    Rewiring (``rewire``, called every few hundred training steps outside the play): the masks start as a random
    graph of the given density; a connection is cut when it has stayed weak (|gate * strength| below ``cut_below``)
    over two checks in a row and is older than ``grace`` checks; a missing connection grows when the gradient the
    loss puts on it (summed since the last check, read off zero "probe" tensors added to the wiring) is larger than
    ``grow_on`` times the mean on the connections there (at most ``grow_max`` of the connections there per check): two different criteria, so a connection neither flickers
    on and off (hysteresis); and a few missing connections sprout at random (``sprout`` per check), kept only if
    they become useful.

    Everything that does not change along the play (gates, the reads' stems and their wiring) is computed once per
    play in ``begin``; ``step`` does the per-frame part only (fewer kernels per frame)."""

    def __init__(self, cfg: AgentConfig):
        super().__init__()
        N, d, V, G = cfg.blocks, cfg.block_dim, cfg.value, len(cfg.look) + 1
        self.N, self.d, self.V, self.G = N, d, V, G
        S = G + 1
        self.stem_reads = nn.Parameter(torch.randn(G, V, d) / math.sqrt(V))
        self.stem_fb = nn.Linear(3 + int(cfg.oracle), d)
        self.in_logit = nn.Parameter(torch.zeros(N, S))
        self.in_w = nn.Parameter(torch.randn(N, S) * .5)
        self.bb_logit = nn.Parameter(torch.zeros(N, N))
        self.bb_w = nn.Parameter(torch.randn(N, N) * .5)
        self.out_logit = nn.Parameter(torch.zeros(N))
        self.use_logit = nn.Parameter(torch.zeros(N))
        self.Wi = nn.Parameter(torch.randn(N, 3 * d, d) / math.sqrt(d))
        self.Wh = nn.Parameter(torch.randn(N, 3 * d, d) / math.sqrt(d))
        self.bi = nn.Parameter(torch.zeros(N, 3 * d))
        self.bh = nn.Parameter(torch.zeros(N, 3 * d))
        off = 1 - torch.eye(N)
        self.register_buffer("off_diag", off)
        dens = cfg.density
        self.register_buffer("in_mask", (torch.rand(N, S) < dens).float() if dens < 1 else torch.ones(N, S))
        self.register_buffer("bb_mask", ((torch.rand(N, N) < dens).float() if dens < 1 else torch.ones(N, N)) * off)
        for k in ("in", "bb"):
            shape = getattr(self, k + "_mask").shape
            self.register_buffer(k + "_probe", torch.zeros(shape))      # gradient readers (rewiring only)
            self.register_buffer(k + "_drive", torch.zeros(shape))      # the probes' gradients summed since the last check
            self.register_buffer(k + "_age", torch.zeros(shape))
            self.register_buffer(k + "_weak", torch.zeros(shape))
        self.register_buffer("lam", torch.tensor(float(cfg.lam)))
        self.register_buffer("trained", torch.tensor(0.0))
        self.lam_warm = max(1, cfg.lam_warm)
        self.rewiring = cfg.rewire
        self.mask = None    # analysis: {"in": (N, S), "bb": (N, N), "out": (N,), "use": (N,)} multiplied onto the gates

    def gates(self):
        g = {"in": torch.sigmoid(GATE_SCALE * self.in_logit) * self.in_mask,
             "bb": torch.sigmoid(GATE_SCALE * self.bb_logit) * self.bb_mask,
             "out": torch.sigmoid(GATE_SCALE * self.out_logit),
             "use": torch.sigmoid(GATE_SCALE * self.use_logit)}
        if self.mask is not None:
            g = {k: v * self.mask[k] if k in self.mask else v for k, v in g.items()}
        return g

    @torch.no_grad()
    def collect(self):
        """After a training step: add the probes' gradients (each step's, overwritten by the next) to the drives."""
        for k in ("in", "bb"):
            p = getattr(self, k + "_probe")
            if p.grad is not None:
                getattr(self, k + "_drive").add_(p.grad)

    def probes(self):
        """The rewiring's gradient readers, made leaves that take a gradient."""
        for p in (self.in_probe, self.bb_probe):
            p.requires_grad_(True)
        return [self.in_probe, self.bb_probe]

    def begin(self, reads):
        """Once per play: the wiring folded into whole-layer matrices, and the reads' part of every gate for all
        frames.  A frame (``step``) is then one matrix product over [h, feedback], one add and PyTorch's fused GRU
        cell (the layout of its gates is [r | z | n], each N blocks of d), the same arithmetic as N separate cells
        wired through the gates."""
        if self.rewiring and not self.in_probe.requires_grad:
            self.in_probe.requires_grad_(True); self.bb_probe.requires_grad_(True)
        B, T, _ = reads.shape
        N, d, G = self.N, self.d, self.G
        g = self.gates()
        a_in = g["in"] * torch.tanh(self.in_w)
        a_bb = g["bb"] * torch.tanh(self.bb_w)
        if self.rewiring and torch.is_grad_enabled():
            a_in = a_in + self.in_probe
            a_bb = a_bb + self.bb_probe
        a_bb = a_bb * g["use"][None, :]                          # a block's state reaches others only if it is used
        Wi = self.Wi.view(N, 3, d, d)                             # (block, gate, unit, input)
        Wh = self.Wh.view(N, 3, d, d)
        src = torch.einsum("btgv,gvd->btgd", reads.reshape(B, T, G, self.V), self.stem_reads)
        m_reads = torch.einsum("ng,btgl->btnl", a_in[:, :G], src)
        self._gx = torch.einsum("btnl,nckl->btcnk", m_reads, Wi).reshape(B, T, 3 * N * d).unbind(1)   # per frame: a slice [:, t] would cost a whole-size gradient each
        a_fb = a_in[:, G]
        W_fb = torch.einsum("n,nckl,lf->cnkf", a_fb, Wi, self.stem_fb.weight).reshape(3 * N * d, -1)
        W_x = torch.einsum("nj,nckl->cnkjl", a_bb, Wi).reshape(3 * N * d, N * d)
        W_h = torch.einsum("nckl,nj->cnkjl", Wh, torch.eye(N, device=Wh.device)).reshape(3 * N * d, N * d)
        top = torch.cat([W_x, W_fb], 1)
        bottom = torch.cat([W_h, torch.zeros_like(W_fb)], 1)
        self._W = torch.cat([top, bottom], 0).t()                # (N d + feedback, 6 N d)
        self._bi = (self.bi.view(N, 3, d).transpose(0, 1)
                    + torch.einsum("n,nckl,l->cnk", a_fb, Wi, self.stem_fb.bias)).reshape(-1)
        self._bh = self.bh.view(N, 3, d).transpose(0, 1).reshape(-1)
        self._out = g["out"] * g["use"]

    def step(self, t, fb, h):
        H = self.N * self.d
        gates = torch.cat([h, fb], 1) @ self._W
        return torch.ops.aten._thnn_fused_gru_cell(self._gx[t] + gates[:, :3 * H], gates[:, 3 * H:], h,
                                          self._bi, self._bh)[0]

    def structure_cost(self):
        """lam (ramped) times the mean gate of the connections there; counts the training steps."""
        g = self.gates()
        total = g["in"].sum() + g["bb"].sum() + g["out"].sum() + g["use"].sum()
        count = self.in_mask.sum() + self.bb_mask.sum() + 2 * self.N
        if torch.is_grad_enabled():
            self.trained.add_(1.0)
        return self.lam * (self.trained / self.lam_warm).clamp(max=1.0) * total / count

    @torch.no_grad()
    def rewire(self, opt=None, generator=None, cut_below=.03, grow_on=2.0, grow_max=.1, sprout=.01, grace=3,
               refill=True):
        """Cut, grow and sprout connections (see the class).  A new connection starts at strength 0 (gate .5), so it
        changes nothing until the gradient grows it, and Adam's second moment on it starts at the median of the
        connections there (zero would make its first steps full size).  ``refill``: as many grow as were cut, the
        strongest drives first, so the density stays where it started and the rewiring explores instead of thinning
        the graph.  Returns counts."""
        stats = {}
        for k, valid in (("in", None), ("bb", self.off_diag)):
            M = getattr(self, k + "_mask")
            age, weak = getattr(self, k + "_age"), getattr(self, k + "_weak")
            logit, w = getattr(self, k + "_logit"), getattr(self, k + "_w")
            on = M > 0
            strength = (torch.sigmoid(GATE_SCALE * logit) * torch.tanh(w)).abs()
            weak.copy_(torch.where(on & (strength < cut_below), weak + 1, torch.zeros_like(weak)))
            cut = on & (weak >= 2) & (age >= grace)
            signed = getattr(self, k + "_drive")
            drive = signed.abs()
            cand = ~on if valid is None else ~on & (valid > 0)
            ref = (drive * on).sum() / on.sum().clamp_min(1)
            grow = cand & (drive > grow_on * ref) & (ref > 0)
            limit = max(1, int(grow_max * float(on.sum())))       # at most this many grow per check: the strongest
            if refill and int(grow.sum()) < int(cut.sum()):
                fill = min(int(cut.sum()), int(cand.sum()))
                top = torch.where(cand, drive, torch.full_like(drive, -1.0)).flatten().topk(fill).indices
                grow = torch.zeros_like(grow).flatten().index_fill_(0, top, True).view_as(grow)
            elif int(grow.sum()) > limit:
                top = torch.where(grow, drive, torch.full_like(drive, -1.0)).flatten().topk(limit).indices
                grow = torch.zeros_like(grow).flatten().index_fill_(0, top, True).view_as(grow)
            r = torch.rand(M.shape, device=M.device, generator=generator)
            sprouted = cand & ~grow & (r < sprout)
            new = grow | sprouted
            M.masked_fill_(cut, 0.0)
            M.masked_fill_(new, 1.0)
            age.add_(1.0).masked_fill_(new | cut, 0.0)
            weak.masked_fill_(new | cut, 0.0)
            w.masked_fill_(new, 0.0)
            logit.masked_fill_(new, 0.0)
            if opt is not None:
                keep = on & ~cut
                for q in (w, logit):
                    st = opt.state.get(q, {})
                    if "exp_avg" in st:
                        st["exp_avg"].masked_fill_(new, 0.0)
                    if "exp_avg_sq" in st and bool(keep.any()):
                        st["exp_avg_sq"].masked_fill_(new, st["exp_avg_sq"][keep].median())
            signed.zero_()
            stats[k] = {"there": int(M.sum()), "cut": int(cut.sum()), "grew": int(grow.sum()),
                        "sprouted": int(sprouted.sum())}
        return stats


class BlockHead(nn.Module):
    """pwm and valve from the blocks' states through the output gates (computed in ``BlockActuator.begin``)."""

    def __init__(self, cell: BlockActuator):
        super().__init__()
        self._cell = [cell]                        # not a submodule: its parameters belong to the cell
        self.lin = nn.Linear(cell.d, 2)

    def begin(self):
        """Once per play (after the cell's): the output gates folded into the head's weights."""
        cell = self._cell[0]
        self._W = (self.lin.weight.view(2, 1, cell.d) * cell._out[None, :, None]).reshape(2, -1)

    def forward(self, h):
        return F.linear(h, self._W, self.lin.bias)


def draw(task: LabTask, plant, B: int, generator, device="cuda"):
    """Everything random in one play, drawn before it: the rigs, the pitch noise and the drop-outs of hearing."""
    params = plant.parameters(B, device, spread=task.spread, generator=generator)
    noise = torch.randn(B, task.steps, device=device, generator=generator)
    keep = torch.rand(B, task.steps, device=device, generator=generator) >= plant.config.dropout
    return params, noise, keep


def episode(agent: Agent, task: LabTask, batch, generator, plant=None, keys=None, device="cuda", detach_parts=(),
            plasticity=None):
    """Listen to a batch of whistles and play them on rigs drawn around the twin.

    ``detach_parts``: parts whose output is cut from the whole-loop gradient (staged training: "ear", "memory").
    ``plasticity``: {"ear": p, "memory": p}, how much of the gradient from downstream reaches the part (0 frozen
    against it, 1 fully plastic); the forward pass is unchanged, the parts' own targets are not scaled.
    Returns a dict of losses and scores (torch scalars)."""
    plant = plant or DifferentiableMotorFlute(plant_config())
    keys = time_keys(task.steps, agent.cfg.keys, device) if keys is None else keys
    rand = draw(task, plant, batch[1].shape[0], generator, device)
    return rollout(agent, batch, rand, keys, plant, detach_parts, plasticity)


def rollout(agent: Agent, batch, rand, keys, plant, detach_parts=(), plasticity=None):
    """The play itself, with every random draw given (``draw``): no host synchronisation, so a whole training
    step can be captured as one CUDA graph (``GraphedTrainer``)."""
    frames, cents, voiced, target = batch
    params, noise, keep = rand
    B, T = cents.shape
    device = cents.device
    code = agent.hear(frames)
    ear_out = agent.ear_head(code)
    plasticity = plasticity or {}
    if "ear" in detach_parts:
        code = code.detach()
    elif "ear" in plasticity:
        code = gate(code, plasticity["ear"])
    reads = agent.reads(code, keys)
    recall = agent.recall_head(reads)
    if "memory" in detach_parts:
        reads = reads.detach()
    elif "memory" in plasticity:
        reads = gate(reads, plasticity["memory"])
    # local losses
    wn = torch.where(voiced, (cents - WHISTLE_MID) / WHISTLE_SCALE, torch.zeros_like(cents))
    tn = torch.where(voiced, (target - FLUTE_MID) / FLUTE_SCALE, torch.zeros_like(target))
    vf = voiced.float()
    ear_loss = (vf * F.smooth_l1_loss(ear_out[..., 0], wn, reduction="none", beta=.02)).sum() / vf.sum().clamp_min(1) + \
        F.binary_cross_entropy_with_logits(ear_out[..., 1], vf)
    recall_loss = (vf * F.smooth_l1_loss(recall[..., 0], tn, reduction="none", beta=.02)).sum() / vf.sum().clamp_min(1) + \
        F.binary_cross_entropy_with_logits(recall[..., 1], vf)
    # play
    cfg = plant.config
    Q = max(1, cfg.hearing_delay_steps + cfg.hearing_delay_jitter + 1)
    index = (Q - 1 - params.hearing_delay_steps.clamp(0, Q - 1))[:, None]
    hist_c = torch.zeros(B, Q, device=device)
    hist_s = torch.zeros(B, Q, device=device, dtype=torch.bool)
    state = plant.initial_state(B, device)
    h = torch.zeros(B, agent.state_size, device=device)
    pwm = torch.zeros(B, device=device)
    heard = torch.full((B,), cfg.home_cents, device=device)
    valid = torch.zeros(B, device=device)
    played, probs, pwms = [], [], []
    blocks = isinstance(agent.gru, BlockActuator)
    if blocks:
        agent.gru.begin(reads)
        agent.out.begin()
    reads_t = reads.unbind(1)       # per frame, once: a slice reads[:, t] would cost a whole-size gradient each
    for t in range(T):
        fb = torch.stack([(heard - FLUTE_MID) / FLUTE_SCALE, valid, pwm], 1)
        if agent.cfg.oracle:
            fb = torch.cat([fb, tn[:, t, None]], 1)
        if blocks:
            h = agent.gru.step(t, fb, h)
        else:
            h = agent.gru(torch.cat([reads_t[t], fb], 1), h)
        o = agent.out(h)
        pwm = torch.tanh(o[:, 0])
        p = torch.sigmoid(o[:, 1])
        state = plant.step(state, pwm, params)
        c, sounding = plant.flute(state, p, params)
        # what the robot hears (physical_plant.AudibleListener, with its noise drawn beforehand)
        hist_c = torch.cat([hist_c[:, 1:], c[:, None]], 1)
        hist_s = torch.cat([hist_s[:, 1:], sounding[:, None]], 1)
        v = hist_s.gather(1, index)[:, 0] & keep[:, t]
        now = hist_c.gather(1, index)[:, 0] + cfg.pitch_noise_cents * noise[:, t]
        heard = torch.where(v, now, heard)
        valid = v.float()
        played.append(c); probs.append(p); pwms.append(pwm)
    played = torch.stack(played, 1); probs = torch.stack(probs, 1); pwms = torch.stack(pwms, 1)
    err = (played - torch.where(voiced, target, played)).abs()
    pitch_cost = F.smooth_l1_loss(err / 100, torch.zeros_like(err), reduction="none", beta=.25)
    # the pitch the plunger is at counts on every voiced frame, open or closed; the valve: open on notes, shut on rests
    loss = (vf * (pitch_cost + (1 - probs)) + (1 - vf) * probs).mean()
    loss = loss + .02 * (pwms[:, 1:] - pwms[:, :-1]).abs().mean()
    if isinstance(agent.gru, BlockActuator):
        loss = loss + agent.gru.structure_cost()
    with torch.no_grad():
        sounding_ok = voiced & (probs >= .5) & (played <= cfg.overblow_cents)
        score = (sounding_ok & (err <= 25)).float().sum() / vf.sum().clamp_min(1)
        # the same share with wider bands, and the root-mean-square error (fixed shapes: no host sync in a graph)
        score50 = (sounding_ok & (err <= 50)).float().sum() / vf.sum().clamp_min(1)
        score100 = (sounding_ok & (err <= 100)).float().sum() / vf.sum().clamp_min(1)
        cents_err = (err * vf).sum() / vf.sum().clamp_min(1)
        rms_err = ((err ** 2 * vf).sum() / vf.sum().clamp_min(1)).sqrt()
        ear_err = ((ear_out[..., 0] - wn).abs() * WHISTLE_SCALE * vf).sum() / vf.sum().clamp_min(1)
        recall_err = ((recall[..., 0] - tn).abs() * FLUTE_SCALE * vf).sum() / vf.sum().clamp_min(1)
    return {"loss": loss, "ear_loss": ear_loss, "recall_loss": recall_loss, "score": score, "score50": score50,
            "score100": score100, "cents": cents_err, "rms_cents": rms_err, "ear_cents": ear_err,
            "recall_cents": recall_err}


class GraphedTrainer:
    """One training step (play, whole-loop loss + weighted part targets, backward, clip, Adam) captured once as a
    CUDA graph and replayed: the play's 250 small steps cost one launch instead of thousands.  The batch, the
    random draws, the part-target weights and the plasticity are copied into fixed tensors before every replay,
    so the L2 part can change them between steps without capturing again."""

    def __init__(self, agent, task, keys, plant, parameters, lr, batch_size, generator, detach_parts=(),
                 plastic=("ear", "memory"), warmup=3, device="cuda", actuator=None, parts=None, fresh_open=True):
        """``parts``: {name: parameters} (among ``parameters``), each put in its own group whose learning rate is
        ``lr`` times the scale given to ``step`` for it.  A part with nothing to learn from must get scale 0:
        with a zero gradient Adam still moves the weights on its momentum for ~10 steps, enough to wreck a part
        just trained (the ear 111 -> 1000 cent).  A stopped part (scale 0) gets no gradient, and its Adam state
        is cleared when it opens again, as staged training starts each stage with a new Adam: otherwise the
        gradients seen while it was stopped stay in Adam's second moment (~1000 steps) and hold its steps down.
        ``actuator``: shorthand for parts={"actuator": actuator}."""
        self.agent, self.task, self.keys, self.plant = agent, task, keys, plant
        self.parameters = list(parameters)
        self.probes = agent.gru.probes() if isinstance(agent.gru, BlockActuator) and agent.gru.rewiring else []
        self.detach_parts = detach_parts
        self.lr = lr
        parts = dict(parts or {})
        if actuator is not None:
            parts["actuator"] = actuator
        self.parts = {name: list(qs) for name, qs in parts.items()}
        self.fresh_open = fresh_open   # False: keep a part's Adam across stops (parts taking turns every few steps)
        self.part_lr = {name: torch.tensor(float(lr), device=device) for name in parts}
        self.part_open = {name: torch.tensor(1.0, device=device) for name in parts}
        self.part_was = {name: torch.tensor(1.0, device=device) for name in parts}
        if parts:
            ids = {id(q) for qs in parts.values() for q in qs}
            groups = [{"params": list(qs), "lr": self.part_lr[name]} for name, qs in parts.items()]
            rest = [q for q in self.parameters if id(q) not in ids]
            if rest:
                groups.append({"params": rest, "lr": lr})
            self.opt = torch.optim.Adam(groups, capturable=True)
        else:
            self.opt = torch.optim.Adam(self.parameters, lr, capturable=True)
        g = generator
        self.batch = [x.clone() for x in synth_batch(task, batch_size, g, device)]
        params, noise, keep = draw(task, plant, batch_size, g, device)
        self.params = params
        self.noise, self.keep = noise.clone(), keep.clone()
        self.weights = torch.zeros(2, device=device)
        self.plasticity = torch.ones(2, device=device)
        self.plastic = tuple(plastic)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):                       # real steps (Adam's state is built here)
                self.opt.zero_grad(set_to_none=True)
                self._body()
        torch.cuda.current_stream().wait_stream(side)
        self.opt.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._body()

    def _body(self):
        plast = {name: self.plasticity[i] for i, name in enumerate(("ear", "memory")) if name in self.plastic}
        out = rollout(self.agent, self.batch, (self.params, self.noise, self.keep), self.keys, self.plant,
                      self.detach_parts, plast)
        loss = out["loss"] + self.weights[0] * out["ear_loss"] + self.weights[1] * out["recall_loss"]
        loss.backward(inputs=self.parameters + self.probes)   # what this trainer trains, and the rewiring's probes
        for name, qs in self.parts.items():
            for q in qs:
                if q.grad is not None:
                    q.grad.mul_(self.part_open[name])
        torch.nn.utils.clip_grad_norm_(self.parameters, 1.0)
        for name, qs in (self.parts.items() if self.fresh_open else ()):   # a part just opened: a fresh Adam
            keep = 1.0 - self.part_open[name] * (1.0 - self.part_was[name])
            for q in qs:
                st = self.opt.state.get(q)
                if st:
                    st["exp_avg"].mul_(keep); st["exp_avg_sq"].mul_(keep); st["step"].mul_(keep)
        self.opt.step()
        for name in self.parts:
            self.part_was[name].copy_(self.part_open[name])
        return out

    def step(self, batch, rand, weights=(0.0, 0.0), plasticity=(1.0, 1.0), actuator=1.0, scales=None):
        """``scales``: {part: learning-rate scale} for the parts given at construction (``actuator`` is the
        actuator's scale when ``scales`` leaves it out)."""
        for dst, src in zip(self.batch, batch):
            dst.copy_(src)
        params, noise, keep = rand
        for name, value in vars(params).items():
            if torch.is_tensor(value):
                getattr(self.params, name).copy_(value)
        self.noise.copy_(noise); self.keep.copy_(keep)
        self.weights.copy_(torch.as_tensor(weights, dtype=torch.float32))
        self.plasticity.copy_(torch.as_tensor(plasticity, dtype=torch.float32))
        scales = dict(scales or {})
        scales.setdefault("actuator", actuator)
        for name, t in self.part_lr.items():
            scale = float(scales.get(name, 1.0))
            t.fill_(self.lr * scale)
            self.part_open[name].fill_(1.0 if scale > 0 else 0.0)
        self.graph.replay()
        if self.probes:
            self.agent.gru.collect()
        return self.out
