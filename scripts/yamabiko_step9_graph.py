"""PC: a prototype - step9's training step with fixed shapes, so that it can be captured once as a CUDA graph and
replayed (flute_rl/yamabiko/lab.py's GraphedTrainer does this for the small yamabiko: one launch instead of
thousands of small ones from Python).  yamabiko_step9_train.py is not changed and is used as it is for the model,
the data and the reference step.

What is different from ``Step9.play(train=True)``:

* the play's length is fixed (``lead + the longest song + tail``); a batch whose longest song is shorter is padded,
  and the padding is masked out of every loss, so the loss is the same sum
* the losses are masked sums instead of sums over boolean-indexed elements (no shape depends on the data)
* nothing is read back to Python inside the step (the statistics stay tensors)
* every random number is drawn before the step, in the order ``play`` draws them (the start position, the
  listener's first state, the microphone's noise of every 10 ms), and read from fixed tensors
* the score is recalled before the step, without a gradient: ONLY the actuator and the valve can learn here
  (--parts actuator / actuator,valve).  The memory, key and hold inside the graph are not done.
* the upstream organs (memory, key, hold) learn inside the step too (2026-12-25): the songs' codes padded to the
  longest song, every song's key computed at once (``keys``), --memory-weight; see ``recall_fixed``
* not done: --shortcut, --practice, --upstream-every, the Transformer memory

    python scripts/yamabiko_step9_graph.py check --device cpu --batch 8 -- <yamabiko_step9_train.py's arguments>
    python scripts/yamabiko_step9_graph.py time --device cuda --batch 256 -- <the same>
    python scripts/yamabiko_step9_graph.py train -- <the same, with --out, --steps, --batch, --device cuda>

``train``: yamabiko_step9_train.py's training with the step replayed from the graph - the same songs, rigs and
random numbers in the same order, the same evaluations, log lines and files (.json, .pt), so a run of it can be
read and carried on (--init) as any other.  With ``--eager`` the fixed-shape step is run without the graph (any
device).

``check``: the same songs, rigs and random numbers through ``Step9.play`` and through the fixed-shape step (and on
cuda through the graph): the losses and the gradients side by side.  ``time``: seconds a step of the reference,
of the fixed-shape step run eagerly, and of the graph replayed; the capture's time and the GPU's memory.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import yamabiko_step8_e2e as train_e2e  # noqa: E402
import yamabiko_step9_train as train  # noqa: E402
from flute_rl.yamabiko import ear_hearing  # noqa: E402
from flute_rl.yamabiko.physical_plant import listener_for  # noqa: E402
from flute_rl.yamabiko.step8 import HOMING_STEPS  # noqa: E402
from yamabiko_memory_train import batch as make_batch  # noqa: E402
from yamabiko_step8_e2e import KEY_MED_SCALE, cut, laid_out, memory_loss, settled  # noqa: E402
from yamabiko_twin_finetune import repeat, rigs_around  # noqa: E402


class _Stop(Exception):
    pass


def build(train_args):
    """The model, its arguments and the data exactly as yamabiko_step9_train.main sets them up (its --probe path,
    stopped where the first batch would be drawn)."""
    made = {}

    class Kept(train.Step9):
        def __init__(self, args, dev):
            super().__init__(args, dev)
            made["model"] = self

    def stop(*a, **k):
        raise _Stop

    old = sys.argv, train.Step9, train.rigs_around
    sys.argv = ["yamabiko_step9_train.py", *train_args, "--probe", "1"]
    train.Step9, train.rigs_around = Kept, stop
    try:
        train.main()
    except _Stop:
        pass
    finally:
        sys.argv, train.Step9, train.rigs_around = old
    model = made["model"]
    data = torch.load(model.args.data, weights_only=False)
    return model, model.args, data


class Tape:
    """``torch`` as ear_hearing sees it, its ``randn`` read from a tape drawn before the step (the microphone's
    noise of every 10 ms); everything else is torch's own."""

    def __init__(self):
        self.tape, self.i = None, 0

    def __getattr__(self, name):
        return getattr(torch, name)

    def randn(self, *a, **k):
        if self.tape is None:
            return torch.randn(*a, **k)
        x = self.tape[self.i]; self.i += 1
        return x


TAPE = Tape()
ear_hearing.torch = TAPE


INDEX = {}


class Seq:
    """A (B, T) tensor whose columns picked with a Python list (``x[:, ids]``, as the actuator's and the valve's
    features do) come through an index tensor made once on the device: a list would be copied from the CPU at
    every use, which a graph's capture refuses."""

    def __init__(self, x):
        self.x = x

    shape = property(lambda self: self.x.shape)
    dtype = property(lambda self: self.x.dtype)
    device = property(lambda self: self.x.device)

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], list):
            at = (tuple(key[1]), str(self.x.device))
            if at not in INDEX:
                INDEX[at] = torch.tensor(key[1], device=self.x.device)
            return self.x.index_select(1, INDEX[at])
        return self.x[key]


FUSED = {}


def fused(plant, params):
    """``plant.step`` and ``plant.flute`` (DifferentiableMotorFlute) as two TorchScript functions over plain tensors:
    the same formulas with the configuration's branches and constants written in, so that the fuser makes one GPU
    kernel of each instead of some fifty small ones (and one of each backward).  Returns (step, flute) taking and
    returning the plant's own dataclasses; ``check`` compares the gradients with the plant's own code."""
    from flute_rl.yamabiko import physical_plant as pp
    cfg = plant.config
    band = params.deadband is not None and cfg.deadband > 0
    key = (id(plant), band, params.tube_offset_m is None, params.temp_offset_c is None)
    if key in FUSED:
        return FUSED[key]
    if cfg.flute_model != "closed_tube":
        raise SystemExit("--fuse: only the closed tube is written out")
    L = ["def step(pos, vel, tq, pwm, gain, tau, inertia, cf, vf, vmax, band):",
         "    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) -> Tuple[Tensor, Tensor, Tensor]",
         "    pwm = pwm.clamp(-1.0, 1.0)"]
    if band:
        if cfg.kinetic_deadband_ratio != 1.0:
            L += [f"    rest = torch.exp(-(vel / {pp.STICTION_SPEED!r}) ** 2)",
                  f"    band = band * ({cfg.kinetic_deadband_ratio!r} + {1.0 - cfg.kinetic_deadband_ratio!r} * rest)"]
        L += ["    excess = pwm.abs() - band"]
        L += ([f"    excess = torch.nn.functional.softplus(excess / {cfg.soft_deadband!r}) * {cfg.soft_deadband!r}"]
              if cfg.soft_deadband > 0 else ["    excess = torch.relu(excess)"])
        L += ["    banded = torch.sign(pwm) * excess / (1.0 - band)",
              "    pwm = pwm + (banded - pwm).detach()" if plant.deadband_gradient else "    pwm = banded"]
    L += [f"    alpha = ({cfg.dt!r} / tau).clamp(max=1.0)",
          "    tq = tq + alpha * (gain * pwm - tq)",
          "    friction = cf * torch.tanh(vel / .015) + vf * vel",
          "    acc = (tq - friction) / inertia",
          f"    vel = torch.max(torch.min(vel + {cfg.dt!r} * acc, vmax), -vmax)",
          f"    raw = pos + {cfg.dt!r} * vel",
          "    pos = raw.clamp(0.0, 1.0)",
          "    hit = ((raw <= 0.0) & (vel < 0.0)) | ((raw >= 1.0) & (vel > 0.0))"]
    L += (["    pos = raw + (pos - raw).detach()", "    vel = vel - torch.where(hit, vel, torch.zeros_like(vel)).detach()"]
          if plant.wall_gradient else ["    vel = torch.where(hit, torch.zeros_like(vel), vel)"])
    L += ["    return pos, vel, tq", "",
          "def flute(pos, air, offset, tube, temp):",
          "    # type: (Tensor, Tensor, Tensor, Tensor, Tensor) -> Tuple[Tensor, Tensor]",
          f"    length = ({cfg.effective_length_m!r} + tube - pos * {cfg.stroke_m!r}).clamp_min({cfg.min_length_m!r})",
          f"    speed = (331.3 + 0.606 * ({cfg.temp_c!r} + temp)) * torch.ones_like(offset)",
          "    period = 4.0 * length / speed",
          f"    cents = 1200.0 * torch.log2(1.0 / period / {pp.A4_HZ!r}) + offset",
          "    sounding = air >= .5"]
    if cfg.overblow_cents is not None:
        L += [f"    sounding = sounding & (cents <= {cfg.overblow_cents!r})"]
    L += ["    return cents, sounding", ""]
    torch._C._jit_set_texpr_fuser_enabled(True)          # the fuser for the GPU: without the override the functions
    torch._C._jit_override_can_fuse_on_gpu(True)         # run as they are written (measured: 3.7 times the time)
    unit = torch.jit.CompilationUnit("\n".join(L))
    f_step, f_flute = unit.step, unit.flute
    State = pp.PhysicalPlantState

    def step(state, pwm, q):
        return State(*f_step(state.position, state.velocity, state.torque, pwm, q.torque_gain, q.torque_tau_s, q.inertia,
                             q.coulomb_friction, q.viscous_friction, q.max_velocity_strokes_s,
                             q.deadband if band else q.inertia))

    def flute(state, air, q):
        zero = torch.zeros_like(q.flute_offset_cents)
        return f_flute(state.position, air, q.flute_offset_cents, zero if q.tube_offset_m is None else q.tube_offset_m,
                       zero if q.temp_offset_c is None else q.temp_offset_c)

    FUSED[key] = step, flute
    return FUSED[key]


RENDER = []


def fused_listener(listener):
    """``EarListener._step`` with the sound's rendering (the three harmonics, the envelope, the noise mixed in) as one
    TorchScript function; the rest is the listener's own code.  Set on the instance: ``listener.step`` calls it."""
    import math
    import types
    from flute_rl.yamabiko.ear_hearing import HOP, SAMPLE_RATE, EarListenerState
    if not RENDER:
        torch._C._jit_set_texpr_fuser_enabled(True)
        torch._C._jit_override_can_fuse_on_gpu(True)
        RENDER.append(torch.jit.CompilationUnit(f"""
def render(c, s, phase0, env0, gain, harm, noise, n, decay):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) -> Tuple[Tensor, Tensor, Tensor]
    f = torch.where(s, 440.0 * 2.0 ** (c / 1200.0), torch.zeros_like(c))
    phase = phase0[:, None] + {2.0 * math.pi!r} * f[:, None] * n[None] / {float(SAMPLE_RATE)!r}
    y = harm[:, 0, None] * torch.sin(phase) + harm[:, 1, None] * torch.sin(2.0 * phase) + harm[:, 2, None] * torch.sin(3.0 * phase)
    target = s.float()[:, None]
    env = target + (env0[:, None] - target) * decay
    return gain[:, None] * env * (.25 * y + .03 * noise), phase, env
""").render)
    render = RENDER[0]

    def _step(self, cents, sounding, params, state, generator=None):
        device = cents.device
        history_cents = torch.cat([state.history_cents[:, 1:], (cents if self.grad else cents.detach())[:, None]], 1)
        history_sounding = torch.cat([state.history_sounding[:, 1:], sounding[:, None]], 1)
        delay = (torch.zeros_like(cents, dtype=torch.long) if params.hearing_delay_steps is None
                 else params.hearing_delay_steps.clamp(0, self.queue - 1))
        index = (self.queue - 1 - delay)[:, None]
        c = history_cents.gather(1, index)[:, 0].float()
        s = history_sounding.gather(1, index)[:, 0]
        at_dev = ("render", str(device))
        if at_dev not in INDEX:
            n = self.n.to(device)
            INDEX[at_dev] = (n, ((1.0 - self.a) ** n[None]), torch.arange(HOP, device=device)[None])
        n, decay, span = INDEX[at_dev]
        noise = TAPE.randn((c.shape[0], HOP), device=device, generator=generator)
        y, phase, env = render(c, s, state.phase, state.env, state.gain, state.harm, noise, n, decay)
        at = state.at
        if self.bank is not None:
            wrap = at + HOP >= len(self.bank)
            at = torch.where(wrap, torch.zeros_like(at), at)
            y = y + self.bank[at[:, None] + span]
            at = at + HOP
        buf = torch.cat([state.buf[:, HOP:], y.float()], 1)
        self.code = self.ear.embed(buf)
        out = self.ear.fc[2](self.code)
        logits, v = out[:, :self.ear.config.bins], out[:, self.ear.config.bins]
        heard, p = self.decode(logits, v)
        new_phase, new_env = torch.remainder(phase[:, -1], 2 * math.pi), env[:, -1]
        if self.soft:
            heard = heard.to(cents.dtype)
            return heard, p.to(cents.dtype), EarListenerState(history_cents, history_sounding, heard, new_phase, new_env, buf, at,
                                                              state.gain, state.harm)
        valid = p >= self.threshold
        heard = torch.where(valid, heard.to(cents.dtype), state.last_cents)
        return heard, valid, EarListenerState(history_cents, history_sounding, heard, new_phase, new_env, buf, at, state.gain, state.harm)

    listener._step = types.MethodType(_step, listener)
    return listener


FUSE = [False]                                           # train --fuse, check --fuse: the fixed step on the fused plant
HERD = [None]                                            # yamabiko_step12_herd.py: several models' weights in one step


def longest(model, data):
    """The longest song's ticks over the training data."""
    n = 0
    for name in ("train", "real_train"):
        items = data[name]
        for i in range(0, len(items), 64):
            n = max(n, int(make_batch(items[i:i + 64], "cpu")[3].sum(1).max()))
    return n


def keys(recall, raw, p, mask):
    """``Recall.key`` of every song at once: (B,) cents added, from the recalled pitch and voice probability of the
    instants listened (``mask``).  The instants not listened are sorted last with no weight and the song's highest
    pitch, where they change nothing."""
    m = mask.bool()
    w = p ** 4 * mask
    mass = w.sum(1)
    top = torch.where(m, raw, raw.new_full((), float("-inf"))).amax(1, keepdim=True)
    order = torch.argsort(torch.where(m, raw.detach(), raw.new_full((), float("inf"))), 1)
    x, ww = torch.where(m, raw, top).gather(1, order), w.gather(1, order)
    cw = torch.cumsum(ww, 1)
    at = (cw - ww / 2) / cw[:, -1:].clamp_min(1e-12)
    B, L = raw.shape

    def interp(xq):
        idx = torch.searchsorted(at.detach().contiguous(), xq.contiguous()).clamp(1, L - 1)
        a0, a1, x0, x1 = at.gather(1, idx - 1), at.gather(1, idx), x.gather(1, idx - 1), x.gather(1, idx)
        frac = ((xq - a0) / (a1 - a0).clamp_min(1e-12)).clamp(0, 1)
        return x0 + frac * (x1 - x0)

    q = interp(recall.levels[None].expand(B, -1))
    med = interp(raw.new_full((B, 1), .5))
    f = torch.cat([(q - med) / 100.0, torch.log(mass.clamp_min(1e-12))[:, None] / 5.0], 1)
    if recall.key_full:
        f = torch.cat([f, (med - (recall.low + recall.high) / 2) / KEY_MED_SCALE], 1)
        shift = 100.0 * recall.keynet(f)[:, 0]
    else:
        shift = (recall.low + recall.high) / 2 - med[:, 0] + 100.0 * recall.keynet(f)[:, 0]
    return torch.where(mass < 2, torch.zeros_like(shift), shift)


def recall_fixed(model, S):
    """``Recall.forward`` and the score laid out in the actuator's time, on the fixed tensors (with gradient).
    -> the score as the play reads it, and what the upstream's own loss reads."""
    recall, memory = model.recall, model.recall.memory
    ear, mask = S["ear"], S["mask"]
    W, G = memory.write(ear, mask)
    r = torch.einsum("bvk,tk->btv", W, memory.code(S["steps"]))
    hidden = memory.dec[:-1](torch.cat([r, G[:, None].expand(-1, r.shape[1], -1)], 2))
    out = memory.dec[-1](hidden)
    raw, vlog = train_e2e.RAW_MID + train_e2e.RAW_HALF * out[..., 0], out[..., 1]
    if getattr(recall, "wires", None) is not None:       # step12: the memory's side through its wires
        cents, p, raw, vlog = recall.wires(recall, raw, vlog, hidden, mask, keys)
    else:
        p = torch.sigmoid(vlog)
        cents = torch.clamp(recall.held(raw, p) + keys(recall, raw, p, mask)[:, None], recall.low, recall.high)
    asked = cents                                        # the memory's own loss reads the score before step12's key path
    if model.paths is not None and model.paths.on("key"):
        cents = torch.clamp(cents + model.paths.key(hidden, mask)[:, None], recall.low, recall.high)
    inside = S["inside"]
    in_c, in_p = cents.gather(1, S["lay"]), p.gather(1, S["lay"])
    in_v = (in_p >= .5) & inside
    in_s = in_p * inside
    dtype = in_c.dtype
    made = {"in_c": in_c, "in_p": in_p, "in_v": in_v, "soft": in_s, "a_voice": in_s if model.soft_voice else in_v.to(dtype),
            "v_voice": in_s if model.soft_valve else in_v.to(dtype), "organ": (asked, vlog, S["target"], S["voice"], mask)}
    if model.free is not None and not getattr(model, "free_closed", False):     # step11h: the free signals laid out
        sig = model.free.signals(hidden)
        made["free"] = sig.gather(1, S["lay"][..., None].expand(-1, -1, sig.shape[2])) * inside[..., None]
    return made


def upstream_of(model, args):
    """Whether the step reaches the memory, the key or the hold (they learn, or their own loss is asked)."""
    return any(q.requires_grad for part in ("memory", "key", "hold") for q in model.part(part))


@torch.no_grad()
def prepare(model, items, rigs, generator, plant, total, upstream=False, bulk=False):
    """What a step reads, at the fixed length ``total`` ticks: the score as the memory recalls it (no gradient;
    with ``upstream`` what the memory reads instead, padded to the longest song), the reference, the masks, and
    every random number ``play`` would draw, in its order."""
    dev = model.dev
    ear, target, voice, mask = make_batch(items, dev)
    n = mask.sum(1).long()
    if upstream:                                         # the recall is the step's: here only what it reads
        cents, p = target, voice
    else:
        cents, p, raw, vlog = model.recall(ear, mask)
    in_c, inside = laid_out(cents, n, model.lead, model.tail)
    in_p, _ = laid_out(p, n, model.lead, model.tail)
    in_v = (in_p >= .5) & inside
    in_s = in_p * inside
    ref_c, _ = laid_out(target, n, model.lead, model.tail)
    ref_v, _ = laid_out(voice, n, model.lead, model.tail)
    ref_v = (ref_v > .5) & inside
    keep = settled(ref_c, ref_v, model.run, model.back)
    a_voice = (in_s if model.soft_voice else in_v).to(in_c.dtype)
    v_voice = (in_s if model.soft_valve else in_v).to(in_c.dtype)
    B, T = in_c.shape
    if T > total:
        raise SystemExit(f"a song of {T} ticks is longer than the fixed {total}")
    dtype = in_c.dtype

    def pad(x, hold=False):                              # to the fixed length: the last value held, or nothing
        if T == total:
            return x.contiguous()
        tail = x[:, -1:].expand(B, total - T) if hold else torch.zeros(B, total - T, device=dev, dtype=x.dtype)
        return torch.cat([x, tail], 1)

    listener = listener_for(plant.config)
    pos0 = torch.rand(B, generator=generator, device=dev, dtype=dtype) * .8
    first = listener.initial_state(B, dev, dtype, generator)
    tape = torch.zeros(total * model.k, B, ear_hearing.HOP, device=dev)      # the padding hears no noise: play draws
    if bulk:                                                                 # one draw: other numbers than play's own
        tape[:T * model.k] = torch.randn((T * model.k, B, ear_hearing.HOP), device=dev, generator=generator)   # order,
    else:                                                                    # the same noise; 1316 small draws less
        for i in range(T * model.k):                                         # only its own length's
            tape[i] = torch.randn((B, ear_hearing.HOP), device=dev, generator=generator)
    w_voice = torch.ones_like(in_c)
    rest_weight = float(getattr(model.args, "rest_weight", 0.0) or 0.0)
    if rest_weight:
        r = int(model.args.rest_ticks)
        v = ref_v.to(dtype)[:, None]
        before = F.max_pool1d(F.pad(v, (r, 0)), r + 1, 1)[:, 0] > 0
        after = F.max_pool1d(F.pad(v, (0, r)), r + 1, 1)[:, 0] > 0
        w_voice = 1 + rest_weight * (~ref_v & inside & before & after).to(dtype)
    live = torch.zeros(total, device=dev, dtype=dtype); live[:T] = 1
    out = {"in_c": pad(in_c, True), "a_voice": pad(a_voice), "v_voice": pad(v_voice), "ref_c": pad(ref_c, True),
           "ref_v": pad(ref_v), "keep": pad(keep), "inside": pad(inside), "live": live,
           "in_v": pad(in_v), "w_voice": pad(w_voice), "n_onset": (ref_v & ~keep).sum().clamp_min(1).to(dtype),
           "n_keep": keep.sum().clamp_min(1).to(dtype), "n_in": inside.sum().clamp_min(1).to(dtype),
           "n_all": torch.tensor(float(B * T), device=dev, dtype=dtype), "pos0": pos0, "tape": tape}
    if upstream:
        for name in ("in_c", "a_voice", "v_voice", "in_v"):     # made in the step
            del out[name]
        L, long = ear.shape[1], total - model.lead - model.tail

        def wide(x):
            return torch.cat([x, torch.zeros(B, long - L, *x.shape[2:], device=dev, dtype=x.dtype)], 1)

        t = torch.arange(total, device=dev)[None] - model.lead
        out.update(ear=wide(ear), mask=wide(mask), target=wide(target), voice=wide(voice),
                   steps=torch.arange(long, device=dev), lay=torch.minimum(t.clamp(min=0).expand(B, -1), n[:, None] - 1))
    out.update({f"rig.{k}": v for k, v in vars(rigs).items() if torch.is_tensor(v)})
    out.update({f"ear.{k}": v for k, v in vars(first).items() if torch.is_tensor(v)})
    return out


def fill(static, fresh):
    """``fresh``'s values copied into the fixed tensors ``static`` (what a replayed graph reads)."""
    for k, v in fresh.items():
        static[k].copy_(v)


def play_fixed(model, S, rigs, first, plant, truncate, voice_weight, score=None):
    """``Step9.play(train=True)`` on the fixed tensors ``S``: every window's loss backpropagated as it ends.
    ``score``: the score as the step recalled it (leaves: the windows' gradients gather on them).
    Returns the statistics as tensors."""
    args = model.args
    score = score or S
    in_c, a_voice, v_voice, ref_c = score["in_c"], score["a_voice"], score["v_voice"], S["ref_c"]
    ref_v, keep, inside, live = S["ref_v"], S["keep"], S["inside"], S["live"]
    B = in_c.shape[0]; device, dtype = in_c.device, in_c.dtype
    actuator, valve, twin = model.actuator, model.valve, repeat(model.twin, B)
    listener = listener_for(plant.config)
    for name in ("n", "centres"):                        # the ear listener's constants, on the device once (it moves
        if torch.is_tensor(getattr(listener, name, None)):       # them from the CPU at every step otherwise)
            at = (name, str(device))
            if at not in INDEX:
                INDEX[at] = getattr(listener, name).to(device)
            setattr(listener, name, INDEX[at])
    effort_weight = float(getattr(args, "effort_weight", 0.0) or 0.0)
    pitch_weight = float(getattr(args, "pitch_weight", 1.0))
    onset_weight = float(getattr(args, "onset_weight", 0.0) or 0.0)
    local_weight = float(getattr(args, "local_weight", 0.0) or 0.0)
    herd = HERD[0]
    own = {part: [q for q in (herd.part(part) if herd else model.part(part)) if q.requires_grad] for part in ("actuator", "valve")}
    p_step, p_flute, m_step = plant.step, plant.flute, actuator.motor.step
    if FUSE[0]:
        (p_step, p_flute), (m_step, _) = fused(plant, rigs), fused(actuator.motor, twin)
        if hasattr(listener, "ear"):
            fused_listener(listener)
    with torch.no_grad():
        state = plant.initial_state(B, device, dtype)
        state.position = S["pos0"]
        for _ in range(HOMING_STEPS):
            state = plant.step(state, -torch.ones(B, device=device, dtype=dtype), rigs)
        heard_state = dataclasses.replace(first)
        estimate, fast = actuator.start(B, device, dtype, twin)
    heard = torch.zeros(B, device=device, dtype=dtype)
    valid = torch.zeros(B, device=device, dtype=dtype)
    pwm = torch.zeros(B, device=device, dtype=dtype)
    h = torch.zeros(B, valve.config.hidden, device=device, dtype=dtype)
    queue = [torch.zeros(B, device=device, dtype=dtype) for _ in range(plant.config.valve_delay_steps)]
    prev = torch.zeros(B, device=device, dtype=dtype)
    song = actuator.empty_song(B, S['ref_c'].shape[1], device, dtype) if actuator.config.prev_play else None
    if song is not None:
        song = {k: (Seq(v) if torch.is_tensor(v) and v.dim() == 2 else v) for k, v in song.items()}
    seq_c, seq_a, seq_v = Seq(in_c), Seq(a_voice), Seq(v_voice)
    fr = score.get("free")
    px = model.paths
    ticking = px is not None and px.any_tick()
    ps = px.begin(B, device, dtype) if ticking else None
    ear_code = None
    w_pitch, w_air, w_pwm, last_pwm = [], [], [], [None]
    stats = {k: torch.zeros((), device=device, dtype=dtype) for k in ("play", "voice", "effort", "hit", "local_a", "local_v")}
    if herd:                                             # every member's own play and hit (its rows of the batch)
        stats.update({k: torch.zeros(herd.K, device=device, dtype=dtype) for k in ("m.play", "m.hit")})
    T = S["ref_c"].shape[1]

    def close(t0, t1):
        pw, aw = torch.stack(w_pitch, 1), torch.stack(w_air, 1)
        k = keep[:, t0:t1].to(dtype)
        rows = (F.smooth_l1_loss(pw / 100, ref_c[:, t0:t1] / 100, beta=.25, reduction="none") * k).sum(1)
        lp = rows.sum() / S["n_keep"]
        loss = pitch_weight * lp
        if onset_weight:
            o = (ref_v[:, t0:t1] & ~keep[:, t0:t1]).to(dtype)
            loss = loss + onset_weight * (F.smooth_l1_loss(pw / 100, ref_c[:, t0:t1] / 100, beta=.25, reduction="none") * o).sum() / S["n_onset"]
        i = inside[:, t0:t1].to(dtype)
        if voice_weight:
            lv = (F.binary_cross_entropy(aw.clamp(1e-5, 1 - 1e-5), ref_v[:, t0:t1].to(dtype), weight=S["w_voice"][:, t0:t1],
                                         reduction="none") * i).sum() / S["n_in"]
            loss = loss + voice_weight * lv
            stats["voice"] += lv.detach()
        if effort_weight:
            u = torch.stack(w_pwm, 1)
            before = last_pwm[0] if last_pwm[0] is not None else u[:, 0].detach()
            du = u - torch.cat([before[:, None], u[:, :-1]], 1)
            le = ((u ** 2 + du ** 2) * live[None, t0:t1]).sum() / S["n_all"]
            loss = loss + effort_weight * le
            stats["effort"] += le.detach()
            last_pwm[0] = u[:, -1].detach()
        loss.backward(retain_graph=bool(local_weight))
        stats["play"] += lp.detach()
        if local_weight:                                # each playing organ against what IT was asked, to its own weights
            la = (F.smooth_l1_loss(pw / 100, in_c.detach()[:, t0:t1] / 100, beta=.25, reduction="none") * k).sum() / S["n_keep"]
            lo = (F.binary_cross_entropy(aw.clamp(1e-5, 1 - 1e-5), score["in_v"][:, t0:t1].to(dtype), reduction="none") * i).sum() / S["n_in"]
            for part, l in (("actuator", la), ("valve", lo)):
                qs = own[part]
                if qs and l.requires_grad:
                    for q, g in zip(qs, torch.autograd.grad(local_weight * l, qs, retain_graph=True, allow_unused=True)):
                        if g is not None:
                            q.grad = g if q.grad is None else q.grad + g
            stats["local_a"] += la.detach(); stats["local_v"] += lo.detach()
        elif "in_v" in score:                           # watched without the loss: the organs against what they were asked
            with torch.no_grad():
                stats["local_a"] += (F.smooth_l1_loss(pw / 100, in_c[:, t0:t1] / 100, beta=.25, reduction="none") * k).sum() / S["n_keep"]
                stats["local_v"] += (F.binary_cross_entropy(aw.clamp(1e-5, 1 - 1e-5), score["in_v"][:, t0:t1].to(dtype),
                                                            reduction="none") * i).sum() / S["n_in"]
        hits = (((pw.detach() - ref_c[:, t0:t1]).abs() <= 25).to(dtype) * k).sum(1)
        stats["hit"] += hits.sum() / S["n_keep"]
        if herd:
            stats["m.play"] += rows.detach().view(herd.K, -1).sum(1) / S["n_keep"]
            stats["m.hit"] += hits.view(herd.K, -1).sum(1) / S["n_keep"]
        w_pitch.clear(); w_air.clear(); w_pwm.clear()

    t0 = 0
    for t in range(T):
        if truncate and t and t % truncate == 0:
            close(t0, t); t0 = t
            state, estimate, heard_state = cut(state), cut(estimate), cut(heard_state)
            fast, pwm, h, prev, heard, valid = (x.detach() for x in (fast, pwm, h, prev, heard, valid))
            queue = [x.detach() for x in queue]
            if ticking:
                ps = px.cut(ps)
                ear_code = None if ear_code is None else ear_code.detach()
        wr = getattr(model, "wiring", None)
        extra = fr is not None or ticking
        if wr is not None:                               # step12: the organs' inputs through the learnt wires
            wbus = wr.bus(seq_c, seq_a, t, heard, valid, pwm, prev, song, fast, h)
            fast = actuator.cell(torch.tanh(actuator.inp(wr.inputs_a(wbus))), fast)
            pwm = torch.tanh(actuator.head(fast)[:, 0])
        else:
            xa = actuator.features(seq_c, seq_a, t, heard, valid, pwm, estimate, twin, song)
        if wr is not None:
            pass
        elif extra:                                        # as Step9.play: the free signals and step12's paths before the tanh
            da, dv = model.free(fr[:, t], fr[:, min(t + train.AHEAD, T - 1)]) if fr is not None else (0.0, 0.0)
            if ticking:
                pa, pv = px.tick(t, T, in_c, a_voice, heard, valid, fast, h, ear_code, ps)
                da, dv = (da if pa is None else da + pa), (dv if pv is None else dv + pv)
            fast = actuator.cell(torch.tanh(actuator.inp(xa) + da), fast)
            pwm = torch.tanh(actuator.head(fast)[:, 0])
        else:
            pwm, fast = actuator.act(xa, fast)
        if effort_weight:
            w_pwm.append(pwm)
        xv = wr.inputs_v(wbus, pwm) if wr is not None else valve.features(seq_c, seq_v, t, heard, valid, pwm, estimate, prev)
        if extra and wr is None:
            h = valve.cell(torch.tanh(valve.inp(xv) + dv), h)
            p_open = torch.sigmoid(valve.out(h)[:, 0])
        else:
            p_open, h = valve.step(xv, h)
        prev = p_open
        emit, air_sum = 0.0, 0.0
        for _ in range(model.k):
            queue.append(p_open); air = queue.pop(0); air_sum = air_sum + air
            state = p_step(state, pwm, rigs)
            estimate = m_step(estimate, pwm, twin)
            emitted, sounding = p_flute(state, (air >= .5).to(dtype), rigs)
            heard, valid, heard_state = listener.step(emitted, sounding, rigs, heard_state, None)
            valid = valid.to(dtype)
            emit = emit + emitted
            if ticking and px.on("ear"):
                ear_code = listener.code.to(dtype) if args.hearing_grad else listener.code.detach().to(dtype)
        w_pitch.append(emit / model.k); w_air.append(air_sum / model.k)
    close(t0, T)
    return stats


def unpack(model, S, plant, B):
    """The rigs and the listener's first state as the dataclasses the play reads, over the fixed tensors."""
    twin = repeat(model.twin, B)
    rigs = type(twin)(**{k: S.get(f"rig.{k}", v) for k, v in vars(twin).items()})
    listener = listener_for(plant.config)
    base = listener.initial_state(B, model.dev, S["ref_c"].dtype, None)
    first = type(base)(**{k: S.get(f"ear.{k}", v) for k, v in vars(base).items()})
    return rigs, first


def fixed_step(model, S, plant, args, params, opt=None):
    """One step on ``S``: the play with its backward, the clip and (with ``opt``) Adam.  ``S['tape']`` is read."""
    rigs, first = unpack(model, S, plant, S["ref_c"].shape[0])
    score, roots = None, []
    herd = HERD[0]
    if herd:
        herd.refresh()                                   # the members' weights stacked for this step
    if "ear" in S:                                       # the upstream in the step: the score recalled with gradient,
        made = recall_fixed(model, S)                    # the play on leaves cut from it (as Step9.play's roots)
        score = dict(made)                               # (the soft voice a leaf itself: no node shared by the
        for name in ("in_c", "soft", "free"):            # windows, so each window's graph is freed as it ends)
            if name in made and made[name].requires_grad:                 # (check: the leaves' values from Step9's own recall, so
                leaf = S.get("exact." + name, made[name]).detach().clone().requires_grad_(True)    # the plays are the
                roots.append((made[name], leaf))                                                    # same to the bit)
                score[name] = leaf
        hard = made["in_v"].to(score["soft"].dtype)
        score["a_voice"] = score["soft"] if model.soft_voice else hard
        score["v_voice"] = score["soft"] if model.soft_valve else hard
    TAPE.tape, TAPE.i = S["tape"], 0
    try:
        stats = play_fixed(model, S, rigs, first, plant, args.truncate, args.voice_weight, score)
    finally:
        TAPE.tape = None
    if score is not None:
        roots = [(x, leaf.grad) for x, leaf in roots if leaf.grad is not None]
        weight = float(getattr(args, "memory_weight", 0.0) or 0.0)
        if roots:
            torch.autograd.backward([x for x, _ in roots], [g for _, g in roots], retain_graph=bool(weight))
        if weight:
            lm = memory_loss(*made["organ"])
            stats["organ"] = lm.detach()
            floor = float(getattr(args, "memory_floor", 0.0) or 0.0)
            (weight * (herd.K if herd else 1) * (F.relu(lm - floor) if floor else lm)).backward()   # (a mean over all rows)
        else:                                            # watched all the same (11i: how far the score in between
            with torch.no_grad():                        # leaves the rule's once its loss is weakened)
                stats["organ"] = memory_loss(*made["organ"])
    for part in model.parts:                             # as the training logs them: before the clip
        g = [q.grad for q in model.part(part) if q.grad is not None]
        if g:
            stats["grad." + part] = torch.sqrt(sum((x.float() ** 2).sum() for x in g))
    if herd:
        stats.update(herd.norms())
    if opt is not None:
        if herd:
            herd.clip(1.0)                               # every member's own clip
        else:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return stats


def unsupported(model, args, parts):
    bad = [p for p in parts if p not in ("memory", "key", "hold", "actuator", "valve", "free", "wiring", "inner", "mwiring", "minner") and not p.startswith("p_")]
    if model.free is not None and not upstream_of(model, args):
        bad.append("--free without the memory, the key or the hold learning")
    for name in ("practice",):
        if getattr(args, name, 0):
            bad.append("--" + name.replace("_", "-"))
    if model.tf:
        bad.append("the Transformer memory")
    if getattr(args, "memory_weight", 0) and not upstream_of(model, args):
        bad.append("--memory-weight without the memory, the key or the hold learning")
    if getattr(args, "upstream_every", 1) != 1:
        bad.append("--upstream-every")
    if model.shortcut is not None:
        bad.append("--shortcut")
    if bad:
        raise SystemExit(f"not in this prototype: {', '.join(bad)}")


def draw(model, data, args, rng, batch):
    k = int(round(batch * args.real_share)) if data["real_train"] else 0
    return [data["train"][i] for i in rng.choice(len(data["train"]), batch - k)] + \
           [data["real_train"][i] for i in rng.choice(len(data["real_train"]), k)]


def grads(params):
    return [None if q.grad is None else q.grad.detach().clone() for q in params]


def compare(a, b):
    """The two gradients' cosine, the largest difference over the largest value, and the norms."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    missing = sum((x is None) != (y is None) for x, y in zip(a, b))
    fa, fb = torch.cat([x.flatten() for x, _ in pairs]).double(), torch.cat([y.flatten() for _, y in pairs]).double()
    return {"cosine": float(F.cosine_similarity(fa, fb, 0)), "max_diff_over_max": float((fa - fb).abs().max() / fa.abs().max()),
            "norm_a": float(fa.norm()), "norm_b": float(fb.norm()), "tensors_only_in_one": int(missing)}


def sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


class Graphed:
    """The fixed-shape step captured as a CUDA graph (with ``opt``: clip and Adam inside, as GraphedTrainer)."""

    def __init__(self, model, S, plant, args, params, opt=None, warmup=2):
        self.model, self.S, self.params, self.opt = model, S, params, opt
        body = lambda: fixed_step(model, S, plant, args, params, opt)  # noqa: E731
        model.recall.hidden = None                       # Step9's recall keeps its last hidden layer, and with it the
        gc.collect()                                     # graph of a step played before on another stream
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        rates = [g["lr"] for g in opt.param_groups] if opt is not None else []
        for g in (opt.param_groups if opt is not None else ()):
            g["lr"] = 0.0                                # the warm-up makes Adam's state and moves no weight ...
        with torch.cuda.stream(side):
            for _ in range(warmup):
                for q in params:
                    q.grad = None
                body()
        torch.cuda.current_stream().wait_stream(side)
        for g, rate in zip(opt.param_groups if opt is not None else (), rates):
            g["lr"] = rate
        for st in (opt.state.values() if opt is not None else ()):       # ... and that state is emptied again: the
            for v in st.values():                                         # first replay is Adam's first step
                if torch.is_tensor(v):
                    v.zero_()
        for q in params:
            q.grad = None
        gc.collect()                                     # no graph of an earlier step left (its nodes would be on
        torch.cuda.synchronize()                         # another stream than the capture's)
        started = time.time()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.stats = body()
        torch.cuda.synchronize()
        self.capture_seconds = time.time() - started

    def step(self, fresh):
        fill(self.S, fresh)
        self.graph.replay()
        return self.stats


def train_run(train_args, mine):
    """yamabiko_step9_train.main's training loop, the step replayed from the graph."""
    import json
    model, args, data = build(train_args)
    dev, B, plant = args.device, args.batch, model.plant
    parts = [p for p in (args.parts or ",".join(model.parts)).split(",") if p]
    params = model.parameters(parts)
    unsupported(model, args, parts)
    up = upstream_of(model, args)
    cuda = str(dev).startswith("cuda")
    graph = cuda and not mine.eager
    total = mine.ticks or model.lead + longest(model, data) + model.tail
    started = time.time()

    def evaluate():
        return {"synthetic": model.score(data["test"], args.spread, args.eval_chunk, args.truncate),
                "real": model.score(data["real_test"], args.spread, args.eval_chunk, args.truncate)}

    report = {"config": {**vars(args), "graph": bool(graph), "fixed_ticks": total}}
    if mine.skip_before:                                 # a stage carrying on: the stage before scored these weights
        report["before"] = {k: {"hit": 0.0} for k in ("synthetic", "real")}
    else:
        report["before"] = evaluate()
        print(f"before: {report['before']}  {time.time() - started:.0f}s", flush=True)
    resets = [p for p in args.reset.split(",") if p]
    rates = {p: args.lr for p in parts}
    for item in (args.part_lr or "").split(","):
        if item.strip():
            name, value = item.split("=")
            rates[name.strip()] = float(value)
    rates.update({p: args.reset_lr for p in resets if p in parts})
    print(f"learning rates: {rates}", flush=True)
    print(f"{'the graph replayed' if graph else 'the fixed-shape step, eager'}: {B} songs fixed at {total} ticks", flush=True)
    opt = torch.optim.Adam([{"params": model.part(p), "lr": rates[p]} for p in parts], capturable=graph)
    gen = torch.Generator(dev).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    value = lambda s: s["synthetic"]["hit"] + s["real"]["hit"]  # noqa: E731
    best = {"value": value(report["before"]), "step": 0, **report["before"]}
    best_state, history, log = model.state(), [], []
    g, S, spent = None, None, {"prepare": 0.0, "step": 0.0, "eval": 0.0, "capture": 0.0}
    for step in range(1, args.steps + 1):
        t = time.time()
        chosen = draw(model, data, args, rng, B)
        rigs = rigs_around(model.twin, B, args.spread, gen)
        fresh = prepare(model, chosen, rigs, gen, plant, total, up, bulk=not mine.same_noise)
        sync(dev); spent["prepare"] += time.time() - t; t = time.time()
        if graph:
            if g is None:
                S = {k: v.clone() for k, v in fresh.items()}
                torch.cuda.empty_cache()                 # what the evaluation before left cached: the graph's pool is its own
                g = Graphed(model, S, plant, args, params, opt)
                spent["capture"] = time.time() - t; t = time.time()
                print(f"captured in {spent['capture']:.0f} s", flush=True)
            stats = g.step(fresh)
        else:
            opt.zero_grad(set_to_none=True)
            stats = fixed_step(model, fresh, plant, args, params, opt)
        stats = {k: float(v) for k, v in stats.items()}
        spent["step"] += time.time() - t
        norms = {p: stats.pop("grad." + p, 0.0) for p in model.parts}
        hit = stats.pop("hit")
        if not getattr(args, "effort_weight", 0):
            stats.pop("effort")
        log.append({"step": step, **stats, "hit": hit, "grad": norms})
        if step % args.log_every == 0 or step == 1:
            gs = " ".join(f"{p}={norms[p]:.3g}" for p in model.parts)
            organ = f" organ {stats['organ']:.4f}" if "organ" in stats else ""
            if "local_a" in stats:
                organ += f" local {stats['local_a']:.4f}/{stats['local_v']:.4f}"
            print(f"step {step:5d} play {stats['play']:.4f} voice {stats['voice']:.4f}{organ} hit {hit:.3f} grad {gs}  "
                  f"{time.time() - started:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            t = time.time()
            s = evaluate()
            s["drift"] = model.drift()
            if cuda:
                torch.cuda.empty_cache()                 # the evaluation's cache is not kept beside the graph's pool
                print(f"gpu: {torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GB free of {torch.cuda.mem_get_info()[1] / 2 ** 30:.1f}", flush=True)
            spent["eval"] += time.time() - t
            history.append({"step": step, **s})
            print(f"eval {step}: {s}  {time.time() - started:.0f}s", flush=True)
            if value(s) > best["value"] or args.keep_last:
                best = {"value": value(s), "step": step, **s}
                best_state = model.state()
            out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
            out.with_suffix(".json").write_text(json.dumps({**report, "kept": best, "history": history, "log": log}, indent=1),
                                                encoding="utf-8")
    model.load(best_state)
    report.update(kept=best, history=history, log=log, seconds=spent)
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "report": report}, str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"kept step {best['step']}: {best}", flush=True)
    print(f"seconds: {({k: round(v) for k, v in spent.items()})}, {time.time() - started:.0f} in all", flush=True)
    if args.export:
        title = args.title or f"{args.export}: {args.base} を E2E で追加学習（{args.parts}、{out.name}）"
        print(f"exported {train.export_step(model, args.export, args.base, title)}", flush=True)


def main():
    argv = sys.argv[1:]
    cut_at = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("check", "time", "train"))
    ap.add_argument("--eager", action="store_true", help="train: the fixed-shape step without the graph")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fuse", action="store_true",
                    help="the plant's and the motor model's step and the flute as fused TorchScript functions (fewer GPU kernels)")
    ap.add_argument("--skip-before", action="store_true", help="train: no evaluation before the first step (use with --keep-last)")
    ap.add_argument("--same-noise", action="store_true",
                    help="train: the microphone's noise drawn step by step as Step9.play draws it (slower; the default draws it at once)")
    ap.add_argument("--batch", type=int, default=0, help="check, time: songs a step (default 8); train: the training's own --batch")
    ap.add_argument("--ticks", type=int, default=0, help="the fixed length in ticks (default: lead + the data's longest song + tail)")
    ap.add_argument("--repeat", type=int, default=5, help="time: steps measured of each kind")
    ap.add_argument("--no-graph", action="store_true", help="on cuda: the fixed-shape step eagerly only")
    ap.add_argument("--no-reference", action="store_true", help="time: skip the reference step (it is slow)")
    ap.add_argument("--inexact", action="store_true",
                    help="check, with the upstream: the play on the step's own recall (it differs from Step9's by rounding, "
                         "which the play amplifies) instead of on Step9's values")
    ap.add_argument("--jitter", type=float, default=0.0,
                    help="check: the fixed step's score moved by noise of this many cents (how far a rounding's difference "
                         "in the score moves the gradient)")
    ap.add_argument("--off-by", type=float, default=0.0,
                    help="check: the fixed step's reference pitch moved by this many cents (the comparison must then differ)")
    mine = ap.parse_args(argv[:cut_at])
    dev = mine.device
    FUSE[0] = mine.fuse
    if mine.mode == "train":
        return train_run(argv[cut_at + 1:], mine)
    mine.batch = mine.batch or 8
    model, args, data = build([*argv[cut_at + 1:], "--device", dev, "--batch", str(mine.batch)])
    parts = [p for p in (args.parts or ",".join(model.parts)).split(",") if p]
    params = model.parameters(parts)
    unsupported(model, args, parts)
    up = upstream_of(model, args)
    plant, B = model.plant, mine.batch
    total = mine.ticks or model.lead + longest(model, data) + model.tail
    cuda = str(dev).startswith("cuda")
    print(f"{dev}: {B} songs, fixed at {total} ticks ({total * model.k} steps of 10 ms), parts {parts}, "
          f"{sum(q.numel() for q in params)} weights learn", flush=True)
    rng = np.random.default_rng(args.seed + 1)
    gen = torch.Generator(dev).manual_seed(args.seed)

    if mine.mode == "check":
        chosen = draw(model, data, args, rng, B)
        state = gen.get_state()
        captured = None
        if cuda and not mine.no_graph:                   # the graph first: a step played before it on the default
            rigs = rigs_around(model.twin, B, args.spread, gen)     # stream leaves nodes the capture refuses
            S = prepare(model, chosen, rigs, gen, plant, total, up)
            if up and not mine.inexact:
                X = prepare(model, chosen, rigs, torch.Generator(dev).manual_seed(0), plant, total)
                S["exact.in_c"], S["exact.soft"] = X["in_c"], X["a_voice"] if model.soft_voice else X["v_voice"]
            g = Graphed(model, {k: v.clone() for k, v in S.items()}, plant, args, params)
            st = {k: v.clone() for k, v in g.step(S).items()}
            captured = (st, grads(params), g.capture_seconds)
            gen.set_state(state)
        # the reference: Step9.play as the training calls it
        rigs = rigs_around(model.twin, B, args.spread, gen)
        for q in params:
            q.grad = None
        pitch, ref_c, keep, _, _, _, mem, stats = model.play(chosen, rigs, gen, plant, train=True, truncate=args.truncate,
                                                             voice_weight=args.voice_weight)
        if args.memory_weight:
            lm = memory_loss(*mem)
            stats["organ"] = float(lm)
            (args.memory_weight * (F.relu(lm - args.memory_floor) if args.memory_floor else lm)).backward()
        del mem
        ref = grads(params)
        each = {part: grads(model.part(part)) for part in parts}
        hit = (((pitch - ref_c).abs() <= 25) & keep).sum().item() / max(keep.sum().item(), 1)
        print(f"reference   play {stats['play']:.6f} voice {stats['voice']:.6f} effort {stats.get('effort', 0):.6f} "
              f"organ {stats.get('organ', 0):.6f} hit {hit:.4f}  ({pitch.shape[1]} ticks)", flush=True)
        # the fixed-shape step, the same random numbers
        for name, length in (("fixed, same length", pitch.shape[1]), (f"fixed, padded to {total}", total)):
            gen.set_state(state)
            rigs = rigs_around(model.twin, B, args.spread, gen)
            S = prepare(model, chosen, rigs, gen, plant, length, up)
            S["ref_c"] = S["ref_c"] + mine.off_by
            if up and not mine.inexact:                  # the play is chaotic: a rounding's difference in the score
                X = prepare(model, chosen, rigs, torch.Generator(dev).manual_seed(0), plant, length)    # moves the
                S["exact.in_c"] = X["in_c"]                                                              # gradient
                S["exact.soft"] = X["a_voice"] if model.soft_voice else X["v_voice"]
            if mine.jitter and "in_c" in S:
                S["in_c"] = S["in_c"] + mine.jitter * torch.randn(S["in_c"].shape, generator=torch.Generator().manual_seed(1)).to(dev)
            for q in params:
                q.grad = None
            st = fixed_step(model, S, plant, args, params)
            print(f"{name:24s} play {float(st['play']):.6f} voice {float(st['voice']):.6f} effort {float(st['effort']):.6f} "
                  f"organ {float(st.get('organ', 0)):.6f} hit {float(st['hit']):.4f}  gradient against the reference: "
                  f"{compare(ref, grads(params))}", flush=True)
            for part in parts:
                c = compare(each[part], grads(model.part(part)))
                print(f"    {part:9s} cosine {c['cosine']:.9f} largest difference {c['max_diff_over_max']:.2e} "
                      f"norms {c['norm_a']:.6g} {c['norm_b']:.6g}", flush=True)
        if captured:
            st, got, seconds = captured
            print(f"{'graph, padded':24s} play {float(st['play']):.6f} voice {float(st['voice']):.6f} effort {float(st['effort']):.6f} "
                  f"organ {float(st.get('organ', 0)):.6f} hit {float(st['hit']):.4f}  gradient against the reference: "
                  f"{compare(ref, got)}  (captured in {seconds:.1f} s)", flush=True)
        return

    # time: the same number of steps of each kind, every one with new songs, rigs and noise
    def clock(step, n):
        took = []
        for _ in range(n):
            sync(dev); t = time.time(); step(); sync(dev); took.append(time.time() - t)
        return took

    start = copy.deepcopy(model.state())
    rate = args.reset_lr

    def reference():
        chosen = draw(model, data, args, rng, B)
        rigs = rigs_around(model.twin, B, args.spread, gen)
        opt.zero_grad(set_to_none=True)
        *_, mem, _ = model.play(chosen, rigs, gen, plant, train=True, truncate=args.truncate, voice_weight=args.voice_weight)
        if args.memory_weight:
            (args.memory_weight * memory_loss(*mem)).backward()
        del mem
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

    split = {"prepare": [], "step": []}

    def fresh():
        sync(dev); t = time.time()
        chosen = draw(model, data, args, rng, B)
        rigs = rigs_around(model.twin, B, args.spread, gen)
        out = prepare(model, chosen, rigs, gen, plant, total, up)
        sync(dev); split["prepare"].append(time.time() - t)
        return out

    def eager():
        S = fresh()
        opt.zero_grad(set_to_none=True)
        fixed_step(model, S, plant, args, params, opt)

    report = {}
    if not mine.no_reference:
        opt = torch.optim.Adam(params, rate)
        report["reference"] = clock(reference, mine.repeat)
        print(f"reference (Step9.play, batch's own length): {np.round(report['reference'], 2)} s", flush=True)
        model.load(start)
    opt = torch.optim.Adam(params, rate)
    report["fixed eager"] = clock(eager, mine.repeat)
    print(f"fixed-shape step, eager: {np.round(report['fixed eager'], 2)} s (of which preparing {np.round(split['prepare'], 2)})", flush=True)
    model.load(start)
    if cuda and not mine.no_graph:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        opt = torch.optim.Adam(params, rate, capturable=True)
        S = {k: v.clone() for k, v in fresh().items()}
        g = Graphed(model, S, plant, args, params, opt)
        split["prepare"].clear()
        report["graph"] = clock(lambda: g.step(fresh()), mine.repeat)
        print(f"graph replayed: {np.round(report['graph'], 3)} s (of which preparing {np.round(split['prepare'], 3)}); "
              f"captured in {g.capture_seconds:.1f} s; GPU memory held {(torch.cuda.memory_allocated() - before) / 2 ** 30:.2f} GB, "
              f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB; play {float(g.stats['play']):.4f} hit {float(g.stats['hit']):.3f}",
              flush=True)
    med = {k: float(np.median(v)) for k, v in report.items()}
    print("median seconds a step:", {k: round(v, 3) for k, v in med.items()}, flush=True)


if __name__ == "__main__":
    main()
