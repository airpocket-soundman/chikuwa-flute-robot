"""PC: step9 - step8r4 learnt end to end, with the gradient through every part it can reach.

    python scripts/yamabiko_step9_train.py --out runs/step9/s9_01 --export step9a            # every part
    python scripts/yamabiko_step9_train.py --out runs/step9/s9f_01 --parts memory,key,hold,actuator --export step9f

The parts of step8r4 joined in PyTorch as step8 runs them (scripts/yamabiko_step8_e2e.py's ``Recall``: the memory
written with the ear's codes, read back over the song, the key by the key network alone, the rests held by the
gated cell; then the actuator and the valve every tick in closed loop on rigs drawn around the twin, hearing the
flute through the ear on its rendered sound), and they learn from the play alone:

* the pitch the flute gave against the rule's score of the whistle on the settled note time (what
  ``yamabiko_step8_sim.py`` scores), and
* whether the air flowed when the score sounds (``--voice-weight``): the valve's part of the task.  The valve's
  0/1 stays at the hardware; it learns from the open probability the air follows.
* ``--memory-weight``: the memory's own loss (the rule's score) added, 0 by default - with it the interface
  between the memory and the actuator is pinned to the score's cents, without it the parts may agree on another.

What carries a gradient (``--parts``): memory (the write and read networks), key, hold, actuator, valve.  With
``--hearing-grad`` the gradient also flows from what is heard back through the ear (its weights as they are) and
the rendered sound to the pitch the flute emitted: the actuator learns how what it does changes what it will
hear.  The ear's own weights stay as they are here (its codes of the listened whistle are computed once; training
the ear needs the audio and is the next step).

The play is cut into windows of ``--truncate`` ticks: each window's loss is backpropagated when the window ends
and the plant's, the networks' and the hearing's states are then cut from the graph (truncated backpropagation
through time, docs/step8.md: through a whole song the gradient's norm reached 100-600).  The score's path from the
memory into every window is never cut: the memory, key and hold get every window's gradient.

Logged: the play loss, the hit on the batch, every part's gradient norm; at every evaluation every part's relative
weight change since the start.  Scored on held-out whistles (synthetic and the rig's held-out takes) on fixed rigs;
the best is kept.  ``--export NAME`` writes models/NAME/ (``--base``'s folder with the new memory, actuator and
valve runtimes, and its ONNX graph).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko import physical_plant as pp  # noqa: E402
from flute_rl.yamabiko.features import ticks  # noqa: E402
from flute_rl.yamabiko.nn_performer import NNTwinPerformer  # noqa: E402
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig, listener_for  # noqa: E402
from flute_rl.yamabiko.residual_numpy import export_nn, export_valve  # noqa: E402
from flute_rl.yamabiko.score_memory import MemoryConfig, export, torch_model  # noqa: E402
from flute_rl.yamabiko.step8 import HOMING_STEPS, LEAD_STEPS, TAIL_STEPS  # noqa: E402
from flute_rl.yamabiko.valve_nn import ValveNN  # noqa: E402
from yamabiko_memory_train import at_tick, batch as make_batch, load_ear, make, real_items  # noqa: E402
from yamabiko_step8_e2e import HOLDOUT, Recall, cut, laid_out, layers_to, memory_loss, settled  # noqa: E402
from yamabiko_twin_finetune import load_twin, repeat, rigs_around  # noqa: E402

PARTS = ("memory", "key", "hold", "actuator", "valve")
AHEAD = 4            # ticks: the shortcut also gives the score's code this far ahead


class Residual(nn.Module):
    """x + MLP(LayerNorm(x)): one pre-LayerNorm residual block."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.body = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x):
        return x + self.body(self.norm(x))


class Shortcut(torch.nn.Module):
    """step9's shortcuts: the actuator and the valve also read, past the score's cents and the ear's pitch, what
    those were made from - the memory's decoder's last hidden layer at this instant and ``AHEAD`` ticks on, and the
    ear's code of the frame just heard.  Each through a layer norm and a linear layer that starts at zero, added
    before the tanh of the reader's input layer: at the start the model is the base, the learning opens them."""

    def __init__(self, score, heard, actuator, valve):
        super().__init__()
        self.norm_score, self.norm_heard = torch.nn.LayerNorm(score), torch.nn.LayerNorm(heard)
        self.a = torch.nn.Linear(2 * score + heard, actuator, bias=False)
        self.v = torch.nn.Linear(2 * score + heard, valve, bias=False)
        torch.nn.init.zeros_(self.a.weight); torch.nn.init.zeros_(self.v.weight)

    def forward(self, now, ahead, heard):
        z = torch.cat([self.norm_score(now), self.norm_score(ahead), self.norm_heard(heard)], 1)
        return self.a(z), self.v(z)


class Free(torch.nn.Module):
    """step11h's free signals: beside the fixed numbers the memory hands over (pitch, voice), ``n`` signals with no
    meaning given - a new output layer on the memory's decoder's last hidden layer (small random weights, tanh),
    read by the actuator and the valve at this instant and ``AHEAD`` ticks on through new input weights that start
    at zero, added before the tanh of the reader's input layer.  At the start the model is the one without them
    (the readers' weights are zero) and the readers get a gradient at the first step (the sender is not zero)."""

    def __init__(self, hidden, n, actuator, valve, seed):
        super().__init__()
        kept = torch.random.get_rng_state()          # its own draw: the other parts' draws stay as without it
        torch.manual_seed(seed)
        self.send = torch.nn.Linear(hidden, n)
        torch.random.set_rng_state(kept)
        self.a = torch.nn.Linear(2 * n, actuator, bias=False)
        self.v = torch.nn.Linear(2 * n, valve, bias=False)
        torch.nn.init.zeros_(self.a.weight); torch.nn.init.zeros_(self.v.weight)

    def signals(self, hidden):
        return torch.tanh(self.send(hidden))

    def forward(self, now, ahead):
        z = torch.cat([now, ahead], 1)
        return self.a(z), self.v(z)


class Paths(torch.nn.Module):
    """step12's candidate paths: more ways for what one organ has to reach another, each through new weights that
    start at zero (the model is the one without them until the learning opens one), each a part of its own
    (``p_<name>``: its own rate, its own gradient norm, its own closing test).

    ear    the ear's code of the frame just heard -> the actuator and the valve (before their input layers' tanh)
    ahead  the score 8 and 16 ticks on (pitch against now's, voice) -> the actuator and the valve
    cross  the valve's state -> the actuator, the actuator's state -> the valve (the tick before's)
    drift  the heard pitch's error against the score, summed slowly (about 0.2 s and 2 s) -> the actuator and the valve
    key    the memory's decoder's hidden layer, averaged over the song listened -> cents added to the whole score
    """
    NAMES = ("ear", "ahead", "cross", "drift", "key")

    def __init__(self, names, memory, code, actuator, valve, normalize):
        super().__init__()
        self.normalize = [normalize]
        self.closed = set()

        def zero(d, out):
            layer = torch.nn.Linear(d, out, bias=False)
            torch.nn.init.zeros_(layer.weight)
            return layer

        made = {}
        for name in names:
            if name not in self.NAMES:
                raise SystemExit(f"--paths: {name} is not one of {self.NAMES}")
            if name == "key":
                made[name] = torch.nn.ModuleDict({"k": zero(memory, 1)})
            elif name == "cross":
                made[name] = torch.nn.ModuleDict({"a": zero(valve, actuator), "v": zero(actuator, valve)})
            else:
                d = code if name == "ear" else 4
                made[name] = torch.nn.ModuleDict({"a": zero(d, actuator), "v": zero(d, valve)})
        self.p = torch.nn.ModuleDict(made)

    def on(self, name):
        return name in self.p and name not in self.closed

    def any_tick(self):
        return any(self.on(n) for n in ("ear", "ahead", "cross", "drift"))

    def begin(self, B, device, dtype):
        return {"sum": torch.zeros(B, 4, device=device, dtype=dtype)}

    @staticmethod
    def cut(ps):
        return {k: v.detach() for k, v in ps.items()}

    def key(self, hidden, mask):
        """(B,) cents added to the whole song's score."""
        pool = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return 5.0 * self.p["key"]["k"](pool)[:, 0]     # (5 cents a unit: Adam moves each of the 256 weights by its rate a
                                                        # step, and at 100 the whole song was 20 cents off after two steps)

    def tick(self, t, T, c, v, heard, valid, fast, h, code, ps):
        """What the paths add before the tanh of the actuator's and the valve's input layers at tick ``t``."""
        da, dv = [], []
        if self.on("ear") and code is not None:
            z = F.layer_norm(code, code.shape[-1:])
            da.append(self.p["ear"]["a"](z)); dv.append(self.p["ear"]["v"](z))
        if self.on("ahead"):
            t8, t16 = min(t + 8, T - 1), min(t + 16, T - 1)
            z = torch.stack([(c[:, t8] - c[:, t]) / 1200.0, (c[:, t16] - c[:, t]) / 1200.0, v[:, t8], v[:, t16]], 1)
            da.append(self.p["ahead"]["a"](z)); dv.append(self.p["ahead"]["v"](z))
        if self.on("cross"):
            da.append(self.p["cross"]["a"](h)); dv.append(self.p["cross"]["v"](fast))
        if self.on("drift"):
            e = (self.normalize[0](heard) - self.normalize[0](c[:, t])) * valid
            i = ps["sum"]
            i = torch.stack([.9 * i[:, 0] + .1 * e, .99 * i[:, 1] + .01 * e, .9 * i[:, 2] + .1 * valid, .99 * i[:, 3] + .01 * valid], 1)
            ps["sum"] = i
            da.append(self.p["drift"]["a"](i)); dv.append(self.p["drift"]["v"](i))
        return (sum(da) if da else None), (sum(dv) if dv else None)


class Wiring(torch.nn.Module):
    """step12: the wires between the organs as weights that learn.  Every tick the organs' outputs lie on one bus -
    the score's pitch and voice at the look-ahead ticks (the memory), the heard pitch (times its validity), the
    validity, and the score's pitch now and the heard pitch once more times the validity (the ear), the motor's command of the tick before (the
    actuator), the valve's command of the tick before (the valve), the play before (the record) - and the actuator's
    and the valve's input vectors are linear maps of the whole bus (the valve's also of this tick's motor command).
    The organs themselves are as they are.  ``wired``: the maps that give the organs exactly the inputs they were
    built with (the gap is the bus's score now minus the heard pitch, both times the validity); ``zero`` and ``random``: no wire is given.
    New against the built wiring: the valve's command to the actuator, the record and the motor's last command to
    the valve."""

    def __init__(self, actuator, valve, normalize, init="wired", seed=0, inner=""):
        super().__init__()
        ca = actuator.config
        # --wiring-inner: the organs' own states of the tick before (the actuator's and the valve's GRU states) on the
        # bus as well, through maps of their own that start at zero (ia, iv); "mixed": the same signals of another
        # song of the batch (the row before) - as many wires with the same values, without what they say of this song
        self.inner, self.mixed, self.rows = bool(inner), inner == "mixed", None
        if self.inner:
            e = actuator.cell.weight_hh.shape[1] + valve.cell.weight_hh.shape[1]
            self.ia = torch.nn.Linear(e, actuator.inp.weight.shape[1], bias=False)
            self.iv = torch.nn.Linear(e, valve.inp.weight.shape[1], bias=False)
            with torch.no_grad():
                self.ia.weight.zero_(); self.iv.weight.zero_()
        self.window, self.look, self.normalize = tuple(ca.window), tuple(ca.prev_look), [normalize]
        if not (ca.twin_free and ca.prev_play) or ca.positions or ca.song_slot or ca.current or ca.rig_memory:
            raise SystemExit("--wiring: for an actuator with the play before, without the twin's state and the other extras")
        w, l = len(self.window), len(self.look)
        self.names = ([f"pitch+{k}" for k in self.window] + [f"voice+{k}" for k in self.window]
                      + ["heard", "valid", "pitch*valid", "heard*valid", "motor-1", "valve-1"]
                      + [f"err+{k}" for k in self.look] + [f"had+{k}" for k in self.look] + [f"cmd+{k}" for k in self.look] + ["has"])
        n = len(self.names)
        fa, fv = actuator.inp.weight.shape[1], valve.inp.weight.shape[1]
        self.a = torch.nn.Linear(n, fa, bias=False)
        self.v = torch.nn.Linear(n + 1, fv, bias=False)             # the last column: this tick's motor command
        A, V = torch.zeros(fa, n), torch.zeros(fv, n + 1)
        at = {name: i for i, name in enumerate(self.names)}
        for i in range(w):                                          # the actuator's inputs as NNTwinPerformer.features lays them
            A[i, at[f"pitch+{self.window[i]}"]] = 1; A[w + i, at[f"voice+{self.window[i]}"]] = 1
        o = 2 * w
        A[o, at["heard"]] = 1; A[o + 1, at["valid"]] = 1
        A[o + 2, at["pitch*valid"]] = 1; A[o + 2, at["heard*valid"]] = -1
        A[o + 3, at["motor-1"]] = 1; A[o + 4, at["voice+0"]] = 1
        o += 5
        for j, name in enumerate(("err", "had", "cmd")):
            for i in range(l):
                A[o + j * l + i, at[f"{name}+{self.look[i]}"]] = 1
        A[o + 3 * l, at["has"]] = 1
        if valve.config.twin_free is False or fv != 2 * w + 5 or o + 3 * l + 1 != fa:
            raise SystemExit("--wiring: the organs' inputs are not laid out as expected")
        for i in range(w):                                          # the valve's as ValveNN.features
            V[i, at[f"pitch+{self.window[i]}"]] = 1; V[w + i, at[f"voice+{self.window[i]}"]] = 1
        o = 2 * w
        V[o, at["heard"]] = 1; V[o + 1, at["valid"]] = 1
        V[o + 2, at["pitch*valid"]] = 1; V[o + 2, at["heard*valid"]] = -1
        V[o + 3, n] = 1; V[o + 4, at["valve-1"]] = 1
        self.register_buffer("built_a", A.clone()); self.register_buffer("built_v", V.clone())
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            if init == "wired":
                self.a.weight.copy_(A); self.v.weight.copy_(V)
            elif init == "zero":
                self.a.weight.zero_(); self.v.weight.zero_()
            else:                                                   # random: as many wires' worth of weight, anywhere
                for lin, built in ((self.a, A), (self.v, V)):
                    lin.weight.copy_(torch.randn(built.shape, generator=g) * float(built.pow(2).mean().sqrt()))

    def bus(self, cents, voice, t, heard, valid, pwm, prev_open, song, fast=None, h=None):
        n = self.normalize[0]; steps = cents.shape[1]; dtype = cents.dtype
        ids = [min(t + k, steps - 1) for k in self.window]
        look = [min(t + k, steps - 1) for k in self.look]
        v = valid.to(dtype)
        hn = n(heard) * v                               # the heard pitch counts as far as it is valid (twice in the gap,
        now = torch.stack([hn, v, n(cents[:, t]) * v, hn * v, pwm, prev_open], 1)       # as the organs were built)
        out = [n(cents[:, ids]), voice[:, ids].to(dtype), now,
               song["err"][:, look], song["valid"][:, look], song["pwm"][:, look], song["has"][:, None]]
        if self.inner:
            x = torch.cat([fast, h], 1).to(dtype)
            if self.rows is not None:                   # in a herd: the members that mix, row by row
                x = torch.where(self.rows[:, None], x.roll(1, 0), x)
            elif self.mixed:
                x = x.roll(1, 0)
            out.append(x)
        return torch.cat(out, 1)

    def inputs_a(self, bus):
        n = len(self.names)
        return self.a(bus[:, :n]) + self.ia(bus[:, n:]) if self.inner else self.a(bus)

    def inputs_v(self, bus, pwm):
        n = len(self.names)
        if self.inner:
            return self.v(torch.cat([bus[:, :n], pwm[:, None]], 1)) + self.iv(bus[:, n:])
        return self.v(torch.cat([bus, pwm[:, None]], 1))


class MemWiring(torch.nn.Module):
    """step12: the wires between the memory's reading, the hold and the key as maps that learn (the organs and the
    superposed memory itself stay).  Three buses, each a stage further: (1) the read pitch x = (raw - mid) / half (mid: the middle of the score's range),
    the read voice l = logit / 4 (cut at p = 1e-4) and its probability p -> the hold's two gate inputs and the
    pitch it holds; (2) + the held pitch -> the key's pitch stream and its weights' stream (the key takes the
    weights to the fourth power, cut to 0 .. 1); (3) + the key (cents / half, the same at every instant) -> the
    pitch out ((cents - mid) / half) and the voice out (logit / 4).  ``built_*`` are the wires as built by hand
    (7 of 27: the play is the base's up to the cut of the voice's logit); ``init``: wired | zero | random (the
    built wiring's scale).  ``inner``: the memory's last hidden layer on every bus through maps of their own from
    zero.  For step8r3's own start of the hold (profile start_fill false)."""

    def __init__(self, hidden, init="wired", seed=0, inner=False):
        super().__init__()
        self.h, self.k, self.o = (torch.nn.Linear(n, m, bias=False) for n, m in ((3, 3), (4, 2), (5, 2)))
        bh, bk, bo = torch.zeros(3, 3), torch.zeros(2, 4), torch.zeros(2, 5)
        bh[0, 1] = bh[1, 2] = bh[2, 0] = 1.0           # gate <- l, p; the held pitch <- x
        bk[0, 0] = bk[1, 2] = 1.0                       # the key's pitch <- x, its weights <- p
        bo[0, 3] = bo[0, 4] = bo[1, 1] = 1.0            # pitch out <- held + key; voice out <- l
        for name, b in (("h", bh), ("k", bk), ("o", bo)):
            self.register_buffer(f"built_{name}", b)
        kept = torch.random.get_rng_state()
        torch.manual_seed(seed)
        with torch.no_grad():
            for lin, b in ((self.h, bh), (self.k, bk), (self.o, bo)):
                if init == "wired":
                    lin.weight.copy_(b)
                elif init == "zero":
                    lin.weight.zero_()
                else:                                   # random: the built wiring's root mean square
                    lin.weight.copy_(torch.randn_like(b) * b.pow(2).mean().sqrt())
        torch.random.set_rng_state(kept)
        self.inner = bool(inner)
        if self.inner:
            self.ih, self.ik, self.io = (torch.nn.Linear(hidden, m, bias=False) for m in (3, 2, 2))
            for lin in (self.ih, self.ik, self.io):
                torch.nn.init.zeros_(lin.weight)

    def forward(self, recall, raw, vlog, hidden, mask, keys=None):
        """``keys``: every song's key at once (yamabiko_step9_graph.keys), instead of ``Recall.key`` song by song."""
        from flute_rl.yamabiko.score_memory import RAW_HALF
        RAW_MID = (recall.low + recall.high) / 2     # the pitches about the score's range's middle: no wire is inside it
        p = torch.sigmoid(vlog)
        pc = p.clamp(1e-4, 1 - 1e-4)
        s = torch.stack([(raw - RAW_MID) / RAW_HALF, torch.log(pc / (1 - pc)) / 4, p], -1)
        u = self.h(s) + (self.ih(hidden) if self.inner else 0)
        g = torch.sigmoid(recall.hold(u[..., :2])[..., 0]).clamp(1e-4, 1 - 1e-4)
        h = torch.zeros_like(raw[:, 0]); w = torch.zeros_like(h)
        hs = []
        for t in range(raw.shape[1]):
            h = g[:, t] * u[:, t, 2] + (1 - g[:, t]) * h
            w = g[:, t] + (1 - g[:, t]) * w
            hs.append(h / w.clamp_min(1e-6))
        s = torch.cat([s, torch.stack(hs, 1)[..., None]], -1)
        u = self.k(s) + (self.ik(hidden) if self.inner else 0)
        n = mask.sum(1).long()
        if keys is not None:
            shift = keys(recall, RAW_MID + RAW_HALF * u[..., 0], u[..., 1].clamp(0, 1), mask)
        else:
            shift = torch.stack([recall.key(RAW_MID + RAW_HALF * u[b, :n[b], 0], u[b, :n[b], 1].clamp(0, 1)) for b in range(len(n))])
        s = torch.cat([s, (shift / RAW_HALF)[:, None, None].expand(-1, s.shape[1], 1)], -1)
        u = self.o(s) + (self.io(hidden) if self.inner else 0)
        cents = torch.clamp(RAW_MID + RAW_HALF * u[..., 0], recall.low, recall.high)
        vout = 4 * u[..., 1]
        return cents, torch.sigmoid(vout), raw, vout


class Step9:
    def __init__(self, args, dev):
        self.dev, self.args = dev, args
        base = ROOT / "models" / args.base
        self.profile = json.loads((base / "profile.json").read_text(encoding="utf-8"))
        arrays = dict(np.load(base / self.profile["memory_runtime"]))
        ck = torch.load(args.memory, map_location=dev, weights_only=False)
        self.tf = ck["config"].get("arch") == "tf"  # a Transformer memory under the base's key, hold, actuator and valve
        if self.tf:
            from flute_rl.yamabiko.tf_memory import TFMemoryConfig, torch_model as tf_model
            memory = tf_model(TFMemoryConfig(**ck["config"])).to(dev)
        else:
            memory = torch_model(MemoryConfig(**ck["config"])).to(dev)
        memory.load_state_dict(ck["state_dict"])
        mine = {} if self.tf else export(memory)    # the checkpoint must be the base's memory
        off = [k for k in mine if k in arrays and not np.allclose(mine[k], arrays[k], atol=1e-6)]
        if off:
            raise SystemExit(f"{args.memory} is not {args.base}'s memory: {off[:4]}")
        self.memory_arrays = arrays
        self.recall = Recall(memory, arrays).to(dev)
        self.recall.fill_start = self.profile.get("start_fill") is not False
        twin, temp_c, plant_name = load_twin(args.twin, dev)
        self.twin = twin
        extra = {"temp_c": temp_c} if temp_c else {}
        extra["motor_masking"] = 0.0                # the motor's noise is in the sound
        self.plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, soft_deadband=args.soft_deadband, **extra),
                                              wall_gradient=True)
        self.eval_plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, **extra))
        self.actuator = NNTwinPerformer.from_checkpoint(torch.load(args.actuator, map_location=dev, weights_only=False),
                                                        self.eval_plant, dev)
        wide = int(getattr(args, "actuator_hidden", 0) or 0)
        if wide and wide != self.actuator.config.hidden:        # --actuator-hidden: the same actuator, wider, from random
            import dataclasses
            self.actuator = NNTwinPerformer(self.eval_plant,
                                            dataclasses.replace(self.actuator.config, hidden=wide)).to(dev)
        self.deep_zero = bool(getattr(args, "actuator_deep_zero", False))
        deep = int(getattr(args, "actuator_deep", 0) or 0)
        if deep:                                    # step11d: residual blocks (pre-LayerNorm) between the cell and the head
            h = self.actuator.config.hidden
            self.actuator.head = nn.Sequential(*[Residual(h) for _ in range(deep)], *self.actuator.head).to(dev)
        self.valve = ValveNN.from_checkpoint(torch.load(args.valve, map_location=dev, weights_only=False),
                                             self.eval_plant.config.normalize, dev)
        vwide = int(getattr(args, "valve_hidden", 0) or 0)
        if vwide and vwide != self.valve.config.hidden:         # --valve-hidden: the same valve inside a wider one
            import dataclasses
            import yamabiko_step12_units as units
            kept = {k: v.detach().clone() for k, v in self.valve.state_dict().items()}
            self.valve = ValveNN(self.eval_plant.config.normalize, dataclasses.replace(self.valve.config, hidden=vwide)).to(dev)
            units.embed(self.valve, kept)
        self.k = self.actuator.config.tick
        self.lead, self.tail = ticks(LEAD_STEPS, self.k), ticks(TAIL_STEPS, self.k)
        self.run, self.back = args.run_steps // self.k, -(-15 // self.k)
        self.soft_voice = bool(self.profile.get("soft_voice"))
        self.soft_valve = bool(self.profile.get("soft_valve"))
        self.shortcut = None
        if getattr(args, "shortcut", False):
            from yamabiko_memory_train import load_ear
            self.shortcut = Shortcut(memory.config.d if self.tf else memory.config.hidden, load_ear(args.ear, dev).config.hidden,
                                     self.actuator.config.hidden, self.valve.config.hidden).to(dev)
        self.free = None
        if int(getattr(args, "free", 0) or 0):          # step11h (not with the Transformer memory or --shortcut)
            self.free = Free(memory.config.hidden, int(args.free), self.actuator.config.hidden,
                             self.valve.config.hidden, args.seed + 200).to(dev)
        self.paths = None
        names = [n for n in (getattr(args, "paths", "") or "").split(",") if n]
        if names:                                       # step12 (not with the Transformer memory or --shortcut)
            ear = getattr(listener_for(self.plant.config), "ear", None)
            self.paths = Paths(names, memory.config.hidden, ear.config.hidden if ear is not None else 1,
                               self.actuator.config.hidden, self.valve.config.hidden, self.eval_plant.config.normalize).to(dev)
            self.paths.closed = {n for n in (getattr(args, "paths_closed", "") or "").split(",") if n}
        self.wiring = None
        if getattr(args, "wiring", ""):                 # step12: the wires between the organs learn
            self.wiring = Wiring(self.actuator, self.valve, self.eval_plant.config.normalize, args.wiring, args.seed + 400,
                                 getattr(args, "wiring_inner", "")).to(dev)
        self.mem_wiring = bool(getattr(args, "mem_wiring", ""))
        if self.mem_wiring:                             # step12: the wires inside the memory's side learn
            if self.tf or not self.recall.key_full or self.recall.fill_start:
                raise SystemExit("--mem-wiring: for the superposed memory with the whole key from its network and the hold's own start")
            self.recall.wires = MemWiring(memory.config.hidden, args.mem_wiring, args.seed + 500,
                                          getattr(args, "mem_wiring_inner", "") == "on").to(dev)
        self.parts = (PARTS + (("shortcut",) if self.shortcut is not None else ()) + (("free",) if self.free is not None else ())
                      + tuple(f"p_{n}" for n in names) + (("wiring",) if self.wiring is not None else ())
                      + (("inner",) if self.wiring is not None and self.wiring.inner else ())
                      + (("mwiring",) if self.mem_wiring else ()) + (("minner",) if self.mem_wiring and self.recall.wires.inner else ()))
        self.start = {p: [q.detach().clone() for q in self.part(p)] for p in self.parts}

    def modules(self):
        m = {"memory": self.recall.memory, "key": self.recall.keynet, "hold": self.recall.hold,
             "actuator": self.actuator, "valve": self.valve}
        if self.shortcut is not None:
            m["shortcut"] = self.shortcut
        if self.free is not None:
            m["free"] = self.free
        if self.paths is not None:
            m.update({f"p_{n}": q for n, q in self.paths.p.items()})
        if self.wiring is not None:
            m["wiring"] = torch.nn.ModuleList([self.wiring.a, self.wiring.v])
            if self.wiring.inner:                       # the maps from the organs' states: a part of their own
                m["inner"] = torch.nn.ModuleList([self.wiring.ia, self.wiring.iv])
        if self.mem_wiring:
            w = self.recall.wires
            m["mwiring"] = torch.nn.ModuleList([w.h, w.k, w.o])
            if w.inner:
                m["minner"] = torch.nn.ModuleList([w.ih, w.ik, w.io])
        return m

    def actuator_width(self, live, woken=None, seed=0):
        """step12 (G2): the actuator's width as the number of its living units.  A unit whose incoming and outgoing
        weights are all zero stays at zero and gets no gradient (the cell's and the layers' units are zero at zero
        input), so a width-256 actuator with ``live`` units alive is one of that width.  ``woken`` None: the units
        from ``live`` on are put to zero (after --reset).  ``woken`` = the width before: the units woken..live get
        incoming weights drawn afresh (uniform +-1/sqrt(live), as PyTorch draws them) and outgoing weights of zero -
        the play is the same as before to the last digit, and the new units learn from the first step."""
        a = self.actuator; h = a.config.hidden; g = torch.Generator().manual_seed(seed)
        inp, cell, h0, h1 = a.inp, a.cell, a.head[-3], a.head[-1]
        with torch.no_grad():
            if woken is not None:
                new = slice(woken, live)
                def draw(*shape):
                    return ((torch.rand(*shape, generator=g) * 2 - 1) / live ** .5).to(inp.weight)
                inp.weight[new] = draw(live - woken, inp.weight.shape[1]); inp.bias[new] = draw(live - woken)
                for k in range(3):                      # the cell's three gates
                    rows = slice(k * h + woken, k * h + live)
                    for w in (cell.weight_ih, cell.weight_hh):
                        w[rows, :live] = draw(live - woken, live)
                        w[k * h:k * h + woken, new] = 0.0
                    cell.bias_ih[rows] = draw(live - woken); cell.bias_hh[rows] = draw(live - woken)
                h0.weight[new, :live] = draw(live - woken, live); h0.bias[new] = draw(live - woken)
                h0.weight[:woken, new] = 0.0
                h1.weight[:, new] = 0.0
            dead = slice(live, h)
            inp.weight[dead] = 0.0; inp.bias[dead] = 0.0
            for k in range(3):
                rows = slice(k * h + live, (k + 1) * h)
                for w in (cell.weight_ih, cell.weight_hh):
                    w[rows] = 0.0; w[:, dead] = 0.0
                cell.bias_ih[rows] = 0.0; cell.bias_hh[rows] = 0.0
            h0.weight[dead] = 0.0; h0.weight[:, dead] = 0.0; h0.bias[dead] = 0.0
            h1.weight[:, dead] = 0.0
            for m in ([self.free] if self.free is not None else []) + (list(self.paths.p.values()) if self.paths is not None else []):
                if hasattr(m, "a") and m.a.weight.shape[0] == h:        # the paths' receivers in the actuator
                    m.a.weight[dead] = 0.0
        print(f"actuator: {live} of {h} units alive" + (f" ({woken}..{live} woken, outgoing weights zero)" if woken is not None else ""), flush=True)

    def reset(self, names, seed):
        """Research B: the parts named back to their state before any learning (every layer drawn afresh as
        PyTorch initialises it), the rest as they are; ``drift`` is then measured from the reset weights."""
        torch.manual_seed(seed)
        modules = self.modules()
        for name in names:
            n = 0
            for m in modules[name].modules():
                if m is not modules[name] and hasattr(m, "reset_parameters"):
                    m.reset_parameters(); n += 1
            if self.deep_zero:                       # a residual block starts as the identity
                for m in modules[name].modules():
                    if isinstance(m, Residual):
                        torch.nn.init.zeros_(m.body[-1].weight); torch.nn.init.zeros_(m.body[-1].bias)
            print(f"reset {name}: {n} layers drawn afresh", flush=True)
            self.start[name] = [q.detach().clone() for q in self.part(name)]

    def part(self, name):
        return list(self.modules()[name].parameters())

    def parameters(self, parts):
        for p in self.parts:                         # only the parts named carry a gradient
            for q in self.part(p):
                q.requires_grad_(p in parts)
        return [q for p in parts for q in self.part(p)]

    def grad_norms(self):
        out = {}
        for p in self.parts:
            g = [q.grad for q in self.part(p) if q.grad is not None]
            out[p] = float(torch.sqrt(sum((x.float() ** 2).sum() for x in g))) if g else 0.0
        return out

    def layer_grads(self):
        """Every weight tensor's gradient norm and its size relative to the weights' (``--probe``)."""
        out = {}
        for p, m in self.modules().items():
            for name, q in m.named_parameters():
                g = 0.0 if q.grad is None else float(q.grad.norm())
                out[f"{p}.{name}"] = (g, g / max(float(q.norm()), 1e-12))
        return out

    def drift(self):
        """Every part's weights' change since the start, relative to their size then."""
        out = {}
        for p in self.parts:
            now, then = self.part(p), self.start[p]
            d = sum(float(((a - b) ** 2).sum()) for a, b in zip(now, then))
            n = sum(float((b ** 2).sum()) for b in then)
            out[p] = (d / max(n, 1e-12)) ** .5
        return out

    def play(self, items, rigs, generator, plant, train=False, truncate=50, voice_weight=0.0):
        """Play ``items`` on ``rigs``.  ``train``: every window's loss backpropagated as the window ends (the
        score's graph kept for the next window).  Returns (pitch (B, T), ref_c, keep, air (B, T), ref_v, inside,
        the memory's outputs)."""
        ear, target, voice, mask = make_batch(items, self.dev)
        n = mask.sum(1).long()
        cents, p, raw, vlog = self.recall(ear, mask)
        asked = cents                                   # what the memory's own loss reads: the score before step12's key path
        px = self.paths
        if px is not None and px.on("key"):
            cents = torch.clamp(cents + px.key(self.recall.hidden, mask)[:, None], self.recall.low, self.recall.high)
        truth = getattr(self, "truth", ())              # --truth: parts' outputs swapped for the score (evaluation)
        if truth:
            sung = (voice > .5) & mask.bool()
            if "pitch" in truth:                        # the score's pitch, held through the rests as the hold does
                at = torch.where(sung, torch.arange(sung.shape[1], device=sung.device)[None], -1).cummax(1)[0]
                at = torch.where(at < 0, sung.float().argmax(1)[:, None], at)
                cents = target.gather(1, at)
            elif "key" in truth:                        # the key that fits best: the median error taken out
                err = torch.where(sung, target - cents, torch.nan)
                cents = cents + torch.nan_to_num(err.nanmedian(1)[0])[:, None]
            if "voice" in truth:
                p = sung.to(p.dtype)
        in_c, inside = laid_out(cents, n, self.lead, self.tail)
        in_p, _ = laid_out(p, n, self.lead, self.tail)
        fr = None                                       # step11h: the free signals in the actuator's time
        if self.free is not None and not getattr(self, "free_closed", False):
            T_ = in_c.shape[1]
            at = (torch.arange(T_, device=in_c.device)[None] - self.lead).clamp(min=0)
            at = torch.minimum(at.expand(len(n), -1), n[:, None] - 1)
            fr = self.free.signals(self.recall.hidden)[torch.arange(len(n), device=in_c.device)[:, None], at] * inside[..., None]
        roots = []                                      # train: the windows' gradients gathered where the score
        if train and self.shortcut is None:             # enters the play, and sent back through the memory, the key
            for x in (in_c, in_p):                      # and the hold once at the end (the same sum as a backward
                if x.requires_grad:                     # through them at every window, at a fraction of the time)
                    roots.append((x, x.detach().requires_grad_(True)))
            if roots and roots[0][0] is in_c:
                in_c = roots[0][1]
            if roots and roots[-1][0] is in_p:
                in_p = roots[-1][1]
            if fr is not None and fr.requires_grad:
                roots.append((fr, fr.detach().requires_grad_(True)))
                fr = roots[-1][1]
        in_v = (in_p >= .5) & inside
        in_s = in_p * inside
        ref_c, _ = laid_out(target, n, self.lead, self.tail)
        ref_v, _ = laid_out(voice, n, self.lead, self.tail)
        ref_v = (ref_v > .5) & inside
        keep = settled(ref_c, ref_v, self.run, self.back)
        a_voice = in_s if self.soft_voice else in_v            # what the actuator reads of the voice
        v_voice = in_s if self.soft_valve else in_v            # and the valve
        B, T = in_c.shape; device, dtype = in_c.device, in_c.dtype
        sc = self.shortcut
        if sc is not None:                              # the decoder's hidden layer in the actuator's time
            at = (torch.arange(T, device=device)[None] - self.lead).clamp(min=0)
            at = torch.minimum(at.expand(B, -1), n[:, None] - 1)
            hid = self.recall.hidden[torch.arange(B, device=device)[:, None], at] * inside[..., None]
            code = torch.zeros(B, sc.norm_heard.normalized_shape[0], device=device, dtype=dtype)
        actuator, valve, twin = self.actuator, self.valve, repeat(self.twin, B)
        listener = listener_for(plant.config)
        with torch.no_grad():
            state = plant.initial_state(B, device, dtype)
            state.position = torch.rand(B, generator=generator, device=device, dtype=dtype) * .8
            for _ in range(HOMING_STEPS):
                state = plant.step(state, -torch.ones(B, device=device, dtype=dtype), rigs)
            heard_state = (listener.initial_state(B, device, dtype, generator) if hasattr(listener, "ear")
                           else listener.initial_state(B, device, dtype))
            estimate, fast = actuator.start(B, device, dtype, twin)
        heard = torch.zeros(B, device=device, dtype=dtype)
        valid = torch.zeros(B, device=device, dtype=dtype)
        pwm = torch.zeros(B, device=device, dtype=dtype)
        h = torch.zeros(B, valve.config.hidden, device=device, dtype=dtype)
        queue = [torch.zeros(B, device=device, dtype=dtype) for _ in range(plant.config.valve_delay_steps)]
        prev = torch.zeros(B, device=device, dtype=dtype)
        song = actuator.empty_song(B, T, device, dtype) if actuator.config.prev_play else None
        record = getattr(self, "record", None)          # --practice: the play before of the same songs on the same
        keeping = getattr(self, "keeping", False) and song is not None      # rigs, as step8's practice gave it
        if song is not None and record is not None:
            song = record
            if actuator.config.record_keys and not song.get("recalled"):
                song = actuator.recall_record(song)
        rec_err, rec_valid, rec_pwm = [], [], []
        n_keep, n_in = keep.sum().clamp_min(1), inside.sum().clamp_min(1)
        onset_weight = float(getattr(self.args, "onset_weight", 0.0) or 0.0)
        pitch_weight = float(getattr(self.args, "pitch_weight", 1.0))
        n_onset = (ref_v & ~keep).sum().clamp_min(1)
        rest_weight = float(getattr(self.args, "rest_weight", 0.0) or 0.0)
        local_weight = float(getattr(self.args, "local_weight", 0.0) or 0.0)
        w_voice = torch.ones_like(in_c)
        if rest_weight:                                 # the short rests' silent instants count more (as the valve
            r = int(self.args.rest_ticks)               # and the memory were taught by parts: a note within r ticks
            v = ref_v.to(dtype)[:, None]                # on both sides)
            before = F.max_pool1d(F.pad(v, (r, 0)), r + 1, 1)[:, 0] > 0
            after = F.max_pool1d(F.pad(v, (0, r)), r + 1, 1)[:, 0] > 0
            w_voice = 1 + rest_weight * (~ref_v & inside & before & after).to(dtype)
        pitch_all, air_all, w_pitch, w_air = [], [], [], []
        effort_weight = float(getattr(self.args, "effort_weight", 0.0) or 0.0)
        w_pwm, last_pwm = [], [None]
        stats = {"play": 0.0, "voice": 0.0}

        def close(t0, t1):
            """The window [t0, t1): its loss backpropagated (train), its pitch and air kept (detached)."""
            pw, aw = torch.stack(w_pitch, 1), torch.stack(w_air, 1)
            if train:
                k = keep[:, t0:t1]
                lp = F.smooth_l1_loss(pw[k] / 100, ref_c[:, t0:t1][k] / 100, beta=.25, reduction="sum") / n_keep
                loss = pitch_weight * lp
                if onset_weight:                        # the notes' beginnings too (not yet settled): how the
                    o = ref_v[:, t0:t1] & ~k                # flute arrives at a note is what the rests' pitch is for
                    loss = loss + onset_weight * F.smooth_l1_loss(pw[o] / 100, ref_c[:, t0:t1][o] / 100, beta=.25,
                                                                  reduction="sum") / n_onset
                if voice_weight:
                    i = inside[:, t0:t1]
                    lv = F.binary_cross_entropy(aw[i].clamp(1e-5, 1 - 1e-5), ref_v[:, t0:t1][i].to(dtype),
                                                weight=w_voice[:, t0:t1][i], reduction="sum") / n_in
                    loss = loss + voice_weight * lv
                    stats["voice"] += float(lv)
                if effort_weight and w_pwm:             # --effort-weight: the command's size and its change from
                    u = torch.stack(w_pwm, 1)           # tick to tick cost (the twin lets the motor be driven at
                    before = last_pwm[0] if last_pwm[0] is not None else u[:, 0].detach()   # full scale back and
                    du = u - torch.cat([before[:, None], u[:, :-1]], 1)                     # forth; the rig's motor
                    le = (u ** 2).mean() + (du ** 2).mean()                                 # was never fitted there)
                    loss = loss + effort_weight * le * (t1 - t0) / T
                    stats["effort"] = stats.get("effort", 0.0) + float(le) * (t1 - t0) / T
                    last_pwm[0] = u[:, -1].detach()
                if loss.requires_grad:
                    loss.backward(retain_graph=True)
                stats["play"] += float(lp)
                if local_weight:                        # each playing organ's own measure, against what IT was asked
                    la = F.smooth_l1_loss(pw[k] / 100, in_c.detach()[:, t0:t1][k] / 100, beta=.25,   # (not the score):
                                          reduction="sum") / n_keep                                 # the commanded pitch
                    i = inside[:, t0:t1]                                                            # played, the
                    lo = F.binary_cross_entropy(aw[i].clamp(1e-5, 1 - 1e-5), in_v[:, t0:t1][i].to(dtype),   # commanded
                                                reduction="sum") / n_in                             # voice sounded;
                    for part, l in (("actuator", la), ("valve", lo)):       # its gradient only to that organ's weights
                        qs = [q for q in self.part(part) if q.requires_grad]
                        if qs and l.requires_grad:
                            for q, g in zip(qs, torch.autograd.grad(local_weight * l, qs, retain_graph=True,
                                                                    allow_unused=True)):
                                if g is not None:
                                    q.grad = g if q.grad is None else q.grad + g
                    stats["local_a"] = stats.get("local_a", 0.0) + float(la)
                    stats["local_v"] = stats.get("local_v", 0.0) + float(lo)
            pitch_all.append(pw.detach()); air_all.append(aw.detach())
            w_pitch.clear(); w_air.clear(); w_pwm.clear()

        command, played = getattr(self, "command", None), getattr(self, "played", None)
        ticking = px is not None and px.any_tick() and sc is None
        ps = px.begin(B, device, dtype) if ticking else None
        ear_code = None
        t0 = 0
        for t in range(T):
            if truncate and t and t % truncate == 0:
                close(t0, t); t0 = t
                state, estimate, heard_state = cut(state), cut(estimate), cut(heard_state)
                fast, pwm, h, prev, heard, valid = (x.detach() for x in (fast, pwm, h, prev, heard, valid))
                queue = [x.detach() for x in queue]
                if sc is not None:
                    code = code.detach()
                if ticking:
                    ps = px.cut(ps)
                    ear_code = None if ear_code is None else ear_code.detach()
            wr = self.wiring
            if wr is not None:                          # step12: the organs' inputs through the learnt wires
                wbus = wr.bus(in_c, a_voice, t, heard, valid, pwm, prev, song, fast, h)
                xa = wr.inputs_a(wbus)
                fast = actuator.cell(torch.tanh(actuator.inp(xa)), fast)
                pwm = torch.tanh(actuator.head(fast)[:, 0])
                if played is not None:
                    played.append(pwm.detach())
                if effort_weight and train:
                    w_pwm.append(pwm)
                h = valve.cell(torch.tanh(valve.inp(wr.inputs_v(wbus, pwm))), h)
                p_open = torch.sigmoid(valve.out(h)[:, 0])
            else:
                xa = actuator.features(in_c, a_voice, t, heard, valid, pwm, estimate, twin, song)
            if wr is not None:
                pass
            elif sc is None and (fr is not None or ticking):    # as act and step, the free signals and step12's paths
                da, dv = self.free(fr[:, t], fr[:, min(t + AHEAD, T - 1)]) if fr is not None else (0.0, 0.0)   # added
                if ticking:                                                                                      # before
                    pa, pv = px.tick(t, T, in_c, a_voice.to(dtype), heard, valid, fast, h, ear_code, ps)         # the tanh
                    da, dv = (da if pa is None else da + pa), (dv if pv is None else dv + pv)
                fast = actuator.cell(torch.tanh(actuator.inp(xa) + da), fast)
                pwm = torch.tanh(actuator.head(fast)[:, 0])
                if played is not None:
                    played.append(pwm.detach())
                if effort_weight and train:
                    w_pwm.append(pwm)
                xv = valve.features(in_c, v_voice, t, heard, valid, pwm, estimate, prev)
                h = valve.cell(torch.tanh(valve.inp(xv) + dv), h)
                p_open = torch.sigmoid(valve.out(h)[:, 0])
            elif sc is None:
                pwm, fast = actuator.act(xa, fast)
                if command is not None:                 # --bound: the motor's command given tick by tick
                    pwm = torch.tanh(command[:, t])
                if played is not None:
                    played.append(pwm.detach())
                if effort_weight and train:
                    w_pwm.append(pwm)
                p_open, h = valve.step(valve.features(in_c, v_voice, t, heard, valid, pwm, estimate, prev), h)
            else:                                       # as act and step, the shortcuts added before the tanh
                da, dv = sc(hid[:, t], hid[:, min(t + AHEAD, T - 1)], code)
                fast = actuator.cell(torch.tanh(actuator.inp(xa) + da), fast)
                pwm = torch.tanh(actuator.head(fast)[:, 0])
                if played is not None:
                    played.append(pwm.detach())
                if effort_weight and train:
                    w_pwm.append(pwm)
                xv = valve.features(in_c, v_voice, t, heard, valid, pwm, estimate, prev)
                h = valve.cell(torch.tanh(valve.inp(xv) + dv), h)
                p_open = torch.sigmoid(valve.out(h)[:, 0])
            prev = p_open
            emit, air_sum = 0.0, 0.0
            for _ in range(self.k):
                queue.append(p_open); air = queue.pop(0); air_sum = air_sum + air
                state = plant.step(state, pwm, rigs)
                estimate = actuator.motor.step(estimate, pwm, twin)
                emitted, sounding = plant.flute(state, (air >= .5).to(dtype), rigs)
                heard, valid, heard_state = listener.step(emitted, sounding, rigs, heard_state, generator)
                if "hearing" in truth:                  # heard at once and exactly
                    heard, valid = emitted, sounding
                valid = valid.to(dtype)
                if sc is not None:
                    code = listener.code.to(dtype) if self.args.hearing_grad else listener.code.detach().to(dtype)
                if ticking and px.on("ear"):
                    ear_code = listener.code.to(dtype) if self.args.hearing_grad else listener.code.detach().to(dtype)
                emit = emit + emitted
            w_pitch.append(emit / self.k); w_air.append(air_sum / self.k)
            if keeping:
                normalize = plant.config.normalize
                rec_err.append(((normalize(heard) - normalize(in_c[:, t])) * valid).detach())
                rec_valid.append(valid.detach()); rec_pwm.append(pwm.detach())
        close(t0, T)
        if keeping:                                     # this play's record, for the next play (data, no grad)
            self.record = {"err": torch.stack(rec_err, 1), "valid": torch.stack(rec_valid, 1),
                           "pwm": torch.stack(rec_pwm, 1), "has": torch.ones(B, device=device, dtype=dtype)}
        roots = [(x, leaf.grad) for x, leaf in roots if leaf.grad is not None]
        if roots:
            torch.autograd.backward([x for x, _ in roots], [g for _, g in roots], retain_graph=True)
        return (torch.cat(pitch_all, 1), ref_c, keep, torch.cat(air_all, 1), ref_v, inside,
                (asked, vlog, target, voice, mask), stats)

    def bound(self, items, spread, chunk, truncate, iters, lr):
        """What the instrument allows: for every chunk of ``score``'s songs on ``score``'s rigs, the motor's command
        itself (one number a tick, a song) taught by the played pitch from the actuator's own play.  Returns the
        commands by chunk for ``score``."""
        commands = {}
        for q in (q for m in self.modules().values() for q in m.parameters()):
            q.requires_grad_(False)
        for i in range(0, len(items), chunk):
            part = items[i:i + chunk]
            rigs = rigs_around(self.twin, len(part), spread, torch.Generator(self.dev).manual_seed(7777 + i))
            self.command, self.played = None, []
            with torch.no_grad():
                self.play(part, rigs, torch.Generator(self.dev).manual_seed(i), self.eval_plant, truncate=truncate)
            c = torch.atanh(torch.stack(self.played, 1).clamp(-.999, .999)).requires_grad_(True)
            self.played = None
            opt, best = torch.optim.Adam([c], lr=lr), (float("inf"), None)
            for it in range(iters):
                opt.zero_grad(set_to_none=True)
                self.command = c
                *_, stats = self.play(part, rigs, torch.Generator(self.dev).manual_seed(i), self.plant, train=True,
                                      truncate=truncate)
                if stats["play"] < best[0]:             # the loss is of the command before this step
                    best = (stats["play"], c.detach().clone())
                opt.step()
                if it == 0 or (it + 1) % 50 == 0:
                    print(f"bound chunk {i} iteration {it + 1}: play {stats['play']:.4f} best {best[0]:.4f}", flush=True)
            commands[i] = best[1]
        self.command = None
        return commands

    def score(self, items, spread, chunk, truncate, commands=None):
        hits, keyed, maes, voiced, heard_hits = [], [], [], [], []
        drive = []
        offsets = []
        note_hits, sound, silence, rests = [], [], [], {"0-60": [], "60-120": [], "120-": []}
        with torch.no_grad():
            for i in range(0, len(items), chunk):
                part = items[i:i + chunk]
                rigs = rigs_around(self.twin, len(part), spread, torch.Generator(self.dev).manual_seed(7777 + i))
                self.command = commands[i] if commands is not None else None
                self.record = None
                for again in range(int(getattr(self, "practice", 0) or 0), 0, -1):   # --practice: the plays before
                    self.keeping = True
                    self.play(part, rigs, torch.Generator(self.dev).manual_seed(i + 100000 * again), self.eval_plant,
                              truncate=truncate)
                self.keeping = False
                self.played = []
                pitch, ref_c, keep, air, ref_v, inside, _, _ = self.play(part, rigs, torch.Generator(self.dev).manual_seed(i),
                                                                        self.eval_plant, truncate=truncate)
                self.record = None
                u, self.played = torch.stack(self.played, 1), None
                for b in range(len(part)):              # how the motor is driven: size, full scale, reversals a second
                    ub = u[b][inside[b]]
                    drive.append((float(ub.abs().mean()), float((ub.abs() > .95).float().mean()),
                                  float(((ub[1:] * ub[:-1]) < 0).float().mean()) * 100 / self.k))
                err = pitch - ref_c
                for b in range(len(part)):
                    k = keep[b]
                    if k.sum() < 10:
                        continue
                    e = err[b][k]
                    hits.append(float((e.abs() <= 25).float().mean()))
                    ka = k & (air[b] >= .5)                 # only where the air flows: what the simulator scores
                    heard_hits.append(float(((err[b][ka]).abs() <= 25).float().mean()) if ka.sum() >= 10 else float("nan"))
                    keyed.append(float(((e - e.median()).abs() <= 25).float().mean()))
                    offsets.append(abs(float(e.median())))  # how far the whole song is off (cent)
                    maes.append(float(e.abs().mean()))
                    ins = inside[b]
                    on = air[b] >= .5                       # as yamabiko_step8_sim.py's musical(): a silent note
                    note_hits.append(float(((e.abs() <= 25) & on[k]).float().mean()))      # instant is a miss
                    rv = ref_v[b]
                    sound.append(float(on[rv & ins].float().mean()))
                    if (~rv & ins).any():
                        silence.append(float((~on[rv.logical_not() & ins]).float().mean()))
                    idx = torch.nonzero(ins)[:, 0]
                    a, z = int(idx[0]), int(idx[-1]) + 1
                    r, o = rv[a:z].cpu().numpy(), on[a:z].cpu().numpy()
                    edges = np.flatnonzero(np.diff(np.concatenate([[1], r.astype(np.int8), [1]])))
                    for i0, i1 in zip(edges[::2], edges[1::2]):   # the rests between notes: was the air ever shut?
                        if i0 == 0 or i1 == len(r):
                            continue
                        ms = (i1 - i0) * 10 * self.k
                        rests["0-60" if ms <= 60 else "60-120" if ms <= 120 else "120-"].append(float(not o[i0:i1].all()))
                    voiced.append(float(((air[b][ins] >= .5) == ref_v[b][ins]).float().mean()))
        self.command = None
        return {"hit": float(np.mean(hits)), "in_key": float(np.mean(keyed)), "mae": float(np.mean(maes)),
                "offset": float(np.mean(offsets)),
                "drive": [round(float(x), 3) for x in np.mean(drive, 0)],     # |pwm|, full-scale share, reversals/s
                "air_follows_score": float(np.mean(voiced)), "hit_sounding": float(np.nanmean(heard_hits)),
                "sounding_share": float(np.mean([0.0 if np.isnan(h) else 1.0 for h in heard_hits])), "songs": len(hits),
                "note_hit": float(np.mean(note_hits)), "sound_in_notes": float(np.mean(sound)),
                "silence_in_rests": float(np.mean(silence)) if silence else float("nan"),
                "rests_kept": {b: [len(v), float(np.mean(v)) if v else float("nan")] for b, v in rests.items()}}

    def state(self):
        return {"memory": {k: v.detach().clone() for k, v in self.recall.state_dict().items()},
                "actuator": {k: v.detach().clone() for k, v in self.actuator.state_dict().items()},
                "valve": {k: v.detach().clone() for k, v in self.valve.state_dict().items()},
                **({} if self.shortcut is None else
                   {"shortcut": {k: v.detach().clone() for k, v in self.shortcut.state_dict().items()}}),
                **({} if self.free is None else
                   {"free": {k: v.detach().clone() for k, v in self.free.state_dict().items()}}),
                **({} if self.paths is None else
                   {"paths": {k: v.detach().clone() for k, v in self.paths.state_dict().items()}}),
                **({} if self.wiring is None else
                   {"wiring": {k: v.detach().clone() for k, v in self.wiring.state_dict().items()}})}

    def load(self, st, skip=()):
        if self.mem_wiring:                          # a state without the memory's wires: --mem-wiring's stay
            keep = {} if "mwiring" in skip else {k: v for k, v in st["memory"].items() if k.startswith("wires.")}
            self.recall.load_state_dict({**{k: v for k, v in st["memory"].items() if not k.startswith("wires.")}, **keep}, strict=False)
        else:
            self.recall.load_state_dict({k: v for k, v in st["memory"].items() if not k.startswith("wires.")})
        import yamabiko_step12_units as units          # a narrower state goes into the first units of a wider net
        if "actuator" not in skip:                   # --fresh actuator: the one drawn afresh stays (any width)
            units.embed(self.actuator, st["actuator"])
        if "valve" not in skip:
            units.embed(self.valve, st["valve"])
        if self.shortcut is not None and "shortcut" in st:
            self.shortcut.load_state_dict(st["shortcut"])
        if self.free is not None and "free" in st:
            self.free.load_state_dict(st["free"])
        if self.wiring is not None and "wiring" in st and "wiring" not in skip:     # a state without wires: --wiring's stay
            self.wiring.load_state_dict(st["wiring"], strict=False)   # (a state without the inner maps: theirs stay zero)
        if self.paths is not None and "paths" in st:    # the paths the state has; the others stay at zero
            self.paths.load_state_dict(st["paths"], strict=False)


def export_step(model, name, base, title):
    """models/<name>/: ``base``'s folder with this memory, actuator and valve, and its ONNX graph."""
    src, dst = ROOT / "models" / base, ROOT / "models" / name
    dst.mkdir(parents=True, exist_ok=True)
    profile = json.loads((src / "profile.json").read_text(encoding="utf-8"))
    for key in ("ear_runtime", "heads", "twin_runtime"):
        if profile.get(key):
            shutil.copy(src / profile[key], dst / profile[key])
    arrays = dict(model.memory_arrays)
    arrays.update({k: v for k, v in export(model.recall.memory).items() if k in arrays})
    arrays.update(layers_to(model.recall.keynet, "mem.keynet"))
    for i in (0, 2):
        arrays[f"mem.hold.{i}.w"] = model.recall.hold[i].weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"mem.hold.{i}.b"] = model.recall.hold[i].bias.detach().cpu().numpy().astype(np.float32)
    names = {"memory_runtime": f"mem_{name}_runtime.npz", "runtime": f"nn_{name}_runtime.npz",
             "valve_runtime": f"valve_{name}_runtime.npz"}
    np.savez(dst / names["memory_runtime"], **arrays)
    np.savez(dst / names["runtime"], **export_nn(model.actuator, model.twin, 0))
    np.savez(dst / names["valve_runtime"], **export_valve(model.valve))
    profile.update(name=name, title=title, doc="docs/step9.md", graph="onnx/step8_run.onnx", **names)
    (dst / "profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_step8_run_onnx.py"), "--step", name], check=True)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="step8r4", help="the models/ folder to start from")
    ap.add_argument("--memory", default="runs/tick20/mem_t20_02.pt", help="the base's memory as a checkpoint")
    ap.add_argument("--actuator", default="runs/step8r/nn_f80_t20_ear_03h.pt", help="the base's actuator (.pt)")
    ap.add_argument("--valve", default="runs/step8r/valve_t20_ear_02h.pt", help="the base's valve (.pt)")
    ap.add_argument("--ear", default="runs/ear/ear_08.pt", help="the base's ear (.pt): what is heard while playing")
    ap.add_argument("--noise-bank", default="runs/step8r/noise_bank.npy")
    ap.add_argument("--twin", default="runs/real/twin_y1f80_04.json")
    ap.add_argument("--data", default="runs/e2e8/data40.pt", help="cache of the ear's codes (yamabiko_step8_e2e.py)")
    ap.add_argument("--parts", default=None, help="comma-separated; default: every part (with --shortcut also 'shortcut')")
    ap.add_argument("--reset", default="", help="research B: these parts drawn afresh before training (comma-separated)")
    ap.add_argument("--part-lr", default=None,
                    help="learning rates of parts, e.g. memory=1e-4,key=1e-4 (Adam moves every weight by about its rate "
                         "per step whatever the gradient's size: a part with large weights hardly moves at the others' rate)")
    ap.add_argument("--init", default=None, help="an earlier run's .pt to carry on from")
    ap.add_argument("--even-freqs", action="store_true",
                    help="the memory's position frequencies equally spaced over 0..max_hz instead of drawn at random "
                         "(the same count; docs/memory-length.md: no cross-talk up to keys / max_hz seconds)")
    ap.add_argument("--fresh", default="", help="with --init: these parts are not taken from it (memory, key and hold are drawn afresh again) - "
                    "they stay as --reset or --actuator-hidden drew them (comma-separated)")
    ap.add_argument("--reset-lr", type=float, default=1e-3, help="the learning rate of the reset parts")
    ap.add_argument("--hearing-grad", action="store_true", help="the gradient through what is heard (the ear's input)")
    ap.add_argument("--voice-weight", type=float, default=.3)
    ap.add_argument("--memory-weight", type=float, default=0.0)
    ap.add_argument("--local-weight", type=float, default=0.0,
                    help="the playing organs' own measures beside the whole's: the actuator by the pitch it was asked "
                         "(the recalled one, not the score), the valve by the voice it was asked; each one's gradient "
                         "goes to that organ's weights alone")
    ap.add_argument("--memory-floor", type=float, default=0.0,
                    help="with --memory-weight: the organ's loss counts only above this value (a floor it must not "
                         "fall under; above it the played pitch alone says which way)")
    ap.add_argument("--onset-weight", type=float, default=0.0,
                    help="the pitch loss on the notes' unsettled beginnings too, at this weight (the hold's signal)")
    ap.add_argument("--pitch-weight", type=float, default=1.0, help="the weight of the pitch loss (0 with --probe: the voice's gradient alone)")
    ap.add_argument("--run-steps", type=int, default=30,
                    help="10 ms steps into a note from which its pitch is counted (30: the settled time; 8: as the simulator scores now)")
    ap.add_argument("--probe", type=int, default=0,
                    help="no learning: this many batches' gradients, every weight tensor's norm (and relative to the weights) "
                         "averaged, written to --out .json")
    ap.add_argument("--probe-cosine", action="store_true",
                    help="with --probe: the cosine between the play's gradient and the memory's own loss's, on memory, key and hold")
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--songs", type=int, default=1200, help="synthetic songs of a --data cache that is not there yet")
    ap.add_argument("--seconds", type=float, nargs=2, default=(3.0, 40.0))
    ap.add_argument("--shortcut", action="store_true",
                    help="the actuator and the valve also read the memory's decoder's hidden layer and the ear's code "
                         "of what is heard (zero at the start; the part 'shortcut'; PyTorch only, not exported yet)")
    ap.add_argument("--free", type=int, default=0, metavar="N",
                    help="step11h: N free signals from the memory's decoder to the actuator and the valve beside the "
                         "fixed numbers (the readers' weights start at zero, the sender's small and random; the part "
                         "'free'; PyTorch only, not exported yet)")
    ap.add_argument("--free-closed", action="store_true", help="with --free: the signals not read (the closing test)")
    ap.add_argument("--paths", default="", help="step12: candidate paths, comma-separated out of ear, ahead, cross, drift, key "
                                                "(new weights from zero; each a part p_<name>)")
    ap.add_argument("--paths-closed", default="", help="with --paths: these paths not used (the closing test)")
    ap.add_argument("--rest-weight", type=float, default=0.0,
                    help="the voice loss counts the silent instants of short rests this much more")
    ap.add_argument("--rest-ticks", type=int, default=4, help="a short rest's instant: a note within this many ticks on both sides")
    ap.add_argument("--upstream-every", type=int, default=1,
                    help="memory, key and hold move only every this many steps, on the gradient gathered over them "
                         "(the key's gradient flips its sign from batch to batch)")
    ap.add_argument("--keep-last", action="store_true", help="keep the state at the last evaluation, not the best hit")
    ap.add_argument("--effort-weight", type=float, default=0.0, help="the mean square of the motor's command and of "
                    "its change from tick to tick added to the loss with this weight (the rig's motor is not to be "
                    "driven at full scale back and forth)")
    ap.add_argument("--practice", type=int, default=0, help="the songs played this many times before the play that "
                    "counts, each play reading the record of the one before (the pitch's error, heard or not, the "
                    "command: step8's practice); in training one play before, for a random half of the songs")
    ap.add_argument("--eval-only", action="store_true", help="score the base (or --init) on the held-out songs and stop")
    ap.add_argument("--truth", nargs="*", default=[], metavar="PARTS",
                    help="with --eval-only: score again with these outputs swapped for the score's own, each a "
                         "comma-separated set of pitch (the recalled pitch), key (the best key for the recalled pitch), "
                         "voice (sound or rest), hearing (the flute's pitch heard at once and exactly)")
    ap.add_argument("--wire-penalty", type=float, default=0.0,
                    help="step12, in the herd: after every step the wiring's weights shrink toward zero by the wiring's rate times this "
                         "and stop at zero (a penalty on the wires' sizes as a proximal step: pruning while learning)")
    ap.add_argument("--wire-keep-zeros", action="store_true",
                    help="step12, in the herd: the wiring's weights that are zero at the start stay zero (learning under a fixed pruning)")
    ap.add_argument("--mem-wiring", default="", choices=("", "wired", "zero", "random"),
                    help="step12: the wires between the memory's reading, the hold, the key and the score out as maps that "
                         "learn (the parts 'mwiring'; wired: as built, the base's play)")
    ap.add_argument("--mem-wiring-inner", default="", choices=("", "on"),
                    help="with --mem-wiring: the memory's last hidden layer on its buses through maps from zero (the part 'minner')")
    ap.add_argument("--wiring-inner", default="", choices=("", "on", "mixed"),
                    help="with --wiring: the actuator's and the valve's own states of the tick before on the bus too (maps from "
                         "zero); mixed: the same signals of another song of the batch (the control)")
    ap.add_argument("--wiring", default="", choices=("", "wired", "zero", "random"),
                    help="step12: the wires between the organs as weights (the part 'wiring') - wired: as built; zero, random: none given")
    ap.add_argument("--valve-hidden", type=int, default=0, help="step12 (G2): the valve inside a net of this width (its units "
                    "the first ones, the others at zero: the play unchanged)")
    ap.add_argument("--live", default="", help="step12 (G2): the living units of the populations, e.g. a=64,v.gru=32 "
                    "(a.inp, a.gru, a.head, v.inp, v.gru; a = the actuator's three, v = the valve's two), set after --reset and --init")
    ap.add_argument("--woken", default="", help="with --live: the widths before - the units from there up to --live are woken")
    ap.add_argument("--actuator-live", type=int, default=0, help="step12 (G2): only this many of the actuator's units alive "
                    "(the rest at zero: they stay there), set after --reset and --init")
    ap.add_argument("--actuator-woken", type=int, default=-1, help="with --actuator-live: the width before - the units from it "
                    "up to --actuator-live are woken (incoming weights afresh, outgoing zero: the play unchanged)")
    ap.add_argument("--actuator-hidden", type=int, default=0,
                    help="the actuator's recurrent width (the checkpoint's by default); another width starts from random")
    ap.add_argument("--actuator-deep", type=int, default=0,
                    help="step11d: this many residual blocks between the actuator's cell and its head (PyTorch only)")
    ap.add_argument("--actuator-deep-zero", action="store_true",
                    help="with --actuator-deep and --reset actuator: each block's last layer starts at zero (the identity)")
    ap.add_argument("--bound", type=int, default=0, metavar="ITERATIONS",
                    help="with --eval-only: what the instrument allows - the motor's command itself taught by the played "
                         "pitch for this many iterations a chunk (the score's pitch and voice given, heard exactly)")
    ap.add_argument("--bound-lr", type=float, default=0.005)
    ap.add_argument("--truncate", type=int, default=50)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--real-share", type=float, default=.4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--soft-deadband", type=float, default=.05)
    ap.add_argument("--spread", type=float, default=.12)
    ap.add_argument("--offset-spread", type=float, default=15.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--eval-chunk", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--export", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    from flute_rl.yamabiko.ear_hearing import ear_listener_factory
    pp.LISTENER = ear_listener_factory(args.ear, args.noise_bank or None, dev, soft=True, grad=args.hearing_grad)
    import yamabiko_twin_finetune
    yamabiko_twin_finetune.SHIFTED["flute_offset_cents"] = args.offset_spread
    started = time.time()
    model = Step9(args, dev)
    model.practice = args.practice
    model.free_closed = args.free_closed
    if not model.profile.get("soft_hearing"):
        raise SystemExit(f"{args.base} does not hear with the ear's probability (soft_hearing): step9 starts from step8r4")
    cache = pathlib.Path(args.data)
    if cache.exists():
        data = torch.load(cache, weights_only=False)
    else:                                           # as yamabiko_step8_e2e.py makes it: the base's ear and memory
        ear, cfg = load_ear(args.ear, dev), model.recall.memory.config
        train = make(np.random.default_rng(args.seed), args.songs, tuple(args.seconds), ear, cfg, dev)
        test = make(np.random.default_rng(args.seed + 50), 32, (4.0, args.seconds[1]), ear, cfg, dev)
        real_train, real_test = real_items(args.real, HOLDOUT, ear, cfg, dev, np.random.default_rng(args.seed + 7),
                                           seconds=tuple(args.seconds))
        data = {k: at_tick(v, model.k) for k, v in (("train", train), ("test", test), ("real_train", real_train),
                                                    ("real_test", real_test))}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, cache)
    print(f"data: {len(data['train'])} synthetic, {len(data['real_train'])} real for training; "
          f"{len(data['test'])} + {len(data['real_test'])} held out  {time.time() - started:.0f}s", flush=True)

    def evaluate():
        return {"synthetic": model.score(data["test"], args.spread, args.eval_chunk, args.truncate),
                "real": model.score(data["real_test"], args.spread, args.eval_chunk, args.truncate)}

    parts = [p for p in (args.parts or ",".join(model.parts)).split(",") if p]
    resets = [p for p in args.reset.split(",") if p]
    if resets:
        model.reset(resets, args.seed + 100)
    if args.init:                                   # carry on from an earlier run's kept state (drift still from the start)
        fresh = [p for p in args.fresh.split(",") if p]
        model.load(torch.load(args.init, map_location=dev, weights_only=False)["state"], skip=fresh)
        print(f"from {args.init}" + (f" (kept as drawn afresh: {', '.join(fresh)})" if fresh else ""), flush=True)
        again = [p for p in fresh if p in ("memory", "key", "hold")]
        if again:                                   # these sit inside the memory's state: drawn afresh once more after it
            model.reset(again, args.seed + 100)
    if args.live:
        import yamabiko_step12_units as units
        model.living = units.apply(model, units.parse(args.live), units.parse(args.woken), args.seed + 300)
    if args.actuator_live:
        model.actuator_width(args.actuator_live, args.actuator_woken if args.actuator_woken >= 0 else None, args.seed + 300)
    if args.even_freqs:                             # after every load: a state kept with random ones does not undo it
        f = model.recall.memory.freqs
        with torch.no_grad():
            f.copy_((torch.arange(len(f), device=f.device, dtype=f.dtype) + .5) * model.recall.memory.config.max_hz / len(f))
        print(f"position frequencies: {len(f)} equally spaced up to {model.recall.memory.config.max_hz} Hz", flush=True)
    params = model.parameters(parts)
    if args.probe:
        gen = torch.Generator(dev).manual_seed(args.seed)
        rng = np.random.default_rng(args.seed + 1)
        total, parts_sum, cosines = {}, {p: 0.0 for p in model.parts}, {}
        for i in range(args.probe):
            k = int(round(args.batch * args.real_share)) if data["real_train"] else 0
            chosen = [data["train"][j] for j in rng.choice(len(data["train"]), args.batch - k)] + \
                     [data["real_train"][j] for j in rng.choice(len(data["real_train"]), k)]
            rigs = rigs_around(model.twin, args.batch, args.spread, gen)
            for q in params:
                q.grad = None
            *_, mem, stats = model.play(chosen, rigs, gen, model.plant, train=True, truncate=args.truncate,
                                        voice_weight=args.voice_weight)
            if args.memory_weight:
                (args.memory_weight * memory_loss(*mem)).backward()
            if args.probe_cosine:                   # does the play's gradient point where the score's own does?
                up = ("memory", "key", "hold")
                mine = {p: [None if q.grad is None else q.grad.clone() for q in model.part(p)] for p in up}
                for q in params:
                    q.grad = None
                memory_loss(*mem).backward()
                for p in up:
                    pairs = [(x, q.grad) for x, q in zip(mine[p], model.part(p)) if x is not None and q.grad is not None]
                    dot = sum(float((x * y).sum()) for x, y in pairs)
                    na = sum(float((x * x).sum()) for x, _ in pairs) ** .5; nb = sum(float((y * y).sum()) for _, y in pairs) ** .5
                    cosines.setdefault(p, []).append(dot / max(na * nb, 1e-20))
                print("cosine with the score's own gradient:", {p: round(v[-1], 3) for p, v in cosines.items()}, flush=True)
                for p in up:
                    for x, q in zip(mine[p], model.part(p)):
                        q.grad = x
            for name, (g, r) in model.layer_grads().items():
                a = total.setdefault(name, [0.0, 0.0]); a[0] += g / args.probe; a[1] += r / args.probe
            for p, g in model.grad_norms().items():
                parts_sum[p] += g / args.probe
            print(f"probe {i + 1}: play {stats['play']:.4f} voice {stats['voice']:.4f}  {time.time() - started:.0f}s", flush=True)
        out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps({"config": vars(args), "parts": parts_sum, "layers": total, "cosine": cosines}, indent=1),
                                            encoding="utf-8")
        for name, (g, r) in total.items():
            print(f"{name:40s} grad {g:10.4g}  relative {r:10.4g}")
        print("parts:", {p: round(g, 4) for p, g in parts_sum.items()})
        return
    report = {"config": vars(args), "before": evaluate()}
    print(f"before: {report['before']}  {time.time() - started:.0f}s", flush=True)
    if args.eval_only:
        for names in args.truth:                    # the same songs with these parts' outputs swapped for the score
            model.truth = tuple(names.split(","))
            report[f"truth:{names}"] = evaluate()
            print(f"truth {names}: {report[f'truth:{names}']}  {time.time() - started:.0f}s", flush=True)
        if args.bound:                              # what the instrument allows: the command itself taught, the
            model.truth = ("pitch", "voice", "hearing")     # score's pitch and voice given, heard exactly
            report["bound"] = {}
            for name, items in (("synthetic", data["test"]), ("real", data["real_test"])):
                commands = model.bound(items, args.spread, args.eval_chunk, args.truncate, args.bound, args.bound_lr)
                report["bound"][name] = model.score(items, args.spread, args.eval_chunk, args.truncate, commands)
            print(f"bound: {report['bound']}  {time.time() - started:.0f}s", flush=True)
        model.truth = ()
        out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        if args.export:                             # a kept state, scored and then made playable, without
            if model.shortcut is not None or model.tf or model.free is not None:      # training it one step further (2026-12-17)
                print("not exported: the shortcuts and the Transformer memory are in PyTorch only", flush=True)
            else:
                title = args.title or f"{args.export}: {args.init or args.base} を採点して書き出し"
                print(f"exported {export_step(model, args.export, args.base, title)}", flush=True)
        return
    rates = {p: args.lr for p in parts}              # every part's learning rate: --lr, --part-lr's, --reset-lr
    for item in (args.part_lr or "").split(","):
        if item.strip():
            name, value = item.split("=")
            rates[name.strip()] = float(value)
    rates.update({p: args.reset_lr for p in resets if p in parts})
    print(f"learning rates: {rates}", flush=True)
    UP = ("memory", "key", "hold")
    opt = torch.optim.Adam([{"params": model.part(p), "lr": rates[p]} for p in parts if p not in UP or args.upstream_every == 1])
    up = [p for p in parts if p in UP and args.upstream_every > 1]
    opt_up = torch.optim.Adam([{"params": model.part(p), "lr": rates[p]} for p in up]) if up else None
    down_params = [q for p in parts if p not in up for q in model.part(p)]
    up_params = [q for p in up for q in model.part(p)]
    gen = torch.Generator(dev).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    value = lambda s: s["synthetic"]["hit"] + s["real"]["hit"]  # noqa: E731
    best = {"value": value(report["before"]), "step": 0, **report["before"]}
    best_state, history, log = model.state(), [], []
    for step in range(1, args.steps + 1):
        k = int(round(args.batch * args.real_share)) if data["real_train"] else 0
        chosen = [data["train"][i] for i in rng.choice(len(data["train"]), args.batch - k)] + \
                 [data["real_train"][i] for i in rng.choice(len(data["real_train"]), k)]
        rigs = rigs_around(model.twin, args.batch, args.spread, gen)
        opt.zero_grad(set_to_none=True)
        if opt_up is not None and (step - 1) % args.upstream_every == 0:
            opt_up.zero_grad(set_to_none=True)
        model.record = None
        if args.practice:                           # one play before (no gradient through it), its record read by
            model.keeping = True                    # a random half of the songs: a first play is still to be played
            with torch.no_grad():                   # (--practice 2 and more: one to N plays before, each reading the
                for _ in range(int(rng.integers(1, args.practice + 1))):    # one before it, the number drawn anew)
                    model.play(chosen, rigs, gen, model.plant, truncate=args.truncate)
            model.keeping = False
            if model.record is not None:
                has = (torch.rand(args.batch, generator=gen, device=dev) < .5).to(model.record["err"].dtype)
                model.record = {"err": model.record["err"] * has[:, None], "valid": model.record["valid"] * has[:, None],
                                "pwm": model.record["pwm"] * has[:, None], "has": has}
        pitch, ref_c, keep, air, ref_v, inside, mem, stats = model.play(chosen, rigs, gen, model.plant, train=True,
                                                                        truncate=args.truncate, voice_weight=args.voice_weight)
        if args.memory_weight:                      # the upstream organ's own measure beside the played pitch:
            lm = memory_loss(*mem)                  # as a pull towards it, or (--memory-floor) only a penalty while
            stats["organ"] = float(lm)              # it is worse than the floor
            (args.memory_weight * (F.relu(lm - args.memory_floor) if args.memory_floor else lm)).backward()
        del mem
        model.record = None
        norms = model.grad_norms()
        if opt_up is None:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        else:
            torch.nn.utils.clip_grad_norm_(down_params, 1.0); opt.step()
            if step % args.upstream_every == 0:
                for q in up_params:                      # the mean over the steps gathered
                    if q.grad is not None:
                        q.grad /= args.upstream_every
                torch.nn.utils.clip_grad_norm_(up_params, 1.0); opt_up.step()
        hit = (((pitch - ref_c).abs() <= 25) & keep).sum().item() / max(keep.sum().item(), 1)
        log.append({"step": step, **stats, "hit": hit, "grad": norms})
        if step % args.log_every == 0 or step == 1:
            g = " ".join(f"{p}={norms[p]:.3g}" for p in model.parts)
            organ = f" organ {stats['organ']:.4f}" if "organ" in stats else ""
            if "local_a" in stats:
                organ += f" local {stats['local_a']:.4f}/{stats['local_v']:.4f}"
            print(f"step {step:5d} play {stats['play']:.4f} voice {stats['voice']:.4f}{organ} hit {hit:.3f} grad {g}  "
                  f"{time.time() - started:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            s = evaluate()
            s["drift"] = model.drift()
            history.append({"step": step, **s})
            print(f"eval {step}: {s}  {time.time() - started:.0f}s", flush=True)
            if value(s) > best["value"] or args.keep_last:      # --keep-last: the state at the last evaluation
                best = {"value": value(s), "step": step, **s}   # (the loss asks for more than the hit measures)
                best_state = model.state()
            out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
            out.with_suffix(".json").write_text(json.dumps({**report, "kept": best, "history": history, "log": log}, indent=1),
                                                encoding="utf-8")
    model.load(best_state)
    report.update(kept=best, history=history, log=log)
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "report": report}, str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"kept step {best['step']}: {best}", flush=True)
    if args.export and (model.shortcut is not None or model.tf or model.free is not None):
        print("not exported: the shortcuts and the Transformer memory are in PyTorch only", flush=True)
    elif args.export:
        title = args.title or f"{args.export}: {args.base} を E2E で追加学習（{args.parts}、{out.name}）"
        print(f"exported {export_step(model, args.export, args.base, title)}", flush=True)


if __name__ == "__main__":
    main()
