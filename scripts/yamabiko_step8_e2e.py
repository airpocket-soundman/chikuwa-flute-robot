"""PC: step8 learnt end to end - the memory, its key and rest networks and the actuator, together, from how the
flute played on rigs around the production twin.

    python scripts/yamabiko_step8_e2e.py --out runs/e2e8/e2e_01                 # from step8p9's parts
    python scripts/yamabiko_step8_e2e.py --out runs/e2e8/e2e_01 --export step8e2e   # and a models/ folder

step8p9 is made of parts learnt one by one (the ear, the memory with its key network and its rest-hold network,
the actuator, the valve) and joined.  Here the parts after the ear are joined in PyTorch as step8 runs them
(``Step8`` and ``Recalled``: the memory written with the ear's codes every 20 ms, read back over the song, the
key from the recalled song's quantiles by the key network, the rests held by the gated cell, the score laid out
with the lead and tail, then the actuator and the valve in closed loop on rigs drawn around the twin, homing
first), and the whole learns from one loss: the pitch the flute gave against the rule's score of the whistle on
the settled note time (what ``yamabiko_step8_sim.py`` scores), plus a little of the memory's own loss.  The ear
(its codes are computed once) and the valve stay as they are.  The plant passes the gradient through its end
stops (``wall_gradient``: the lab's trap at the home stop).

Scored on held-out whistles (synthetic and the rig's held-out takes) on fixed rigs, before and during; the best
is kept.  ``--export NAME``: writes models/NAME/ (step8p9's folder with the new memory and actuator runtimes,
no ONNX graph) for ``yamabiko_step8_sim.py --step NAME``.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko.features import ticks  # noqa: E402
from flute_rl.yamabiko.nn_performer import NNTwinPerformer  # noqa: E402
from flute_rl.yamabiko import physical_plant as pp  # noqa: E402
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig, listener_for  # noqa: E402
from flute_rl.yamabiko.residual_numpy import export_nn  # noqa: E402
from flute_rl.yamabiko.score_memory import KEY_LEVELS, KEY_MED_SCALE, RAW_HALF, RAW_MID, MemoryConfig, export, torch_model  # noqa: E402
from flute_rl.yamabiko.step8 import HOMING_STEPS, LEAD_STEPS, TAIL_STEPS  # noqa: E402
from flute_rl.yamabiko.valve_nn import ValveNN  # noqa: E402
from yamabiko_memory_train import at_tick, batch as make_batch, load_ear, make, real_items  # noqa: E402
from yamabiko_twin_finetune import load_twin, repeat, rigs_around  # noqa: E402

HOLDOUT = ["20261124_111404", "20261124_111830", "20261125_115203", "20261126_103658", "20261126_105453"]


def mlp_from(arrays, prefix, act):
    """An nn.Sequential of the runtime's layers ``prefix0, prefix2, ...`` (``act`` between them)."""
    names = sorted({k[:-2] for k in arrays if k.startswith(prefix) and k.endswith(".w") and k[len(prefix):-2].isdigit()},
                   key=lambda s: int(s[len(prefix):]))
    layers = []
    for i, name in enumerate(names):
        w = torch.tensor(np.asarray(arrays[name + ".w"], np.float32))
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w); lin.bias.data.copy_(torch.tensor(np.asarray(arrays[name + ".b"], np.float32)))
        layers.append(lin)
        if i < len(names) - 1:
            layers.append(act())
    return nn.Sequential(*layers)


def layers_to(seq, prefix):
    """The arrays of ``mlp_from``'s layers again."""
    out = {}
    lin = [m for m in seq if isinstance(m, nn.Linear)]
    for i, m in enumerate(lin):
        out[f"{prefix}{2 * i}.w"] = m.weight.detach().cpu().numpy().astype(np.float32)
        out[f"{prefix}{2 * i}.b"] = m.bias.detach().cpu().numpy().astype(np.float32)
    return out


class Recall(nn.Module):
    """The memory as step8p9 reads it back: raw pitch and voice per instant, the key network's key, the hold
    cell's pitch through the rests (score_memory.key_features / MemoryRuntime.shift_from_raw / hold_pitch)."""

    def __init__(self, memory, arrays):
        super().__init__()
        self.memory = memory
        self.keynet = mlp_from(arrays, "mem.keynet", nn.ReLU)
        self.hold = nn.Sequential(nn.Linear(2, arrays["mem.hold.0.w"].shape[0]), nn.Tanh(), nn.Linear(arrays["mem.hold.0.w"].shape[0], 1))
        for i in (0, 2):
            self.hold[i].weight.data.copy_(torch.tensor(np.asarray(arrays[f"mem.hold.{i}.w"], np.float32)))
            self.hold[i].bias.data.copy_(torch.tensor(np.asarray(arrays[f"mem.hold.{i}.b"], np.float32)))
        self.low, self.high = float(arrays["mem.low"]), float(arrays["mem.high"])
        self.key_full = "mem.keynet_full" in arrays       # the whole key from the network, no rule's guess
        self.register_buffer("levels", torch.tensor(KEY_LEVELS, dtype=torch.float32))
        self.fill_start = True

    @staticmethod
    def interp(xq, at, x):
        idx = torch.searchsorted(at.detach().contiguous(), xq.contiguous()).clamp(1, len(at) - 1)
        a0, a1, x0, x1 = at[idx - 1], at[idx], x[idx - 1], x[idx]
        frac = ((xq - a0) / (a1 - a0).clamp_min(1e-12)).clamp(0, 1)
        return x0 + frac * (x1 - x0)

    def key(self, raw, p):
        """One song's key (cents added) from its recalled pitch and voice probability (the instants listened)."""
        w = p ** 4
        mass = w.sum()
        if float(mass) < 2:
            return raw.new_zeros(())
        order = torch.argsort(raw.detach())
        x, ww = raw[order], w[order]
        cw = torch.cumsum(ww, 0)
        at = (cw - ww / 2) / cw[-1]
        q = self.interp(self.levels, at, x)
        med = self.interp(self.levels.new_tensor([.5]), at, x)[0]
        f = torch.cat([(q - med) / 100.0, torch.log(mass)[None] / 5.0])
        if self.key_full:
            f = torch.cat([f, ((med - (self.low + self.high) / 2) / KEY_MED_SCALE)[None]])
            return 100.0 * self.keynet(f)[0]
        guess = (self.low + self.high) / 2 - med
        return guess + 100.0 * self.keynet(f)[0]

    def held(self, raw, p):
        """(B, L) the hold cell's pitch, before the key."""
        p = p.clamp(1e-4, 1 - 1e-4)
        g = torch.sigmoid(self.hold(torch.stack([torch.log(p / (1 - p)) / 4, p], -1))[..., 0]).clamp(1e-4, 1 - 1e-4)
        h = torch.zeros_like(raw[:, 0]); s = torch.zeros_like(h)
        hs, ss = [], []
        for t in range(raw.shape[1]):
            h = g[:, t] * raw[:, t] + (1 - g[:, t]) * h
            s = g[:, t] + (1 - g[:, t]) * s
            hs.append(h / s.clamp_min(1e-6)); ss.append(s)
        held, s = torch.stack(hs, 1), torch.stack(ss, 1)
        if not self.fill_start:                       # step8r3: the cell's own pitch before the first note
            return held
        first = (s >= .5).float().argmax(1)
        before = torch.arange(raw.shape[1], device=raw.device)[None] < first[:, None]
        return torch.where(before, held.gather(1, first[:, None]), held)

    def forward(self, ear, mask):
        """-> (cents (B, L) as the actuator gets them, voice probability (B, L), raw pitch, voice logit)."""
        W, G = self.memory.write(ear, mask)
        if hasattr(self.memory, "stream"):              # the Transformer memory (tf_memory): its reading stream kept
            raw, vlog = self.memory.read_raw(W, G, torch.arange(ear.shape[1], device=ear.device))
            self.hidden = self.memory.hidden
        else:
            r = torch.einsum("bvk,tk->btv", W, self.memory.code(torch.arange(ear.shape[1], device=ear.device)))
            self.hidden = self.memory.dec[:-1](torch.cat([r, G[:, None].expand(-1, r.shape[1], -1)], 2))   # as read_raw;
            out = self.memory.dec[-1](self.hidden)      # the decoder's last hidden layer kept (step9's shortcut)
            raw, vlog = RAW_MID + RAW_HALF * out[..., 0], out[..., 1]
        if getattr(self, "wires", None) is not None:    # step12: the wires between the memory, the hold and the key learn
            return self.wires(self, raw, vlog, self.hidden, mask)
        p = torch.sigmoid(vlog)
        n = mask.sum(1).long()
        shift = torch.stack([self.key(raw[b, :n[b]], p[b, :n[b]]) for b in range(len(n))])
        cents = torch.clamp(self.held(raw, p) + shift[:, None], self.low, self.high)
        return cents, p, raw, vlog


def laid_out(values, n, lead, tail):
    """(B, L) per-instant values -> (B, lead + max n + tail) in the actuator's time, and whether inside the song."""
    total = lead + int(n.max()) + tail
    t = torch.arange(total, device=values.device)[None] - lead
    idx = torch.minimum(t.clamp(min=0).expand(len(n), -1), (n[:, None] - 1))
    return values.gather(1, idx), (t >= 0) & (t < n[:, None])


def settled(ref_c, ref_v, run_ticks, back):
    """Voiced instants ``run_ticks`` into their note, not in a glide (yamabiko_step8_sim.settled in ticks)."""
    B, T = ref_v.shape
    run = torch.zeros(B, device=ref_v.device); keep = torch.zeros(B, T, dtype=torch.bool, device=ref_v.device)
    for i in range(T):
        run = torch.where(ref_v[:, i], run + 1, torch.zeros_like(run))
        keep[:, i] = (run > run_ticks) & ((ref_c[:, i] - ref_c[:, max(0, i - back)]).abs() < 50)
    return keep


def cut(s):
    """The dataclass state ``s`` with its tensors cut from the graph (truncated backpropagation through time)."""
    for k, v in vars(s).items():
        if torch.is_tensor(v):
            setattr(s, k, v.detach())
    return s


def closed_loop(actuator, valve, plant, cents, voice, params, twin, generator, voice_in=None, truncate=0):
    """step8's play on the simulated rigs: homing at full reverse, then the actuator (with gradients) and the valve
    (as it is) every tick, the plant every 10 ms.  Returns the pitch over each tick (B, T).  What comes back is
    what ``listener_for`` hears (with ``--ear-hearing`` the ear on the flute's rendered sound).  ``voice_in``: what
    the actuator reads of the voice (the memory's probability), the valve reads ``voice``.  ``twin`` is only
    passed for the call's form: the actuator is twin-free, its inputs are the score and what it hears.
    ``truncate``: every that many ticks the plant's and the actuator's state are cut from the graph, so the play
    loss reaches back at most that far through the rig (the score's path into the actuator is never cut)."""
    B, T = cents.shape; device, dtype = cents.device, cents.dtype
    listener = listener_for(plant.config)
    with torch.no_grad():
        state = plant.initial_state(B, device, dtype)
        state.position = torch.rand(B, generator=generator, device=device, dtype=dtype) * .8
        for _ in range(HOMING_STEPS):
            state = plant.step(state, -torch.ones(B, device=device, dtype=dtype), params)
        heard_state = (listener.initial_state(B, device, dtype, generator) if hasattr(listener, "ear")
                       else listener.initial_state(B, device, dtype))      # the sound's level and timbre drawn by the seed
        estimate, fast = actuator.start(B, device, dtype, twin)
    heard = torch.zeros(B, device=device, dtype=dtype)
    valid = torch.zeros(B, device=device, dtype=torch.bool)
    pwm = torch.zeros(B, device=device, dtype=dtype)
    h = torch.zeros(B, valve.config.hidden, device=device, dtype=dtype)
    queue = [torch.zeros(B, device=device, dtype=dtype) for _ in range(plant.config.valve_delay_steps)]
    prev = torch.zeros(B, device=device, dtype=dtype)
    band = twin.deadband.to(dtype)
    song = actuator.empty_song(B, T, device, dtype) if actuator.config.prev_play else None
    tick = actuator.config.tick
    out = []
    for t in range(T):
        if truncate and t and t % truncate == 0:
            state, estimate = cut(state), cut(estimate)
            fast, pwm = fast.detach(), pwm.detach()
        pwm, fast = actuator.act(actuator.features(cents, voice if voice_in is None else voice_in, t, heard, valid, pwm,
                                                   estimate, twin, song), fast)
        with torch.no_grad():
            p, h = valve.step(valve.features(cents, voice, t, heard, valid, pwm, estimate, prev), h)
        prev = p
        emit = 0.0
        for _ in range(tick):
            queue.append(p); air = queue.pop(0)
            state = plant.step(state, pwm, params)
            estimate = actuator.motor.step(estimate, pwm, twin)
            emitted, sounding = plant.flute(state, (air >= .5).to(dtype), params)
            heard, valid, heard_state = listener.step(emitted, sounding, params, heard_state, generator)
            if plant.config.motor_masking > 0:
                lost = torch.rand(valid.shape, generator=generator, device=device) < plant.config.motor_masking
                valid = valid & ~((pwm.abs() > band) & lost)
            emit = emit + emitted
        out.append(emit / tick)
    return torch.stack(out, 1)


class Step8E2E:
    def __init__(self, args, dev):
        self.dev = dev
        arrays = dict(np.load(args.memory_runtime))
        ck = torch.load(args.memory, map_location=dev, weights_only=False)
        memory = torch_model(MemoryConfig(**ck["config"])).to(dev)
        memory.load_state_dict(ck["state_dict"])
        self.memory_arrays = arrays
        self.recall = Recall(memory, arrays).to(dev)
        self.recall.fill_start = not args.no_start_fill
        twin, temp_c, plant_name = load_twin(args.twin, dev)
        self.twin = twin
        extra = {"temp_c": temp_c} if temp_c else {}
        if args.ear_hearing:
            extra["motor_masking"] = 0.0                  # the motor's noise is in the sound
        self.plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, **({} if args.hard_plant else {"soft_deadband": args.soft_deadband}), **extra),
                                              wall_gradient=True)
        self.eval_plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, **extra))
        self.actuator = NNTwinPerformer.from_checkpoint(torch.load(args.actuator, map_location=dev, weights_only=False),
                                                        self.eval_plant, dev)
        vck = torch.load(args.valve, map_location=dev, weights_only=False)
        self.valve = ValveNN.from_checkpoint(vck, self.eval_plant.config.normalize, dev).eval()
        for q in self.valve.parameters():
            q.requires_grad_(False)
        self.k = self.actuator.config.tick
        self.lead, self.tail = ticks(LEAD_STEPS, self.k), ticks(TAIL_STEPS, self.k)
        self.run, self.back = 30 // self.k, -(-15 // self.k)
        self.soft_voice = args.soft_voice

    def parameters(self, parts):
        out = []
        if "memory" in parts:
            out += list(self.recall.memory.parameters())
        if "key" in parts:
            out += list(self.recall.keynet.parameters())
        if "hold" in parts:
            out += list(self.recall.hold.parameters())
        if "actuator" in parts:
            out += list(self.actuator.parameters())
        return out

    def play(self, items, rigs, generator, plant, truncate=0):
        ear, target, voice, mask = make_batch(items, self.dev)
        n = mask.sum(1).long()
        cents, p, raw, vlog = self.recall(ear, mask)
        in_c, inside = laid_out(cents, n, self.lead, self.tail)
        in_p, _ = laid_out(p, n, self.lead, self.tail)
        in_v = (in_p >= .5) & inside
        in_s = in_p * inside if self.soft_voice else None
        ref_c, _ = laid_out(target, n, self.lead, self.tail)
        ref_v, _ = laid_out(voice, n, self.lead, self.tail)
        ref_v = (ref_v > .5) & inside
        pitch = closed_loop(self.actuator, self.valve, plant, in_c, in_v, rigs, repeat(self.twin, len(items)), generator, in_s,
                            truncate)
        keep = settled(ref_c, ref_v, self.run, self.back)
        return pitch, ref_c, keep, (cents, vlog, target, voice, mask)

    def score(self, items, spread, chunk):
        """Hits on fixed rigs (the same for every call: drawn per chunk from a fixed seed)."""
        hits, keyed, maes = [], [], []
        with torch.no_grad():
            for i in range(0, len(items), chunk):
                part = items[i:i + chunk]
                rigs = rigs_around(self.twin, len(part), spread, torch.Generator(self.dev).manual_seed(7777 + i))
                pitch, ref_c, keep, _ = self.play(part, rigs, torch.Generator(self.dev).manual_seed(i), self.eval_plant)
                err = pitch - ref_c
                for b in range(len(part)):
                    k = keep[b]
                    if k.sum() < 10:
                        continue
                    e = err[b][k]
                    hits.append(float((e.abs() <= 25).float().mean()))
                    keyed.append(float(((e - e.median()).abs() <= 25).float().mean()))
                    maes.append(float(e.abs().mean()))
        return {"hit": float(np.mean(hits)), "in_key": float(np.mean(keyed)), "mae": float(np.mean(maes)), "songs": len(hits)}

    def state(self):
        return {"memory": {k: v.detach().clone() for k, v in self.recall.state_dict().items()},
                "actuator": {k: v.detach().clone() for k, v in self.actuator.state_dict().items()}}

    def load(self, st):
        self.recall.load_state_dict(st["memory"]); self.actuator.load_state_dict(st["actuator"])


def memory_loss(cents, vlog, target, voice, mask):
    """The memory's own target: the rule's score in the notes (cents) and voice everywhere listened."""
    pitch = (F.smooth_l1_loss(cents / 100, target / 100, beta=.25, reduction="none") * voice * mask).sum() / (voice * mask).sum().clamp_min(1)
    return pitch + (F.binary_cross_entropy_with_logits(vlog, voice, reduction="none") * mask).sum() / mask.sum()


def export_step(model, name, base, out_prefix):
    """models/<name>/: ``base``'s folder with this memory and actuator; no ONNX graph."""
    src, dst = ROOT / "models" / base, ROOT / "models" / name
    dst.mkdir(parents=True, exist_ok=True)
    profile = json.loads((src / "profile.json").read_text(encoding="utf-8"))
    for key in ("ear_runtime", "valve_runtime", "heads", "twin_runtime"):
        if profile.get(key):
            shutil.copy(src / profile[key], dst / profile[key])
    arrays = dict(model.memory_arrays)
    arrays.update({k: v for k, v in export(model.recall.memory).items() if k in arrays})
    arrays.update(layers_to(model.recall.keynet, "mem.keynet"))
    for i in (0, 2):
        arrays[f"mem.hold.{i}.w"] = model.recall.hold[i].weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"mem.hold.{i}.b"] = model.recall.hold[i].bias.detach().cpu().numpy().astype(np.float32)
    mem_name, act_name = f"mem_{name}_runtime.npz", f"nn_{name}_runtime.npz"
    np.savez(dst / mem_name, **arrays)
    np.savez(dst / act_name, **export_nn(model.actuator, model.twin, 0))
    profile.update(name=name, title=f"{name}: {base} の記憶（調・休符を含む）と演奏 NN を、本番のツインの上で一緒に学び直した（E2E、{out_prefix}）",
                   memory_runtime=mem_name, runtime=act_name)
    profile.update(sound_only=True, top_cut=False, graph="onnx/step8_run.onnx")
    (dst / "profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_step8_run_onnx.py"), "--step", name], check=True)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", default="runs/tick20/mem_t20_02.pt")
    ap.add_argument("--memory-runtime", default="models/step8p9/mem_t20_02kh_runtime.npz")
    ap.add_argument("--ear", default="runs/ear/ear_08.pt")
    ap.add_argument("--actuator", default="runs/tick20/nn_f80_t20_off_02.pt")
    ap.add_argument("--valve", default="runs/tick20/valve_t20_off2.pt")
    ap.add_argument("--twin", default="runs/real/twin_y1f80_04.json", help="the production twin (step8p9's actuator)")
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--real-holdout", nargs="*", default=HOLDOUT)
    ap.add_argument("--data", default="runs/e2e8/data.pt", help="cache of the ear codes")
    ap.add_argument("--songs", type=int, default=1200)
    ap.add_argument("--seconds", type=float, nargs=2, default=(3.0, 12.0))
    ap.add_argument("--eval-seconds", type=float, nargs=2, default=(4.0, 12.0), help="the held-out synthetic songs' length")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--real-share", type=float, default=.4)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--parts", default="memory,key,hold,actuator")
    ap.add_argument("--memory-weight", type=float, default=.3)
    ap.add_argument("--soft-deadband", type=float, default=.05)
    ap.add_argument("--spread", type=float, default=.12)
    ap.add_argument("--offset-spread", type=float, default=15.0, help="the flute's offset spread over the rigs (cent)")
    ap.add_argument("--truncate", type=int, default=0, help="ticks the play loss reaches back through the rig (0: the whole song)")
    ap.add_argument("--hard-plant", action="store_true", help="train on the plant as it is evaluated (no soft deadband)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-songs", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--export", default=None, help="write models/<name>/ from the best state")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--soft-voice", action="store_true", help="the actuator reads the memory's voice probability")
    ap.add_argument("--no-start-fill", action="store_true", help="the hold cell's own pitch before the first note")
    ap.add_argument("--ear-hearing", default=None, metavar="EAR.pt",
                    help="hear the flute through this ear on its rendered sound over the rig's background")
    ap.add_argument("--noise-bank", default="runs/step8r/noise_bank.npy")
    ap.add_argument("--base", default="step8p9", help="the models/ folder the export starts from")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    torch.manual_seed(args.seed)
    if args.ear_hearing:
        from flute_rl.yamabiko.ear_hearing import ear_listener_factory
        pp.LISTENER = ear_listener_factory(args.ear_hearing, args.noise_bank or None, dev)
    import yamabiko_twin_finetune
    yamabiko_twin_finetune.SHIFTED["flute_offset_cents"] = args.offset_spread
    started = time.time()
    model = Step8E2E(args, dev)
    cache = pathlib.Path(args.data)
    if cache.exists():
        data = torch.load(cache, weights_only=False)
    else:
        ear = load_ear(args.ear, dev)
        cfg = model.recall.memory.config
        rng = np.random.default_rng(args.seed)
        train = make(rng, args.songs, tuple(args.seconds), ear, cfg, dev)
        test = make(np.random.default_rng(args.seed + 50), args.eval_songs, tuple(args.eval_seconds), ear, cfg, dev)
        real_train, real_test = real_items(args.real, args.real_holdout, ear, cfg, dev, np.random.default_rng(args.seed + 7),
                                           seconds=tuple(args.seconds))
        data = {k: at_tick(v, model.k) for k, v in (("train", train), ("test", test), ("real_train", real_train),
                                                    ("real_test", real_test))}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, cache)
    print(f"data: {len(data['train'])} synthetic, {len(data['real_train'])} real for training; "
          f"{len(data['test'])} + {len(data['real_test'])} held out  {time.time() - started:.0f}s", flush=True)
    def evaluate():
        return {"synthetic": model.score(data["test"], args.spread, args.batch),
                "real": model.score(data["real_test"], args.spread, args.batch)}

    report = {"config": vars(args), "before": evaluate()}
    print(f"before: {report['before']}  {time.time() - started:.0f}s", flush=True)
    params = model.parameters(args.parts.split(","))
    opt = torch.optim.Adam(params, lr=args.lr)
    gen = torch.Generator(dev).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    value = lambda s: s["synthetic"]["hit"] + s["real"]["hit"]
    best = {"value": value(report["before"]), "step": 0, **report["before"]}
    best_state = model.state()
    history = []
    for step in range(1, args.steps + 1):
        k = int(round(args.batch * args.real_share)) if data["real_train"] else 0
        chosen = [data["train"][i] for i in rng.choice(len(data["train"]), args.batch - k)] + \
                 [data["real_train"][i] for i in rng.choice(len(data["real_train"]), k)]
        rigs = rigs_around(model.twin, args.batch, args.spread, gen)
        pitch, ref_c, keep, (cents, vlog, target, voice, mask) = model.play(chosen, rigs, gen, model.plant, args.truncate)
        play_loss = F.smooth_l1_loss(pitch[keep] / 100, ref_c[keep] / 100, beta=.25)
        loss = play_loss + args.memory_weight * memory_loss(cents, vlog, target, voice, mask)
        opt.zero_grad(set_to_none=True); loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step()
        if step % args.log_every == 0 or step == 1:
            hit = (((pitch - ref_c).abs() <= 25) & keep).sum().item() / max(keep.sum().item(), 1)
            print(f"step {step:5d} loss {loss.item():.4f} play {play_loss.item():.4f} hit {hit:.3f} grad {gnorm:.3g}  {time.time() - started:.0f}s",
                  flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            s = evaluate()
            history.append({"step": step, **s})
            print(f"eval {step}: {s}  {time.time() - started:.0f}s", flush=True)
            if value(s) > best["value"]:
                best = {"value": value(s), "step": step, **s}
                best_state = model.state()
            out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
            out.with_suffix(".json").write_text(json.dumps({**report, "kept": best, "history": history}, indent=2),
                                                encoding="utf-8")
    model.load(best_state)
    report.update(kept=best, history=history)
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "report": report}, str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"kept step {best['step']}: {best}", flush=True)
    if args.export:
        print(f"exported {export_step(model, args.export, args.base, out.name)}", flush=True)


if __name__ == "__main__":
    main()
