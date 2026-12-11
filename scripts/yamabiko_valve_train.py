"""PC: train the valve network (tonguing) beside a frozen actuator network, around one fitted twin.

    python scripts/yamabiko_valve_train.py runs/real/twin_y1f80_01.json --actuator models/step1/nn_f80_02.pt \
        --out runs/real/valve_f80_01

The valve learns to let the air through only where the score has a note and the plunger is within ``--tol``
cent of it (the glide between notes stays silent), shutting for rests and repeated notes ahead of the
servo's delay.  Reported on 48 fixed rigs around the twin, against the rule "open when the score has a
note": the share of sounding time within 25 cent of the target, the share sounding off by more than 50 cent
(glides), and the share of the score's notes that sounded.  Writes <out>.pt, <out>.json, <out>_runtime.npz.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from flute_rl.yamabiko.features import WINDOW  # noqa: E402
from flute_rl.yamabiko.nn_performer import NNTwinPerformer, junk_rests  # noqa: E402
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig  # noqa: E402
from flute_rl.yamabiko.residual_numpy import export_valve  # noqa: E402
from flute_rl.yamabiko.valve_nn import ValveConfig, ValveNN, play_with_valve  # noqa: E402
from yamabiko_twin_finetune import load_twin, repeat, rigs_around, songs  # noqa: E402


class RuleValve(torch.nn.Module):
    """The step1 rule as a stand-in valve network: open when the score has a note now."""

    def __init__(self, normalize, tick=1):
        super().__init__()
        self.config = ValveConfig(hidden=1, tick=tick)
        self.valve = ValveNN(normalize, ValveConfig(tick=tick))

    def features(self, *args):
        return self.valve.features(*args)

    def step(self, x, h):
        return x[:, len(WINDOW)], h                    # voice[t] (the voice block starts after the cents)


def travel_target(plant, twin, cents, voice, speed_share=.8, cap=40, min_leap=150.0):
    """Open on the score's notes, except the start of a note reached by a leap of more than ``min_leap``
    cent: shut for the time the plunger needs to get there (twin's top speed x ``speed_share``, at most
    ``cap`` steps).  Rests and the score's re-articulation gaps stay shut.  It depends only on the score and
    the twin, never on what is heard: the flute must sound for the actuator to hear where it is."""
    want = voice.clone()
    flat = cents.reshape(-1)
    one = type(twin)(**{k: (v[:1].expand(flat.numel()).clone() if torch.is_tensor(v) and v.dim() == 1 else v)
                        for k, v in vars(twin).items()})
    pos = plant.position_for_cents(flat, one).reshape(cents.shape)          # (B, T) stroke positions
    speed = (twin.max_velocity_strokes_s[:1] * speed_share).item() * plant.config.dt * TICK   # strokes per step
    v = voice.cpu().numpy(); c = cents.cpu().numpy(); x = pos.detach().cpu().numpy()
    w = want.cpu().numpy()
    for b in range(v.shape[0]):
        starts = np.flatnonzero(np.diff(np.r_[0, v[b].astype(int)]) == 1)
        last = None
        for a in starts:
            if last is not None and abs(c[b, a] - c[b, last]) > min_leap:
                steps = int(min(cap, np.ceil(abs(x[b, a] - x[b, last]) / max(speed, 1e-6))))
                w[b, a:a + steps] = False
            last = a
    return torch.as_tensor(w, device=voice.device)


TICK = 1      # 10 ms steps per network step (the actuator's)
RAW_RESTS = False      # the actuator takes the rests as recalled: junk there (nn_performer.junk_rests)
SELF_HOME = 0          # an actuator that homes itself: this many network steps of rest before every song (step8's lead)


def at_tick(cents, voice):
    """Every TICK-th step of 10 ms songs (and junk in the rests for an actuator of ``raw_rests``)."""
    if TICK > 1:
        cents, voice = cents[:, ::TICK].contiguous(), voice[:, ::TICK].contiguous()
    if RAW_RESTS:
        cents = junk_rests(cents, voice)
    if SELF_HOME:                                       # the rest before the song, the target at its first note
        cents = torch.cat([cents[:, :1].expand(-1, SELF_HOME), cents], 1)
        voice = torch.cat([torch.zeros_like(voice[:, :SELF_HOME]), voice], 1)
    return cents, voice


def whistle_songs(rng, count, steps, device):
    """Targets as the whistle copy makes them (synthetic whistles, flute_rl.yamabiko.score_memory.teacher):
    fast notes, glides and short gaps, padded / cut to ``steps``."""
    from flute_rl.yamabiko.ear_synth import phrase
    from flute_rl.yamabiko.score_memory import MemoryConfig, teacher
    cfg = MemoryConfig()
    cs, vs = [], []
    while len(cs) < count:
        _, c, _ = phrase(rng, steps / 100 + 1)
        t = teacher(c, cfg, {"max_gap_steps": 2})
        if t is None:
            continue
        tc, tv = t
        cs.append(np.r_[tc, np.full(steps, tc[-1])][:steps]); vs.append(np.r_[tv, np.zeros(steps, bool)][:steps])
    return at_tick(torch.tensor(np.stack(cs), device=device, dtype=torch.float32), torch.tensor(np.stack(vs), device=device))


def scores(emitted, sounding, cents, voice):
    error = (emitted - cents).abs()
    s, v = sounding & voice, voice
    on = float((error[s] < 25).float().mean()) if s.any() else 0.0
    glide = float(((error > 50) & sounding).float().sum() / sounding.float().sum().clamp_min(1))
    coverage = float(s.float().sum() / v.float().sum().clamp_min(1))
    return {"on_target": on, "glide": glide, "coverage": coverage}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("twin")
    ap.add_argument("--actuator", required=True, help="the frozen actuator network (NNTwinPerformer .pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=40.0, help="--target heard: open only within this many cent")
    ap.add_argument("--min-leap", type=float, default=150.0, help="--target travel: shut only for leaps over this [cent]")
    ap.add_argument("--cap", type=int, default=40, help="--target travel: shut at most this many steps")
    ap.add_argument("--whistle-songs", type=float, default=0.0,
                    help="share of training songs made from synthetic whistles by the rule pipeline (fast, gappy)")
    ap.add_argument("--target", choices=["travel", "heard", "score"], default="travel",
                    help="travel: shut for rests, re-articulation and the travel of a leap (score and twin only); "
                         "heard: open only where the flute sounds within --tol (it learns to stay shut)")
    ap.add_argument("--twin-free", action="store_true", help="step7: no twin position / velocity inputs")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=128, help="rigs played at once (128 since 2026-11-25)")
    ap.add_argument("--song-steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--chatter", type=float, default=.05, help="cost of the mean |change| of the valve command")
    ap.add_argument("--rest-weight", type=float, default=0.0,
                    help="extra weight of the loss in the score's rests of --rest-steps or less (between two notes)")
    ap.add_argument("--rest-steps", type=int, default=20, help="in 10 ms steps")
    ap.add_argument("--keep-last", action="store_true", help="keep the last evaluated step, not the best by the score")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--spread", type=float, default=.12)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ear-hearing", default=None, metavar="EAR.pt",
                    help="hear the flute through this ear on its rendered sound over the rig's background "
                         "(flute_rl/yamabiko/ear_hearing.py) instead of the pitch with a noise model; the motor's "
                         "masking is then left to the sound")
    ap.add_argument("--noise-bank", default="runs/step8r/noise_bank.npy", help="--ear-hearing: the rig's background")
    ap.add_argument("--soft-hearing", action="store_true",
                    help="--ear-hearing: the networks read the ear's voicing probability, not >= .5 (step8r4)")
    ap.add_argument("--recall-songs", default=None,
                    help="songs as the memory recalls them (scripts/yamabiko_recall_songs.py, made with --runtime), "
                         "mixed into the training songs at --recall-share")
    ap.add_argument("--recall-share", type=float, default=.5)
    ap.add_argument("--soft-voice", action="store_true",
                    help="with --recall-songs: the valve (and the actuator) read the memory's voice probability; "
                         "the targets keep voice >= .5 (step8r4)")
    args = ap.parse_args(); device = args.device
    hearing = {}
    if args.ear_hearing:
        from flute_rl.yamabiko import physical_plant as _pp
        from flute_rl.yamabiko.ear_hearing import ear_listener_factory
        _pp.LISTENER = ear_listener_factory(args.ear_hearing, args.noise_bank or None, device, soft=args.soft_hearing)
        hearing = {"motor_masking": 0.0}
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    twin, temp_c, plant_name = load_twin(args.twin, device)
    plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, **hearing, **({"temp_c": temp_c} if temp_c else {})))
    actuator = NNTwinPerformer.from_checkpoint(torch.load(args.actuator, map_location=device, weights_only=False),
                                               plant, device).eval()
    for p in actuator.parameters():
        p.requires_grad_(False)
    global TICK, RAW_RESTS, SELF_HOME
    TICK = actuator.config.tick                        # the valve network runs with the actuator
    RAW_RESTS = actuator.config.raw_rests
    if actuator.config.self_home:                      # step8's lead then: the lead and the homing's time
        from flute_rl.yamabiko.features import ticks
        from flute_rl.yamabiko.step8 import HOMING_STEPS, LEAD_STEPS
        SELF_HOME = ticks(LEAD_STEPS, TICK) + -(-HOMING_STEPS // TICK)
    args.cap = max(1, -(-args.cap // TICK))
    valve = ValveNN(plant.config.normalize, ValveConfig(twin_free=args.twin_free, tick=TICK)).to(device)
    generator = torch.Generator(device).manual_seed(args.seed)
    eval_rigs = rigs_around(twin, 48, args.spread, torch.Generator(device).manual_seed(7777))
    eval_twin = repeat(twin, 48)
    recall = None
    if args.recall_songs:
        r = np.load(args.recall_songs)
        if int(r["tick"]) != TICK:
            raise SystemExit(f"{args.recall_songs} is in steps of {int(r['tick'])}, the network's of {TICK}")
        recall = (r["cents"], r["prob"] if (args.soft_voice and "prob" in r) else r["voice"].astype(np.float32))

    def with_recall(rng, cents, voice, share):
        """``share`` of the songs replaced by recalled ones; voice as the networks read it (float with
        --soft-voice: the memory's probability, 0/1 on the rule's songs) and as the targets use it (>= .5)."""
        voice = voice.float() if args.soft_voice else voice
        k = int(round(len(cents) * share)) if recall is not None else 0
        if k:
            rows = rng.choice(len(recall[0]), k)
            T = cents.shape[1]
            take = lambda a: torch.tensor(np.stack([np.resize(x, T) for x in a[rows]]), device=device)  # noqa: E731
            rv = take(recall[1]).float()
            cents = torch.cat([cents[:len(cents) - k], take(recall[0]).to(cents.dtype)])
            voice = torch.cat([voice[:len(voice) - k], rv if args.soft_voice else rv >= .5])
        mask = voice >= .5 if voice.is_floating_point() else voice
        return cents, voice, mask

    eval_cents, eval_voice = at_tick(*songs(np.random.default_rng(900), 48, 500, device, plant.config))
    eval_sets = [("", *with_recall(np.random.default_rng(902), eval_cents, eval_voice, 0.0))]
    whistle_cents, whistle_voice = whistle_songs(np.random.default_rng(901), 48, 500, device)
    eval_sets.append(("whistle_", *with_recall(np.random.default_rng(903), whistle_cents, whistle_voice, 0.0)))
    if recall is not None:                              # the songs as step8 recalls them
        eval_sets.append(("recall_", *with_recall(np.random.default_rng(904), eval_cents, eval_voice, 1.0)))
    batch_twin = repeat(twin, args.batch)

    def evaluate(model):
        """Scores on the usual songs, and (as whistle_*) on whistle-copy scores."""
        out = {}
        for prefix, c, v, m in eval_sets:
            with torch.no_grad():
                emitted, air, sounding, cmd = play_with_valve(actuator, model, plant, c, v, eval_rigs, eval_twin,
                                                              torch.Generator(device).manual_seed(0))
            out.update({prefix + k: x for k, x in scores(emitted, sounding, c, m).items()})
        return out

    rule = evaluate(RuleValve(plant.config.normalize, TICK).to(device))
    print("rule  (open on the score's notes): " + json.dumps({k: round(v, 3) for k, v in rule.items()}), flush=True)
    best, history, started = None, [], time.time()
    optimizer = torch.optim.AdamW(valve.parameters(), lr=args.lr, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=args.lr * .05)
    for step in range(1, args.steps + 1):
        rigs = rigs_around(twin, args.batch, args.spread, generator)
        cents, voice = at_tick(*songs(rng, args.batch, args.song_steps, device, plant.config))
        if args.whistle_songs:
            k = int(round(args.batch * args.whistle_songs))
            wc, wv = whistle_songs(rng, k, args.song_steps, device)
            cents, voice = torch.cat([cents[:args.batch - k], wc]), torch.cat([voice[:args.batch - k], wv])
        cents, vin, voice = with_recall(rng, cents, voice, args.recall_share)
        emitted, air, sounding, cmd = play_with_valve(actuator, valve, plant, cents, vin, rigs, batch_twin, generator)
        if args.target == "travel":
            want = travel_target(plant, batch_twin, cents, voice, cap=args.cap, min_leap=args.min_leap).to(air.dtype)
        elif args.target == "score":                   # tongue exactly as the score: open on its notes
            want = voice.to(air.dtype)
        else:
            want = (voice & ((emitted - cents).abs() < args.tol)).to(air.dtype)
        d = -(-plant.config.valve_delay_steps // TICK)     # the air's delay in ticks
        weight = None
        if args.rest_weight:                                # the score's short rests count more: tonguing
            vb = voice.cpu().numpy().astype(bool); wb = np.ones(vb.shape, np.float32)
            for i in range(vb.shape[0]):
                edges = np.diff(np.r_[0, (~vb[i]).astype(int), 0])
                for a0, b0 in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                    if a0 > 0 and b0 < vb.shape[1] and (b0 - a0) * TICK <= args.rest_steps:
                        wb[i, a0:b0] += args.rest_weight
            weight = torch.as_tensor(wb, device=air.device)[:, d:]
        loss = (F.binary_cross_entropy(air[:, d:].clamp(1e-5, 1 - 1e-5), want[:, d:], weight=weight)
                + args.chatter * (cmd[:, 1:] - cmd[:, :-1]).abs().mean())
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(valve.parameters(), 1.0); optimizer.step(); schedule.step()
        if step == 1 or step % 10 == 0:
            print(f"step {step:4d} loss {float(loss):.4f}  {time.time() - started:6.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(valve)
            score = sum(m[p + "glide"] + (1 - m[p + "coverage"]) * .5 + (1 - m[p + "on_target"])
                        for p in ("", "whistle_")) / 2
            history.append({"step": step, **m})
            print(f"eval {step}: " + json.dumps({k: round(v, 3) for k, v in m.items()}) + f" score {score:.3f}", flush=True)
            if best is None or score < best["score"] or args.keep_last:
                best = {"step": step, "score": score, **m}
                best_state = {k: v.detach().clone() for k, v in valve.state_dict().items()}
    valve.load_state_dict(best_state)
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(valve.checkpoint(best=best, twin=args.twin, actuator=args.actuator), str(out) + ".pt")
    report = {"twin": args.twin, "actuator": args.actuator, "rule": rule, "kept": best, "history": history,
              **{k: v for k, v in vars(args).items() if k not in ("twin", "actuator")}}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(str(out) + "_runtime.npz", **export_valve(valve))
    print(f"kept step {best['step']}: " + json.dumps({k: round(v, 3) for k, v in best.items() if k != 'step'})
          + "  rule: " + json.dumps({k: round(v, 3) for k, v in rule.items()}))
    print(f"saved {out}.pt, {out}.json and {out}_runtime.npz")


if __name__ == "__main__":
    main()
