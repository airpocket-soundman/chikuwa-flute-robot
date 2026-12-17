"""PC: train the network-only performer (flute_rl/yamabiko/nn_performer.py) around one fitted twin.

    python scripts/yamabiko_nn_train.py runs/real/twin_y1_02.json --teacher runs/real/twin_y1_02_tuned.pt \
        --out runs/real/nn_y1_01

1. imitation: the teacher (a residual performer: skeleton + network) plays songs on rigs drawn around the
   twin; the network learns its commands from what the teacher heard (teacher forcing)
2. closed loop: the network plays the simulator itself and learns from pitch error plus ``--smooth`` x the
   mean |change of PWM| per step, with the rig's static friction and the motor hiding the flute
   (PhysicalPlantConfig.yamabiko1)

The weights kept are the ones with the best score (play error + 100 x smooth x mean |dPWM|) on 48 fixed
rigs around the twin; the teacher's score is printed for comparison.  Writes ``<out>.pt``, ``<out>.json``
and ``<out>_runtime.npz`` (NumPy, for the server's play).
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
from flute_rl.yamabiko.nn_performer import NNConfig, NNTwinPerformer, junk_rests  # noqa: E402
from flute_rl.yamabiko.physical_plant import DifferentiableMotorFlute, PhysicalPlantConfig  # noqa: E402
from flute_rl.yamabiko.residual_numpy import export_nn  # noqa: E402
from flute_rl.yamabiko.residual_performer import ResidualTwinPerformer  # noqa: E402
from yamabiko_twin_finetune import load_twin, repeat, rigs_around, songs  # noqa: E402


def teacher_play(teacher, plant, rigs, twin, cents, voice, generator):
    trace = []
    with torch.no_grad():
        result, _ = teacher.perform(plant, cents, voice, rigs, None, generator, twin=twin, trace=trace)
    heard = torch.stack([h for h, _ in trace], 1); valid = torch.stack([v for _, v in trace], 1)
    return result, heard, valid


TICK = 1      # 10 ms steps per network step (--tick)


def next_note(cents, voice):
    """For every step: the pitch of the next note (the note itself while it sounds, the last note after the end)."""
    out = cents.clone()
    nxt = torch.where(voice[:, -1], cents[:, -1], torch.full_like(cents[:, -1], float("nan")))
    for t in range(cents.shape[1] - 1, -1, -1):
        nxt = torch.where(voice[:, t], cents[:, t], nxt)
        out[:, t] = nxt
    last = torch.where(voice, cents, torch.full_like(cents, float("nan")))       # after the last note: the last note
    for t in range(1, cents.shape[1]):
        last[:, t] = torch.where(torch.isnan(last[:, t]), last[:, t - 1], last[:, t])
    return torch.where(torch.isnan(out), last, out)


def rest_cost(result, cents, voice, weight):
    """``--rest-next``: in the rests (silent, the valve shut) the plunger should already wait at the next note."""
    if not weight:
        return 0.0
    target = next_note(cents, voice)
    rest = ~voice & torch.isfinite(target)
    if not rest.any():
        return 0.0
    gap = (result["pitch_cents"] - target)[rest]
    return weight * F.smooth_l1_loss(gap / 100, torch.zeros_like(gap), beta=.2)


def measure(result, cents, voice):
    """(pitch error per step, mean |change of PWM| per 10 ms: a network every 20 ms counts half its change)."""
    error = result["pitch_cents"] - cents
    tv = (result["pwm"][:, 1:] - result["pwm"][:, :-1]).abs().mean() / TICK
    return error, tv


RAW_RESTS = False      # --raw-rests: junk in the rests
RECALL = None          # --recall-songs: (cents, voice) of songs as the memory recalls them, at the network's tick
RECALL_SHARE = 0.0
SOFT = False           # --soft-voice: the network reads the memory's voice probability (the loss masks stay >= .5)


def song_set(rng, batch, steps, device, config):
    """``songs`` of ``steps`` 10 ms steps, at the network's tick (every TICK-th step); with RAW_RESTS junk in the
    rests (the error is only counted on the notes)."""
    cents, voice = songs(rng, batch, steps, device, config)
    if TICK > 1:
        cents, voice = cents[:, ::TICK].contiguous(), voice[:, ::TICK].contiguous()
    if RAW_RESTS:
        g = torch.Generator(device).manual_seed(int(rng.integers(1 << 31)))
        cents = junk_rests(cents, voice, g)
    k = int(round(batch * RECALL_SHARE)) if RECALL is not None else 0
    if k:                                            # songs as step8 reads them from the memory (real rests)
        rc, rv = RECALL[:2]
        if SOFT:
            rv = RECALL[2]
        rows = rng.choice(len(rc), k)
        T = cents.shape[1]
        take = lambda a: np.stack([np.resize(r, T) for r in a[rows]])      # noqa: E731
        cents = torch.cat([cents[:batch - k], torch.tensor(take(rc), device=device, dtype=cents.dtype)])
        voice = voice.float() if SOFT else voice
        voice = torch.cat([voice[:batch - k], torch.tensor(take(rv), device=device, dtype=voice.dtype)])
    elif SOFT:
        voice = voice.float()
    return cents, voice


def split_voice(cents, voice):
    """(cents, voice as a mask, what the network reads): with --soft-voice the probability, else None."""
    if voice.is_floating_point():
        return cents, voice >= .5, voice
    return cents, voice, None


def valve_miss(result, voice):
    """Mean fraction of steps the air does not follow the score (open in a rest, shut in a note)."""
    if "valve" not in result:
        return torch.zeros((), device=voice.device)
    v = voice.to(result["valve"].dtype)
    return (v * (1 - result["valve"]) + (1 - v) * result["valve"]).mean()


def with_lead(cents, voice, rng, lead):
    """A rest of ``lead`` (lo, hi) steps before every song, the target held at its first note: the network
    homes the plunger and gets to that note in it."""
    if not lead:
        return cents, voice
    n = int(rng.integers(*lead))
    first = cents[:, :1].expand(-1, n)
    rest = torch.zeros(voice.shape[0], n, dtype=voice.dtype, device=voice.device)
    return torch.cat([first, cents], 1), torch.cat([rest, voice], 1)


def dump_step(folder, step, cents, voice, result, trace, rigs, twin, loss, mae):
    """One training step's batch for the twin viewer: the songs, and every rig's play and its parameters
    (as the ratio to the twin, or the shift from it)."""
    folder = pathlib.Path(folder); folder.mkdir(parents=True, exist_ok=True)
    c = lambda t: t.detach().float().cpu().numpy()
    params = {}
    for name, value in vars(rigs).items():
        if value is None:
            continue
        base = getattr(twin, name, None)
        if base is None:
            continue
        params[name] = c(value.float())
        params["twin_" + name] = c(base.float().reshape(-1))[:1]
    np.savez_compressed(folder / f"step_{step}.npz", step=step, loss=loss, mae=mae,
                        cents=c(cents), voice=c(voice).astype(bool), pitch=c(result["pitch_cents"]),
                        pwm=c(result["pwm"]), **{k: c(v) for k, v in trace.items()},
                        **{"rig_" + k: v for k, v in params.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("twin")
    ap.add_argument("--teacher", required=True, help="residual performer checkpoint to imitate first")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imitate-steps", type=int, default=150)
    ap.add_argument("--soft-deadband", type=float, default=0.0,
                    help="train through a softplus deadband edge of this width (evaluation keeps the exact one)")
    ap.add_argument("--positions", action="store_true", help="also feed the twin's position of target and heard")
    ap.add_argument("--all-nn", action="store_true",
                    help="every actuator command from the network: valve output, motor current input, self homing")
    ap.add_argument("--valve-weight", type=float, default=1.0, help="weight of the valve-follows-the-score cost")
    ap.add_argument("--song-slot", type=int, default=0,
                    help="practice: a song memory of this size per step (from --init, its weights start at 0)")
    ap.add_argument("--prev-play", action="store_true",
                    help="practice by the record of the previous play (iterative learning control), from --init")
    ap.add_argument("--plays", type=int, default=1,
                    help="practice: plays of the same song on the same rig per episode, the song memory kept "
                         "between them; later plays weigh more")
    ap.add_argument("--eval-plays", type=int, default=5)
    ap.add_argument("--dump-steps", type=int, nargs="*", default=None,
                    help="training steps whose batch (every rig's play) is saved for the twin viewer "
                         "(default: about 13 spread over the run; none with --no-dump)")
    ap.add_argument("--no-dump", action="store_true", help="save no training steps for the twin viewer")
    ap.add_argument("--dump-dir", default=None,
                    help="where --dump-steps go (step_<n>.npz; default runs/twin_viewer/<name of --out>)")
    ap.add_argument("--rig-memory", type=int, default=0,
                    help="step7: a rig memory of this size kept across different songs on the same rig (from --init)")
    ap.add_argument("--rig-aux", type=float, default=0.0,
                    help="--rig-memory: weight of guessing the rig from the memory after each song (training only)")
    ap.add_argument("--rig-rate", type=float, default=None, help="--rig-memory: the memory's write rate")
    ap.add_argument("--new-lr", type=float, default=10.0, help="learning-rate factor for the newly added parts")
    ap.add_argument("--rig-oracle", action="store_true",
                    help="stage 1 of the rig memory: the true rig (nn_performer.RIG_AUX) is its content, never written")
    ap.add_argument("--rig-fit", action="store_true",
                    help="stage 2: the network from --init (a --rig-oracle one) is frozen; only the rig memory is "
                         "trained to tell the rig, from what it hears over songs on the same rig")
    ap.add_argument("--songs-per-rig", type=int, default=3,
                    help="--rig-memory: different songs played one after another on the same rigs per episode")
    ap.add_argument("--twin-free", action="store_true",
                    help="step7: drop the twin's position / velocity / positions inputs (from --init by name)")
    ap.add_argument("--init", default=None, help="start from this NN checkpoint (then imitation is skipped)")
    ap.add_argument("--hidden", type=int, default=0,
                    help="width of the actuator built from random (default: NNConfig's 64).  The E2E runs of step9 "
                         "reach their best at 256 (--actuator-hidden there), so the split-trained bench needs the "
                         "same knob to be compared at the same width (2026-12-17)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--smooth", type=float, default=.3)
    ap.add_argument("--spread", type=float, default=.12)
    ap.add_argument("--batch", type=int, default=128,
                    help="rigs played at once (128 since 2026-11-25: as good as 32 x 4 the steps, in a quarter of the time)")
    ap.add_argument("--song-steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-3, help="(2e-3 with 128 rigs; it was 1e-3 with 32)")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--raw-rests", action="store_true",
                    help="junk in the songs' rests (nn_performer.junk_rests): the network learns to ignore the score's "
                         "pitch there, so step8 can give the memory's pitch in rests as it is (no rule holding the note)")
    ap.add_argument("--self-home", action="store_true",
                    help="the network homes the plunger itself from wherever it is, in a rest of 1.2 to 2 s before the "
                         "song (step8 then has no homing run: its lead is the homing's time and the lead before)")
    ap.add_argument("--offset-spread", type=float, default=None,
                    help="cents the rigs' flute offset is spread by (+-; default 5): wider when step8 adds no "
                         "calibration offset to the score (profile \"shift\": false)")
    ap.add_argument("--record-keys", type=int, default=0,
                    help="the practice record as a holographic memory of this many frequencies (from --init: the network "
                         "learns to read the record through its cross-talk)")
    ap.add_argument("--rest-next", type=float, default=0.0,
                    help="weight of the pitch in the rests against the next note's (the plunger waits there, unheard)")
    ap.add_argument("--recall-songs", default=None,
                    help="songs as the memory recalls them (scripts/yamabiko_recall_songs.py), mixed into the songs "
                         "(training and evaluation) at --recall-share")
    ap.add_argument("--recall-share", type=float, default=.5)
    ap.add_argument("--tick", type=int, default=None,
                    help="10 ms steps per network step (2: every 20 ms; default: the --init network's, else 1); "
                         "the plant stays at 10 ms, the command held for the tick")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--soft-voice", action="store_true",
                    help="with --recall-songs made with their probability: the network reads the memory's voice "
                         "probability, not voice >= .5 (the synthetic songs' 0/1 as it is)")
    ap.add_argument("--ear-hearing", default=None, metavar="EAR.pt",
                    help="hear the flute through this ear on its rendered sound over the rig's background "
                         "(flute_rl/yamabiko/ear_hearing.py) instead of the pitch with a noise model; the motor's "
                         "masking is then left to the sound")
    ap.add_argument("--noise-bank", default="runs/step8r/noise_bank.npy", help="--ear-hearing: the rig's background")
    ap.add_argument("--soft-hearing", action="store_true",
                    help="--ear-hearing: the network reads the ear's voicing probability, not >= .5 (step8r4)")
    args = ap.parse_args(); device = args.device
    hearing = {}
    if args.ear_hearing:
        from flute_rl.yamabiko import physical_plant as _pp
        from flute_rl.yamabiko.ear_hearing import ear_listener_factory
        _pp.LISTENER = ear_listener_factory(args.ear_hearing, args.noise_bank or None, device, soft=args.soft_hearing)
        hearing = {"motor_masking": 0.0}
    if args.no_dump:
        args.dump_steps = []
    elif args.dump_steps is None:                    # the log for the twin viewer, kept by default
        args.dump_steps = sorted({s for s in [1, 2, 5, 10, 25, 50] if s <= args.steps}
                                 | {max(1, round(args.steps * f)) for f in (.1, .2, .3, .4, .5, .6, .8, 1.0)})
    if args.dump_steps and not args.dump_dir:
        args.dump_dir = str(pathlib.Path("runs/twin_viewer") / pathlib.Path(args.out).name)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    if args.offset_spread is not None:
        import yamabiko_twin_finetune
        yamabiko_twin_finetune.SHIFTED["flute_offset_cents"] = args.offset_spread
    twin, temp_c, plant_name = load_twin(args.twin, device)
    plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(plant_name, **hearing, **({"temp_c": temp_c} if temp_c else {})))
    train_plant = DifferentiableMotorFlute(PhysicalPlantConfig.named(
        plant_name, soft_deadband=args.soft_deadband, **hearing, **({"temp_c": temp_c} if temp_c else {})))
    teacher = ResidualTwinPerformer.from_checkpoint(torch.load(args.teacher, map_location=device, weights_only=False),
                                                    plant, device).eval()
    if args.init:
        upgrade = dict(valve=True, current=True, self_home=True) if args.all_nn else {}
        if args.self_home:
            upgrade.update(self_home=True)
        if args.twin_free:
            upgrade.update(twin_free=True, positions=False)
        if args.song_slot:
            upgrade.update(song_slot=args.song_slot)
        if args.prev_play:
            upgrade.update(prev_play=True)
        if args.rig_memory:
            upgrade.update(rig_memory=args.rig_memory)
            if args.rig_rate is not None:
                upgrade.update(rig_rate=args.rig_rate)
        if args.tick:
            upgrade.update(tick=args.tick)
        if args.raw_rests:
            upgrade.update(raw_rests=True)
        if args.record_keys:
            upgrade.update(record_keys=args.record_keys)
        model = NNTwinPerformer.from_checkpoint(torch.load(args.init, map_location=device, weights_only=False),
                                                plant, device, **upgrade)
        args.imitate_steps = 0
    else:
        cfg = NNConfig(positions=args.positions and not args.twin_free,
                       twin_free=args.twin_free, tick=args.tick or 1)
        if args.hidden:
            import dataclasses
            cfg = dataclasses.replace(cfg, hidden=args.hidden)
        model = NNTwinPerformer(plant, cfg).to(device)
    global TICK, RAW_RESTS, RECALL, RECALL_SHARE, SOFT
    TICK, RAW_RESTS = model.config.tick, model.config.raw_rests
    if args.recall_songs:
        r = np.load(args.recall_songs)
        if int(r["tick"]) != TICK:
            raise SystemExit(f"{args.recall_songs} is in steps of {int(r['tick'])}, the network's of {TICK}")
        RECALL, RECALL_SHARE = (r["cents"], r["voice"], r["prob"] if "prob" in r else r["voice"]), args.recall_share
        SOFT = args.soft_voice and "prob" in r
    if TICK > 1 and args.imitate_steps:
        raise SystemExit("imitation needs a teacher at the network's tick: start from --init")
    generator = torch.Generator(device).manual_seed(args.seed)
    eval_rigs = rigs_around(twin, 48, args.spread, torch.Generator(device).manual_seed(7777))
    eval_twin = repeat(twin, 48)
    lead = (120 // TICK, 200 // TICK) if model.config.self_home else None
    eval_cents, eval_voice, eval_vin = split_voice(*with_lead(*song_set(np.random.default_rng(900), 48, 500, device, plant.config),
                                                              np.random.default_rng(901), lead))
    batch_twin = repeat(twin, args.batch)

    practice = bool(model.config.song_slot or model.config.prev_play)
    rig_mode = bool(model.config.rig_memory)
    if args.rig_fit:                                 # stage 2: only the rig memory learns
        for n, p_ in model.named_parameters():
            p_.requires_grad_(n.startswith("rigmem."))
    if rig_mode:                                     # different songs, one after another, on the same rigs
        eval_sets = [with_lead(*song_set(np.random.default_rng(900 + k), 48, 500, device, plant.config),
                               np.random.default_rng(1900 + k), lead) for k in range(args.eval_plays)]

    def evaluate():
        """(MAE, |dPWM|, score) of the last play; with a song memory the same songs are played ``--eval-plays``
        times on the same rigs and ``evaluate.per_play`` keeps every play's MAE (practice should lower it)."""
        song, per_play = None, []
        if rig_mode:
            rig = None
            with torch.no_grad():
                model.eval()
                for k, (ec, ev) in enumerate(eval_sets):
                    if args.rig_oracle:
                        rig = model.rig_answer(eval_rigs, eval_twin)
                    result = model.perform(plant, ec, ev, eval_rigs, eval_twin, torch.Generator(device).manual_seed(k),
                                           rig=rig, rig_write=not args.rig_oracle)
                    rig = result["rig"]
                    error, tv = measure(result, ec, ev)
                    per_play.append(round(float(error[ev].abs().mean()), 2))
                model.train()
            evaluate.per_play = per_play
            evaluate.miss = 0.0
            mae = float(np.mean(per_play[1:]))                  # the songs after the first on a rig
            return mae, float(tv), mae + 100 * args.smooth * float(tv)
        with torch.no_grad():
            model.eval()
            for play in range(args.eval_plays if practice else 1):
                result = model.perform(plant, eval_cents, eval_voice, eval_rigs, eval_twin,
                                       torch.Generator(device).manual_seed(play), song=song, voice_in=eval_vin)
                song = result["song"]
                error, tv = measure(result, eval_cents, eval_voice)
                per_play.append(round(float(error[eval_voice].abs().mean()), 2))
            model.train()
        evaluate.per_play = per_play
        mae = float(np.mean(per_play[1:])) if practice else per_play[0]       # practice: plays 2.. count
        miss = float(valve_miss(result, eval_voice))
        evaluate.miss = miss
        rest_gap = 0.0                                # --rest-next: how far from the next note it waits in the rests
        if args.rest_next:
            target = next_note(eval_cents, eval_voice)
            rest = ~eval_voice & torch.isfinite(target)
            rest_gap = float((result["pitch_cents"] - target)[rest].abs().mean()) if rest.any() else 0.0
        evaluate.rest_gap = rest_gap
        return mae, float(tv), (mae + 100 * args.smooth * float(tv) + 100 * args.valve_weight * miss
                                + args.rest_next * rest_gap)

    evaluate.miss, evaluate.rest_gap = 0.0, 0.0
    if TICK == 1:
        t_result, _, _ = teacher_play(teacher, plant, eval_rigs, eval_twin, eval_cents, eval_voice,
                                      torch.Generator(device).manual_seed(0))
        t_error, t_tv = measure(t_result, eval_cents, eval_voice)
        teacher_eval = {"mae": float(t_error[eval_voice].abs().mean()), "dpwm": float(t_tv)}
    else:                                            # the teacher plays every 10 ms: not comparable
        teacher_eval = {"mae": float("nan"), "dpwm": float("nan")}
    print(f"teacher: MAE {teacher_eval['mae']:.1f} cents, mean |dPWM| {teacher_eval['dpwm']:.3f}", flush=True)

    history, started = [], time.time()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    for step in range(1, args.imitate_steps + 1):
        rigs = rigs_around(twin, args.batch, args.spread, generator)
        cents, voice = songs(rng, args.batch, args.song_steps, device, plant.config)
        result_t, heard, valid = teacher_play(teacher, plant, rigs, batch_twin, cents, voice, generator)
        pred = model.imitate(cents, voice, heard, valid, result_t["pwm"], batch_twin)
        loss = F.mse_loss(pred, result_t["pwm"])
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        if step == 1 or step % 25 == 0:
            print(f"imitate {step:4d} mse {float(loss):.4f}  {time.time() - started:6.0f}s", flush=True)
    mae, tv, score = evaluate()
    print(f"{'start' if args.init else 'after imitation'}: MAE {mae:.1f} cents, mean |dPWM| {tv:.3f}"
          f"{f', rest gap {evaluate.rest_gap:.0f} cents' if args.rest_next else ''}"
          f"{f'  per play {evaluate.per_play}' if (practice or rig_mode) else ''}", flush=True)
    best = {"step": 0, "mae": mae, "dpwm": tv, "score": score, "per_play": evaluate.per_play}
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history.append({"step": 0, "mae": mae, "dpwm": tv})

    new = [p for n, p in model.named_parameters() if n.startswith(("rigmem.", "rig_aux."))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("rigmem.", "rig_aux."))]
    optimizer = torch.optim.AdamW([{"params": rest, "lr": args.lr * .3},
                                   {"params": new, "lr": args.lr * .3 * args.new_lr}], weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=args.lr * .03)
    for step in range(1, args.steps + 1):
        rigs = rigs_around(twin, args.batch, args.spread, generator)
        cents, voice, vin = split_voice(*with_lead(*song_set(rng, args.batch, args.song_steps, device, plant.config), rng, lead))
        if rig_mode:                                   # different songs on the same rigs, the rig memory kept
            rig, loss, weights = None, 0.0, np.linspace(.3, 1.0, args.songs_per_rig)
            answer = model.rig_answer(rigs, batch_twin)
            if args.rig_oracle:                        # stage 1: one song, the true rig as the memory
                weights = np.ones(1)
            for weight in weights:
                result = model.perform(train_plant, cents, voice, rigs, batch_twin, generator,
                                       rig=answer if args.rig_oracle else rig, rig_write=not args.rig_oracle)
                rig = result["rig"]
                error, tv = measure(result, cents, voice)
                miss = valve_miss(result, voice)
                if args.rig_fit:                       # stage 2: the memory after each song should tell the rig
                    loss = loss + float(weight) * F.mse_loss(rig, answer)
                else:
                    loss = loss + float(weight) * (F.smooth_l1_loss(error[voice] / 100, torch.zeros_like(error[voice]), beta=.2)
                                                   + args.smooth * tv + args.valve_weight * miss)
                if args.rig_aux:
                    answer = model.rig_answer(rigs, batch_twin)
                    loss = loss + args.rig_aux * F.mse_loss(model.rig_aux(rig), answer)
                cents, voice = with_lead(*song_set(rng, args.batch, args.song_steps, device, plant.config), rng, lead)
            loss = loss / float(weights.sum())
        song, weights = None, (np.linspace(.3, 1.0, args.plays) if args.plays > 1 else np.ones(1))
        if rig_mode:
            weights = []
        else:
            loss = 0.0
        trace = {} if step in args.dump_steps and args.dump_dir else None
        for weight in weights:                         # the same songs on the same rigs, the memory kept
            result = model.perform(train_plant, cents, voice, rigs, batch_twin, generator, song=song,
                                   trace=trace if weight == weights[-1] else None, voice_in=vin)
            song = result["song"]
            error, tv = measure(result, cents, voice)
            miss = valve_miss(result, voice)
            loss = loss + float(weight) * (F.smooth_l1_loss(error[voice] / 100, torch.zeros_like(error[voice]), beta=.2)
                                           + args.smooth * tv + args.valve_weight * miss
                                           + rest_cost(result, cents, voice, args.rest_next))
        if not rig_mode:
            loss = loss / float(np.sum(weights))
        if trace:
            dump_step(args.dump_dir, step, cents, voice, result, trace, rigs, twin, float(loss),
                      float(error[voice].abs().mean()))
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); schedule.step()
        if step == 1 or step % 10 == 0:
            print(f"step {step:4d} loss {float(loss):.4f} MAE {float(error[voice].abs().mean()):6.1f} |dPWM| {float(tv):.3f}"
                  f" valve miss {float(miss):.3f}"
                  f"  {time.time() - started:6.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            mae, tv_e, score = evaluate()
            history.append({"step": step, "mae": mae, "dpwm": tv_e, "per_play": evaluate.per_play})
            print(f"eval {step}: MAE {mae:.1f} |dPWM| {tv_e:.3f} valve miss {evaluate.miss:.3f}"
                  f"{f' rest gap {evaluate.rest_gap:.0f}' if args.rest_next else ''} score {score:.1f}"
                  f"{f'  per play {evaluate.per_play}' if (practice or rig_mode) else ''}", flush=True)
            if score < best["score"]:
                best = {"step": step, "mae": mae, "dpwm": tv_e, "score": score, "per_play": evaluate.per_play}
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state); model.eval()
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.checkpoint(best=best, twin=args.twin, teacher=args.teacher), str(out) + ".pt")
    report = {"twin": args.twin, "teacher": args.teacher, "teacher_eval": teacher_eval, "kept": best,
              "history": history, **{k: v for k, v in vars(args).items() if k not in ("twin", "teacher")}}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(str(out) + "_runtime.npz", **export_nn(model, twin, 0))
    print(f"kept step {best['step']}: MAE {best['mae']:.1f} cents, mean |dPWM| {best['dpwm']:.3f} "
          f"(teacher {teacher_eval['mae']:.1f}, {teacher_eval['dpwm']:.3f})")
    print(f"saved {out}.pt, {out}.json and {out}_runtime.npz")


if __name__ == "__main__":
    main()
