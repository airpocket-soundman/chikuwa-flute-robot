"""T1 on the small Yamabiko (flute_rl/yamabiko/lab.py, docs/layers-lab.md): parts grown and joined versus one body.

    python scripts/lab_t1.py --mode staged   --seed 0 --out runs/lab/t1_staged_s0
    python scripts/lab_t1.py --mode one      --seed 0 --out runs/lab/t1_one_s0
    python scripts/lab_t1.py --mode scaffold --seed 0 --out runs/lab/t1_scaffold_s0

Modes (the same network and the same number of played episodes ``--play-steps``):
* staged:   the ear learns the whistle's pitch (``--ear-steps``), then the memory learns to recall the target score
            from the frozen ear (``--memory-steps``), then the actuator learns on the twin from the whole-loop loss
            with the ear and memory frozen (the way step5..8 were made; the designer plays L2-L4)
* one:      every part from random weights, the whole-loop loss only ("did it match the model whistle")
* scaffold: one, with the parts' own targets added and taken away linearly over the first ``--fade`` of the run (M1)
* joint:    one, with the parts' own targets kept at full weight all through
* finetune: staged, then the whole loop on all parts for ``--finetune`` of the play steps (step8b's way)
* l2:       one, with the part targets weighted by an L2 part (flute_rl/yamabiko/lab_l2.py) that picks the weights
            every ``--interval`` steps and learns, during the run, from how much the whole-loop loss fell
* l2p:      l2, and the L2 part also opens and shuts the ear's and the memory's plasticity against the whole loop
* l2a:      l2p, and the L2 part also sets the actuator's plasticity (its learning rate times 0, 0.1 or 1)
Writes ``<out>.json`` (learning curve on fixed held-out whistles and rigs) and ``<out>.pt``.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flute_rl.yamabiko.lab import (Agent, AgentConfig, DifferentiableMotorFlute, GraphedTrainer, LabTask, draw, episode,  # noqa: E402
                                   plant_config, synth_batch, time_keys)


def evaluate(agent, task, bank, keys, device, plant=None):
    agent.eval()
    sums = {}
    with torch.no_grad():
        for i, b in enumerate(bank):
            g = torch.Generator(device).manual_seed(10_000 + i)
            out = episode(agent, task, b, g, plant=plant, keys=keys, device=device)
            for k, v in out.items():
                sums[k] = sums.get(k, 0.0) + float(v) / len(bank)
    agent.train()
    return sums


def local_losses(agent, batch, keys):
    """The parts' own targets without playing (cheap): ear pitch and memory recall."""
    from flute_rl.yamabiko.lab import FLUTE_MID, FLUTE_SCALE, WHISTLE_MID, WHISTLE_SCALE
    import torch.nn.functional as F
    frames, cents, voiced, target = batch
    code = agent.hear(frames)
    ear_out = agent.ear_head(code)
    reads = agent.reads(code, keys)
    recall = agent.recall_head(reads)
    vf = voiced.float()
    wn = torch.where(voiced, (cents - WHISTLE_MID) / WHISTLE_SCALE, torch.zeros_like(cents))
    tn = torch.where(voiced, (target - FLUTE_MID) / FLUTE_SCALE, torch.zeros_like(target))
    ear = (vf * F.smooth_l1_loss(ear_out[..., 0], wn, reduction="none", beta=.02)).sum() / vf.sum() + \
        F.binary_cross_entropy_with_logits(ear_out[..., 1], vf)
    rec = (vf * F.smooth_l1_loss(recall[..., 0], tn, reduction="none", beta=.02)).sum() / vf.sum() + \
        F.binary_cross_entropy_with_logits(recall[..., 1], vf)
    return ear, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["staged", "one", "scaffold", "joint", "finetune", "l2", "l2p", "l2a", "l2f", "l2r"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--play-steps", type=int, default=1200)
    ap.add_argument("--ear-steps", type=int, default=600)
    ap.add_argument("--memory-steps", type=int, default=600)
    ap.add_argument("--fade", type=float, default=.5)
    ap.add_argument("--finetune", type=float, default=.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--interval", type=int, default=25, help="l2: training steps between the regulator's decisions")
    ap.add_argument("--l2-init", default="", help="l2/l2p: start the L2 part from this network (grown across runs)")
    ap.add_argument("--l2-seed", type=int, default=-1, help="l2/l2p: seed of the L2 part's own choices (default --seed)")
    ap.add_argument("--hidden", type=int, default=96, help="the actuator's GRU size")
    ap.add_argument("--value", type=int, default=32, help="the memory's value channels")
    ap.add_argument("--deadband-gradient", action="store_true", help="straight-through gradient across the motor's deadband")
    ap.add_argument("--actuator", default="gru", choices=("gru", "blocks"), help="blocks: uniform blocks with learnt wiring")
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--block-dim", type=int, default=16)
    ap.add_argument("--lam", type=float, default=0.0, help="blocks: cost of the wiring (times the mean gate)")
    ap.add_argument("--lam-warm", type=int, default=2000, help="blocks: training steps over which the cost is ramped up")
    ap.add_argument("--density", type=float, default=1.0, help="blocks: share of connections there at the start")
    ap.add_argument("--rewire-every", type=int, default=0, help="blocks: cut / grow / sprout connections every N steps")
    ap.add_argument("--init-agent", default="", help="start from these weights (re-learning after a change)")
    ap.add_argument("--rig", default="", help="JSON overrides of the yamabiko1 twin (a changed rig), for training and evaluation")
    ap.add_argument("--look", type=int, nargs="+", default=[0, 3, 6, 10, 16], help="frames ahead the memory is read")
    ap.add_argument("--oracle", action="store_true", help="control: the actuator also gets the true target pitch")
    ap.add_argument("--ear-act", default="relu", choices=("relu", "leaky"), help="the ear's activation")
    ap.add_argument("--l2-script", default="",
                    help="l2a: a schedule given by hand instead of the L2 part's choices, JSON "
                         "[[until_fraction, w_ear, w_memory, p_ear, p_memory, p_actuator], ...], or @file")
    ap.add_argument("--l2-flip", type=int, default=-1,
                    help="l2/l2p/l2a: draw this decision (0-based) from --l2-flip-seed instead of the L2 part's own "
                         "random stream (two runs that differ in one decision only)")
    ap.add_argument("--l2-flip-seed", type=int, default=0)
    ap.add_argument("--l2-fixed", action="store_true", help="l2/l2p: the L2 part does not learn within the run")
    ap.add_argument("--wall-gradient", action="store_true",
                    help="the twin's end stops pass the gradient on (straight-through); the motion is unchanged")
    ap.add_argument("--keep-adam", action="store_true",
                    help="a part keeps its Adam state across stops (for parts taking turns every few steps)")
    ap.add_argument("--eager", action="store_true", help="no CUDA graph (slow; for checking)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed)
    task = LabTask()
    agent = Agent(AgentConfig(ear_act=args.ear_act, hidden=args.hidden, value=args.value, oracle=args.oracle, look=tuple(args.look),
                              actuator=args.actuator, blocks=args.blocks, block_dim=args.block_dim, lam=args.lam,
                              lam_warm=args.lam_warm, density=args.density, rewire=args.rewire_every > 0)).to(device)
    keys = time_keys(task.steps, agent.cfg.keys, device)
    bank_g = torch.Generator(device).manual_seed(777)
    bank = [synth_batch(task, 64, bank_g, device) for _ in range(4)]
    g = torch.Generator(device).manual_seed(args.seed)
    curve, t0 = [], time.time()
    groups = agent.groups()
    rig = json.loads(args.rig) if args.rig else {}
    plant = DifferentiableMotorFlute(plant_config(**rig), wall_gradient=args.wall_gradient,
                                     deadband_gradient=args.deadband_gradient)
    eval_plant = DifferentiableMotorFlute(plant_config(**rig))
    if args.init_agent:
        agent.load_state_dict(torch.load(args.init_agent))

    trainers, rewires = [], []
    rewire_g = torch.Generator(device).manual_seed(args.seed + 555)

    def trainer(parameters, lr, detach_parts=(), actuator=None, parts=None):
        """A training step on the twin: a CUDA graph replayed (fast), or eager with --eager.  The graph's capture
        runs 3 real steps (WARM), counted in the budget."""
        if args.eager:
            named = dict(parts or {})
            if actuator is not None:
                named["actuator"] = actuator
            if named:
                ids = {id(q) for qs in named.values() for q in qs}
                opt = torch.optim.Adam([{"params": list(qs), "lr": lr, "name": n} for n, qs in named.items()] +
                                       [{"params": [q for q in parameters if id(q) not in ids], "lr": lr}])
            else:
                opt = torch.optim.Adam(parameters, lr)

            def step(weights=(0.0, 0.0), plasticity=(1.0, 1.0), act=1.0, scales=None):
                sc = dict(scales or {}); sc.setdefault("actuator", act)
                for grp in opt.param_groups:
                    if "name" in grp:
                        grp["lr"] = lr * sc.get(grp["name"], 1.0)
                plast = {"ear": plasticity[0], "memory": plasticity[1]}
                out = episode(agent, task, synth_batch(task, args.batch, g, device), g, plant=plant, keys=keys, device=device,
                              detach_parts=detach_parts, plasticity=plast)
                loss = out["loss"] + weights[0] * out["ear_loss"] + weights[1] * out["recall_loss"]
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0); opt.step()
                return out
            return step, 0
        tr = GraphedTrainer(agent, task, keys, plant, parameters, lr, args.batch, g, detach_parts=detach_parts,
                            actuator=actuator, parts=parts, fresh_open=not args.keep_adam)
        trainers.append(tr)

        def step(weights=(0.0, 0.0), plasticity=(1.0, 1.0), act=1.0, scales=None):
            return tr.step(synth_batch(task, args.batch, g, device), draw(task, plant, args.batch, g, device),
                           weights, plasticity, act, scales)
        return step, 3

    def log(phase, step, played):
        e = evaluate(agent, task, bank, keys, device, eval_plant)
        e.update(phase=phase, step=step, played=played, seconds=round(time.time() - t0, 1))
        curve.append(e)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()}), flush=True)

    played = 0
    if args.init_agent:
        log("start", 0, 0)
    if args.mode in ("staged", "finetune"):
        opt = torch.optim.Adam(groups["ear"], args.lr)
        for s in range(args.ear_steps):
            ear, _ = local_losses(agent, synth_batch(task, args.batch, g, device), keys)
            opt.zero_grad(); ear.backward(); opt.step()
        log("ear", args.ear_steps, 0)
        opt = torch.optim.Adam(groups["memory"], args.lr)
        for s in range(args.memory_steps):
            _, rec = local_losses(agent, synth_batch(task, args.batch, g, device), keys)
            opt.zero_grad(); rec.backward(); opt.step()
        log("memory", args.memory_steps, 0)
        play = args.play_steps if args.mode == "staged" else int(args.play_steps * (1 - args.finetune))
        step, warm = trainer(groups["actuator"], args.lr, detach_parts=("ear", "memory"))
        played += warm
        for s in range(play - warm):
            step()
            played += 1
            if played % args.eval_every == 0:
                log("actuator", s + 1, played)
        if args.mode == "finetune":
            step, warm = trainer(list(agent.parameters()), args.lr * .3)
            played += warm
            for s in range(args.play_steps - play - warm):
                step()
                played += 1
                if played % args.eval_every == 0:
                    log("finetune", s + 1, played)
    elif args.mode in ("l2", "l2p", "l2a", "l2f", "l2r"):
        from flute_rl.yamabiko.lab_l2 import WeightRegulator
        if args.mode == "l2r":
            # no part targets: the L2 part sets each part's learning rate (times 0, .3, 1 or 3)
            reg = WeightRegulator(seed=args.l2_seed if args.l2_seed >= 0 else args.seed, levels=(0.0,), plastic=True,
                                  plastic_parts=("ear", "memory", "actuator"), plastic_levels=(0.0, .3, 1.0, 3.0))
        elif args.mode == "l2f":
            # no part targets at all (plan ウ): the L2 part only freezes or opens each part, and does not see the
            # designer's part losses either
            reg = WeightRegulator(seed=args.l2_seed if args.l2_seed >= 0 else args.seed, levels=(0.0,), plastic=True,
                                  plastic_parts=("ear", "memory", "actuator"), plastic_levels=(0.0, 1.0))
        else:
            reg = WeightRegulator(seed=args.l2_seed if args.l2_seed >= 0 else args.seed,
                                  plastic=args.mode in ("l2p", "l2a"),
                                  plastic_parts=("ear", "memory", "actuator") if args.mode == "l2a" else None)
        if args.l2_init:
            reg.net.load_state_dict(torch.load(args.l2_init))
        probe = synth_batch(task, 32, torch.Generator(device).manual_seed(4242), device)

        def probe_loss():
            agent.eval()
            with torch.no_grad():
                out = episode(agent, task, probe, torch.Generator(device).manual_seed(4243), plant=eval_plant, keys=keys,
                              device=device)
            agent.train()
            return float(out["loss"]), float(out["ear_loss"]), float(out["recall_loss"])

        # every part in its own group: a part with nothing to learn from (target weight 0, plasticity 0) is
        # stopped instead of drifting on Adam's momentum
        step, warm = trainer(list(agent.parameters()), args.lr, parts=groups)
        played += warm
        whole, ear_l, rec_l = probe_loss()

        def parts_seen(e, r):   # l2f: no part targets, so it does not see the designer's part losses either
            return {"ear": 1.0, "memory": 1.0} if args.mode in ("l2f", "l2r") else {"ear": e, "memory": r}
        progress, decisions = 0.0, []
        flip_g = torch.Generator().manual_seed(args.l2_flip_seed)
        n_dec = 0

        def decide(x):
            nonlocal n_dec
            out = reg.decide(x, flip_g if n_dec == args.l2_flip else None)
            n_dec += 1
            return out
        w = decide(reg.state(0.0, whole, progress, parts_seen(ear_l, rec_l)))
        text = pathlib.Path(args.l2_script[1:]).read_text() if args.l2_script.startswith("@") else args.l2_script
        script = json.loads(text) if text else None
        for s in range(args.play_steps - warm):
            if script:
                seg = next(x for x in script if played / args.play_steps < x[0] or x is script[-1])
                w = {"ear": seg[1], "memory": seg[2]}
                reg.plasticity = {"ear": seg[3], "memory": seg[4], "actuator": seg[5]}
            pe, pm = reg.plasticity.get("ear", 1.0), reg.plasticity.get("memory", 1.0)
            if args.mode == "l2r":       # the choice is a learning-rate scale; the gradient reaches every open part
                step((0.0, 0.0), (float(pe > 0), float(pm > 0)), reg.plasticity.get("actuator", 1.0),
                     {"ear": pe, "memory": pm})
            else:
                step((w["ear"], w["memory"]), (pe, pm), reg.plasticity.get("actuator", 1.0),
                     {"ear": float(w["ear"] > 0 or pe > 0), "memory": float(w["memory"] > 0 or pm > 0)})
            played += 1
            if args.rewire_every and played % args.rewire_every == 0:
                st = agent.gru.rewire(trainers[-1].opt if trainers else None, rewire_g)
                rewires.append({"played": played, **st})
            if played % args.interval == 0:
                new_whole, ear_l, rec_l = probe_loss()
                progress = (whole - new_whole) / max(whole, 1e-4)
                if not args.l2_fixed:
                    reg.learn(progress)
                decisions.append({"played": played, "ear": w["ear"], "memory": w["memory"], "progress": progress,
                                  "whole": new_whole, "plasticity": dict(reg.plasticity), **reg.last,
                                  "logdrop": math.log(max(whole, 1e-4)) - math.log(max(new_whole, 1e-4))})
                whole = new_whole
                w = decide(reg.state(played / args.play_steps, whole, progress, parts_seen(ear_l, rec_l)))
            if played % args.eval_every == 0:
                log(args.mode, s + 1, played)
                curve[-1]["weights"] = dict(w)
        curve.append({"decisions": decisions})
    else:
        step, warm = trainer(list(agent.parameters()), args.lr)
        played += warm
        for s in range(warm, args.play_steps):
            w = 0.0
            if args.mode == "scaffold":
                w = max(0.0, 1.0 - s / (args.fade * args.play_steps))
            elif args.mode == "joint":
                w = 1.0
            step((w, w))
            played += 1
            if played % args.eval_every == 0:
                log(args.mode, s + 1, played)
    if rewires:
        curve.append({"rewires": rewires})
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"args": vars(args), "curve": curve}, indent=1))
    torch.save(agent.state_dict(), out.with_suffix(".pt"))


if __name__ == "__main__":
    main()
