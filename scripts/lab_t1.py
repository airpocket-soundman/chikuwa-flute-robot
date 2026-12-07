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
Writes ``<out>.json`` (learning curve on fixed held-out whistles and rigs) and ``<out>.pt``.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flute_rl.yamabiko.lab import Agent, LabTask, episode, synth_batch, time_keys  # noqa: E402


def evaluate(agent, task, bank, keys, device):
    agent.eval()
    sums = {}
    with torch.no_grad():
        for i, b in enumerate(bank):
            g = torch.Generator(device).manual_seed(10_000 + i)
            out = episode(agent, task, b, g, keys=keys, device=device)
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
    ap.add_argument("--mode", required=True, choices=["staged", "one", "scaffold", "joint", "finetune", "l2"])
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
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed)
    task = LabTask()
    agent = Agent().to(device)
    keys = time_keys(task.steps, agent.cfg.keys, device)
    bank_g = torch.Generator(device).manual_seed(777)
    bank = [synth_batch(task, 64, bank_g, device) for _ in range(4)]
    g = torch.Generator(device).manual_seed(args.seed)
    curve, t0 = [], time.time()
    groups = agent.groups()

    def log(phase, step, played):
        e = evaluate(agent, task, bank, keys, device)
        e.update(phase=phase, step=step, played=played, seconds=round(time.time() - t0, 1))
        curve.append(e)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()}), flush=True)

    played = 0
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
        opt = torch.optim.Adam(groups["actuator"], args.lr)
        for s in range(play):
            out = episode(agent, task, synth_batch(task, args.batch, g, device), g, keys=keys, device=device,
                          detach_parts=("ear", "memory"))
            opt.zero_grad(); out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(groups["actuator"], 1.0); opt.step()
            played += 1
            if played % args.eval_every == 0:
                log("actuator", s + 1, played)
        if args.mode == "finetune":
            opt = torch.optim.Adam(agent.parameters(), args.lr * .3)
            for s in range(args.play_steps - play):
                out = episode(agent, task, synth_batch(task, args.batch, g, device), g, keys=keys, device=device)
                opt.zero_grad(); out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0); opt.step()
                played += 1
                if played % args.eval_every == 0:
                    log("finetune", s + 1, played)
    elif args.mode == "l2":
        from flute_rl.yamabiko.lab_l2 import WeightRegulator
        reg = WeightRegulator(seed=args.seed)
        probe = synth_batch(task, 32, torch.Generator(device).manual_seed(4242), device)

        def probe_loss():
            agent.eval()
            with torch.no_grad():
                out = episode(agent, task, probe, torch.Generator(device).manual_seed(4243), keys=keys, device=device)
            agent.train()
            return float(out["loss"]), float(out["ear_loss"]), float(out["recall_loss"])

        opt = torch.optim.Adam(agent.parameters(), args.lr)
        whole, ear_l, rec_l = probe_loss()
        progress, decisions = 0.0, []
        w = reg.decide(reg.state(0.0, whole, progress, {"ear": ear_l, "memory": rec_l}))
        for s in range(args.play_steps):
            out = episode(agent, task, synth_batch(task, args.batch, g, device), g, keys=keys, device=device)
            loss = out["loss"] + w["ear"] * out["ear_loss"] + w["memory"] * out["recall_loss"]
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0); opt.step()
            played += 1
            if played % args.interval == 0:
                new_whole, ear_l, rec_l = probe_loss()
                progress = (whole - new_whole) / max(whole, 1e-4)
                reg.learn(progress)
                decisions.append({"played": played, "ear": w["ear"], "memory": w["memory"], "progress": progress,
                                  "whole": new_whole})
                whole = new_whole
                w = reg.decide(reg.state(played / args.play_steps, whole, progress, {"ear": ear_l, "memory": rec_l}))
            if played % args.eval_every == 0:
                log("l2", s + 1, played)
                curve[-1]["weights"] = dict(w)
        curve.append({"decisions": decisions})
    else:
        opt = torch.optim.Adam(agent.parameters(), args.lr)
        for s in range(args.play_steps):
            out = episode(agent, task, synth_batch(task, args.batch, g, device), g, keys=keys, device=device)
            loss = out["loss"]
            if args.mode == "scaffold":
                w = max(0.0, 1.0 - s / (args.fade * args.play_steps))
                loss = loss + w * (out["ear_loss"] + out["recall_loss"])
            elif args.mode == "joint":
                loss = loss + out["ear_loss"] + out["recall_loss"]
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0); opt.step()
            played += 1
            if played % args.eval_every == 0:
                log(args.mode, s + 1, played)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"args": vars(args), "curve": curve}, indent=1))
    torch.save(agent.state_dict(), out.with_suffix(".pt"))


if __name__ == "__main__":
    main()
