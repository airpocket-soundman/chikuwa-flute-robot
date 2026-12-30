"""PC: what the body allows, and every song's own score (for paired comparisons).

    python scripts/yamabiko_step9_bound.py songs --out runs/step9r6/eval/NAME.json -- <yamabiko_step9_train.py's arguments, --init ...>
    python scripts/yamabiko_step9_bound.py bound --iters 3000 --start model --out runs/step9r6/eval/bound.json -- <the same>
    python scripts/yamabiko_step9_bound.py bound ... --save-commands runs/x/commands.pt --out ... -- <the same>
    python scripts/yamabiko_step9_bound.py teach --commands runs/x/commands.pt --lr 5e-5 --iters 300 --out runs/x/teach.json -- <the same>

``songs``: the model plays the held-out songs as the evaluation does (the same songs, rigs, starting positions and
noise: yamabiko_step9_train.Step9.score's chunks and seeds) and every song's own numbers are written: the share of
the settled instants within 25 and within 10 cent, as played and with the song's own key taken out (in_key), the
mean error, the full-scale share.  The means equal the evaluation's.

``bound``: for every song on its rig the motor's command itself (one number a tick) is optimised by gradient on
the differentiable plant alone - the score's pitch known, nothing heard, the valve not asked: the pitch the plunger
makes is what is counted, as in the evaluation.  It starts from the model's own command (``--start model``: the
result cannot be under the model's play; another model's ``--init`` gives another start), from noise (``--start random``)
or from nothing (``--start zero``: inside the motor's dead band nothing moves and no gradient arrives - it stays there).  The command knows the song and the
rig's quirks in full and is open loop (the hearing's noise never enters).  What is found is a lower bound of what
the body can play; two starts reaching the same height say how firm it is.  ``--effort W`` adds the training's
drive cost (size and change of the command).  CPU: the plant is a handful of small vectors a step.
``--save-commands`` keeps every song's best command (with its rig, start and score, to check them) for ``teach``.

``teach``: can the organs give the bound's commands at all?  On the SAME held-out songs and rigs the actuator, the
valve and the wiring (the memory, the key, the hold and the ear as they are) are trained to give ``--commands``'
command at every tick inside the song (mean squared difference), playing closed loop as the evaluation does (the
model hears itself; the same rigs, starts and noise; truncated backpropagation as the training).  One iteration is
one pass over the chunks, a step of Adam a chunk.  Every ``--every`` iterations the difference and the play's
numbers are printed.  ``--forced``: the bound's command is what the motor gets (the organs see the play the command
makes, not their own).  This is a fit on the test songs - it says what the organs can copy on these very songs with
the inputs they get, nothing about other songs.  The trained state goes to <out>.pt (``--init`` reads it).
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

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import yamabiko_step9_graph as G  # noqa: E402
from flute_rl.yamabiko.step8 import HOMING_STEPS  # noqa: E402
from yamabiko_memory_train import batch as make_batch  # noqa: E402
from yamabiko_step8_e2e import laid_out, settled  # noqa: E402
from yamabiko_twin_finetune import SCALED, rigs_around  # noqa: E402


def per_song(pitch, ref_c, keep, command, inside):
    """Rows of one chunk: a song's numbers from its played pitch (B, T), as Step9.score counts them."""
    rows = []
    err = pitch - ref_c
    for b in range(pitch.shape[0]):
        k = keep[b]
        if k.sum() < 10:
            rows.append(None); continue
        e = err[b][k]; c = e - e.median()
        u = command[b][inside[b]]
        rows.append({"hit": float((e.abs() <= 25).float().mean()), "in_key": float((c.abs() <= 25).float().mean()),
                     "hit10": float((e.abs() <= 10).float().mean()), "in_key10": float((c.abs() <= 10).float().mean()),
                     "mae": float(e.abs().mean()), "mae_key": float(c.abs().mean()), "offset": abs(float(e.median())),
                     "full": float((u.abs() > .95).float().mean()), "size": float(u.abs().mean()),
                     "reversals": float(((u[1:] * u[:-1]) < 0).float().mean()), "ticks": int(inside[b].sum()),
                     "notes_s": None})
    return rows


def chunks(model, data, args):
    for name, items in (("synthetic", data["test"]), ("real", data["real_test"])):
        for i in range(0, len(items), args.eval_chunk):
            part = items[i:i + args.eval_chunk]
            rigs = rigs_around(model.twin, len(part), args.spread, torch.Generator(model.dev).manual_seed(7777 + i))
            yield name, i, part, rigs


def model_play(model, part, rigs, i, truncate):
    model.command, model.record, model.played = None, None, []
    with torch.no_grad():
        pitch, ref_c, keep, air, ref_v, inside, _, _ = model.play(part, rigs, torch.Generator(model.dev).manual_seed(i),
                                                                 model.eval_plant, truncate=truncate)
    u, model.played = torch.stack(model.played, 1), None
    return pitch, ref_c, keep, inside, u


def notes_a_second(ref_c, ref_v, inside, k):
    """How fast the song is: the score's note changes a second of its length."""
    out = []
    for b in range(ref_c.shape[0]):
        c, v = ref_c[b][inside[b]], ref_v[b][inside[b]]
        change = ((c[1:] - c[:-1]).abs() > 30) & v[1:] | (v[1:] & ~v[:-1])
        out.append(float(change.sum()) / (len(c) * k / 100))
    return out


def rig_oddness(rigs, twin):
    """How far a rig is from the twin: the largest relative difference of its motor's numbers."""
    d = [(getattr(rigs, n) / getattr(twin, n).to(getattr(rigs, n).device) - 1).abs() for n in SCALED
         if getattr(rigs, n) is not None]
    return torch.nan_to_num(torch.stack(d, 1), 0.0, 0.0, 0.0).max(1).values.tolist()    # (a field at 0 in the twin: no ratio)


def simulate(plant, rigs, pos0, c, k, cpu_step=None):
    """The plunger's pitch (B, T) for the command ``c`` (before tanh), from the homed start: the plant alone."""
    B, T = c.shape
    step, flute = cpu_step or (plant.step, plant.flute)
    with torch.no_grad():
        state = plant.initial_state(B, c.device, c.dtype)
        state.position = pos0
        for _ in range(HOMING_STEPS):
            state = plant.step(state, -torch.ones(B, dtype=c.dtype), rigs)
    air = torch.ones(B, dtype=c.dtype)
    u = torch.tanh(c)
    out = []
    for t in range(T):
        emit = 0.0
        for _ in range(k):
            state = step(state, u[:, t], rigs)
            emit = emit + flute(state, air, rigs)[0]
        out.append(emit / k)
    return torch.stack(out, 1), u


class Taught:
    """teach: the actuator's head watched tick by tick (a forward hook): the command it gives against the taught one,
    every window's squared difference backpropagated as the window ends.  ``forced``: the taught command goes out."""

    def __init__(self, head, truncate, forced):
        self.truncate, self.forced, self.u = truncate, forced, None
        self.handle = head.register_forward_hook(self)

    def begin(self, u, inside, grad):
        self.u, self.c, self.inside, self.grad = u, torch.atanh(u.clamp(-.999, .999)), inside, grad
        self.t, self.window, self.square, self.n = 0, [], 0.0, int(inside.sum())

    def __call__(self, module, inputs, out):
        if self.u is None:
            return None
        if self.truncate and self.t and self.t % self.truncate == 0:
            self.close()
        self.window.append(torch.tanh(out[:, 0])); self.t += 1
        if self.forced:
            out = out.clone(); out[:, 0] = self.c[:, self.t - 1]
            return out
        return None

    def close(self):
        """The window's squared difference inside the songs (backpropagated: its share of the chunk's mean)."""
        if self.window:
            t0 = self.t - len(self.window)
            loss = (((torch.stack(self.window, 1) - self.u[:, t0:self.t]) ** 2) * self.inside[:, t0:self.t]).sum()
            if self.grad and loss.requires_grad:
                (loss / max(self.n, 1)).backward()
            self.square += float(loss.detach()); self.window.clear()

    def end(self):
        self.close(); self.u = None
        return self.square, self.n


def teach(model, args, mine, held, started):
    """The organs taught the saved commands on the held-out songs themselves.  Returns (history, the last rows)."""
    saved = torch.load(mine.commands, weights_only=False)
    at, taught = 0, []
    for name, i, part, rigs, pos0, ref_c, inside, speed, odd in held:   # the commands' songs must be these songs
        B, T = ref_c.shape
        rows = slice(at, at + B); at += B
        same = (saved["names"][rows] == [name] * B and torch.allclose(saved["pos0"][rows], pos0.cpu())
                and torch.equal(saved["inside"][rows, :T], inside.cpu())
                and torch.allclose(saved["ref"][rows, :T][inside.cpu()], ref_c.cpu()[inside.cpu()])
                and all(v is None or torch.allclose(saved["rigs"][k][rows], v.detach().cpu()) for k, v in vars(rigs).items()
                        if torch.is_tensor(v) or v is None))
        if not same:
            raise SystemExit(f"{mine.commands}: not the commands of these songs and rigs ({name} chunk {i})")
        taught.append(torch.tanh(saved["c"][rows, :T]).to(model.dev))
    if at != len(saved["names"]):
        raise SystemExit(f"{mine.commands}: {len(saved['names'])} songs, here {at}")
    params = model.parameters(("actuator", "valve") + (("wiring",) if model.wiring is not None else ()))
    opt = torch.optim.Adam(params, lr=mine.lr)
    watch = Taught(model.actuator.head, args.truncate, mine.forced)
    power = sum(float(((u ** 2) * h[6]).sum()) for u, h in zip(taught, held)) / sum(int(h[6].sum()) for h in held)
    print(f"teach: {at} songs, {sum(q.numel() for q in params)} weights, lr {mine.lr}, the taught command's mean square {power:.4f}"
          + ("  (forced)" if mine.forced else ""), flush=True)

    def measure():
        """The model's own play (never forced): its rows, its command's difference from the taught, its means; with
        --forced the difference under forcing too (what the training lowers)."""
        rows, square, n, under = {"synthetic": [], "real": []}, 0.0, 0, 0.0
        for (name, i, part, rigs, pos0, _, ins, speed, odd), u in zip(held, taught):
            if mine.forced:
                watch.begin(u, ins, False); model_play(model, part, rigs, i, args.truncate); under += watch.end()[0]
            watch.forced = False
            watch.begin(u, ins, False)
            pitch, ref_c, keep, inside, played = model_play(model, part, rigs, i, args.truncate)
            s, m = watch.end(); square += s; n += m
            watch.forced = mine.forced
            for b, row in enumerate(per_song(pitch, ref_c, keep, played, inside)):
                if row is not None:
                    row.update(notes_s=speed[b], rig=odd[b], seconds=row["ticks"] * model.k / 100)
                    rows[name].append(row)
        mean = {name: {q: float(np.mean([r[q] for r in v])) for q in ("hit", "in_key", "hit10", "in_key10", "full")}
                for name, v in rows.items()}
        return rows, square / max(n, 1), mean, under / max(n, 1)

    history, rng, trained = [], np.random.default_rng(0), float("nan")
    for it in range(mine.iters + 1):
        if it % mine.every == 0 or it == mine.iters:
            rows, loss, m, under = measure()
            history.append({"iteration": it, "imitation": loss, "trained": trained, **({"forced": under} if mine.forced else {}), **m})
            print(f"iteration {it}: imitation {loss:.5f} (of {power:.4f}; while training {trained:.5f}"
                  + (f"; forced {under:.5f}" if mine.forced else "") + ")  in_key "
                  f"{m['synthetic']['in_key']:.3f} / {m['real']['in_key']:.3f}  hit {m['synthetic']['hit']:.3f} / {m['real']['hit']:.3f}  "
                  f"in_key10 {m['synthetic']['in_key10']:.3f} / {m['real']['in_key10']:.3f}  hit10 {m['synthetic']['hit10']:.3f} / "
                  f"{m['real']['hit10']:.3f}  {time.time() - started:.0f}s", flush=True)
        if it == mine.iters:
            break
        square, n = 0.0, 0
        for j in rng.permutation(len(held)):            # a step a chunk, the chunks in a new order every pass
            name, i, part, rigs = held[j][:4]
            opt.zero_grad(set_to_none=True)
            model.command, model.record, model.played = None, None, None
            watch.begin(taught[j], held[j][6], True)    # the evaluation's play (its plant, start and noise), with the graph
            model.play(part, rigs, torch.Generator(model.dev).manual_seed(i), model.eval_plant, truncate=args.truncate)
            s, m = watch.end(); square += s; n += m
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        trained = square / max(n, 1)
    watch.handle.remove()
    torch.save({"state": model.state(), "report": {"mode": "teach", "commands": mine.commands, "init": args.init,
                                                   "iters": mine.iters, "lr": mine.lr, "history": history}},
               str(pathlib.Path(mine.out).with_suffix(".pt")))
    return history, rows, power


def main():
    argv = sys.argv[1:]
    cut_at = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("songs", "bound", "teach"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=None, help="bound: the command's (0.02); teach: the organs' (5e-5)")
    ap.add_argument("--start", default="model", choices=("model", "zero", "random"))
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save-commands", default=None, help="bound: every song's best command kept here (.pt) for teach")
    ap.add_argument("--commands", default=None, help="teach: the commands --save-commands kept")
    ap.add_argument("--every", type=int, default=10, help="teach: the play is measured every this many iterations")
    ap.add_argument("--forced", action="store_true", help="teach: the taught command drives the motor (teacher forcing)")
    mine = ap.parse_args(argv[:cut_at])
    mine.lr = mine.lr if mine.lr is not None else 5e-5 if mine.mode == "teach" else .02
    if mine.mode == "teach" and not mine.commands:
        raise SystemExit("teach: --commands (from bound --save-commands)")
    model, args, data = G.build([*argv[cut_at + 1:], "--out", str(pathlib.Path(mine.out).with_suffix(""))])
    for q in (q for m in model.modules().values() for q in m.parameters()):
        q.requires_grad_(False)
    started = time.time()
    rows = {"synthetic": [], "real": []}
    torch.set_num_threads(mine.threads)
    cpu = lambda x: x.detach().cpu() if torch.is_tensor(x) else x      # noqa: E731
    kept, held = [], []                                 # bound: every chunk's songs, gathered into one batch
    for name, i, part, rigs in chunks(model, data, args):
        pitch, ref_c, keep, inside, u = model_play(model, part, rigs, i, args.truncate)
        ear, target, voice, mask = make_batch(part, model.dev)
        ref_v = (laid_out(voice, mask.sum(1).long(), model.lead, model.tail)[0] > .5) & inside
        speed, odd = notes_a_second(ref_c, ref_v, inside, model.k), rig_oddness(rigs, model.twin)
        if mine.mode == "teach":                        # the first play only says which songs these are
            pos0 = torch.rand(len(part), generator=torch.Generator(model.dev).manual_seed(i), device=model.dev) * .8
            held.append((name, i, part, rigs, pos0, ref_c, inside, speed, odd))
            continue
        if mine.mode == "bound":
            pos0 = torch.rand(len(part), generator=torch.Generator(model.dev).manual_seed(i), device=model.dev) * .8
            kept.append((name, speed, odd, {k: cpu(v) for k, v in vars(rigs).items()}, cpu(ref_c), cpu(keep), cpu(inside),
                         cpu(pos0), cpu(u)))
            continue
        for b, row in enumerate(per_song(pitch, ref_c, keep, u, inside)):
            if row is not None:
                row.update(notes_s=speed[b], rig=odd[b], seconds=row["ticks"] * model.k / 100)
                rows[name].append(row)
    history, extra = [], {}
    if mine.mode == "teach":
        history, rows, power = teach(model, args, mine, held, started)
        extra = {"commands": mine.commands, "lr": mine.lr, "forced": mine.forced, "taught_mean_square": power}
    if mine.mode == "bound":
        T = max(x[4].shape[1] for x in kept)
        wide = lambda x: F.pad(x, (0, T - x.shape[1]))                     # noqa: E731
        names = [n for x in kept for n in [x[0]] * len(x[1])]
        speed, odd = [v for x in kept for v in x[1]], [v for x in kept for v in x[2]]
        r = type(model.twin)(**{k: (None if kept[0][3][k] is None else torch.cat([x[3][k] for x in kept]))
                                for k in kept[0][3]})
        ref, kp, ins = (torch.cat([wide(x[j]) for x in kept]) for j in (4, 5, 6))
        pos0, u = torch.cat([x[7] for x in kept]), torch.cat([wide(x[8]) for x in kept])
        c = (torch.atanh(u.clamp(-.999, .999)) if mine.start == "model" else torch.zeros_like(ref) if mine.start == "zero"
             else torch.randn(ref.shape, generator=torch.Generator().manual_seed(1))).requires_grad_(True)
        fused = G.fused(model.plant, r)
        opt = torch.optim.Adam([c], lr=mine.lr)
        n_keep = kp.sum(1).clamp_min(1)
        best, best_c = torch.full((len(names),), float("inf")), c.detach().clone()

        def count():
            with torch.no_grad():                       # counted on the evaluation's plant (no straight-through walls)
                p, uu = simulate(model.eval_plant, r, pos0, best_c, model.k)
            return per_song(p, ref, kp, uu, ins)

        def means(got):
            return {n: {q: float(np.mean([g[q] for g, m in zip(got, names) if g is not None and m == n]))
                        for q in ("hit", "in_key", "hit10", "in_key10", "full")} for n in ("synthetic", "real")}

        for it in range(mine.iters):
            opt.zero_grad(set_to_none=True)
            p, uu = simulate(model.plant, r, pos0, c, model.k, fused)
            each = (F.smooth_l1_loss(p / 100, ref / 100, beta=.25, reduction="none") * kp).sum(1) / n_keep
            better = each.detach() < best               # every song keeps its own best command
            best = torch.where(better, each.detach(), best); best_c[better] = c.detach()[better]
            loss = each.sum()
            if mine.effort:
                du = uu[:, 1:] - uu[:, :-1]
                loss = loss + mine.effort * len(names) * (((uu ** 2) * ins).sum() + ((du ** 2) * ins[:, 1:]).sum()) / ins.sum()
            loss.backward(); opt.step()
            if it == 0 or (it + 1) % 250 == 0:
                m = means(count()); history.append({"iteration": it + 1, "play": float(best.mean()), **m})
                print(f"iteration {it + 1}: best play {float(best.mean()):.4f}  in_key {m['synthetic']['in_key']:.3f} / "
                      f"{m['real']['in_key']:.3f}  hit {m['synthetic']['hit']:.3f} / {m['real']['hit']:.3f}  "
                      f"full {m['synthetic']['full']:.3f} / {m['real']['full']:.3f}  {time.time() - started:.0f}s", flush=True)
        for b, row in enumerate(count()):
            if row is not None:
                row.update(notes_s=speed[b], rig=odd[b], seconds=row["ticks"] * model.k / 100)
                rows[names[b]].append(row)
        if mine.save_commands:                          # for teach: the commands, and what says whose they are
            pathlib.Path(mine.save_commands).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"c": best_c, "names": names, "pos0": pos0, "ref": ref, "inside": ins, "keep": kp, "rigs": vars(r),
                        "best": best, "init": args.init, "spread": args.spread, "eval_chunk": args.eval_chunk,
                        "iters": mine.iters, "start": mine.start, "effort": mine.effort}, mine.save_commands)
    mean = {name: {q: float(np.mean([r[q] for r in v])) for q in ("hit", "in_key", "hit10", "in_key10", "mae", "mae_key", "full")}
            for name, v in rows.items()}
    print(json.dumps(mean, indent=1), f"{time.time() - started:.0f}s", flush=True)
    out = pathlib.Path(mine.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"mode": mine.mode, "start": mine.start, "iters": mine.iters, "effort": mine.effort, "init": args.init, "spread": args.spread, "history": history, **extra,
                               "mean": mean, "songs": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
