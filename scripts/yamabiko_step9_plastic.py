"""PC: step9, research B' - a hand-built part of step8r4 replaced by a homogeneous network drawn at random, and
learnt end to end from the play alone: does it grow, and into the same mechanism?

    python scripts/yamabiko_step9_plastic.py --plastic key --out runs/step9/plastic/pkey_01
    python scripts/yamabiko_step9_plastic.py --plastic hold --out runs/step9/plastic/phold_01
    python scripts/yamabiko_step9_plastic.py --plastic key,hold --out runs/step9/plastic/pkh_01

``--plastic key``: the key from the recalled song's quantiles (a sort and the key network) replaced by
``flute_rl.yamabiko.plastic.PlasticKey`` (every instant through an MLP, attention and mean pooling over the song,
an MLP to the key).  ``--plastic hold``: the gated hold cell replaced by ``PlasticHold`` (a GRU; at first the held
pitch is the recalled pitch).  The rest is step8r4 as ``yamabiko_step9_train.py`` joins it, and the training is
its: the play's pitch against the rule's score on the settled notes and whether the air flowed, each 1 s window
backpropagated as it ends, the score's path never cut - so every window's gradient reaches the plastic part (the
key is added to every instant of the score: its signal is as dense as the actuator's, not one value per song).

``--parts``: what learns; by default only the plastic parts ("pkey", "phold", at ``--reset-lr``); the others
(memory, key, hold, actuator, valve) may be named too (at ``--lr``, or ``--part-lr``).  ``--distil N``: first N
steps of matching the old structure's output on training songs (no play; off by default - the question is whether
the part grows from the play alone).

Measured before, at every evaluation and at the end, on the held-out songs:
* the play (``Step9.score``: hit, hit where the air flows, air against the score);
* the key's error against the rule's key (``target.shift``), for the plastic key and for the old key network on
  the same recalled songs, the correlation of the two keys over the songs, and of the attention with the voice
  probability within a song (did it find "weigh the voiced instants"?);
* the held pitch through the rests against the rule's note before, for the plastic hold and the old cell, and the
  linear CKA of the GRU's states with the old cell's (held pitch, gate).

Writes ``<out>.json`` (history) and ``<out>.pt`` (the kept state: ``Step9.state()``, which holds the plastic
modules' weights in the memory's state dict).  Limit: no NumPy runtime and no ONNX graph for the plastic parts
yet - nothing is written to models/, and the simulator (``yamabiko_step8_sim.py``) cannot play it; the scores here
are the training script's (``hit_sounding`` is the nearest to the simulator's).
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
from flute_rl.yamabiko import physical_plant as pp  # noqa: E402
from flute_rl.yamabiko.plastic import plastic_recall  # noqa: E402
from flute_rl.yamabiko.probes import cka  # noqa: E402
from yamabiko_memory_train import batch as make_batch  # noqa: E402
from yamabiko_step9_train import PARTS, Step9  # noqa: E402
from yamabiko_twin_finetune import rigs_around  # noqa: E402

PLASTIC = {"key": "pkey", "hold": "phold"}


class PlasticStep9(Step9):
    """``Step9`` with plastic parts in the recalled score; they are parts of their own ("pkey", "phold")."""

    def __init__(self, args, dev, plastic):
        super().__init__(args, dev)
        self.recall = plastic_recall(self.recall, plastic, args.key_hidden, args.hold_hidden, args.seed + 200, args.leak)
        self.parts = PARTS + tuple(PLASTIC[p] for p in plastic)
        for p in self.parts[len(PARTS):]:
            self.start[p] = [q.detach().clone() for q in self.part(p)]

    def part(self, name):
        if name == "pkey":
            return list(self.recall.pkey.parameters())
        if name == "phold":
            return list(self.recall.phold.parameters())
        return super().part(name)

    def parameters(self, parts):
        for p in self.parts:
            for q in self.part(p):
                q.requires_grad_(p in parts)
        return [q for p in parts for q in self.part(p)]

    def grad_norms(self):
        out = {}
        for p in self.parts:
            g = [q.grad for q in self.part(p) if q.grad is not None]
            out[p] = float(torch.sqrt(sum((x.float() ** 2).sum() for x in g))) if g else 0.0
        return out

    def drift(self):
        out = {}
        for p in self.parts:
            d = sum(float(((a - b) ** 2).sum()) for a, b in zip(self.part(p), self.start[p]))
            n = sum(float((b ** 2).sum()) for b in self.start[p])
            out[p] = (d / max(n, 1e-12)) ** .5
        return out

    @torch.no_grad()
    def structure(self, items, chunk=16):
        """What the plastic parts are, against the old structures, on ``items`` (no play)."""
        key_new, key_old, key_true, att_p, hold_new, hold_old, states, cells = [], [], [], [], [], [], [], []
        for i in range(0, len(items), chunk):
            ear, target, voice, mask = make_batch(items[i:i + chunk], self.dev)
            self.recall(ear, mask)
            L = self.recall.last
            n = mask.sum(1).long()
            raw, p = L["raw"], L["p"]
            old_k = L["key_old"] if "key_old" in L else L["key"]
            old_h = L["held_old"] if "held_old" in L else L["held"]
            key_new += L["key"].tolist(); key_old += old_k.tolist(); key_true += target.shifts.tolist()
            pc = p.clamp(1e-4, 1 - 1e-4)
            gate = torch.sigmoid(self.recall.hold(torch.stack([torch.log(pc / (1 - pc)) / 4, pc], -1))[..., 0])
            for b in range(len(n)):
                m = int(n[b])
                if "attention" in L and m > 4:
                    a, q = L["attention"][b, :m].cpu().numpy(), p[b, :m].cpu().numpy()
                    if a.std() > 0 and q.std() > 0:
                        att_p.append(float(np.corrcoef(a, q)[0, 1]))
                v = voice[b, :m] > .5
                if v.any():
                    first = int(torch.nonzero(v)[0])
                    rest = ~v; rest[:first] = False
                    if rest.any():                       # the rule's score holds the note before through a rest
                        want = (target[b, :m] - target.shifts[b])[rest]
                        hold_new.append(float((L["held"][b, :m][rest] - want).abs().mean()))
                        hold_old.append(float((old_h[b, :m][rest] - want).abs().mean()))
                if "hold_states" in L:
                    states.append(L["hold_states"][b, :m].cpu().numpy())
                    cells.append(torch.stack([old_h[b, :m] / 1000.0, gate[b, :m]], -1).cpu().numpy())
        kn, ko, kt = (np.asarray(x, np.float64) for x in (key_new, key_old, key_true))
        out = {"key_mae": float(np.abs(kn - kt).mean()), "key_mae_old": float(np.abs(ko - kt).mean()),
               "hold_rest_mae": float(np.mean(hold_new)) if hold_new else None,
               "hold_rest_mae_old": float(np.mean(hold_old)) if hold_old else None, "songs": len(kn)}
        if self.recall.pkey is not None:
            out["key_corr_with_old"] = float(np.corrcoef(kn, ko)[0, 1]) if kn.std() > 0 and ko.std() > 0 else None
            out["key_corr_with_rule"] = float(np.corrcoef(kn, kt)[0, 1]) if kn.std() > 0 else None
            out["attention_corr_with_voice"] = float(np.mean(att_p)) if att_p else None
        if states:
            out["hold_cka_with_cell"] = cka(np.concatenate(states), np.concatenate(cells))
        return out

    def distil(self, items, steps, batch, lr, rng):
        """The plastic parts matched to the old structures' outputs on training songs (no play)."""
        params = [q for name in self.parts[len(PARTS):] for q in self.part(name)]
        for q in params:
            q.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=lr)
        for step in range(1, steps + 1):
            ear, _, _, mask = make_batch([items[i] for i in rng.choice(len(items), batch)], self.dev)
            with torch.no_grad():
                W, G = self.recall.memory.write(ear, mask)
                raw, vlog = self.recall.memory.read_raw(W, G, torch.arange(ear.shape[1], device=self.dev))
                p = torch.sigmoid(vlog)
            loss = raw.new_zeros(())
            self.recall(ear, mask)
            L = self.recall.last
            if self.recall.pkey is not None:
                loss = loss + F.smooth_l1_loss(self.recall.pkey(raw, p, mask)[0] / 100, L["key_old"] / 100)
            if self.recall.phold is not None:
                loss = loss + (F.smooth_l1_loss(self.recall.phold(raw, p)[0] / 100, L["held_old"] / 100, reduction="none")
                               * mask).sum() / mask.sum()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % 50 == 0 or step == steps:
                print(f"distil {step:5d} loss {float(loss):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plastic", required=True, help="key, hold or key,hold")
    ap.add_argument("--key-hidden", type=int, default=32)
    ap.add_argument("--hold-hidden", type=int, default=16)
    ap.add_argument("--leak", type=float, default=0.0,
                    help="share of the score cut off the flute's range that is kept (0: step8's cut, which passes no "
                         "gradient where it cuts - a random key puts most of the score there; try 0.02)")
    ap.add_argument("--distil", type=int, default=0, help="steps of matching the old structure first (off: 0)")
    ap.add_argument("--base", default="step8r4")
    ap.add_argument("--memory", default="runs/tick20/mem_t20_02.pt")
    ap.add_argument("--actuator", default="runs/step8r/nn_f80_t20_ear_03h.pt")
    ap.add_argument("--valve", default="runs/step8r/valve_t20_ear_02h.pt")
    ap.add_argument("--ear", default="runs/ear/ear_08.pt")
    ap.add_argument("--noise-bank", default="runs/step8r/noise_bank.npy")
    ap.add_argument("--twin", default="runs/real/twin_y1f80_04.json")
    ap.add_argument("--data", default="runs/e2e8/data40.pt")
    ap.add_argument("--parts", default=None, help="what learns (default: the plastic parts): pkey, phold, " + ", ".join(PARTS))
    ap.add_argument("--part-lr", default=None, help="e.g. memory=1e-4,actuator=2e-5")
    ap.add_argument("--init", default=None, help="an earlier run's .pt of the same --plastic to carry on from")
    ap.add_argument("--reset-lr", type=float, default=1e-3, help="the plastic parts' learning rate")
    ap.add_argument("--lr", type=float, default=2e-5, help="the other parts' learning rate")
    ap.add_argument("--hearing-grad", action="store_true")
    ap.add_argument("--voice-weight", type=float, default=.3)
    ap.add_argument("--onset-weight", type=float, default=0.0, help="as yamabiko_step9_train.py")
    ap.add_argument("--truncate", type=int, default=50)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--real-share", type=float, default=.4)
    ap.add_argument("--soft-deadband", type=float, default=.05)
    ap.add_argument("--spread", type=float, default=.12)
    ap.add_argument("--offset-spread", type=float, default=15.0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-songs", type=int, default=0, help="held-out songs of each kind to play at an evaluation (0: all)")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--eval-chunk", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    plastic = [p.strip() for p in args.plastic.split(",") if p.strip()]
    from flute_rl.yamabiko.ear_hearing import ear_listener_factory
    pp.LISTENER = ear_listener_factory(args.ear, args.noise_bank or None, dev, soft=True, grad=args.hearing_grad)
    import yamabiko_twin_finetune
    yamabiko_twin_finetune.SHIFTED["flute_offset_cents"] = args.offset_spread
    started = time.time()
    model = PlasticStep9(args, dev, plastic)
    data = torch.load(args.data, weights_only=False)
    cut = args.eval_songs or None
    held = {"synthetic": data["test"][:cut], "real": data["real_test"][:cut]}
    print(f"plastic: {plastic}; data: {len(data['train'])} synthetic, {len(data['real_train'])} real for training; "
          f"{len(held['synthetic'])} + {len(held['real'])} held out  {time.time() - started:.0f}s", flush=True)

    def evaluate():
        out = {k: model.score(v, args.spread, args.eval_chunk, args.truncate) for k, v in held.items()}
        out["structure"] = {k: model.structure(v, args.eval_chunk) for k, v in held.items()}
        return out

    rng = np.random.default_rng(args.seed + 1)
    if args.init:
        model.load(torch.load(args.init, map_location=dev, weights_only=False)["state"])
        print(f"from {args.init}", flush=True)
    if args.distil:
        model.distil(data["train"], args.distil, args.batch, args.reset_lr, rng)
    new = [PLASTIC[p] for p in plastic]
    parts = [p for p in (args.parts.split(",") if args.parts else new) if p]
    params = model.parameters(parts)
    report = {"config": vars(args), "before": evaluate()}
    print(f"before: {report['before']}  {time.time() - started:.0f}s", flush=True)
    rates = {p: (args.reset_lr if p in new else args.lr) for p in parts}
    for item in (args.part_lr or "").split(","):
        if item.strip():
            name, value = item.split("=")
            rates[name.strip()] = float(value)
    print(f"learning rates: {rates}", flush=True)
    opt = torch.optim.Adam([{"params": model.part(p), "lr": rates[p]} for p in parts])
    gen = torch.Generator(dev).manual_seed(args.seed)
    value = lambda s: s["synthetic"]["hit"] + s["real"]["hit"]  # noqa: E731
    best = {"value": value(report["before"]), "step": 0, **report["before"]}
    best_state, history, log = model.state(), [], []
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        k = int(round(args.batch * args.real_share)) if data["real_train"] else 0
        chosen = [data["train"][i] for i in rng.choice(len(data["train"]), args.batch - k)] + \
                 [data["real_train"][i] for i in rng.choice(len(data["real_train"]), k)]
        rigs = rigs_around(model.twin, args.batch, args.spread, gen)
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        pitch, ref_c, keep, air, ref_v, inside, mem, stats = model.play(chosen, rigs, gen, model.plant, train=True,
                                                                        truncate=args.truncate, voice_weight=args.voice_weight)
        del mem
        norms = model.grad_norms()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        hit = (((pitch - ref_c).abs() <= 25) & keep).sum().item() / max(keep.sum().item(), 1)
        log.append({"step": step, **stats, "hit": hit, "grad": norms, "seconds": time.time() - t0})
        if step % args.log_every == 0 or step == 1:
            g = " ".join(f"{p}={norms[p]:.3g}" for p in model.parts if p in parts or norms[p])
            print(f"step {step:5d} play {stats['play']:.4f} voice {stats['voice']:.4f} hit {hit:.3f} grad {g}  "
                  f"{time.time() - started:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            s = evaluate()
            s["drift"] = model.drift()
            history.append({"step": step, **s})
            print(f"eval {step}: {s}  {time.time() - started:.0f}s", flush=True)
            if value(s) > best["value"]:
                best = {"value": value(s), "step": step, **s}
                best_state = model.state()
            out.with_suffix(".json").write_text(json.dumps({**report, "kept": best, "history": history, "log": log}, indent=1),
                                                encoding="utf-8")
    report.update(kept=best, history=history, log=log)
    torch.save({"state": best_state, "plastic": plastic, "report": report}, str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"kept step {best['step']}: {best}", flush=True)


if __name__ == "__main__":
    main()
