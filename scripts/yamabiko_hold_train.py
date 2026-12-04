"""PC: the memory's hold head, a gated recurrent cell that carries the pitch through the rests of the recalled song.

    python scripts/yamabiko_hold_train.py --memory runs/tick20/mem_t20_02k.pt --runtime runs/tick20/mem_t20_02k_runtime.npz \
        --out runs/tick20/mem_t20_02kh

What the holographic memory recalls in a rest means nothing (some 200 cent off): step8 held the rests at the note
before by a rule (step8.Recalled._last_voiced).  Here a small network does it: per recalled instant a gate g from the
voice probability p (an MLP of logit p and p), and the cell

    h_t = g_t r_t + (1 - g_t) h_{t-1},   s_t = g_t + (1 - g_t) s_{t-1},   held_t = h_t / s_t

(r the recalled pitch before the key; s the weight of what has been seen, so held is a leaky average of the pitch
heard so far); before the first instant with s >= 0.5 the score reads that instant (the first note).  Taught on the
recalled songs (synthetic whistles and the rig's, not the held-out takes) to give the whistle's pitch held through
its rests (score_memory.teacher), against which the rule is scored too.  Writes ``<out>_runtime.npz``: the memory's
arrays plus ``mem.hold.*`` (score_memory.MemoryRuntime and step8 then use it instead of the rule).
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
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from flute_rl.yamabiko.score_memory import MemoryConfig, torch_model  # noqa: E402
from yamabiko_key_net_train import HOLDOUT, recalled  # noqa: E402
from yamabiko_memory_train import at_tick, load_ear, make, real_items  # noqa: E402

EPS = 1e-4


class Hold(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        with torch.no_grad():                           # start near the rule: open where p >= 0.5
            self.net[0].weight.zero_(); self.net[0].bias.zero_(); self.net[2].weight.zero_()
            self.net[0].weight[0, 0] = 1.0
            self.net[2].weight[0, 0] = 6.0

    def gate(self, p):
        p = p.clamp(1e-4, 1 - 1e-4)
        x = torch.stack([torch.log(p / (1 - p)) / 4, p], -1)
        return torch.sigmoid(self.net(x)[..., 0]).clamp(EPS, 1 - EPS)

    def forward(self, r, p, mask):
        """(B, T) recalled pitch, voice probability, mask -> held pitch (B, T)."""
        g = self.gate(p) * mask
        h = torch.zeros_like(r[:, 0]); s = torch.zeros_like(h)
        hs, ss = [], []
        for t in range(r.shape[1]):
            h = g[:, t] * r[:, t] + (1 - g[:, t]) * h
            s = g[:, t] + (1 - g[:, t]) * s
            hs.append(h); ss.append(s)
        h, s = torch.stack(hs, 1), torch.stack(ss, 1)
        held = h / s.clamp_min(1e-6)
        first = torch.argmax((s >= .5).float(), 1)                       # before it: the first note
        front = held.gather(1, first[:, None]).expand_as(held)
        t = torch.arange(r.shape[1], device=r.device)[None]
        return torch.where(t < first[:, None], front, held)


def rule_hold(raw, prob):
    """step8.Recalled._last_voiced on one song."""
    on = prob >= .5
    out = raw.copy()
    if not on.any():
        return out
    first = int(np.flatnonzero(on)[0])
    out[:first] = raw[first]
    for i in range(first + 1, len(raw)):
        if not on[i]:
            out[i] = out[i - 1]
    return out


def pad(rows, device):
    L = max(len(r[0]) for r in rows)
    R, P, Y, V, M = (torch.zeros(len(rows), L, device=device) for _ in range(5))
    for i, (r, p, y, v) in enumerate(rows):
        n = len(r)
        R[i, :n], P[i, :n], Y[i, :n], V[i, :n], M[i, :n] = (torch.as_tensor(np.asarray(a, np.float32), device=device)
                                                             for a in (r, p, y, v, np.ones(n)))
    return R, P, Y, V, M


def scores(held, rows):
    """Mean |held - teacher| (cents) in the teacher's rests, in its notes, and where the recall is unvoiced."""
    rest, note, unv = [], [], []
    for h, (r, p, y, v) in zip(held, rows):
        e = np.abs(h[:len(y)] - y)
        rest.append(e[~v]); note.append(e[v]); unv.append(e[p < .5])
    f = lambda xs: float(np.concatenate(xs).mean())  # noqa: E731
    return {"rest": round(f(rest), 1), "note": round(f(note), 1), "unvoiced": round(f(unv), 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", required=True)
    ap.add_argument("--runtime", required=True, help="the memory's runtime (.npz) the hold head is added to")
    ap.add_argument("--ear", default="runs/ear/ear_08.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--songs", type=int, default=800)
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    started = time.time()
    ck = torch.load(args.memory, map_location=dev, weights_only=False)
    cfg = MemoryConfig(**ck["config"])
    memory = torch_model(cfg).to(dev).eval(); memory.load_state_dict(ck["state_dict"])
    tick = int(round(cfg.step_s / .01))
    ear = load_ear(args.ear, dev)
    rng = np.random.default_rng(args.seed)
    items = at_tick(make(rng, args.songs, (4.0, 40.0), ear, cfg, dev), tick)
    real_train, real_test = real_items(args.real, HOLDOUT, ear, cfg, dev, np.random.default_rng(args.seed + 7), crops=4)
    items += at_tick(real_train, tick)
    real_test = at_tick(real_test, tick)

    def rows_of(its):
        out = []
        for (raw, prob, shift, n), (_, t, v) in zip(recalled(memory, its, dev), its):
            y = t.cpu().numpy().astype(np.float64)[:n] - shift          # the whistle's pitch, held in its rests
            out.append((raw, prob, y, v.cpu().numpy().astype(bool)[:n]))
        return out
    rows = rows_of(items)
    order = rng.permutation(len(rows))
    test, train = [rows[i] for i in order[:120]], [rows[i] for i in order[120:]]
    real = rows_of(real_test) if real_test else []
    print(f"{len(train)} songs to learn from, {len(test)} to test, {len(real)} held-out takes  {time.time() - started:.0f}s",
          flush=True)
    hold = Hold().to(dev)

    def run(model, rs):
        out = []
        with torch.no_grad():
            for i in range(0, len(rs), 64):
                R, P, _, _, M = pad(rs[i:i + 64], dev)
                h = model(R, P, M).cpu().numpy()
                out += [h[j, :len(rs[i + j][0])] for j in range(h.shape[0])]
        return out
    rule = {"test": scores([rule_hold(r, p) for r, p, _, _ in test], test),
            "real": scores([rule_hold(r, p) for r, p, _, _ in real], real) if real else None}
    print("rule:", json.dumps(rule), flush=True)
    print("start:", json.dumps({"test": scores(run(hold, test), test)}), flush=True)
    opt = torch.optim.AdamW(hold.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * .05)
    best, best_state = None, None
    for step in range(1, args.steps + 1):
        pick = [train[i] for i in rng.choice(len(train), args.batch)]
        L = int(rng.integers(150, 600))                  # a stretch of each (the cell is sequential)
        cut = []
        for r, p, y, v in pick:
            a = int(rng.integers(0, max(1, len(r) - L)))
            cut.append((r[a:a + L], p[a:a + L], y[a:a + L], v[a:a + L]))
        R, P, Y, V, M = pad(cut, dev)
        held = hold(R, P, M)
        loss = (F.smooth_l1_loss(held / 100, Y / 100, beta=.25, reduction="none") * M).sum() / M.sum()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == args.steps:
            s = scores(run(hold, test), test)
            score = s["rest"] + s["note"]
            if best is None or score < best:
                best, best_state = score, {k: v.detach().clone() for k, v in hold.state_dict().items()}
            print(f"step {step:5d} loss {loss.item():.4f} test {json.dumps(s)}  {time.time() - started:.0f}s", flush=True)
    hold.load_state_dict(best_state)
    final = {"test": scores(run(hold, test), test), "real": scores(run(hold, real), real) if real else None}
    print("kept:", json.dumps(final), " rule:", json.dumps(rule), flush=True)
    arrays = dict(np.load(args.runtime))
    for name, layer in (("0", hold.net[0]), ("2", hold.net[2])):
        arrays[f"mem.hold.{name}.w"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"mem.hold.{name}.b"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f"{out}_runtime.npz", **arrays)
    torch.save({"state_dict": hold.state_dict(), "memory": args.memory}, f"{out}_hold.pt")
    pathlib.Path(f"{out}.json").write_text(json.dumps({"memory": args.memory, "runtime": args.runtime, "kept": final,
                                                       "rule": rule}, indent=2), encoding="utf-8")
    print(f"saved {out}_runtime.npz", flush=True)


if __name__ == "__main__":
    main()
