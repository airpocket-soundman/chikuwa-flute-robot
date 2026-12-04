"""PC: train step8's two small new networks (flute_rl/yamabiko/step8.py) and write their NumPy file.

    python scripts/yamabiko_step8_train.py --ear models/step5/ear_06.pt --memory runs/memory/mem_05.pt \
        --out models/step8/step8_heads

conductor   a tiny MLP: (button pressed this tick, a double press, "finished" from the end network, a song held,
            the mode before) -> idle / listen / play and the fan's duty.  Taught on random sequences of presses:
            idle -press-> listen -press-> play -finished or press-> idle, and idle -double press-> play again
            when a song is held (practice, step8p); the fan at 0.8 while playing, off otherwise (as the server).
end         a small MLP: from the memory read around the play head (voice probability and how much was written
            there, step8.end_features), "the song has finished": the play head is past the last note heard
            plus the tail.  Taught on synthetic whistles (and the rig's whistles with --real) heard by the ear
            and written into the memory, exactly as the NumPy memory reads them.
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
from flute_rl.yamabiko.features import looks, ticks  # noqa: E402
from flute_rl.yamabiko.step8 import END_LOOK as END_LOOK_10MS, TAIL_STEPS as TAIL_10MS, ahead_of  # noqa: E402
from yamabiko_memory_train import at_tick, load_ear, make, real_items  # noqa: E402

# the end network's look and the tail in the memory's steps (set from the memory in main: 10 or 20 ms)
TICK, END_LOOK, TAIL_STEPS, PER_S = 1, END_LOOK_10MS, TAIL_10MS, 100

FAN = .8


def conductor_episode(rng, length=600):
    """Random presses (single and double) and "finished" signals, and the modes and fan they should give, as the
    play page does: idle -press-> listen -press-> play -finished or a press-> idle, and idle -double press->
    play again when a song is held (practice).  A press while listening with nothing heard yet goes back to
    idle.  "finished" is only above 0 while playing (step8 clears it when the mode changes) and stays high once
    it fires.  ``song``: a song is held (the memory has heard at least 0.1 s)."""
    r = rng.random(length)
    button = (r < .025).astype(np.float32)
    double = ((r >= .025) & (r < .04)).astype(np.float32)
    end = np.zeros(length, np.float32)
    song = np.zeros(length, np.float32)
    mode = np.zeros(length, np.int64)
    m, fired, held, listened = 0, False, False, 0
    for t in range(length):
        if m == 1:
            listened += 1
            if listened > 10:
                held = True
        if m == 2:
            if not fired and rng.random() < .02:
                fired = True
            end[t] = rng.uniform(.6, 1.0) if fired else (rng.uniform(0, .45) if rng.random() < .3 else 0.0)
        song[t] = float(held)
        if m == 0:
            if button[t]:
                m, held, listened = 1, False, 0          # a new song: the one held is let go
                song[t] = 0.0
            elif double[t] and held:
                m = 2
        elif m == 1:
            if button[t] or double[t]:
                m = 2 if held else 0
        else:
            if button[t] or double[t] or end[t] >= .5:
                m = 0
        if m != 2:
            fired = False
        mode[t] = m
    return button, double, end, song, mode


class Conductor(nn.Module):
    """(button, double press, finished, a song held, the mode chosen before as one-hot) -> 3 mode logits and the
    fan's logit."""

    def __init__(self, hidden=24):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, hidden), nn.ReLU(), nn.Linear(hidden, 4))

    def forward(self, button, double, end, song, prev):
        return self.net(torch.cat([torch.stack([button, double, end, song], -1), F.one_hot(prev, 3).float()], -1))


def train_conductor(device, steps=4000):
    """Taught on the steps of random sequences (the mode before is the true one), checked by running whole
    sequences on its own choices."""
    model = Conductor().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(3)
    for step in range(steps):
        b, d, e, g, m = zip(*[conductor_episode(rng) for _ in range(32)])
        b, d, e, g, m = (torch.tensor(np.stack(x), device=device) for x in (b, d, e, g, m))
        prev = torch.cat([torch.zeros_like(m[:, :1]), m[:, :-1]], 1)
        out = model(b, d, e, g, prev)
        loss = F.cross_entropy(out[..., :3].reshape(-1, 3), m.reshape(-1)) \
            + F.binary_cross_entropy_with_logits(out[..., 3], (m == 2).float() * FAN)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        b, d, e, g, m = zip(*[conductor_episode(np.random.default_rng(99 + k), 2000) for k in range(16)])
        b, d, e, g, m = (torch.tensor(np.stack(x), device=device) for x in (b, d, e, g, m))
        prev = torch.zeros(len(m), dtype=torch.long, device=device)
        chosen, fan = [], []
        for t in range(m.shape[1]):                              # closed loop: its own choice fed back
            out = model(b[:, t], d[:, t], e[:, t], g[:, t], prev)
            prev = out[:, :3].argmax(-1)
            chosen.append(prev); fan.append(torch.sigmoid(out[:, 3]))
        chosen, fan = torch.stack(chosen, 1), torch.stack(fan, 1)
        acc = float((chosen == m).float().mean())
        fan_err = float((fan - (m == 2).float() * FAN).abs().max())
    return model, {"mode_accuracy": acc, "fan_max_error": fan_err}


def memory_reads(memory, items, device, extra=None):
    """Per item: (prob, mass) read at every instant 0 .. n + extra, the n listened, the last voiced instant."""
    out = []
    extra = 300 // TICK if extra is None else extra
    with torch.no_grad():
        for c, _, v in items:
            n = len(c)
            ear = c.to(device).float()[None]
            W, G = memory.write(ear, torch.ones(1, n, device=device))
            steps = torch.arange(n + extra + max(END_LOOK) + 1, device=device)
            cents, vlog = memory.read(W, G, steps)
            mass = torch.einsum("bk,tk->bt", W[:, -1], memory.code(steps))[0]
            voiced = np.flatnonzero(v.numpy())
            out.append((torch.sigmoid(vlog[0]).cpu().numpy(), mass.cpu().numpy(), n, int(voiced[-1])))
    return out


def end_x(prob, mass, n, u, listened):
    """end_features for instants ``u`` (step8.end_features; ``listened``: with the listening's end and what is ahead)."""
    ref = max(mass[n // 2], 1e-6)
    x = np.concatenate([np.stack([prob[np.maximum(u + o, 0)], mass[np.maximum(u + o, 0)] / ref], 1) for o in END_LOOK], 1)
    if listened:
        ahead = ahead_of(prob[:n])[np.clip(u + max(END_LOOK) + 1, 0, n)]
        x = np.concatenate([x, np.clip((u - n) / PER_S, -5, 5)[:, None], ahead[:, None]], 1)
    return x


def end_data(reads, rng, per_song=200, listened=True):
    xs, ys = [], []
    for prob, mass, n, last in reads:
        boundary = last + 1 + TAIL_STEPS
        # many instants near the boundary, some anywhere, and some in the song's longest rest
        u = np.r_[rng.integers(0, n + 250 // TICK, per_song // 2), boundary + rng.integers(-80 // TICK, 80 // TICK, per_song // 2)]
        u = np.clip(u, 0, len(prob) - max(END_LOOK) - 1)
        x = end_x(prob, mass, n, u, listened)
        xs.append(x); ys.append((u >= boundary).astype(np.float32))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


def end_timing(end, reads, device):
    """Seconds between where the end network first fires and where it should (last note + tail), per song."""
    err = []
    listened = end[0].weight.shape[1] == 2 * len(END_LOOK) + 2
    with torch.no_grad():
        for prob, mass, n, last in reads:
            u = np.arange(0, len(prob) - max(END_LOOK) - 1)
            x = end_x(prob, mass, n, u, listened).astype(np.float32)
            p = torch.sigmoid(end(torch.tensor(x, device=device)))[:, 0].cpu().numpy()
            fired = np.flatnonzero(p >= .5)
            at = fired[0] if len(fired) else len(u)
            err.append((at - (last + 1 + TAIL_STEPS)) / PER_S)
    err = np.array(err)
    return {"mean_s": float(err.mean()), "abs_mean_s": float(np.abs(err).mean()),
            "early_over_0.3s": float(np.mean(err < -.3)), "late_over_0.5s": float(np.mean(err > .5)), "songs": len(err)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ear", default="models/step5/ear_06.pt")
    ap.add_argument("--memory", required=True)
    ap.add_argument("--real", nargs="*", default=["runs/real/whistle_data", "runs/real/whistle"])
    ap.add_argument("--songs", type=int, default=400)
    ap.add_argument("--real-holdout", nargs="*", default=["20261124_111404", "20261124_111830", "20261125_115203",
                                                          "20261126_103658", "20261126_104537", "20261126_105453"])
    ap.add_argument("--out", default="models/step8/step8_heads")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); dev = args.device
    started = time.time()
    torch.manual_seed(0)
    conductor, cond_report = train_conductor(dev)
    print(f"conductor: {cond_report}  {time.time() - started:.0f}s", flush=True)

    ck = torch.load(args.memory, map_location=dev, weights_only=False)
    memory = torch_model(MemoryConfig(**ck["config"])).to(dev).eval()
    memory.load_state_dict(ck["state_dict"])
    global TICK, END_LOOK, TAIL_STEPS, PER_S
    TICK = int(round(memory.config.step_s / .01))       # the memory's step (step8 runs every network at it)
    END_LOOK, TAIL_STEPS, PER_S = looks(END_LOOK_10MS, TICK), ticks(TAIL_10MS, TICK), 100 // TICK
    ear = load_ear(args.ear, dev)
    train = at_tick(make(np.random.default_rng(21), args.songs, (3.0, 20.0), ear, memory.config, dev), TICK)
    test = at_tick(make(np.random.default_rng(22), 64, (3.0, 20.0), ear, memory.config, dev), TICK)
    real_test = []
    if args.real:
        real_train, real_test = real_items(args.real, args.real_holdout, ear, memory.config, dev, np.random.default_rng(23), crops=4)
        train += at_tick(real_train, TICK); real_test = at_tick(real_test, TICK)
    rng = np.random.default_rng(5)
    x, y = end_data(memory_reads(memory, train, dev), rng)
    print(f"end data: {len(y)} instants from {len(train)} songs  {time.time() - started:.0f}s", flush=True)
    end = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 1)).to(dev)
    opt = torch.optim.Adam(end.parameters(), lr=3e-3)
    xt, yt = torch.tensor(x, device=dev), torch.tensor(y, device=dev)
    for step in range(3000):
        i = torch.randint(0, len(yt), (1024,), device=dev)
        loss = F.binary_cross_entropy_with_logits(end(xt[i])[:, 0], yt[i])
        opt.zero_grad(); loss.backward(); opt.step()
    report = {"conductor": cond_report, "end_synthetic": end_timing(end, memory_reads(memory, test, dev), dev),
              **({"end_real_holdout": end_timing(end, memory_reads(memory, real_test, dev), dev)} if real_test else {}),
              "memory": args.memory, "ear": args.ear}
    print(json.dumps(report, indent=2), flush=True)

    g = lambda t: t.detach().cpu().numpy().astype(np.float32)
    arrays = {"s8.cond.0.w": g(conductor.net[0].weight), "s8.cond.0.b": g(conductor.net[0].bias),
              "s8.cond.2.w": g(conductor.net[2].weight), "s8.cond.2.b": g(conductor.net[2].bias),
              "s8.end.0.w": g(end[0].weight), "s8.end.0.b": g(end[0].bias),
              "s8.end.2.w": g(end[2].weight), "s8.end.2.b": g(end[2].bias)}
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + ".npz", **arrays)
    torch.save({"conductor": conductor.state_dict(), "end": end.state_dict(), "report": report}, str(out) + ".pt")
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {out}.npz, .pt and .json")


if __name__ == "__main__":
    main()
