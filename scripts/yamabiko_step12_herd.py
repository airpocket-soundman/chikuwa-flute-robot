"""PC: several models trained in one replayed step (step12: many candidates for the time of one).

    python scripts/yamabiko_step12_herd.py train --fuse --members runs/step12/NAME.json -- <yamabiko_step9_train.py's arguments>
    python scripts/yamabiko_step12_herd.py check --members ... --batch 4 -- <the same>      (CPU: against the single step)
    python scripts/yamabiko_step12_herd.py time --fuse --members ... -- <the same>

A step of yamabiko_step9_graph.py costs about a second whatever the number of songs: it is the number of small
GPU kernels (1316 steps of 10 ms, each some hundred of them) that counts, not their size.  Here K models of the
same shapes are played in the same kernels: every Linear and GRU cell reads its K members' weights stacked
(one batched matrix product for the K of them), the songs' rows are K blocks of ``--batch`` songs, block i played
by member i.  The plant, the flute and the listener take the K blocks as one batch.

Every member is a whole yamabiko_step9_train.Step9 of its own (its own ``--init``, ``--seed``, ``--part-lr``,
``--reset``: the members file gives each member's name and extra arguments, the arguments after ``--`` are common),
with its own Adam groups and its own gradient clip, scored and saved as a single run's.  Every member plays the
same songs on the same rigs with the same microphone noise (the batch is drawn once and laid out K times): what
differs between members is the member, not the draw.  The losses' sums are over a member's own rows and
normalised by a member's own counts, so a member's gradient is the single run's on those songs (``check``).

members file: [{"name": "a", "args": ["--init", "x.pt"]}, {"name": "b", "args": [...]}, ...]; outputs beside
it: <folder>/<name>.pt, .json, and the common log on stdout.
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import yamabiko_step9_graph as G  # noqa: E402
from yamabiko_twin_finetune import rigs_around  # noqa: E402


class HerdLinear(nn.Module):
    """K Linear layers of the same shape as one: rows [i * b, (i + 1) * b) of the batch go through member i's."""

    def __init__(self, peers):
        super().__init__()
        self.peers, self.K = [peers], len(peers)         # (in a list: the members' modules are not this one's)

    def refresh(self):
        peers = self.peers[0]
        self.W = torch.stack([m.weight for m in peers]).transpose(1, 2)
        self.b = None if peers[0].bias is None else torch.stack([m.bias for m in peers])[:, None]

    def forward(self, x):
        y = x.reshape(self.K, -1, x.shape[-1])
        y = torch.bmm(y, self.W) if self.b is None else torch.baddbmm(self.b, y, self.W)
        return y.reshape(*x.shape[:-1], y.shape[-1])


class HerdGRU(nn.Module):
    """K GRU cells of the same shape as one (torch.nn.GRUCell's formulas)."""

    def __init__(self, peers):
        super().__init__()
        self.peers, self.K = [peers], len(peers)

    def refresh(self):
        peers = self.peers[0]
        self.Wi = torch.stack([m.weight_ih for m in peers]).transpose(1, 2)
        self.Wh = torch.stack([m.weight_hh for m in peers]).transpose(1, 2)
        self.bi = torch.stack([m.bias_ih for m in peers])[:, None]
        self.bh = torch.stack([m.bias_hh for m in peers])[:, None]

    def forward(self, x, h):
        K, H = self.K, h.shape[-1]
        gi = torch.baddbmm(self.bi, x.reshape(K, -1, x.shape[-1]), self.Wi).reshape(-1, 3 * H)
        gh = torch.baddbmm(self.bh, h.reshape(K, -1, H), self.Wh).reshape(-1, 3 * H)
        ir, iz, inn = gi.chunk(3, 1)
        hr, hz, hn = gh.chunk(3, 1)
        r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        n = torch.tanh(inn + r * hn)
        return n + z * (h - n)


class Herd:
    """``members``' modules as one model for the fixed step (``self.model``), and what the step asks of the herd."""

    def __init__(self, members):
        self.members, self.K = members, len(members)
        self.layers = []
        self.model = copy.copy(members[0])
        for root in ("recall", "actuator", "valve", "free", "paths", "wiring"):
            if getattr(members[0], root, None) is None:
                continue
            roots = [getattr(m, root) for m in members]
            new = copy.deepcopy(roots[0])
            for name, sub in list(new.named_modules()):
                if isinstance(sub, (nn.Linear, nn.GRUCell)):
                    peers = [r.get_submodule(name) for r in roots]
                    for q in peers[1:]:
                        if [tuple(x.shape) for x in q.parameters()] != [tuple(x.shape) for x in peers[0].parameters()]:
                            raise SystemExit(f"{root}.{name}: the members' shapes differ")
                    layer = HerdLinear(peers) if isinstance(sub, nn.Linear) else HerdGRU(peers)
                    head, _, leaf = name.rpartition(".")
                    setattr(new.get_submodule(head) if head else new, leaf, layer)
                    self.layers.append(layer)
            left = [n for n, _ in new.named_parameters()]
            if left:
                raise SystemExit(f"{root}: weights outside Linear and GRU cells are not herded: {left}")
            if root == "wiring" and any(r.mixed for r in roots):      # --wiring-inner mixed: member by member
                b = members[0].args.batch
                new.rows = torch.tensor([r.mixed for r in roots], device=members[0].dev).repeat_interleave(b)
            setattr(self.model, root, new)
        self.own = [[q for p in m.parts for q in m.part(p) if q.requires_grad] for m in members]

    def refresh(self):
        for layer in self.layers:
            layer.refresh()

    def part(self, name):
        return [q for m in self.members for q in m.part(name)]

    def params(self):
        return [q for own in self.own for q in own]

    def clip(self, limit):
        for own in self.own:
            torch.nn.utils.clip_grad_norm_(own, limit)

    def norms(self):
        out = []
        for own in self.own:
            g = [q.grad for q in own if q.grad is not None]
            out.append(torch.sqrt(sum((x.float() ** 2).sum() for x in g)) if g else torch.zeros(()))
        stats = {"m.grad": torch.stack([x.to(out[0].device) for x in out])}
        for part in self.members[0].parts:               # the added paths' own gradients (before the clip): the demand
            if part == "free" or part.startswith("p_"):
                each = []
                for m in self.members:
                    g = [q.grad for q in m.part(part) if q.grad is not None]
                    each.append(torch.sqrt(sum((x.float() ** 2).sum() for x in g)) if g else torch.zeros((), device=out[0].device))
                stats["g." + part] = torch.stack(each)
        return stats


def laid_out_k(S, K):
    """The fixed tensors of ``b`` songs laid out K times (member i's block is the same songs, rigs and noise)."""
    out = {}
    for k, v in S.items():
        if k in ("live", "steps") or v.dim() == 0:
            out[k] = v
        elif k == "tape":
            out[k] = v.repeat(1, K, 1)
        else:
            out[k] = v.repeat(K, *([1] * (v.dim() - 1)))
    return out


def rates_of(member, parts):
    args = member.args
    rates = {p: args.lr for p in parts}
    for item in (args.part_lr or "").split(","):
        if item.strip():
            name, value = item.split("=")
            rates[name.strip()] = float(value)
    rates.update({p: args.reset_lr for p in args.reset.split(",") if p and p in parts})
    return rates


def main():
    argv = sys.argv[1:]
    cut_at = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("train", "check", "time", "probe"))
    ap.add_argument("--members", required=True)
    ap.add_argument("--fuse", action="store_true")
    ap.add_argument("--skip-before", action="store_true")
    ap.add_argument("--score-data", default="", help="train: score on this cache's held-out songs instead of --data's own "
                    "(training on another length of songs, scored on the songs of the runs it is compared with)")
    ap.add_argument("--batch", type=int, default=0, help="check, time: songs a member (default: the training's --batch)")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--ticks", type=int, default=0)
    mine = ap.parse_args(argv[:cut_at])
    common = argv[cut_at + 1:]
    G.FUSE[0] = mine.fuse
    spec_path = pathlib.Path(mine.members)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    folder = spec_path.parent
    members, data = [], None
    for item in spec:
        extra = ["--batch", str(mine.batch)] if mine.batch else []
        model, args, data = G.build([*common, *item.get("args", []), *extra, "--out", str(folder / item["name"])])
        members.append(model)
    first, args = members[0], members[0].args
    K, b, dev, plant = len(members), args.batch, args.device, first.plant
    parts = [p for p in (args.parts or ",".join(first.parts)).split(",") if p]
    for m in members:
        m.parameters([p for p in (m.args.parts or ",".join(m.parts)).split(",") if p])
        G.unsupported(m, m.args, parts)
    if not G.upstream_of(first, args):
        raise SystemExit("the herd's step recalls the score itself: the memory, the key or the hold must learn")
    herd = Herd(members)
    G.HERD[0] = herd
    hm, params = herd.model, herd.params()
    total = mine.ticks or first.lead + G.longest(first, data) + first.tail
    cuda = str(dev).startswith("cuda")
    gen = torch.Generator(dev).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    print(f"{K} members x {b} songs fixed at {total} ticks, {sum(q.numel() for q in herd.own[0])} weights a member learn", flush=True)

    def fresh():
        chosen = G.draw(first, data, args, rng, b)
        rigs = rigs_around(first.twin, b, args.spread, gen)
        return G.prepare(first, chosen, rigs, gen, plant, total, True, bulk=True)

    if mine.mode == "check":                             # every member's gradient against its own single step
        S = fresh()
        want = []
        G.HERD[0] = None
        for m in members:
            own = [q for p in m.parts for q in m.part(p) if q.requires_grad]
            for q in own:
                q.grad = None
            st = G.fixed_step(m, {k: v.clone() for k, v in S.items()}, plant, m.args, own)
            want.append((G.grads(own), float(st["play"]), float(st["hit"])))
        G.HERD[0] = herd
        for q in params:
            q.grad = None
        st = G.fixed_step(hm, laid_out_k(S, K), plant, args, params)
        for i, own in enumerate(herd.own):
            print(f"member {i} ({spec[i]['name']}): play {float(st['m.play'][i]):.6f} (single {want[i][1]:.6f}) "
                  f"hit {float(st['m.hit'][i]):.4f} (single {want[i][2]:.4f})  gradient against the single step: "
                  f"{G.compare(want[i][0], G.grads(own))}", flush=True)
        return

    if mine.mode == "probe":                             # step12 (G2): what the loss asks of the units just woken (--live,
        import yamabiko_step12_units as units            # --woken): their outgoing weights' gradient over --repeat batches
        seen = [{} for _ in members]
        for _ in range(mine.repeat):
            for q in params:
                q.grad = None
            G.fixed_step(hm, laid_out_k(fresh(), K), plant, args, params)
            for i, m in enumerate(members):
                for w, *_ in units.edges(m)[0]:
                    if w.grad is not None:
                        seen[i][id(w)] = seen[i].get(id(w), 0) + w.grad.detach().abs() / mine.repeat
        for i, m in enumerate(members):
            L, W = m.living
            d = units.demand(m, seen[i], L, W)
            before, out = units.weights(m, W), {}
            for p, v in d.items():
                cost = (units.weights(m, {**W, p: L[p]}) - before) / (L[p] - W[p])
                out[p] = {"units": L[p] - W[p], "weights_a_unit": cost, "demand": float(v.mean()), "demand_a_weight": float(v.mean()) / cost,
                          "each": [float(x) for x in v]}
                print(f"member {i} ({spec[i]['name']}) {p}: {W[p]} -> {L[p]}  demand a unit {out[p]['demand']:.5f}  "
                      f"a weight {out[p]['demand_a_weight']:.3e}  ({cost:.0f} weights a unit)", flush=True)
            (folder / (spec[i]["name"] + ".probe.json")).write_text(json.dumps({"alive": W, "weights": before, "woken": out}, indent=1), encoding="utf-8")
        return

    rates = [rates_of(m, [p for p in (m.args.parts or ",".join(m.parts)).split(",") if p]) for m in members]
    for i, r in enumerate(rates):
        print(f"member {i} ({spec[i]['name']}): learning rates {r}", flush=True)
    opt = torch.optim.Adam([{"params": m.part(p), "lr": r[p]} for m, r in zip(members, rates) for p in r], capturable=cuda)
    # step12, pruning while learning: after a step a member's wires shrink toward zero by its wiring's rate times
    # --wire-penalty and stop there (the proximal step of a penalty on their sizes), and with --wire-keep-zeros the
    # wires that were zero at the start are put back to zero
    thin = [(i, [q for q in m.part("wiring")], rates[i].get("wiring", 0.0) * m.args.wire_penalty,
             [q.detach() != 0 for q in m.part("wiring")] if m.args.wire_keep_zeros else None)
            for i, m in enumerate(members) if "wiring" in m.parts and (m.args.wire_penalty or m.args.wire_keep_zeros)]

    def thinned():
        with torch.no_grad():
            for _, ws, by, masks in thin:
                for j, q in enumerate(ws):
                    if by:
                        q.copy_(torch.sign(q) * (q.abs() - by).clamp_min(0))
                    if masks is not None:
                        q.mul_(masks[j])

    started = time.time()

    held = data
    if mine.score_data:
        other = torch.load(mine.score_data, weights_only=False)
        held = {"test": other["test"], "real_test": other["real_test"]}
        del other
        print(f"scored on {mine.score_data}: {len(held['test'])} + {len(held['real_test'])} held out", flush=True)

    def evaluate(m):
        return {"synthetic": m.score(held["test"], m.args.spread, m.args.eval_chunk, m.args.truncate),
                "real": m.score(held["real_test"], m.args.spread, m.args.eval_chunk, m.args.truncate)}

    if mine.mode == "time":
        S = laid_out_k(fresh(), K)
        g = G.Graphed(hm, {k: v.clone() for k, v in S.items()}, plant, args, params, opt)
        took = []
        for _ in range(mine.repeat):
            S = laid_out_k(fresh(), K)
            G.sync(dev); t = time.time(); g.step(S); G.sync(dev); took.append(time.time() - t)
        print(f"captured in {g.capture_seconds:.0f} s; a step {np.mean(took):.3f} s (min {np.min(took):.3f}) for {K} members x {b} songs; "
              f"peak memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
        return

    reports = [{"config": {**vars(m.args), "herd": K, "member": spec[i]["name"], "fixed_ticks": total}} for i, m in enumerate(members)]
    for i, m in enumerate(members):
        if mine.skip_before:
            reports[i]["before"] = {k: {"hit": 0.0} for k in ("synthetic", "real")}
        else:
            reports[i]["before"] = evaluate(m)
            print(f"member {i} before: {reports[i]['before']}  {time.time() - started:.0f}s", flush=True)
    history, logs = [[] for _ in members], [[] for _ in members]
    g, spent = None, {"prepare": 0.0, "step": 0.0, "eval": 0.0, "capture": 0.0}

    def save(i, kept):
        out = folder / spec[i]["name"]
        reports[i].update(kept=kept, history=history[i], log=logs[i], seconds=spent)
        out.with_suffix(".json").write_text(json.dumps(reports[i], indent=1), encoding="utf-8")

    for step in range(1, args.steps + 1):
        t = time.time()
        S = laid_out_k(fresh(), K)
        G.sync(dev); spent["prepare"] += time.time() - t; t = time.time()
        if cuda:
            if g is None:
                torch.cuda.empty_cache()
                g = G.Graphed(hm, {k: v.clone() for k, v in S.items()}, plant, args, params, opt)
                spent["capture"] = time.time() - t; t = time.time()
                print(f"captured in {spent['capture']:.0f} s", flush=True)
            stats = g.step(S)
        else:
            opt.zero_grad(set_to_none=True)
            stats = G.fixed_step(hm, S, plant, args, params, opt)
        each = {k: [float(x) for x in v] for k, v in stats.items() if k.startswith(("m.", "g."))}
        if thin:
            thinned()
        spent["step"] += time.time() - t
        for i in range(K):
            logs[i].append({"step": step, "play": each["m.play"][i], "hit": each["m.hit"][i], "grad": each["m.grad"][i],
                            "paths": {k[2:]: v[i] for k, v in each.items() if k.startswith("g.")}})
        if step % args.log_every == 0 or step == 1:
            print(f"step {step:5d} play {' '.join(f'{x:.4f}' for x in each['m.play'])}  hit {' '.join(f'{x:.3f}' for x in each['m.hit'])}  "
                  f"organ {float(stats.get('organ', 0)):.4f}  {time.time() - started:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            t = time.time()
            for i, m in enumerate(members):
                s = evaluate(m)
                s["drift"] = m.drift()
                s["size"] = {p: float(torch.sqrt(sum((q.detach() ** 2).sum() for q in m.part(p))))     # how far a path has opened
                             for p in m.parts if p.startswith("p_")}
                if "wiring" in m.parts:
                    s["wires"] = int(sum((q.detach() != 0).sum() for q in m.part("wiring")))
                history[i].append({"step": step, **s})
                print(f"member {i} ({spec[i]['name']}) eval {step}: {s}  {time.time() - started:.0f}s", flush=True)
                save(i, {"step": step, **s})
            if cuda:
                torch.cuda.empty_cache()
            spent["eval"] += time.time() - t
    for i, m in enumerate(members):
        kept = {"step": args.steps, **history[i][-1]}
        save(i, kept)
        torch.save({"state": m.state(), "report": reports[i]}, str(folder / spec[i]["name"]) + ".pt")
    print(f"seconds: {({k: round(v) for k, v in spent.items()})}, {time.time() - started:.0f} in all", flush=True)


if __name__ == "__main__":
    main()
