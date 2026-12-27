"""step12 (G2): the widths of the actuator's and the valve's layers as the numbers of their living units.

A unit whose incoming and outgoing weights are all zero stays at zero and gets no gradient (tanh, the GRU cell and SiLU
are zero at zero), so a net built wide with only some units alive plays as a narrower one, and the members of a herd keep
one shape whatever their widths.  Waking a unit: incoming weights drawn afresh, outgoing weights zero - the play is the
same to the last digit and the outgoing weights' gradient says at once how much the loss asks for the unit.

Populations (the living units are the first ``live`` of each):
    a.inp   the actuator's input layer       a.gru   its cell       a.head   the hidden layer of its head
    v.inp   the valve's input layer          v.gru   its cell
"""
import torch

POPS = ("a.inp", "a.gru", "a.head", "v.inp", "v.gru")


def edges(model):
    """(weight, rows' population or None, gates of the rows, columns' population or None), and the biases."""
    a, v = model.actuator, model.valve
    h0, h1 = a.head[-3], a.head[-1]
    w = [(a.inp.weight, "a.inp", 1, None), (a.cell.weight_ih, "a.gru", 3, "a.inp"), (a.cell.weight_hh, "a.gru", 3, "a.gru"),
         (h0.weight, "a.head", 1, "a.gru"), (h1.weight, None, 1, "a.head"),
         (v.inp.weight, "v.inp", 1, None), (v.cell.weight_ih, "v.gru", 3, "v.inp"), (v.cell.weight_hh, "v.gru", 3, "v.gru"),
         (v.out.weight, None, 1, "v.gru")]
    b = [(a.inp.bias, "a.inp", 1), (a.cell.bias_ih, "a.gru", 3), (a.cell.bias_hh, "a.gru", 3), (h0.bias, "a.head", 1),
         (v.inp.bias, "v.inp", 1), (v.cell.bias_ih, "v.gru", 3), (v.cell.bias_hh, "v.gru", 3)]
    return w, b


def sizes(model):
    a, v = model.actuator, model.valve
    return {"a.inp": a.inp.weight.shape[0], "a.gru": a.cell.weight_hh.shape[1], "a.head": a.head[-3].weight.shape[0],
            "v.inp": v.inp.weight.shape[0], "v.gru": v.cell.weight_hh.shape[1]}


def parse(text):
    out = {}
    for item in (text or "").split(","):
        if item.strip():
            k, n = item.split("="); k = k.strip()
            for p in (POPS if k == "all" else [q for q in POPS if q == k or q.startswith(k + ".")]):
                out[p] = int(n)
    return out


def apply(model, live, woken=None, seed=0):
    """``live``: the living units of the populations named (the others: all).  ``woken``: the widths before - the units
    from there up to ``live`` are woken; a population not in ``woken`` has no new units (its dead ones are put to zero)."""
    if model.free is not None or model.paths is not None:
        raise SystemExit("--live: not with --free or --paths (their receivers are not in the populations)")
    size = sizes(model); woken = woken or {}
    L = {p: min(live.get(p, size[p]), size[p]) for p in POPS}
    W = {p: min(woken.get(p, L[p]), L[p]) for p in POPS}
    g = torch.Generator().manual_seed(seed)
    ws, bs = edges(model)
    with torch.no_grad():
        for w, rp, gates, cp in ws:
            R = w.shape[0] // gates; C = w.shape[1]
            lr, wr = (L[rp], W[rp]) if rp else (R, R)
            lc, wc = (L[cp], W[cp]) if cp else (C, C)
            for k in range(gates):
                o = k * R
                if lr > wr:                             # new rows read every living column
                    w[o + wr:o + lr, :lc] = ((torch.rand(lr - wr, lc, generator=g) * 2 - 1) / lc ** .5).to(w)
                if lc > wc:                             # the rows that were alive do not read the new columns yet
                    w[o:o + wr, wc:lc] = 0.0
                w[o + lr:o + R] = 0.0
                w[o:o + R, lc:] = 0.0
        for b, rp, gates in bs:
            R = b.shape[0] // gates; lr, wr = L[rp], W[rp]
            for k in range(gates):
                o = k * R
                if lr > wr:
                    b[o + wr:o + lr] = ((torch.rand(lr - wr, generator=g) * 2 - 1) / lr ** .5).to(b)
                b[o + lr:o + R] = 0.0
    print("living units: " + ", ".join(f"{p} {L[p]}/{size[p]}" + (f" ({W[p]}..{L[p]} woken)" if L[p] > W[p] else "") for p in POPS), flush=True)
    return L, W


def weights(model, L):
    """The number of weights among living units."""
    ws, bs = edges(model); n = 0
    for w, rp, gates, cp in ws:
        n += gates * (L[rp] if rp else w.shape[0] // gates) * (L[cp] if cp else w.shape[1])
    for b, rp, gates in bs:
        n += gates * L[rp]
    return n


def demand(model, grads, L, W):
    """Per population: for each woken unit, the summed size of the gradient of its outgoing weights (those into rows that
    were alive before).  ``grads``: {id(weight): accumulated |gradient|}."""
    ws, _ = edges(model); out = {}
    for w, rp, gates, cp in ws:
        if cp and L[cp] > W[cp]:
            R = w.shape[0] // gates; wr = W[rp] if rp else R
            gsum = sum(grads[id(w)][k * R:k * R + wr, W[cp]:L[cp]].sum(0) for k in range(gates))
            out[cp] = out.get(cp, 0) + gsum
    return {p: v.detach().cpu() for p, v in out.items()}


def embed(module, state):
    """A narrower net's weights into this wider one of the same layers: its units are the first ones, the rest zero."""
    own = module.state_dict(); new = {}
    for k, big in own.items():
        small = state[k]
        if tuple(small.shape) == tuple(big.shape):
            new[k] = small; continue
        z = torch.zeros_like(big)
        gates = 3 if k.startswith("cell.") else 1      # a GRU cell's rows are three blocks of its units
        R, r = big.shape[0] // gates, small.shape[0] // gates
        for g in range(gates):
            if big.dim() == 2:
                z[g * R:g * R + r, :small.shape[1]] = small[g * r:(g + 1) * r]
            else:
                z[g * R:g * R + r] = small[g * r:(g + 1) * r]
        new[k] = z
    module.load_state_dict(new)
