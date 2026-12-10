"""step9's measuring tools: what each part of a step8-shaped model does, what passes between the parts, and how two
versions of the same model differ (scripts/yamabiko_step9_probe.py runs them and writes runs/step9/probe/).

A model is a models/<name>/ folder (profiles.load_profiles): its NumPy runtimes are run here, never the ONNX graph,
so any two versions (step8r4, the step9 versions written the same way) are measured on the very same inputs.

* ``Model``: the profile's parts (ear, memory arrays, actuator and valve runtimes, the twin the rigs come from).
* ``listen_song``: one whistle heard as step8 hears it (Step8.tick, the listening), then everything recorded at the
  parts' boundaries: the ear's code and its own pitch, the memory's written values v, its reads r = W k_t, the
  decoder's output, the raw recalled pitch and voice, the key, the held pitch; with the rule's score beside them.
* ``play_score``: the actuator and the valve play a given score on a simulated rig (sim_numpy.NumpyRig, the pitch
  handed back as the simulator's rig hears it), recording their recurrent states, the PWM, the valve and the pitch.
* yardsticks per part (``yardsticks``), representation comparison (``cka``, ``ridge_r2``, ``probe_r2``), the
  holographic memory's diagnostics (``holo_*``).

Everything is NumPy and seeded: the same call gives the same numbers.
"""
from __future__ import annotations

import copy
import pathlib

import numpy as np

from .ear_nn import FRAME, decode
from .profiles import load_profiles
from .residual_numpy import WithValve, runtime_for
from .score_memory import MemoryConfig, MemoryRuntime, hold_pitch, position_code, teacher, teacher_shift
from .sim_numpy import rig_arrays, rigs_around

HOP = 160
WHISTLE = {"max_gap_steps": 2}
HOLDOUT = ["20261124_111404", "20261124_111830", "20261125_115203", "20261126_103658", "20261126_105453"]
REAL = ["runs/real/whistle_data", "runs/real/whistle"]
ROOT = pathlib.Path(__file__).resolve().parents[2]


def frames_of(x):
    x = np.round(np.asarray(x, np.float64) * 32767) / 32768.0
    return [x[e - FRAME:e] for e in range(FRAME, len(x) + 1, HOP)]


# ----- inputs -----------------------------------------------------------------------------------------------

def synthetic_songs(count, seconds=(4.0, 12.0), seed=11):
    """[(name, samples, cents per 10 ms frame (NaN off))]: ear_synth phrases with a little room noise."""
    from .ear_synth import phrase
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        x, cents, _ = phrase(rng, float(rng.uniform(*seconds)))
        x = x + rng.normal(0, 10 ** (rng.uniform(-75, -60) / 20), len(x)).astype(np.float32)
        out.append((f"synth#{k}", x, np.asarray(cents, np.float64)))
    return out


def real_songs(per_take, seconds=(4.0, 12.0), seed=41, folders=REAL, holdout=HOLDOUT):
    """[(name, samples, cents per frame)]: pieces of the held-out rig whistles, cut as yamabiko_step8_sim cuts
    them (whistle_track's pitch as the truth)."""
    from .whistle import whistle_track
    rng = np.random.default_rng(seed)
    out = []
    for path in sorted(p for folder in folders for p in (ROOT / folder).glob("*.npz")):
        if not any(h in path.stem for h in holdout):
            continue
        d = np.load(path)
        if "pcm" not in d.files or ("kind" in d.files and str(d["kind"]) != "whistle"):
            continue
        pcm = d["pcm"]
        track = np.r_[np.nan, whistle_track(pcm, 16000)]
        for k in range(per_take):
            sec = rng.uniform(*seconds)
            start = int(rng.integers(0, max(1, len(pcm) - int(sec * 16000))))
            seg = pcm[start:start + int(sec * 16000)]
            f0 = start // HOP
            out.append((f"{path.stem}#{k}", seg / 32768.0, track[f0:f0 + len(frames_of(seg))]))
    return out


# ----- a model ----------------------------------------------------------------------------------------------

class Model:
    def __init__(self, name):
        from .step8 import Step8
        self.name = name
        self.p = load_profiles()[name]
        self.step8 = Step8.from_profile(self.p)
        self.k = self.step8.k
        self.ear = self.step8.ear
        self.mem_arrays = dict(np.load(self.p["memory_runtime_path"]))
        self.act_arrays = dict(np.load(self.p["runtime_path"]))
        self.valve_arrays = dict(np.load(self.p["valve_runtime_path"]))
        self.cfg = MemoryConfig(low=self.p.get("low_cents", -10.0), high=self.p.get("high_cents", 1200.0))
        self.constants, self.twin = rig_arrays(self.p.get("twin_runtime_path") or self.p["runtime_path"])
        self.start_fill = self.p.get("start_fill") is not False


def listen_song(model: Model, x, cents):
    """Hear ``x`` as step8 does and record every boundary.  Arrays are per memory instant (one per network step)."""
    frames = frames_of(x)
    s8 = copy.deepcopy(model.step8)
    s8.reset()
    for i, f in enumerate(frames):
        s8.tick(f, button=1 if i == 0 else 0)
    mem = s8.memory
    n = mem.n
    k = model.k
    V = np.stack(mem._V)                                           # (n, D+1) the values written (with their 1)
    # the ear's code at the instants written: the frames step8 ran its networks on (every k-th call)
    codes, logits_v = [], []
    for f in frames:
        (lg, v), code = model.ear._run(f)
        codes.append(code); logits_v.append((lg, v))
    codes = np.stack(codes)
    enc = np.stack([mem._mlp("enc", c.astype(np.float32)) for c in codes[: k * n + k]])
    best, err = 0, np.inf
    for off in range(k):                                           # which frames were written
        idx = off + k * np.arange(n)
        if idx[-1] >= len(enc):
            continue
        e = np.abs(enc[idx] - V[:, :-1]).max()
        if e < err:
            best, err = off, e
    idx = np.minimum(best + k * np.arange(n), len(frames) - 1)
    ear_pitch = np.array([decode(lg, v, model.ear.low_cents)[0] for lg, v in (logits_v[i] for i in idx)])
    ear_voiced = np.array([decode(lg, v, model.ear.low_cents)[1] for lg, v in (logits_v[i] for i in idx)])
    K = position_code(np.arange(n), mem.freqs, mem.step_s)          # (n, 2F)
    R = K @ mem.W.T                                                # (n, D+1) the reads at the instants written
    g = mem._global()
    X = np.concatenate([R, np.repeat(g[None].astype(np.float32), n, 0)], 1)
    dec = mem._mlp_rows("dec", X)
    raw, voice, _ = mem.decode_raw_many(R)
    key = float(mem.shift_from_raw(raw, voice))
    held = hold_pitch(mem.a, raw, voice, model.start_fill) if "mem.hold.0.w" in mem.a else raw
    truth = np.asarray(cents[:len(frames)], np.float64)
    t = teacher(truth, model.cfg, WHISTLE)
    rule_c, rule_v = (np.full(len(frames), np.nan), np.zeros(len(frames), bool)) if t is None else t
    rule_key = teacher_shift(truth, model.cfg, WHISTLE)
    return {"n": n, "codes": codes[idx], "V": V, "R": R, "dec": dec, "raw": raw, "voice": voice, "key": key,
            "held": held, "ear_pitch": ear_pitch, "ear_voiced": ear_voiced, "truth": truth[idx] if len(truth) else truth,
            "rule_c": np.asarray(rule_c)[idx], "rule_v": np.asarray(rule_v)[idx], "rule_key": rule_key, "K": K,
            "memory": mem}


def play_score(model: Model, cents, voice, seed=900, rig_index=0):
    """The actuator and valve play ``cents`` / ``voice`` (per 10 ms) on a rig around the profile's twin, as
    sim_numpy.play does but with networks of k steps: (per network step) hidden states, pwm, valve; (per 10 ms)
    the emitted pitch."""
    k = model.k
    rig = rigs_around(model.constants, model.twin, rig_index + 1, seed=seed)[rig_index]
    runtime = WithValve(runtime_for(dict(model.act_arrays)), dict(model.valve_arrays))
    ct, vt = np.asarray(cents, np.float64)[::k], np.asarray(voice, bool)[::k]
    rig.reset(rig.rng.uniform(0, .8))
    if not getattr(runtime.act, "self_home", False):
        for _ in range(rig.imp.homing_steps):
            rig.step(-1.0, False)
    runtime.prepare(ct, vt, keep_song_memory=False)
    emitted, act_h, valve_h, pwms, valves = [], [], [], [], []
    for t in range(len(ct)):
        pwm, valve = runtime.command(t)
        act_h.append(np.array(runtime.act.fast, np.float32).copy()); valve_h.append(np.array(runtime.h, np.float32).copy())
        pwms.append(pwm); valves.append(bool(valve))
        for _ in range(k):
            c, s, h, v = rig.step(pwm, valve)
            emitted.append(c)
        runtime.observe(h if v else 0.0, v)
    return {"emitted": np.array(emitted), "act_h": np.stack(act_h), "valve_h": np.stack(valve_h),
            "pwm": np.array(pwms), "valve": np.array(valves)}


# ----- yardsticks -------------------------------------------------------------------------------------------

def settled(c, v):
    keep = np.zeros(len(c), bool); run = 0
    for i in range(len(c)):
        run = run + 1 if v[i] else 0
        keep[i] = run > 30 and abs(c[i] - c[max(0, i - 15)]) < 50
    return keep


def edges(b):
    b = np.asarray(b, bool).astype(int)
    d = np.diff(np.r_[0, b, 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def timing_error(cmd, ref, step_ms, window=25):
    """Mean |ms| from each onset (offset) of ``ref`` to the nearest of ``cmd`` within ``window`` steps, and the
    share found."""
    out = {}
    for name, (a, b) in (("onset", (edges(ref)[0], edges(cmd)[0])), ("offset", (edges(ref)[1], edges(cmd)[1]))):
        d = [np.min(np.abs(b - x)) for x in a if len(b) and np.min(np.abs(b - x)) <= window]
        out[f"{name}_ms"] = float(np.mean(d) * step_ms) if d else float("nan")
        out[f"{name}_found"] = float(len(d) / max(len(a), 1))
    return out


def yardsticks(model: Model, songs):
    """Each part's function on ``songs`` (a list from synthetic_songs / real_songs), and the recordings."""
    rows, recs = [], []
    for name, x, cents in songs:
        L = listen_song(model, x, cents)
        tv = np.isfinite(L["truth"])
        rv = np.asarray(L["rule_v"], bool)
        if rv.sum() < 10:
            continue
        r = {"song": name, "n": L["n"]}
        # ear: its own pitch where the truth sounds and the ear says so, voicing against the truth
        ok = tv & (L["ear_voiced"] >= .5)
        e = L["ear_pitch"][ok] - L["truth"][ok]
        r["ear_pitch_mae"] = float(np.median(np.abs(e))) if ok.any() else float("nan")
        r["ear_within50"] = float(np.mean(np.abs(e) <= 50)) if ok.any() else float("nan")
        r["ear_voicing_acc"] = float(np.mean((L["ear_voiced"] >= .5) == tv))
        # memory: the recalled raw pitch against the whistle (in its key: the median error taken off), voice
        e = L["raw"][rv] - (L["rule_c"][rv] - L["rule_key"])
        r["memory_raw_mae"] = float(np.mean(np.abs(e)))
        r["memory_in_key_mae"] = float(np.mean(np.abs(e - np.median(e))))
        r["memory_voice_acc"] = float(np.mean((L["voice"] >= .5) == rv))
        # key
        r["key_err"] = float(L["key"] - L["rule_key"])
        # hold: the pitch through the rests (after the first note) against the rule's note before
        first = int(np.flatnonzero(rv)[0])
        rest = ~rv; rest[:first] = False
        if rest.any():
            r["hold_mae"] = float(np.mean(np.abs(L["held"][rest] - (L["rule_c"][rest] - L["rule_key"]))))
        # actuator and valve: the rule's score played on a rig (pitch handed back)
        lead, tail = 60, 60
        rc = np.r_[np.full(lead, L["rule_c"][0]), np.repeat(L["rule_c"], model.k), np.full(tail, L["rule_c"][-1])]
        rvv = np.r_[np.zeros(lead, bool), np.repeat(rv, model.k), np.zeros(tail, bool)]
        P = play_score(model, rc, rvv)
        em = P["emitted"][:len(rc)]
        keep = settled(rc, rvv)[:len(em)]
        err = em[keep] - rc[:len(em)][keep]
        r["act_hit25"] = float(np.mean(np.abs(err) <= 25)) if keep.any() else float("nan")
        r["act_mae"] = float(np.mean(np.abs(err))) if keep.any() else float("nan")
        r.update({f"valve_{a}": b for a, b in timing_error(P["valve"], rvv[::model.k], 10 * model.k).items()})
        r["valve_open_in_notes"] = float(np.mean(P["valve"][rvv[::model.k][:len(P['valve'])]]))
        rows.append(r)
        recs.append({"listen": L, "play": P, "score": (rc[::model.k], rvv[::model.k])})
    keys = [k for k in rows[0] if k not in ("song", "n")] if rows else []
    summary = {k: float(np.nanmean([abs(r[k]) if k == "key_err" else r[k] for r in rows if k in r])) for k in keys}
    summary["key_err_signed"] = float(np.mean([r["key_err"] for r in rows])) if rows else float("nan")
    summary["songs"] = len(rows)
    return summary, rows, recs


# ----- representations --------------------------------------------------------------------------------------

def _center(X):
    X = np.asarray(X, np.float64)
    return X - X.mean(0, keepdims=True)


def cka(X, Y, max_rows=4000, seed=0):
    """Linear CKA between two (rows, features) recordings of the same inputs (1: the same up to rotation and scale)."""
    n = min(len(X), len(Y))
    idx = np.random.default_rng(seed).permutation(n)[:max_rows]
    X, Y = _center(X[idx]), _center(Y[idx])
    num = np.linalg.norm(Y.T @ X) ** 2
    den = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    return float(num / den) if den > 0 else float("nan")


def ridge_r2(X, Y, lam=1e-2, seed=0):
    """R^2 on a held-out half of predicting Y from X linearly (ridge, both standardised)."""
    n = min(len(X), len(Y))
    X, Y = np.asarray(X[:n], np.float64), np.asarray(Y[:n], np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    idx = np.random.default_rng(seed).permutation(n)
    a, b = idx[: n // 2], idx[n // 2:]
    mx, sx = X[a].mean(0), X[a].std(0) + 1e-8
    my = Y[a].mean(0)
    Xa, Xb = (X[a] - mx) / sx, (X[b] - mx) / sx
    W = np.linalg.solve(Xa.T @ Xa + lam * len(a) * np.eye(X.shape[1]), Xa.T @ (Y[a] - my))
    pred = Xb @ W + my
    ss = ((Y[b] - Y[b].mean(0)) ** 2).sum()
    return float(1 - ((Y[b] - pred) ** 2).sum() / ss) if ss > 0 else float("nan")


def signals(recs):
    """{signal: (rows, features)} over all songs, rows in a fixed order (the instants, the play steps)."""
    out = {k: [] for k in ("ear_code", "mem_v", "mem_read", "mem_dec", "held", "act_h", "valve_h")}
    tg = {k: [] for k in ("pitch", "voice", "position")}
    tp = {k: [] for k in ("pitch", "voice", "position")}
    for r in recs:
        L, P = r["listen"], r["play"]
        out["ear_code"].append(L["codes"]); out["mem_v"].append(L["V"][:, :-1]); out["mem_read"].append(L["R"])
        out["mem_dec"].append(L["dec"]); out["held"].append(L["held"][:, None])
        n = L["n"]
        rc = np.where(np.isfinite(L["rule_c"]), L["rule_c"] - L["rule_key"], np.nan)
        tg["pitch"].append(rc); tg["voice"].append(L["rule_v"].astype(float)); tg["position"].append(np.arange(n) / n)
        sc, sv = r["score"]
        T = len(P["act_h"])
        out["act_h"].append(P["act_h"]); out["valve_h"].append(P["valve_h"])
        tp["pitch"].append(np.asarray(sc[:T], float)); tp["voice"].append(np.asarray(sv[:T], float))
        tp["position"].append(np.arange(T) / T)
    S = {k: np.concatenate(v) for k, v in out.items()}
    targets = {"listen": {k: np.concatenate(v) for k, v in tg.items()}, "play": {k: np.concatenate(v) for k, v in tp.items()}}
    return S, targets


def probes(S, targets):
    """Linear probes (held-out R^2) from each signal to pitch, voice and position."""
    out = {}
    for name, X in S.items():
        tgt = targets["play"] if name in ("act_h", "valve_h") else targets["listen"]
        row = {}
        for t, y in tgt.items():
            ok = np.isfinite(y)
            if t == "pitch":
                ok &= tgt["voice"] > .5
            row[t] = ridge_r2(X[ok], y[ok]) if ok.sum() > 50 else float("nan")
        out[name] = row
    return out


def compare(SA, SB):
    """Per signal: CKA, and how well each one's signal predicts the other's (ridge R^2, both ways)."""
    out = {}
    for name in SA:
        X, Y = SA[name], SB[name]
        n = min(len(X), len(Y))
        out[name] = {"rows": n, "cka": cka(X[:n], Y[:n]), "r2_a_to_b": ridge_r2(X[:n], Y[:n]),
                     "r2_b_to_a": ridge_r2(Y[:n], X[:n])}
    return out


# ----- the holographic memory -------------------------------------------------------------------------------

def holo_selectivity(L, bins=((1, 1), (2, 5), (6, 20), (21, 100), (101, 10 ** 9))):
    """Reading at t: the written v_t against what the other instants add (cross-talk), overall and by |t - s|.
    The position codes are fixed, so g(t - s) = k_s . k_t is too; what the training can change is the values."""
    K, V = L["K"], L["V"][:, :-1].astype(np.float64)
    G = K.astype(np.float64) @ K.T.astype(np.float64)              # (n, n), 1 on the diagonal
    n = len(V)
    D = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
    own = np.linalg.norm(V, axis=1)
    total = G @ V
    cross = total - np.diag(G)[:, None] * V
    out = {"v_norm": float(own.mean()), "crosstalk_norm": float(np.linalg.norm(cross, axis=1).mean()),
           "signal_to_crosstalk": float(own.mean() / max(np.linalg.norm(cross, axis=1).mean(), 1e-12)),
           "cos_read_written": float(np.mean(np.sum(total * V, 1) / (np.linalg.norm(total, axis=1) * own + 1e-12)))}
    for lo, hi in bins:
        Gb = np.where((D >= lo) & (D <= hi), G, 0.0)
        out[f"crosstalk_d{lo}-{hi if hi < 10 ** 9 else 'inf'}"] = float(np.linalg.norm(Gb @ V, axis=1).mean())
    return out


def holo_values(L, sample=500, seed=0):
    V = L["V"][:, :-1].astype(np.float64)
    idx = np.random.default_rng(seed).permutation(len(V))[:sample]
    U = V[idx] / (np.linalg.norm(V[idx], axis=1, keepdims=True) + 1e-12)
    C = U @ U.T
    off = C[~np.eye(len(U), dtype=bool)]
    return {"v_norm_mean": float(np.linalg.norm(V, axis=1).mean()), "v_norm_std": float(np.linalg.norm(V, axis=1).std()),
            "v_mean_cos": float(off.mean()), "v_mean_abs_cos": float(np.abs(off).mean())}


def recall_error(L):
    rv = np.asarray(L["rule_v"], bool)
    if rv.sum() < 10:
        return float("nan"), float("nan")
    e = L["raw"][rv] - (L["rule_c"][rv] - L["rule_key"])
    return float(np.mean(np.abs(e - np.median(e)))), float(np.mean((L["voice"] >= .5) == rv))


def holo_capacity(model: Model, lengths=(2, 5, 10, 20, 30, 45, 60), per=2, seed=21):
    """Recall error (in the song's key) and voice accuracy by the song's length (how many instants written)."""
    out = {}
    for s in lengths:
        songs = synthetic_songs(per, (s, s), seed=seed + int(s))
        errs, accs = [], []
        for _, x, c in songs:
            L = listen_song(model, x, c)
            e, a = recall_error(L)
            errs.append(e); accs.append(a)
        out[str(s)] = {"in_key_mae": float(np.nanmean(errs)), "voice_acc": float(np.nanmean(accs))}
    return out


def holo_interference(model: Model, seed=31):
    """Two songs written in a row into one memory (step8 starts a new memory per song: a diagnostic only): the
    second song's recall error read at its own instants, against the same song alone."""
    songs = synthetic_songs(2, (6.0, 8.0), seed=seed)
    La = listen_song(model, *songs[0][1:])
    Lb = listen_song(model, *songs[1][1:])
    mem = MemoryRuntime(model.mem_arrays)
    for c in np.concatenate([La["codes"], Lb["codes"]]):
        mem.listen(c)
    na, nb = La["n"], Lb["n"]
    K = position_code(np.arange(na, na + nb), mem.freqs, mem.step_s)
    raw, voice, _ = mem.decode_raw_many(K @ mem.W.T)
    rv = np.asarray(Lb["rule_v"], bool)
    target = Lb["rule_c"][rv] - Lb["rule_key"]
    e2 = raw[rv] - target
    alone, _ = recall_error(Lb)
    return {"alone_in_key_mae": alone, "after_another_in_key_mae": float(np.mean(np.abs(e2 - np.median(e2)))),
            "after_another_voice_acc": float(np.mean((voice >= .5) == rv))}
