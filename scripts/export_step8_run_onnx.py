"""PC: the whole of step8 as ONE ONNX graph run tick by tick (every 20 ms for networks of 20 ms): every memory and
every decision is in the graph, the program around it only feeds the microphone's frame and the buttons, carries
the state outputs into the next tick's inputs and sends the command.

    python scripts/export_step8_run_onnx.py --step step8p8                 # -> models/step8p8/onnx/step8_run.onnx

State carried from tick to tick (inputs ``<name>``, outputs ``<name>_next``):

  mode, end_p                the conductor's mode and the end network's "finished"
  W, G, A, hi, lo, H, n      the score memory: the holographic matrix, the gate's mean code, its mass, the soft
                             extremes and histogram, the instants written
  tau, t, act_h, valve_h,    the play: ticks since it began, the actuator's step, the two networks' recurrent
  pwm, open, cents_prev      states, their last outputs, the score's pitch at the step before (for the record)
  RAW, VOI, key, mass_ref    the song as recalled while the fan spins up (pitch before the key, voice), its key
                             (the key network on RAW and VOI) and the written mass at its middle
  RecP, RecC, has_prev,      the practice record: the previous play's and this one's tables (error, heard or not,
  played                     the PWM per step), written and read by the graph

Work per mode, each in its own ``If`` (only what the mode needs runs):

  idle      the conductor and the ear
  listen    + the write into W (and G, A, extremes, histogram)
  play      fan spin-up (``warm`` ticks): 20 instants of W read per tick into RAW / VOI; then homing (full reverse,
            the first tick reads the key and the mass at the middle, and holds the rests at the note before unless the
            actuator takes them as recalled, nn.raw_rests); then the actuator and valve networks on one
            read of W at the look-ahead and the end network's instants, the record written into RecC and read from RecP

The same networks and the same arithmetic as the NumPy step8 (flute_rl/yamabiko/step8.py) with the practice record
as a table and a key network (``mem.keynet*``); tests/test_yamabiko_step8_onnx.py runs both and compares them call
by call.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from export_step8_view_onnx import G  # noqa: E402
from export_step_models_onnx import OPSET, ear_graph, gru_graph, layers_of, mlp_graph  # noqa: E402
from flute_rl.yamabiko.ear_nn import BIN_CENTS  # noqa: E402
from flute_rl.yamabiko.features import PREV_LOOK, WINDOW, looks, ticks  # noqa: E402
from flute_rl.yamabiko.profiles import load_profiles  # noqa: E402
from flute_rl.yamabiko.residual_numpy import CONSTANTS  # noqa: E402
from flute_rl.yamabiko.score_memory import HIST_HI, HIST_LO, KEY_LEVELS, RAW_HALF, RAW_MID, STEP_S  # noqa: E402
from flute_rl.yamabiko.step8 import (END_LOOK as END_LOOK_10MS, HOMING_STEPS, self_homing, LEAD_STEPS as LEAD_10MS,  # noqa: E402
                                     MAX_PLAY_STEPS, TAIL_STEPS as TAIL_10MS, WARM_STEPS)

F, I64, B = TensorProto.FLOAT, TensorProto.INT64, TensorProto.BOOL
CHUNK = 22                    # instants of W read per warm-up tick (the song, its tail and the end network's look)


def info(name, shape=None):
    return helper.make_tensor_value_info(name, F, shape or [f"{name}_r", f"{name}_c"])


class Graph(G):
    """G with the branch-building helpers: ``begin`` collects nodes into a branch, ``branch`` closes it."""

    def c(self, name, value, dtype=np.float32):        # a constant asked for again is the same initializer
        if not hasattr(self, "_consts"):
            self._consts = set()
        if name not in self._consts:
            self._consts.add(name)
            super().c(name, value, dtype)
        return name

    def begin(self):
        saved, self.nodes = self.nodes, []
        return saved

    def branch(self, saved, name, outs):
        nodes, self.nodes = self.nodes, saved
        return helper.make_graph(nodes, name, [], [info(o) for o in outs])

    def ident(self, x, name):
        return self.n("Identity", [x], name, f"switch/{name}")

    def where(self, cond, a, b, name):
        return self.n("Where", [cond, a, b], name, f"switch/{name}")


def build(profile, sound_only=False, top_cut=True, soft_voice=False, start_fill=True, soft_hearing=False, soft_valve=False):
    load = lambda p: {k: np.asarray(v) for k, v in np.load(p).items()}  # noqa: E731
    ear, mem = load(profile["ear_runtime_path"]), load(profile["memory_runtime_path"])
    act, valve, heads = load(profile["runtime_path"]), load(profile["valve_runtime_path"]), load(profile["heads_path"])
    tick = int(act["nn.tick"]) if "nn.tick" in act else 1
    hold = not int(act.get("nn.raw_rests", 0))          # the rests held at the note before (step8.Recalled._last_voiced)
    if "mem.keynet0.w" not in mem or "mem.keynet_grid" in mem:
        raise SystemExit("the graph needs a memory with the key network of quantiles (mem.keynet*, no grid)")
    step_s = float(mem["mem.step_s"]) if "mem.step_s" in mem else STEP_S
    WIN, END_LOOK, PREV = looks(WINDOW, tick), looks(END_LOOK_10MS, tick), looks(PREV_LOOK, tick)
    LEAD, TAIL = ticks(LEAD_10MS, tick), ticks(TAIL_10MS, tick)
    WARM, HOMING = ticks(WARM_STEPS, tick), -(-HOMING_STEPS // tick)
    if self_homing(act):                                # the actuator homes itself: the homing's time is lead
        LEAD, HOMING = LEAD + HOMING, 0
    PER_S, NMAX = 100 // tick, MAX_PLAY_STEPS // tick
    NB = WARM * CHUNK                                   # the recalled song's buffers
    assert NB >= NMAX + 5 * TAIL + max(END_LOOK) + 1, (NB, NMAX)
    consts = dict(zip(CONSTANTS, act["constants"].tolist()))
    center, scale = float(consts["feature_center"]), float(consts["feature_scale"])
    K = len(mem["mem.freqs"])
    V1 = layers_of(mem, "mem.enc")[-1][0].shape[0] + 1
    CTX = layers_of(mem, "mem.enc")[0][0].shape[1] - layers_of(mem, "mem.gen")[0][0].shape[1]   # a memory with context:
    # its encoder also reads the ear's codes of the instants before, carried as the state ``past``
    beta = float(mem["mem.beta"])
    bins = int(mem["mem.hist_bins"])
    GD = layers_of(mem, "mem.gen")[-1][0].shape[0] - 2          # the gen network: GD codes, p, gate
    low, high = float(mem["mem.low"]), float(mem["mem.high"])
    H_ACT, H_VALVE = act["nn.cell.w_hh"].shape[1], valve["valve.cell.w_hh"].shape[1]
    if "nn.record_freqs" in act:
        raise SystemExit("the graph keeps the practice record as a table (an actuator without nn.record_freqs)")
    max_above = 250.0 if top_cut else 1e9          # no top cut: every pitch the ear hears reaches the actuator
    g = Graph()
    c = g.c
    ax0, ax1 = c("ax0", [0], np.int64), c("ax1", [1], np.int64)
    one, zero = c("one", [[1.0]]), c("zero", [[0.0]])
    half = c("half", 0.5)

    def sl(x, a, b, axis, name):
        return g.n("Slice", [x, c(f"{name}/a", [a], np.int64), c(f"{name}/b", [b], np.int64), ax1 if axis else ax0], name, name)

    def flat(x, name):                                  # (1, 1) -> (1,) for an If's condition
        return g.n("Reshape", [x, c("flat1", [1], np.int64)], name, name)

    # ----- inputs
    frame = g.inp("frame", [1, 320])
    button, double = g.inp("button", [1, 1]), g.inp("double", [1, 1])
    if sound_only:          # nothing but the microphone and the buttons: no pitch handed in, no calibrated shift
        shift = c("shift0", [[0.0]])
        ext_c, ext_ok, use_ext = c("ext0", [[0.0]]), c("ext0", [[0.0]]), c("ext0", [[0.0]])
    else:
        shift = g.inp("shift", [1, 1])
        ext_c, ext_ok, use_ext = g.inp("heard_ext", [1, 1]), g.inp("heard_ext_ok", [1, 1]), g.inp("use_ext", [1, 1])
    S = {}
    for name, shape in [("mode", [1, 1]), ("end_p", [1, 1]), ("W", [V1, 2 * K]), ("G", [1, GD]), ("A", [1, 1]),
                        ("hi", [1, 1]), ("lo", [1, 1]), ("H", [1, bins]), ("n", [1, 1]), ("tau", [1, 1]), ("t", [1, 1]),
                        ("act_h", [1, H_ACT]), ("valve_h", [1, H_VALVE]), ("pwm", [1, 1]), ("open", [1, 1]),
                        ("cents_prev", [1, 1]), ("RAW", [1, NB]), ("VOI", [1, NB]), ("MAS", [1, NB]), ("key", [1, 1]), ("mass_ref", [1, 1]),
                        ("RecP", [3, NB]), ("RecC", [3, NB]), ("has_prev", [1, 1]), ("played", [1, 1])]:
        S[name] = g.inp(name, shape)
    if CTX:
        S["past"] = g.inp("past", [1, CTX])

    # ----- conductor: buttons, "finished", a song held, the mode before -> this tick's mode and the fan
    has_song = g.n("Cast", [g.n("GreaterOrEqual", [S["n"], c("ten", [[10.0]])], "has_song_b", "cond/has_song_b")], "has_song", "cond/has_song", to=F)
    onehot = g.n("OneHot", [g.n("Cast", [g.n("Reshape", [S["mode"], c("cond/s1", [1], np.int64)], "mode_flat", "cond/mode_flat")],
                                "mode_i", "cond/mode_int", to=I64), c("cond/three", [3], np.int64), c("cond/offon", [0, 1])],
                 "mode_onehot", "cond/one_hot", axis=-1)
    cx = g.n("Concat", [button, double, S["end_p"], has_song, onehot], "cond_in", "cond/inputs", axis=1)
    g.part(mlp_graph([("x", layers_of(heads, "s8.cond."), "y", None)], "cond", ""), "cond/", {"x": cx})
    logits = sl("cond/y", 0, 3, 1, "cond/mode_logits")
    new_mode = g.n("Cast", [g.n("ArgMax", [logits], "mode_arg", "cond/argmax", axis=1, keepdims=1)], "new_mode", "cond/new_mode", to=F)
    fan = g.n("Sigmoid", [sl("cond/y", 3, 4, 1, "cond/fan_logit")], "fan", "cond/fan")
    changed = g.n("Not", [g.n("Equal", [new_mode, S["mode"]], "same_mode", "switch/same_mode")], "changed", "switch/changed")
    is_listen = g.n("Equal", [new_mode, one], "is_listen", "switch/is_listen")
    is_play = g.n("Equal", [new_mode, c("two", [[2.0]])], "is_play", "switch/is_play")
    start_listen = g.n("And", [changed, is_listen], "start_listen", "switch/start_listen")
    start_play = g.n("And", [changed, is_play], "start_play", "switch/start_play")
    end_p0 = g.where(changed, zero, S["end_p"], "end_p0")

    # ----- ear: frame -> code, pitch heard (the best bin and its neighbours, as ear_nn.decode), voicing
    g.part(ear_graph(ear, "ear"), "ear/", {"samples": frame})
    code = "ear/fc0_relu"
    ebins = int(ear["ear.bins"])
    best = g.n("ArgMax", ["ear/pitch_logits"], "ear_best", "ear/best", axis=1, keepdims=1)                       # (1, 1)
    idx = g.n("Add", [best, c("ear/around", np.arange(-2, 3)[None], np.int64)], "ear_idx", "ear/around_best")  # (1, 5)
    inside = g.n("And", [g.n("GreaterOrEqual", [idx, c("ear/zero_i", [[0]], np.int64)], "ear_ge", "ear/ge0"),
                         g.n("Less", [idx, c("ear/nb", [[ebins]], np.int64)], "ear_lt", "ear/lt_bins")], "ear_in", "ear/inside")
    idx_c = g.n("Clip", [idx, c("ear/lo_i", 0, np.int64), c("ear/hi_i", ebins - 1, np.int64)], "ear_idx_c", "ear/clip")
    near = g.n("GatherElements", ["ear/pitch_logits", idx_c], "ear_near", "ear/near", axis=1)
    near = g.where(inside, near, c("ear/minus", [[-1e9]]), "ear_near_m")
    p5 = g.n("Softmax", [near], "ear_p5", "ear/softmax5", axis=1)
    centre5 = g.n("Add", [c("ear/low", float(ear["ear.low_cents"])),
                          g.n("Mul", [g.n("Cast", [idx], "ear_idx_f", "ear/idx_f", to=F), c("ear/bin", float(BIN_CENTS))], "ear_c5", "ear/bin_cents")],
                  "ear_centres5", "ear/centres5")
    heard = g.n("ReduceSum", [g.n("Mul", [p5, centre5], "ear_pc", "ear/p_times_c"), ax1], "heard_cents", "ear/decode", keepdims=1)
    voiced = g.n("Sigmoid", [g.n("Reshape", ["ear/voiced_logit", c("ear/s11", [1, 1], np.int64)], "voiced_l", "ear/voiced_2d")],
                 "heard_voiced", "ear/voiced")
    two_pi_f = c("two_pi_f_dt", (2 * math.pi * step_s * mem["mem.freqs"])[None])

    def codes(steps, name, w2pi, k):                    # (N, 1) instants -> (N, 2k) position codes
        ang = g.n("MatMul", [steps, w2pi], f"{name}_angle", f"{name}/angle")
        return g.n("Div", [g.n("Concat", [g.n("Cos", [ang], f"{name}_cos", f"{name}/cos"), g.n("Sin", [ang], f"{name}_sin", f"{name}/sin")],
                                f"{name}_cs", f"{name}/concat", axis=1), c(f"{name}/sqrtK", math.sqrt(k))], f"{name}_code", f"{name}/code")

    def summary(Gs, A, hi, lo, H, name):                # what the decoder reads besides W k (score_memory._global)
        a_f = g.n("Max", [A, c(f"{name}/eps", [[1e-3]])], f"{name}_A", f"{name}/A_floor")
        mass = g.n("Log", [a_f], f"{name}_logA", f"{name}/log_A")
        parts = [g.n("Div", [Gs, a_f], f"{name}_G", f"{name}/G_mean"),
                 g.n("Div", [g.n("Sub", [hi, mass], f"{name}_hm", f"{name}/hi_m"), c(f"{name}/beta", beta)], f"{name}_hi", f"{name}/hi"),
                 g.n("Neg", [g.n("Div", [g.n("Sub", [lo, mass], f"{name}_lm", f"{name}/lo_m"), c(f"{name}/beta2", beta)], f"{name}_lo0", f"{name}/lo0")],
                     f"{name}_lo", f"{name}/lo"),
                 g.n("Div", [H, a_f], f"{name}_H", f"{name}/H_mean")]
        return g.n("Concat", parts, f"{name}_sum", f"{name}/summary", axis=1)

    def decode(W, steps, summ, name, N):                # read W at ``steps`` (N, 1) and decode: (r (N, V+1), y (N, 2))
        k = codes(steps, f"{name}_k", two_pi_f, K)
        r = g.n("Transpose", [g.n("MatMul", [W, g.n("Transpose", [k], f"{name}_kT", f"{name}/kT", perm=[1, 0])], f"{name}_Wk", f"{name}/W_k")],
                f"{name}_r", f"{name}/r", perm=[1, 0])
        X = g.n("Concat", [r, g.n("Expand", [summ, c(f"{name}/shape", [N, 1], np.int64)], f"{name}_s", f"{name}/summary_rows")],
                f"{name}_x", f"{name}/dec_in", axis=1)
        g.part(mlp_graph([("x", layers_of(mem, "mem.dec"), "y", None)], "dec", ""), f"{name}/dec/", {"x": X})
        return r, f"{name}/dec/y"

    main = g.nodes

    # ================= listen: write the ear's code at instant n
    saved = g.begin()
    keep_m = g.n("Cast", [g.n("Not", [start_listen], "keep_b", "write/keep_b")], "keep", "write/keep", to=F)     # a new song: from zero
    Wk, Gk, Ak, Hk, nk = (g.n("Mul", [S[x], keep_m], f"{x}_kept0", f"write/{x}_kept") for x in ("W", "G", "A", "H", "n"))
    minus = c("write/minus", [[-1e30]])
    hik, lok = (g.where(start_listen, minus, S[x], f"{x}_kept0") for x in ("hi", "lo"))
    room = g.n("Cast", [g.n("Less", [nk, c("write/nmax", [[float(NMAX)]])], "room_b", "write/room_b")], "room", "write/room", to=F)
    k_now = codes(nk, "write_k", two_pi_f, K)
    enc_in = code
    if CTX:                                             # the code and those of the instants before (zeros at a song's start)
        enc_in = g.n("Concat", [code, g.n("Mul", [S["past"], keep_m], "past_kept0", "write/past_kept")], "enc_in", "write/with_context", axis=1)
        past_l = sl(enc_in, 0, CTX, 1, "write/past_plus")
    g.part(mlp_graph([("x", layers_of(mem, "mem.enc"), "v", None)], "enc", ""), "write/enc/", {"x": enc_in})
    v1 = g.n("Mul", [g.n("Concat", ["write/enc/v", one], "v_and_1", "write/append_1", axis=1), room], "v_room", "write/v_room")
    W_l = g.n("Add", [Wk, g.n("MatMul", [g.n("Transpose", [v1], "v_col", "write/v_column", perm=[1, 0]), k_now], "v_k", "write/outer")],
              "W_listen", "write/W_plus")
    g.part(mlp_graph([("x", layers_of(mem, "mem.gen"), "g", None)], "gen", ""), "write/gen/", {"x": code})
    gate = g.n("Mul", [g.n("Sigmoid", [g.n("Clip", [sl("write/gen/g", GD + 1, GD + 2, 1, "write/gate_l"), c("write/m50", -50.0), c("write/p50", 50.0)],
                                           "gate_c", "write/gate_clip")], "gate0", "write/gate"), room], "gate", "write/gate_room")
    p = sl("write/gen/g", GD, GD + 1, 1, "write/p")
    G_l = g.n("Add", [Gk, g.n("Mul", [gate, sl("write/gen/g", 0, GD, 1, "write/gcode")], "a_g", "write/a_g")], "G_listen", "write/G_plus")
    A_l = g.n("Add", [Ak, gate], "A_listen", "write/A_plus")
    # log a as the log-sigmoid of the clipped logit, floored at log 1e-12 as score_memory.listen: through Sigmoid
    # then Log, onnxruntime's sigmoid gives ~0 below about -18 and the extremes (hi, lo) took the floor instead
    # (step8e1's decoder read them: its key 6.5 cent off the NumPy step8's)
    neg = g.n("Neg", ["gate_c"], "gate_neg", "write/gate_neg")
    softplus = g.n("Add", [g.n("Relu", [neg], "gate_sp_r", "write/sp_relu"),
                           g.n("Log", [g.n("Add", [c("write/one_f", 1.0), g.n("Exp", [g.n("Neg", [g.n("Abs", [neg], "gate_sp_a", "write/sp_abs")],
                                                                                         "gate_sp_na", "write/sp_neg_abs")], "gate_sp_e", "write/sp_exp")],
                                               "gate_sp_1", "write/sp_one_plus")], "gate_sp_l", "write/sp_log")], "gate_sp", "write/softplus")
    log_room = g.n("Log", [g.n("Max", [room, c("write/tiny", [[1e-12]])], "room_f", "write/room_floor")], "log_room", "write/log_room")
    la = g.n("Max", [g.n("Sub", [log_room, softplus], "log_a0", "write/log_a0"), c("write/log_tiny", [[math.log(1e-12)]])], "log_a", "write/log_a")

    def logaddexp(a, b, name):
        m = g.n("Max", [a, b], f"{name}_m", f"write/{name}_max")
        return g.n("Add", [m, g.n("Log", [g.n("Add", [g.n("Exp", [g.n("Sub", [a, m], f"{name}_am", f"write/{name}_am")], f"{name}_ea", f"write/{name}_ea"),
                                                      g.n("Exp", [g.n("Sub", [b, m], f"{name}_bm", f"write/{name}_bm")], f"{name}_eb", f"write/{name}_eb")],
                                            f"{name}_s", f"write/{name}_sum")], f"{name}_l", f"write/{name}_log")], f"{name}_out", f"write/{name}")
    bp = g.n("Mul", [p, c("write/beta", beta)], "beta_p", "write/beta_p")
    hi_new = logaddexp(hik, g.n("Add", [bp, la], "hi_in", "write/hi_in"), "hi_lae")
    lo_new = logaddexp(lok, g.n("Add", [g.n("Neg", [bp], "neg_bp", "write/neg_bp"), la], "lo_in", "write/lo_in"), "lo_lae")
    room_b = g.n("Cast", [room], "room_bool", "write/room_bool", to=B)
    hi_l, lo_l = g.where(room_b, hi_new, hik, "hi_listen"), g.where(room_b, lo_new, lok, "lo_listen")
    width = (HIST_HI - HIST_LO) / (bins - 1)
    d = g.n("Div", [g.n("Sub", [g.n("Mul", [p, c("write/thousand", 1000.0)], "p1000", "write/p1000"),
                                c("write/centres", np.linspace(HIST_LO, HIST_HI, bins)[None])], "d0", "write/d0"), c("write/width", width)], "d", "write/d")
    hh = g.n("Mul", [g.n("Mul", [d, d], "d2", "write/d2"), c("write/m_half", -.5)], "hh", "write/hh")
    hh = g.n("Exp", [g.n("Sub", [hh, g.n("ReduceMax", [hh], "hh_max", "write/hh_max", axes=[1], keepdims=1)], "hh_c", "write/hh_c")], "hh_e", "write/hh_exp")
    H_l = g.n("Add", [Hk, g.n("Mul", [gate, g.n("Div", [hh, g.n("ReduceSum", [hh, ax1], "hh_sum", "write/hh_sum", keepdims=1)], "hh_n", "write/hh_norm")],
                              "a_h", "write/a_h")], "H_listen", "write/H_plus")
    n_l = g.n("Add", [nk, room], "n_listen", "write/n_plus")
    zeros_R = c("write/zeros_R", np.zeros((3, NB), np.float32))
    zero_l = g.ident(zero, "has_prev_listen"); zero_p = g.ident(zero, "played_listen")
    Rp_l, Rc_l = g.ident(zeros_R, "RecP_listen"), g.ident(zeros_R, "RecC_listen")
    listen_then = g.branch(saved, "listen", [W_l, G_l, A_l, hi_l, lo_l, H_l, n_l, Rp_l, Rc_l, zero_l, zero_p] + ([past_l] if CTX else []))
    saved = g.begin()
    keeps = [g.ident(S[x], f"{x}_unwritten") for x in ("W", "G", "A", "hi", "lo", "H", "n", "RecP", "RecC", "has_prev", "played") + (("past",) if CTX else ())]
    listen_else = g.branch(saved, "not_listen", keeps)
    mem_out = ["W_next", "G_next", "A_next", "hi_next", "lo_next", "H_next", "n_next", "RecP_m", "RecC_m", "has_prev_m", "played_m"] + (["past_next"] if CTX else [])
    g.nodes.append(helper.make_node("If", [flat(is_listen, "listen_flag")], mem_out, name="switch/listen",
                                    then_branch=listen_then, else_branch=listen_else))

    # ================= play
    saved_main = g.begin()
    # entering play: the clocks and the networks from zero; the same song again: this record becomes the previous
    sp = g.n("Cast", [start_play], "sp_f", "play/start_f", to=F)
    keep_p = g.n("Sub", [one, sp], "keep_p", "play/keep")
    tau0, t0 = g.n("Mul", [S["tau"], keep_p], "tau0", "play/tau0"), g.n("Mul", [S["t"], keep_p], "t0", "play/t0")
    act_h0, valve_h0 = g.n("Mul", [S["act_h"], keep_p], "act_h0", "play/act_h0"), g.n("Mul", [S["valve_h"], keep_p], "valve_h0", "play/valve_h0")
    pwm0, open0 = g.n("Mul", [S["pwm"], keep_p], "pwm0", "play/pwm0"), g.n("Mul", [S["open"], keep_p], "open0", "play/open0")
    again = g.n("And", [start_play, g.n("Greater", ["played_m", half], "was_played", "play/was_played")], "again", "play/again")
    Rp0 = g.where(again, "RecC_m", g.where(start_play, "write/zeros_R", "RecP_m", "Rp_new"), "Rp0")
    Rc0 = g.where(start_play, "write/zeros_R", "RecC_m", "Rc0")
    has0 = g.where(start_play, g.n("Cast", [again], "again_f", "play/again_f", to=F), "has_prev_m", "has_prev0")
    played0 = g.where(start_play, one, "played_m", "played0")
    summ = summary("G_next", "A_next", "hi_next", "lo_next", "H_next", "play_sum")
    tau1 = g.n("Add", [tau0, one], "tau1", "play/tau_plus")

    # --- warm-up: CHUNK instants of the song read into RAW / VOI
    saved = g.begin()
    j = g.n("Add", [g.n("Mul", [tau0, c("warm/chunk", float(CHUNK))], "j0", "warm/j0"), c("warm/range", np.arange(CHUNK, dtype=np.float32)[:, None])],
            "warm_j", "warm/instants")                                                                     # (CHUNK, 1)
    rw, yw = decode("W_next", j, summ, "warm", CHUNK)
    raw_w = g.n("Add", [c("warm/raw_mid", RAW_MID), g.n("Mul", [sl(yw, 0, 1, 1, "warm/y0"), c("warm/raw_half", RAW_HALF)], "warm_rs", "warm/raw_scale")],
                "warm_raw", "warm/raw")
    voi_w = g.n("Sigmoid", [g.n("Clip", [sl(yw, 1, 2, 1, "warm/y1"), c("warm/m50", -50.0), c("warm/p50", 50.0)], "warm_vc", "warm/v_clip")], "warm_voi", "warm/voice")
    jj = g.n("Reshape", [g.n("Cast", [j], "warm_ji", "warm/j_int", to=I64), c("warm/row", [1, CHUNK], np.int64)], "warm_jrow", "warm/j_row")
    RAW_w = g.n("ScatterElements", [S["RAW"], jj, g.n("Reshape", [raw_w, "warm/row"], "warm_rrow", "warm/raw_row")], "RAW_warm", "warm/RAW", axis=1)
    VOI_w = g.n("ScatterElements", [S["VOI"], jj, g.n("Reshape", [voi_w, "warm/row"], "warm_vrow", "warm/voi_row")], "VOI_warm", "warm/VOI", axis=1)
    MAS_w = g.n("ScatterElements", [S["MAS"], jj, g.n("Reshape", [sl(rw, V1 - 1, V1, 1, "warm/mass"), "warm/row"], "warm_mrow", "warm/mas_row")],
                "MAS_warm", "warm/MAS", axis=1)
    warm_outs = [g.ident(zero, "w_pwm"), g.ident(zero, "w_open_out"), g.ident(end_p0, "w_end"), g.ident(t0, "w_t"), g.ident(act_h0, "w_ah"),
                 g.ident(valve_h0, "w_vh"), g.ident(pwm0, "w_pwm_s"), g.ident(open0, "w_open_s"), g.ident(S["cents_prev"], "w_cp"),
                 g.ident(RAW_w, "w_RAW"), g.ident(VOI_w, "w_VOI"), g.ident(MAS_w, "w_MAS"), g.ident(S["key"], "w_key"), g.ident(S["mass_ref"], "w_mref"),
                 g.ident(Rc0, "w_Rc"), g.ident(zero, "w_tc"), g.ident(zero, "w_tv")]
    warm_then = g.branch(saved, "warm", warm_outs)

    # --- after the warm-up: homing (the first tick reads the key and the mass at the middle), then the play
    saved = g.begin()
    first_home = flat(g.n("Equal", [tau0, c("home/warm", [[float(WARM)]])], "first_home2", "home/first2"), "first_home")
    # the key: the key network on the voice-weighted quantiles of the recalled pitch (score_memory.key_features)
    from flute_rl.yamabiko.score_memory import KEY_MED_SCALE
    key_full = "mem.keynet_full" in mem
    saved_k = g.begin()
    nmask = g.n("Less", [c("key/pos", np.arange(NB, dtype=np.float32)[None]), "n_next"], "key_in", "key/inside")              # (1, NB)
    raw_m = g.where(nmask, S["RAW"], c("key/big", [[1e9]]), "key_raw_m")
    xmax = g.n("ReduceMax", [g.where(nmask, S["RAW"], c("key/small", [[-1e9]]), "key_raw_s")], "key_xmax", "key/xmax", axes=[1], keepdims=1)
    raw_m = g.where(nmask, S["RAW"], xmax, "key_raw_pad")                                        # past n: the highest (np.interp clamps)
    w4 = g.n("Mul", [g.n("Mul", [S["VOI"], S["VOI"]], "v2", "key/v2"), g.n("Mul", [S["VOI"], S["VOI"]], "v2b", "key/v2b")], "v4", "key/v4")
    w4 = g.where(nmask, w4, c("key/z", [[0.0]]), "key_w")
    order = g.n("TopK", [g.n("Neg", [raw_m], "key_negx", "key/neg_x"), c("key/nb", [NB], np.int64)], ["key_negs", "key_order"], "key/sort", axis=1)
    xs = g.n("GatherElements", [raw_m, "key_order"], "key_xs", "key/x_sorted", axis=1)
    ws = g.n("GatherElements", [w4, "key_order"], "key_ws", "key/w_sorted", axis=1)
    cw = g.n("CumSum", [ws, c("key/ax1s", 1, np.int64)], "key_cw", "key/cumsum")
    total = g.n("ReduceMax", [cw], "key_total", "key/total", axes=[1], keepdims=1)
    at = g.n("Div", [g.n("Sub", [cw, g.n("Mul", [ws, half], "key_hw", "key/half_w")], "key_at0", "key/at0"),
                     g.n("Max", [total, c("key/eps", [[1e-12]])], "key_tot", "key/total_floor")], "key_at", "key/at")      # (1, NB)
    levels = list(KEY_LEVELS) + [.5]
    L = len(levels)
    lv = c("key/levels", np.asarray(levels, np.float32)[:, None])                                   # (L, 1)
    ge = g.n("Cast", [g.n("GreaterOrEqual", [at, lv], "key_ge", "key/ge")], "key_gef", "key/ge_f", to=F)                       # (L, NB)
    any_ge = g.n("ReduceMax", [ge], "key_any", "key/any", axes=[1], keepdims=1)
    first = g.n("ArgMax", [ge], "key_first", "key/first", axis=1, keepdims=1)                                     # (L, 1)
    first = g.where(g.n("Greater", [any_ge, half], "key_anyb", "key/any_b"), first, c("key/last", [[NB - 1]], np.int64), "key_first2")
    previ = g.n("Max", [g.n("Sub", [first, c("key/one_i", [[1]], np.int64)], "key_p0", "key/prev0"), c("key/zero_i", [[0]], np.int64)], "key_prev", "key/prev")
    Ex = g.n("Expand", [xs, c("key/shapeL", [L, NB], np.int64)], "key_xsL", "key/xs_L")
    Ea = g.n("Expand", [at, "key/shapeL"], "key_atL", "key/at_L")
    x1, x0 = g.n("GatherElements", [Ex, first], "key_x1", "key/x1", axis=1), g.n("GatherElements", [Ex, previ], "key_x0", "key/x0", axis=1)
    a1, a0 = g.n("GatherElements", [Ea, first], "key_a1", "key/a1", axis=1), g.n("GatherElements", [Ea, previ], "key_a0", "key/a0", axis=1)
    frac = g.n("Div", [g.n("Sub", [lv, a0], "key_la", "key/l_minus_a0"), g.n("Max", [g.n("Sub", [a1, a0], "key_da", "key/da"), c("key/eps2", [[1e-12]])],
                                                                                "key_daf", "key/da_floor")], "key_frac0", "key/frac0")
    frac = g.n("Clip", [frac, c("key/f0", 0.0), c("key/f1", 1.0)], "key_frac", "key/frac")
    frac = g.where(g.n("Equal", [first, previ], "key_same", "key/same"), c("key/zf", [[0.0]]), frac, "key_frac2")      # below the first: x[0]
    frac = g.where(g.n("Greater", [any_ge, half], "key_anyb2", "key/any_b2"), frac, c("key/onef", [[1.0]]), "key_frac3")  # above the last: x[last]
    q = g.n("Add", [x0, g.n("Mul", [frac, g.n("Sub", [x1, x0], "key_dx", "key/dx")], "key_fdx", "key/f_dx")], "key_q", "key/q")  # (L, 1)
    qrow = g.n("Reshape", [q, c("key/rowL", [1, L], np.int64)], "key_qrow", "key/q_row")
    med = sl(qrow, L - 1, L, 1, "key/median")
    feats = g.n("Concat", [g.n("Div", [g.n("Sub", [sl(qrow, 0, L - 1, 1, "key/qs"), med], "key_qm", "key/q_minus_med"), c("key/hundred", 100.0)],
                                   "key_qn", "key/q_norm"),
                           g.n("Div", [g.n("Log", [g.n("Max", [total, c("key/eps3", [[1e-12]])], "key_tf", "key/total_f")], "key_lt", "key/log_total"),
                                       c("key/five", 5.0)], "key_mass", "key/mass")]
                          + ([g.n("Div", [g.n("Sub", [med, c("key/mid_f", (low + high) / 2)], "key_mm", "key/med_minus_mid"),
                                          c("key/med_scale", KEY_MED_SCALE)], "key_medn", "key/med_norm")] if key_full else []),
                          "key_x", "key/features", axis=1)
    g.part(mlp_graph([("x", layers_of(mem, "mem.keynet"), "y", None)], "keynet", ""), "key/net/", {"x": feats})
    key_net100 = g.n("Mul", ["key/net/y", c("key/scale100", 100.0)], "key_net100", "key/net_100")
    if key_full:            # the whole key from the network (mem.keynet_full), no rule's guess added
        key_new = g.ident(key_net100, "key_new")
    else:
        key_new = g.n("Add", [g.n("Sub", [c("key/mid", (low + high) / 2), med], "key_guess", "key/guess"), key_net100],
                      "key_new", "key/key")
    mid = g.n("Cast", [g.n("Floor", [g.n("Div", ["n_next", c("key/two", 2.0)], "key_n2", "key/n_half")], "key_mid", "key/mid_instant")],
              "key_mid_i", "key/mid_int", to=I64)
    mref = g.n("Max", [g.n("GatherElements", [S["MAS"], mid], "key_mass_mid", "key/mass_mid", axis=1), c("key/m_eps", [[1e-6]])],
               "mass_ref_new", "key/mass_ref")
    raw_f = S["RAW"]
    hold_head = hold and "mem.hold.0.w" in mem
    if hold_head:
        # the memory's hold head (score_memory.hold_pitch): h = g r + (1 - g) h, s = g + (1 - g) s, held = h / s, the
        # gate from the voice probability.  The whole song at once: inside each stretch of CHUNK instants by its
        # decay matrix, then the stretches' ends carried by theirs
        C = NB // CHUNK
        tri = lambda m: np.tril(np.ones((m, m), np.float32))  # noqa: E731
        pv = g.n("Clip", [S["VOI"], c("hold/p_lo", 1e-4), c("hold/p_hi", 1 - 1e-4)], "hold_p", "hold/p")
        lg = g.n("Div", [g.n("Log", [g.n("Div", [pv, g.n("Sub", [c("hold/one", 1.0), pv], "hold_1mp", "hold/one_minus_p")],
                                         "hold_odds", "hold/odds")], "hold_logit", "hold/logit"), c("hold/four", 4.0)], "hold_lg4", "hold/logit_4")
        xg = g.n("Concat", [g.n("Transpose", [lg], "hold_lgT", "hold/logit_T", perm=[1, 0]),
                            g.n("Transpose", [pv], "hold_pT", "hold/p_T", perm=[1, 0])], "hold_x", "hold/x", axis=1)       # (NB, 2)
        z0 = g.n("Tanh", [g.n("Add", [g.n("MatMul", [xg, c("hold/w0T", mem["mem.hold.0.w"].T)], "hold_m0", "hold/m0"), c("hold/b0", mem["mem.hold.0.b"])],
                                  "hold_a0", "hold/a0")], "hold_z0", "hold/z0")
        z1 = g.n("Add", [g.n("MatMul", [z0, c("hold/w2T", mem["mem.hold.2.w"].T)], "hold_m2", "hold/m2"), c("hold/b2", mem["mem.hold.2.b"])], "hold_z1", "hold/z1")
        gate = g.n("Clip", [g.n("Sigmoid", [g.n("Reshape", [z1, c("hold/row", [1, NB], np.int64)], "hold_z1r", "hold/z1_row")], "hold_g0", "hold/g0"),
                            c("hold/g_lo", 1e-4), c("hold/g_hi", 1 - 1e-4)], "hold_g1", "hold/g1")
        gate = g.where(nmask, gate, c("hold/gz", [[0.0]]), "hold_g")                                    # past n: nothing
        la = g.n("Reshape", [g.n("Log", [g.n("Sub", [c("hold/one2", 1.0), gate], "hold_a", "hold/a")], "hold_la0", "hold/log_a"),
                             c("hold/CL", [C, CHUNK], np.int64)], "hold_la", "hold/log_a_CL")
        L = g.n("CumSum", [la, "key/ax1s"], "hold_L", "hold/L")                                            # (C, CHUNK)
        dif = g.n("Sub", [g.n("Unsqueeze", [L, c("hold/ax2", [2], np.int64)], "hold_Lt", "hold/L_t"),
                          g.n("Unsqueeze", [L, c("hold/ax1", [1], np.int64)], "hold_Lj", "hold/L_j")], "hold_dif", "hold/dif")   # (C, t, j)
        M = g.n("Mul", [g.n("Exp", [g.n("Min", [dif, c("hold/z3", 0.0)], "hold_dmin", "hold/dif_min")], "hold_e", "hold/exp"),
                        c("hold/tri", tri(CHUNK)[None])], "hold_M", "hold/M")
        gr = g.n("Reshape", [g.n("Mul", [gate, S["RAW"]], "hold_gr0", "hold/g_r"), c("hold/CL1", [C, CHUNK, 1], np.int64)], "hold_gr", "hold/g_r_CL")
        g1 = g.n("Reshape", [gate, "hold/CL1"], "hold_g_CL", "hold/g_CL")
        hl = g.n("Reshape", [g.n("MatMul", [M, gr], "hold_hl0", "hold/h_local0"), "hold/CL"], "hold_hl", "hold/h_local")      # (C, CHUNK)
        sl_ = g.n("Reshape", [g.n("MatMul", [M, g1], "hold_sl0", "hold/s_local0"), "hold/CL"], "hold_sl", "hold/s_local")
        P = g.n("Exp", [L], "hold_P", "hold/P")                                                            # decay since the stretch began
        last = lambda x, name: sl(x, CHUNK - 1, CHUNK, 1, name)  # noqa: E731
        Ld = g.n("CumSum", [g.n("Reshape", [last(L, "hold/L_end"), c("hold/C1", [1, C], np.int64)], "hold_Le", "hold/L_end_row"), "key/ax1s"],
                 "hold_Ld", "hold/Ld")                                                                     # (1, C)
        Ld_c = g.n("Transpose", [Ld], "hold_LdT", "hold/Ld_T", perm=[1, 0])                                # (C, 1)
        Mc = g.n("Mul", [g.n("Exp", [g.n("Min", [g.n("Sub", [Ld_c, Ld], "hold_dc", "hold/dif_c"), c("hold/z4", 0.0)], "hold_dcm", "hold/dif_c_min")],
                               "hold_ec", "hold/exp_c"), c("hold/tri_c", tri(C))], "hold_Mc", "hold/M_c")        # (C, C)
        shift1 = c("hold/shift", np.eye(C, k=-1, dtype=np.float32))                                        # the carry into stretch c: c - 1's
        carry = lambda x, name: g.n("MatMul", [shift1, g.n("MatMul", [Mc, last(x, f"{name}_end")], f"{name}_c0", f"{name}/carry0")],  # noqa: E731
                                    f"{name}_cin", f"{name}/carry_in")                                     # (C, 1)
        h = g.n("Add", [hl, g.n("Mul", [P, carry(hl, "hold/h")], "hold_hc", "hold/h_carried")], "hold_h", "hold/h")
        s_ = g.n("Add", [sl_, g.n("Mul", [P, carry(sl_, "hold/s")], "hold_sc", "hold/s_carried")], "hold_s", "hold/s")
        h = g.n("Reshape", [h, "hold/row"], "hold_h_row", "hold/h_row")
        s_ = g.n("Reshape", [s_, "hold/row"], "hold_s_row", "hold/s_row")
        held = g.n("Div", [h, g.n("Max", [s_, c("hold/s_eps", 1e-6)], "hold_smax", "hold/s_floor")], "hold_held", "hold/held")
        if not start_fill:      # before the first note the cell's own pitch, no rule filling it with the first note's
            raw_f = held
    if hold_head and start_fill:
        first_s = g.n("ArgMax", [g.n("Cast", [g.n("GreaterOrEqual", [s_, half], "hold_seen", "hold/seen")], "hold_seen_f", "hold/seen_f", to=F)],
                      "hold_first", "hold/first", axis=1, keepdims=1)                                       # (1, 1)
        front = g.n("GatherElements", [held, first_s], "hold_front", "hold/front", axis=1)
        raw_f = g.where(g.n("Less", [c("hold/pos_i", np.arange(NB)[None], np.int64), first_s], "hold_before", "hold/before"), front, held, "hold_raw")
    elif hold and not hold_head:
        # every instant's pitch: its own in a note, the last note's in a rest, the first note's before it.  The
        # voiced instants' places in order (scattered at their count), read back at each instant's count
        vb = g.n("And", [nmask, g.n("GreaterOrEqual", [S["VOI"], half], "hold_v", "hold/voiced")], "hold_vb", "hold/voiced_in")
        vf = g.n("Cast", [vb], "hold_vf", "hold/voiced_f", to=F)
        cnt = g.n("CumSum", [vf, "key/ax1s"], "hold_cnt", "hold/count")                                   # (1, NB)
        pos = c("hold/pos_i", np.arange(NB)[None], np.int64)
        slot = g.where(vb, g.n("Sub", [g.n("Cast", [cnt], "hold_cnt_i", "hold/count_int", to=I64), c("hold/one_i", [[1]], np.int64)],
                                   "hold_slot_v", "hold/slot_voiced"),
                       g.n("Add", [pos, c("hold/nb_i", [[NB]], np.int64)], "hold_slot_u", "hold/slot_unvoiced"), "hold_slot")
        places = g.n("ScatterElements", [c("hold/zeros_i", np.zeros((1, 2 * NB)), np.int64), slot, pos], "hold_places", "hold/places", axis=1)
        kk = g.n("Max", [g.n("Sub", [g.n("Cast", [cnt], "hold_cnt_i2", "hold/count_int2", to=I64), c("hold/one_i2", [[1]], np.int64)], "hold_k0", "hold/k0"),
                        c("hold/zero_i", [[0]], np.int64)], "hold_k", "hold/k")
        src = g.n("GatherElements", [places, kk], "hold_src", "hold/source", axis=1)
        raw_f = g.n("GatherElements", [S["RAW"], src], "hold_raw", "hold/raw", axis=1)
    key_then = g.branch(saved_k, "read_key", [g.ident(key_new, "key_out"), g.ident(mref, "mref_out"), g.ident(raw_f, "raw_out")])
    saved_k = g.begin()
    key_else = g.branch(saved_k, "keep_key", [g.ident(S["key"], "key_kept"), g.ident(S["mass_ref"], "mref_kept"), g.ident(S["RAW"], "raw_kept")])
    g.nodes.append(helper.make_node("If", [first_home], ["key_h", "mref_h", "RAW_h"], name="switch/key", then_branch=key_then, else_branch=key_else))
    acting_flag = flat(g.n("GreaterOrEqual", [tau0, c("act/home_end", [[float(WARM + HOMING)]])], "acting2", "act/acting2"), "acting")

    # --- the play itself
    saved_a = g.begin()
    length = g.n("Add", ["n_next", c("act/lt", [[float(LEAD + TAIL)]])], "act_len", "act/length")
    limit = g.n("GreaterOrEqual", [t0, g.n("Add", [length, c("act/ltail", [[float(4 * TAIL)]])], "act_lim0", "act/limit0")], "act_limit", "act/limit")
    # what was heard (the ear, or the simulator's pitch): valid after the first step, not far above the score's top
    h_c = g.where(g.n("Greater", [use_ext, half], "use_ext_b", "act/use_ext"), ext_c, heard, "act_hc")
    h_okf = g.where("use_ext_b", ext_ok, g.n("Cast", [g.n("GreaterOrEqual", [voiced, half], "v_ge", "act/v_ge")], "v_gef", "act/v_ge_f", to=F), "act_hok0")
    h_ok = g.n("And", [g.n("And", [g.n("Greater", [h_okf, half], "act_hok1", "act/hok1"), g.n("Greater", [t0, c("act/zero_t", [[0.0]])], "act_t_pos", "act/t_pos")],
                             "act_hok2", "act/hok2"),
                       g.n("LessOrEqual", [h_c, g.n("Add", [shift, c("act/top", [[high + max_above]])], "act_top", "act/top_plus_shift")], "act_le", "act/le")],
                 "act_hok", "act/heard_ok")
    if soft_hearing:        # step8r4: the ear's voicing probability itself (no cut at .5), still none at the first step
        h_pf = g.where("use_ext_b", ext_ok, voiced, "act_hp")
        valid = g.n("Mul", [h_pf, g.n("Cast", [g.n("And", ["act_t_pos", "act_le"], "act_gate_b", "act/gate_b")], "act_gate", "act/gate", to=F)],
                    "act_valid", "act/valid_p")
    else:
        valid = g.n("Cast", [h_ok], "act_valid", "act/valid", to=F)
    heard_v = g.n("Mul", [h_c, valid], "act_heard_v", "act/heard_v")
    heard_n = g.n("Mul", [g.n("Div", [g.n("Sub", [h_c, c("act/center", center)], "act_hd0", "act/h0"), c("act/scale", scale)], "act_hd1", "act/h1"), valid],
                  "act_heard_n", "act/heard_n")
    # the record of the step before into Rc (step8: observe() after the command): err, valid, pwm at instant t - 1
    err = g.n("Mul", [g.n("Div", [g.n("Sub", [h_c, S["cents_prev"]], "act_e0", "act/e0"), c("act/scale2", scale)], "act_e1", "act/e1"), valid], "act_err", "act/err")
    rec = g.n("Concat", [err, valid, pwm0], "act_rec", "act/rec", axis=1)                      # (1, 3)
    rec = g.n("Mul", [rec, g.n("Cast", [g.n("And", ["act_t_pos", g.n("LessOrEqual", [t0, length], "act_in_song", "act/in_song")], "act_wr", "act/write_b")],
                               "act_wrf", "act/write_f", to=F)], "act_rec_m", "act/rec_masked")
    w_on = g.n("Cast", [g.n("And", ["act_t_pos", "act_in_song"], "act_wr2", "act/write_b2")], "act_wr_i", "act/write_i", to=I64)
    at_i = g.n("Mul", [g.n("Cast", [g.n("Sub", [t0, one], "act_tm1", "act/t_minus_1")], "act_tm1_i", "act/t_minus_1_int", to=I64), w_on],
               "act_at", "act/at")                                                              # nowhere written: index 0, kept
    at3 = g.n("Expand", [at_i, c("act/three1", [3, 1], np.int64)], "act_at3", "act/at3")
    old = g.n("GatherElements", [Rc0, at3], "act_old", "act/old", axis=1)
    put = g.where(g.n("Cast", [w_on], "act_won_b", "act/won_b", to=B), g.n("Transpose", [rec], "act_recT", "act/rec_T", perm=[1, 0]), old, "act_put")
    Rc_a = g.n("ScatterElements", [Rc0, at3, put], "Rc_act", "act/Rc_write", axis=1)
    # one read of W: the score at t + WIN (the actuator's look-ahead) and around the play head (the end network)
    u0 = g.n("Sub", [t0, c("act/lead", [[float(LEAD)]])], "act_u0", "act/u0")
    ids = g.n("Min", [g.n("Add", [t0, c("act/win", np.asarray(WIN, np.float32)[:, None])], "act_ids0", "act/ids0"),
                      g.n("Sub", [length, one], "act_lm1", "act/len_minus_1")], "act_ids", "act/ids")
    u_s = g.n("Sub", [ids, c("act/lead2", [[float(LEAD)]])], "act_us", "act/u_score")
    i_s = g.n("Max", [g.n("Min", [u_s, g.n("Sub", ["n_next", one], "act_nm1", "act/n_minus_1")], "act_is0", "act/is0"), c("act/z0", [[0.0]])], "act_is", "act/i_score")
    i_e = g.n("Max", [g.n("Add", [u0, c("act/look", np.asarray(END_LOOK, np.float32)[:, None])], "act_ie0", "act/ie0"), c("act/z1", [[0.0]])], "act_ie", "act/i_end")
    nw, ne = len(WIN), len(END_LOOK)
    # the score and the end network's look from the song recalled during the fan's spin-up (RAW, VOI, MAS)
    gi = lambda x, name: g.n("Reshape", [g.n("Cast", [x], f"{name}_i", f"{name}/int", to=I64), c(f"{name}/row", [1, -1], np.int64)],
                             f"{name}_row", f"{name}/row")                                            # (N, 1) -> (1, N) int
    is_i = gi(i_s, "act_is")
    ie_i = gi(g.n("Min", [i_e, c("act/nb1", [[float(NB - 1)]])], "act_ie_c", "act/ie_clip"), "act_ie")
    raw = g.n("Reshape", [g.n("GatherElements", ["RAW_h", is_i], "act_raw_r", "act/raw_row", axis=1), c("act/colw", [nw, 1], np.int64)], "act_raw", "act/raw")
    cents = g.n("Clip", [g.n("Add", [raw, "key_h"], "act_keyed", "act/keyed"), c("act/low", low), c("act/high", high)], "act_cents", "act/cents")
    vprob = g.n("Reshape", [g.n("GatherElements", [S["VOI"], is_i], "act_vp_r", "act/vp_row", axis=1), "act/colw"], "act_vp", "act/voice_p")
    in_song = g.n("And", [g.n("GreaterOrEqual", [u_s, c("act/z2", [[0.0]])], "act_us0", "act/u_ge0"), g.n("Less", [u_s, "n_next"], "act_usn", "act/u_lt_n")],
                  "act_us_in", "act/u_in")
    sv = g.n("Cast", [g.n("And", [in_song, g.n("GreaterOrEqual", [vprob, half], "act_vge", "act/v_ge_half")], "act_svb", "act/sv_b")], "act_sv", "act/sv", to=F)
    cs = g.n("Add", [cents, shift], "act_cs", "act/cents_shift")
    sc = g.n("Div", [g.n("Sub", [cs, c("act/center2", center)], "act_sc0", "act/sc0"), c("act/scale3", scale)], "act_sc", "act/sc")
    sc_row = g.n("Reshape", [sc, c("act/row", [1, nw], np.int64)], "act_sc_row", "act/sc_row")
    sv_row = g.n("Reshape", [sv, "act/row"], "act_sv_row", "act/sv_row")
    if soft_voice:          # the actuator reads the voice probability (inside the song), the valve voice >= .5
        sp = g.n("Mul", [vprob, g.n("Cast", [in_song], "act_in_f", "act/in_song_f", to=F)], "act_sp", "act/sp")
        sa_row = g.n("Reshape", [sp, "act/row"], "act_sp_row", "act/sp_row")
    else:
        sa_row = sv_row
    s0, v0 = sl(sc_row, 0, 1, 1, "act/s_now"), sl(sa_row, 0, 1, 1, "act/v_now")
    gap = g.n("Mul", [g.n("Sub", [s0, heard_n], "act_gap0", "act/gap0"), valid], "act_gap", "act/gap")
    # the previous play's record at t + PREV (clipped to the score's end), read from Rp
    ip = g.n("Min", [g.n("Add", [t0, c("act/prev", np.asarray(PREV, np.float32)[:, None])], "act_ip0", "act/ip0"), "act_lm1"], "act_ip", "act/i_prev")
    ip3 = g.n("Expand", [g.n("Reshape", [g.n("Cast", [ip], "act_ip_i", "act/ip_int", to=I64), c("act/prow1", [1, -1], np.int64)], "act_ip_r", "act/ip_row"),
                         c("act/three_p", [3, len(PREV)], np.int64)], "act_ip3", "act/ip3")
    back = g.n("GatherElements", [Rp0, ip3], "act_back", "act/back", axis=1)                   # (3, P): err, valid, pwm
    prev_x = g.n("Concat", [g.n("Reshape", [back, c("act/prow", [1, 3 * len(PREV)], np.int64)], "act_back_row", "act/back_row"), has0],
                 "act_prev", "act/prev_x", axis=1)
    xa = g.n("Concat", [sc_row, sa_row, heard_n, valid, gap, pwm0, v0, prev_x], "act_feat", "act/features", axis=1)
    g.part(gru_graph(act, "nn", [("nn.head.0", "silu"), ("nn.head.2", None)], "Tanh", "pwm", "act", ""), "act/", {"features": xa, "h": act_h0})
    if soft_valve:          # step8r4: the valve reads the voice probability (inside the song) as well
        vin_row = g.n("Reshape", [g.n("Mul", [vprob, g.n("Cast", [in_song], "valve_in_f", "valve/in_song_f", to=F)], "valve_sp", "valve/sp"),
                                  "act/row"], "valve_sp_row", "valve/sp_row")
    else:
        vin_row = sv_row
    xv = g.n("Concat", [sc_row, vin_row, heard_n, valid, gap, "act/pwm", open0], "valve_x", "valve/features", axis=1)
    g.part(gru_graph(valve, "valve", [("valve.out", None)], "Sigmoid", "open_prob", "valve", ""), "valve/", {"features": xv, "h": valve_h0})
    # the end network: voice and written mass around the play head, the listening's end and what is ahead
    col_e = c("end/cole", [ne, 1], np.int64)
    ep = g.n("Reshape", [g.n("GatherElements", [S["VOI"], ie_i], "end_vp_r", "end/vp_row", axis=1), col_e], "end_vp", "end/voice_p")
    em = g.n("Div", [g.n("Reshape", [g.n("GatherElements", [S["MAS"], ie_i], "end_m_r", "end/m_row", axis=1), col_e], "end_m", "end/mass"),
                     "mref_h"], "end_mass", "end/mass_rel")
    pairs = g.n("Reshape", [g.n("Concat", [ep, em], "end_pm", "end/pairs", axis=1), c("end/row", [1, 2 * ne], np.int64)], "end_row", "end/row")
    since = g.n("Clip", [g.n("Div", [g.n("Sub", [u0, "n_next"], "end_un", "end/u_minus_n"), c("end/per_s", float(PER_S))], "end_s0", "end/s0"),
                         c("end/m5", -5.0), c("end/p5", 5.0)], "end_since", "end/since")
    jpos = g.n("Add", [u0, c("end/far", [[float(max(END_LOOK) + 1)]])], "end_j", "end/j")
    after = g.n("And", [g.n("GreaterOrEqual", ["key/pos", jpos], "end_ge", "end/ge"), nmask_ref := g.n("Less", ["key/pos", "n_next"], "end_inn", "end/in_n")],
                "end_after", "end/after")
    ahead = g.n("ReduceMax", [g.where(after, S["VOI"], c("end/zero", [[0.0]]), "end_vm")], "end_ahead", "end/ahead", axes=[1], keepdims=1)
    xe = g.n("Concat", [pairs, since, ahead], "end_x", "end/features", axis=1)
    g.part(mlp_graph([("x", layers_of(heads, "s8.end."), "y", "Sigmoid")], "endnet", ""), "end/", {"x": xe})
    lim_b = limit
    end_a = g.where(lim_b, one, "end/y", "end_act")
    pwm_a = g.where(lim_b, zero, "act/pwm", "pwm_act")
    opn = g.where(lim_b, zero, "valve/open_prob", "open_act")
    t_a = g.where(lim_b, t0, g.n("Add", [t0, one], "act_t1", "act/t_plus"), "t_act")
    ah_a = g.where(lim_b, act_h0, "act/h_next", "ah_act")
    vh_a = g.where(lim_b, valve_h0, "valve/h_next", "vh_act")
    cents_now = sl(g.n("Reshape", [cs, c("act/col", [1, nw], np.int64)], "act_c_row", "act/c_row"), 0, 1, 1, "act/c_now")   # with the shift, as step8's score
    target_v = sl(sv_row, 0, 1, 1, "act/tv")
    act_then = g.branch(saved_a, "act", [g.ident(pwm_a, "a_pwm"), g.ident(opn, "a_open"), g.ident(end_a, "a_end"), g.ident(t_a, "a_t"),
                                         g.ident(ah_a, "a_ah"), g.ident(vh_a, "a_vh"), g.ident(pwm_a, "a_pwm_s"), g.ident(opn, "a_open_s"),
                                         g.ident(cents_now, "a_cp"), g.ident(Rc_a, "a_Rc"), g.ident(cents_now, "a_tc"), g.ident(target_v, "a_tv")])
    saved_a = g.begin()
    home_else = g.branch(saved_a, "home", [g.ident(c("home/minus1", [[-1.0]]), "h_pwm"), g.ident(zero, "h_open"), g.ident(end_p0, "h_end"),
                                           g.ident(t0, "h_t"), g.ident(act_h0, "h_ah"), g.ident(valve_h0, "h_vh"), g.ident(pwm0, "h_pwm_s"),
                                           g.ident(open0, "h_open_s"), g.ident(S["cents_prev"], "h_cp"), g.ident(Rc0, "h_Rc"),
                                           g.ident(zero, "h_tc"), g.ident(zero, "h_tv")])
    a_outs = ["x_pwm", "x_open", "x_end", "x_t", "x_ah", "x_vh", "x_pwm_s", "x_open_s", "x_cp", "x_Rc", "x_tc", "x_tv"]
    g.nodes.append(helper.make_node("If", [acting_flag], a_outs, name="switch/acting", then_branch=act_then, else_branch=home_else))
    after_outs = [g.ident(x, f"y{i}") for i, x in enumerate(a_outs[:9])] + [g.ident("RAW_h", "y_RAW"), g.ident(S["VOI"], "y_VOI"), g.ident(S["MAS"], "y_MAS"),
                                                                           g.ident("key_h", "y_key"), g.ident("mref_h", "y_mref"),
                                                                           g.ident("x_Rc", "y_Rc"), g.ident("x_tc", "y_tc"), g.ident("x_tv", "y_tv")]
    warm_else = g.branch(saved, "after_warm", after_outs)
    warm_flag = flat(g.n("Less", [tau0, c("play/warm", [[float(WARM)]])], "warming2", "play/warming2"), "warming")
    p_outs = ["pp_pwm", "pp_open", "pp_end", "pp_t", "pp_ah", "pp_vh", "pp_pwm_s", "pp_open_s", "pp_cp", "pp_RAW", "pp_VOI", "pp_MAS", "pp_key", "pp_mref",
              "pp_Rc", "pp_tc", "pp_tv"]
    g.nodes.append(helper.make_node("If", [warm_flag], p_outs, name="switch/warm", then_branch=warm_then, else_branch=warm_else))
    play_outs = [g.ident(x, f"P{i}") for i, x in enumerate(p_outs)] + [g.ident(tau1, "P_tau"), g.ident(Rp0, "P_Rp"), g.ident(has0, "P_has"),
                                                                    g.ident(played0, "P_played")]
    play_then = g.branch(saved_main, "play", play_outs)
    saved = g.begin()
    idle_outs = [g.ident(zero, "I_pwm"), g.ident(zero, "I_open"), g.ident(end_p0, "I_end"), g.ident(S["t"], "I_t"), g.ident(S["act_h"], "I_ah"),
                 g.ident(S["valve_h"], "I_vh"), g.ident(S["pwm"], "I_pwm_s"), g.ident(S["open"], "I_open_s"), g.ident(S["cents_prev"], "I_cp"),
                 g.ident(S["RAW"], "I_RAW"), g.ident(S["VOI"], "I_VOI"), g.ident(S["MAS"], "I_MAS"), g.ident(S["key"], "I_key"), g.ident(S["mass_ref"], "I_mref"),
                 g.ident("RecC_m", "I_Rc"), g.ident(zero, "I_tc"), g.ident(zero, "I_tv"), g.ident(S["tau"], "I_tau"), g.ident("RecP_m", "I_Rp"),
                 g.ident("has_prev_m", "I_has"), g.ident("played_m", "I_played")]
    play_else = g.branch(saved, "not_play", idle_outs)
    outs = ["pwm_out", "valve_out", "end_p_next", "t_next", "act_h_next", "valve_h_next", "pwm_next", "open_next", "cents_prev_next",
            "RAW_next", "VOI_next", "MAS_next", "key_next", "mass_ref_next", "RecC_next", "target_cents", "target_voice", "tau_next", "RecP_next",
            "has_prev_next", "played_next"]
    g.nodes.append(helper.make_node("If", [flat(is_play, "play_flag")], outs, name="switch/play", then_branch=play_then, else_branch=play_else))
    mode_next = g.ident(new_mode, "mode_next")
    for name in ["mode_next", fan, heard, voiced] + mem_out[:7] + mem_out[11:] + outs:
        g.outs.append(info(name))
    graph = helper.make_graph(g.nodes, "step8_run", g.ins, g.outs, g.inits)
    graph.doc_string = __doc__.split("\n\n")[0]
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="chikuwa-flute-robot")
    model.ir_version = 8
    onnx.helper.set_model_props(model, {k: str(v) for k, v in
                                        dict(tick=tick, lead=LEAD, tail=TAIL, warm=WARM, homing=HOMING, nmax=NMAX).items()})
    seen, dup = set(), set()

    def scan(gr):                                       # every name is assigned once, in every branch too
        for node in gr.node:
            for o in node.output:
                if o:                                   # "" is an optional output left out
                    (dup if o in seen else seen).add(o)
            for at in node.attribute:
                if at.type == onnx.AttributeProto.GRAPH:
                    scan(at.g)
    scan(model.graph)
    if dup:
        raise SystemExit(f"names assigned twice: {sorted(dup)}")
    onnx.checker.check_model(model)
    return model


STATE = ["mode", "end_p", "W", "G", "A", "hi", "lo", "H", "n", "tau", "t", "act_h", "valve_h", "pwm", "open", "cents_prev", "RAW",
         "VOI", "MAS", "key", "mass_ref", "RecP", "RecC", "has_prev", "played"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default="step8p8")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sound-only", action="store_true",
                    help="the graph's inputs are the microphone's frame and the buttons only (no heard_ext / use_ext / shift)")
    ap.add_argument("--no-top-cut", action="store_true", help="hand the actuator every pitch the ear hears")
    args = ap.parse_args()
    prof = load_profiles()[args.step]
    out = pathlib.Path(args.out or pathlib.Path(prof["runtime_path"]).parent / "onnx" / "step8_run.onnx")
    model = build(prof, sound_only=args.sound_only or bool(prof.get("sound_only")),
                  top_cut=not (args.no_top_cut or prof.get("top_cut") is False), soft_voice=bool(prof.get("soft_voice")),
                  start_fill=prof.get("start_fill") is not False, soft_hearing=bool(prof.get("soft_hearing")),
                  soft_valve=bool(prof.get("soft_valve")))
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
