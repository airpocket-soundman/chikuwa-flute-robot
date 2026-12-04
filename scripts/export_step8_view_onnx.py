"""PC: step8's networks joined in series as ONE ONNX graph, for viewing in Netron (one 10 ms tick).

    python scripts/export_step8_view_onnx.py --step step8p6 --out models/step8p6/onnx/step8_view.onnx

ear -> score memory (write while listening, read while playing) -> actuator and valve networks, the conductor
and the end network, with the mode switch (``Where`` on the conductor's choice) and every state as an input and
an output.  The parts are the same graphs as scripts/export_step_models_onnx.py (each checked there against
the NumPy runtime); the glue between them is written here for viewing and is simplified on purpose:

- the ear's pitch is decoded as a softmax over all bins (the runtime: over the 5 bins around the best);
- the key (``song_key``), the reads before the play (done once while the fan spins up), the rests held at the
  previous note's pitch, the end network's two extra inputs and the previous play's record (``prev_record``)
  come in as inputs: they are fixed formulas or tables outside the networks;
- the memory's soft extremes and pitch histogram (``hi_lo_hist``) are passed through: their running sums are
  formulas of the gate network's last two outputs, not drawn.

Node names start with the part they belong to (ear/, write/, read/, act/, valve/, cond/, end/, switch/), which
the page docs/step8-flow.html uses to light up the parts a mode uses.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np
import onnx
from onnx import TensorProto, compose, helper, numpy_helper

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from export_step_models_onnx import OPSET, ear_graph, gru_graph, layers_of, mlp_graph  # noqa: E402
from flute_rl.yamabiko.ear_nn import BIN_CENTS  # noqa: E402
from flute_rl.yamabiko.features import WINDOW, looks, ticks  # noqa: E402
from flute_rl.yamabiko.profiles import load_profiles  # noqa: E402
from flute_rl.yamabiko.residual_numpy import CONSTANTS  # noqa: E402
from flute_rl.yamabiko.score_memory import RAW_HALF, RAW_MID, STEP_S  # noqa: E402
from flute_rl.yamabiko.step8 import END_LOOK as END_LOOK_10MS, LEAD_STEPS as LEAD_10MS  # noqa: E402


class G:
    def __init__(self):
        self.nodes, self.inits, self.ins, self.outs = [], [], [], []

    def c(self, name, value, dtype=np.float32):
        self.inits.append(numpy_helper.from_array(np.asarray(value, dtype), name))
        return name

    def n(self, op, ins, out, name, **kw):
        self.nodes.append(helper.make_node(op, ins, [out] if isinstance(out, str) else out, name=name, **kw))
        return out

    def inp(self, name, shape):
        self.ins.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
        return name

    def out(self, name, shape):
        self.outs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))

    def part(self, model, prefix, rename):
        """A part's graph with every name prefixed, its inputs wired to ``rename`` (its input -> our tensor)."""
        m = compose.add_prefix(model, prefix)
        wire = {prefix + k: v for k, v in rename.items()}
        for node in m.graph.node:
            for i, x in enumerate(node.input):
                if x in wire:
                    node.input[i] = wire[x]
        self.nodes += list(m.graph.node)
        self.inits += list(m.graph.initializer)


def build(profile):
    load = lambda p: {k: np.asarray(v) for k, v in np.load(p).items()}  # noqa: E731
    ear, mem = load(profile["ear_runtime_path"]), load(profile["memory_runtime_path"])
    act, valve, heads = load(profile["runtime_path"]), load(profile["valve_runtime_path"]), load(profile["heads_path"])
    # one tick of the graph is the networks' step (10 ms, or 20 ms for nn.tick 2 and a memory of 20 ms steps)
    tick = int(act["nn.tick"]) if "nn.tick" in act else 1
    step_s = float(mem["mem.step_s"]) if "mem.step_s" in mem else STEP_S
    WINDOW_T, END_LOOK, LEAD_STEPS = looks(WINDOW, tick), looks(END_LOOK_10MS, tick), ticks(LEAD_10MS, tick)
    consts = dict(zip(CONSTANTS, act["constants"].tolist()))
    center, scale = float(consts["feature_center"]), float(consts["feature_scale"])
    K = len(mem["mem.freqs"])
    V1 = layers_of(mem, "mem.enc")[-1][0].shape[0] + 1
    GD = layers_of(mem, "mem.gen")[-1][0].shape[0] - 2
    EXTRA = layers_of(mem, "mem.dec")[0][0].shape[1] - V1 - GD
    H_ACT, H_VALVE = act["nn.cell.w_hh"].shape[1], valve["valve.cell.w_hh"].shape[1]
    PREV = act["nn.inp.w"].shape[1] - 2 * len(WINDOW) - 5
    END_X = heads["s8.end.0.w"].shape[1] - 2 * len(END_LOOK)
    g = G()

    # ----- inputs: the tick's sound and buttons, then the state carried from the tick before
    frame = g.inp("frame", [1, 320])
    button, double = g.inp("button", [1, 1]), g.inp("double", [1, 1])
    mode_in = g.inp("mode", [1, 1])
    end_in, has_song = g.inp("end_p", [1, 1]), g.inp("has_song", [1, 1])
    W = g.inp("W", [V1, 2 * K])
    Gs, A = g.inp("G", [1, GD]), g.inp("A", [1, 1])
    extra = g.inp("hi_lo_hist", [1, EXTRA])
    n_in, t_in = g.inp("n", [1, 1]), g.inp("t", [1, 1])
    act_h, valve_h = g.inp("act_h", [1, H_ACT]), g.inp("valve_h", [1, H_VALVE])
    pwm_in, open_in = g.inp("pwm", [1, 1]), g.inp("open", [1, 1])
    song_key, shift = g.inp("song_key", [1, 1]), g.inp("shift", [1, 1])
    prev = g.inp("prev_record", [1, PREV])
    mass_ref, end_extra = g.inp("mass_ref", [1, 1]), g.inp("end_extra", [1, END_X])

    # ----- conductor: buttons, end, song held, mode before -> mode, fan
    onehot = g.n("OneHot", [g.n("Cast", [g.n("Reshape", [mode_in, g.c("cond/s1", [1], np.int64)], "mode_flat", "cond/mode_flat")],
                                "mode_i", "cond/mode_int", to=TensorProto.INT64),
                            g.c("cond/three", [3], np.int64), g.c("cond/offon", [0, 1])], "mode_onehot", "cond/one_hot", axis=-1)
    cx = g.n("Concat", [button, double, end_in, has_song, onehot], "cond_in", "cond/inputs", axis=1)
    cond = mlp_graph([("x", layers_of(heads, "s8.cond."), "y", None)], "cond", "")
    g.part(cond, "cond/", {"x": cx})
    logits = g.n("Slice", ["cond/y", g.c("cond/s0", [0], np.int64), g.c("cond/s3", [3], np.int64), g.c("cond/ax1", [1], np.int64)],
                 "mode_logits", "cond/mode_logits")
    new_mode = g.n("Cast", [g.n("ArgMax", [logits], "mode_arg", "cond/argmax", axis=1, keepdims=1)], "new_mode", "cond/new_mode",
                   to=TensorProto.FLOAT)
    fan = g.n("Sigmoid", [g.n("Slice", ["cond/y", "cond/s3", g.c("cond/s4", [4], np.int64), "cond/ax1"], "fan_logit", "cond/fan_logit")],
              "fan", "cond/fan")
    listening = g.n("Equal", [new_mode, g.c("switch/one", [[1.0]])], "listening", "switch/is_listen")
    playing = g.n("Equal", [new_mode, g.c("switch/two", [[2.0]])], "playing", "switch/is_play")

    # ----- ear: frame -> pitch bins, voicing, its code (128)
    g.part(ear_graph(ear, "ear"), "ear/", {"samples": frame})
    code = "ear/fc0_relu"
    bins = int(ear["ear.bins"])
    centres = float(ear["ear.low_cents"]) + BIN_CENTS * np.arange(bins)
    heard = g.n("MatMul", [g.n("Softmax", ["ear/pitch_logits"], "pitch_p", "ear/softmax", axis=1), g.c("ear/centres", centres[:, None])],
                "heard_cents", "ear/decode_pitch")
    voiced = g.n("Sigmoid", [g.n("Reshape", ["ear/voiced_logit", g.c("ear/s11", [1, 1], np.int64)], "voiced_l", "ear/voiced_2d")],
                 "heard_voiced", "ear/voiced")

    # ----- memory, write: v (x) k_n into W, the gate's mean code into G (while listening)
    two_pi_f = g.c("write/two_pi_f_dt", (2 * math.pi * step_s * mem["mem.freqs"])[None])
    def position_code(steps, name, part):  # (N, 1) -> (N, 2K)
        ang = g.n("MatMul", [steps, two_pi_f], f"{name}_angle", f"{part}/{name}_angle")
        return g.n("Div", [g.n("Concat", [g.n("Cos", [ang], f"{name}_cos", f"{part}/{name}_cos"),
                                          g.n("Sin", [ang], f"{name}_sin", f"{part}/{name}_sin")], f"{name}_cs", f"{part}/{name}_concat", axis=1),
                           g.c(f"{part}/{name}_sqrtK", math.sqrt(K))], f"{name}_code", f"{part}/{name}_code")
    k_now = position_code(n_in, "k_now", "write")
    enc = mlp_graph([("x", layers_of(mem, "mem.enc"), "v", None)], "enc", "")
    g.part(enc, "write/enc/", {"x": code})
    v1 = g.n("Concat", ["write/enc/v", g.c("write/one", [[1.0]])], "v_and_1", "write/append_1", axis=1)
    outer = g.n("MatMul", [g.n("Transpose", [v1], "v_col", "write/v_column", perm=[1, 0]), k_now], "v_k", "write/outer_v_k")
    W_out = g.n("Where", [listening, g.n("Add", [W, outer], "W_plus", "write/W_plus_vk"), W], "W_next", "switch/W_write")
    gen = mlp_graph([("x", layers_of(mem, "mem.gen"), "g", None)], "gen", "")
    g.part(gen, "write/gen/", {"x": code})
    gate = g.n("Sigmoid", [g.n("Slice", ["write/gen/g", g.c("write/sg", [GD + 1], np.int64), g.c("write/sg2", [GD + 2], np.int64),
                                         g.c("write/ax1", [1], np.int64)], "gate_logit", "write/gate_logit")], "gate", "write/gate")
    gcode = g.n("Slice", ["write/gen/g", g.c("write/s0", [0], np.int64), g.c("write/sgd", [GD], np.int64), "write/ax1"], "g_code", "write/g_code")
    G_out = g.n("Where", [listening, g.n("Add", [Gs, g.n("Mul", [gate, gcode], "a_g", "write/gate_x_code")], "G_plus", "write/G_plus"), Gs],
                "G_next", "switch/G_write")
    A_out = g.n("Where", [listening, g.n("Add", [A, gate], "A_plus", "write/A_plus"), A], "A_next", "switch/A_write")
    n_out = g.n("Where", [listening, g.n("Add", [n_in, g.c("write/inc", [[1.0]])], "n_plus", "write/n_plus_1"), n_in], "n_next", "switch/n_count")

    # ----- memory, read: the score at t + WINDOW (the actuator's look-ahead) and around the play head (end)
    summary = g.n("Concat", [g.n("Div", [Gs, g.n("Max", [A, g.c("read/eps", [[1e-3]])], "A_floor", "read/A_floor")], "G_mean", "read/G_mean"), extra],
                  "summary", "read/summary", axis=1)
    dec_layers = layers_of(mem, "mem.dec")
    def read(offsets, name):
        steps = g.n("Add", [g.n("Sub", [t_in, g.c(f"read/{name}_lead", [[float(LEAD_STEPS)]])], f"{name}_u0", f"read/{name}_minus_lead"),
                            g.c(f"read/{name}_offsets", np.asarray(offsets, np.float32)[:, None])], f"{name}_steps", f"read/{name}_instants")
        k = position_code(g.n("Max", [g.n("Min", [steps, g.n("Sub", [n_in, g.c(f"read/{name}_one", [[1.0]])], f"{name}_last", f"read/{name}_last")],
                                          f"{name}_hi", f"read/{name}_clip_hi"), g.c(f"read/{name}_zero", [[0.0]])], f"{name}_clip", f"read/{name}_clip_lo"),
                          f"k_{name}", "read")
        r = g.n("Gemm", [k, W], f"r_{name}", f"read/{name}_W_k", transB=1)                      # (N, V+1)
        X = g.n("Concat", [r, g.n("Expand", [summary, g.c(f"read/{name}_shape", [len(offsets), summary_dim], np.int64)],
                                  f"{name}_sum", f"read/{name}_summary")], f"{name}_dec_in", f"read/{name}_dec_in", axis=1)
        dec = mlp_graph([("x", dec_layers, "y", None)], "dec", "")
        g.part(dec, f"read/{name}_dec/", {"x": X})
        return r, f"read/{name}_dec/y"
    summary_dim = GD + EXTRA
    _, y = read(list(WINDOW_T), "score")
    raw = g.n("Add", [g.c("read/raw_mid", RAW_MID), g.n("Mul", [g.n("Slice", [y, g.c("read/c0", [0], np.int64), g.c("read/c1", [1], np.int64),
                                                                             g.c("read/ax", [1], np.int64)], "y0", "read/pitch_out"),
                                                         g.c("read/raw_half", RAW_HALF)], "y0s", "read/pitch_scale")], "raw_pitch", "read/whistle_pitch")
    cents = g.n("Clip", [g.n("Add", [raw, song_key], "keyed", "read/plus_song_key"), g.c("read/low", float(mem["mem.low"])),
                         g.c("read/high", float(mem["mem.high"]))], "score_cents", "read/clip_to_flute")
    vprob = g.n("Sigmoid", [g.n("Slice", [y, "read/c1", g.c("read/c2", [2], np.int64), "read/ax"], "y1", "read/voice_out")], "score_voice", "read/voice_prob")
    sc = g.n("Reshape", [g.n("Div", [g.n("Sub", [g.n("Add", [cents, shift], "sc0", "act/plus_shift"), g.c("act/center", center)], "sc1", "act/minus_center"),
                                     g.c("act/scale", scale)], "sc2", "act/normalise"), g.c("act/row", [1, len(WINDOW)], np.int64)], "score_n", "act/score_row")
    sv = g.n("Reshape", [g.n("Cast", [g.n("GreaterOrEqual", [vprob, g.c("act/half", 0.5)], "sv_b", "act/voice_ge_half")], "sv_f", "act/voice_float",
                             to=TensorProto.FLOAT), "act/row"], "voice_n", "act/voice_row")

    # ----- actuator: score window, voice window, what was heard, its own pwm, the previous play's record
    valid = g.n("Cast", [g.n("GreaterOrEqual", [voiced, "act/half"], "valid_b", "act/heard_valid")], "valid", "act/valid_float", to=TensorProto.FLOAT)
    heard_n = g.n("Mul", [g.n("Div", [g.n("Sub", [heard, "act/center"], "h0", "act/heard_minus_center"), "act/scale"], "h1", "act/heard_normalise"), valid],
                  "heard_n", "act/heard_n")
    s0 = g.n("Slice", [sc, "read/c0", "read/c1", "read/ax"], "score_now", "act/score_now")
    gap = g.n("Mul", [g.n("Sub", [s0, heard_n], "gap0", "act/score_minus_heard"), valid], "gap", "act/gap")
    v0 = g.n("Slice", [sv, "read/c0", "read/c1", "read/ax"], "voice_now", "act/voice_now")
    xa = g.n("Concat", [sc, sv, heard_n, valid, gap, pwm_in, v0, prev], "act_x", "act/features", axis=1)
    g.part(gru_graph(act, "nn", [("nn.head.0", "silu"), ("nn.head.2", None)], "Tanh", "pwm", "act", ""), "act/", {"features": xa, "h": act_h})
    pwm_out = g.n("Where", [playing, "act/pwm", g.c("switch/zero", [[0.0]])], "pwm_out", "switch/pwm_out")
    act_h_out = g.n("Where", [playing, "act/h_next", act_h], "act_h_next", "switch/act_h")

    # ----- valve: the same score and hearing, the actuator's pwm, the valve before
    xv = g.n("Concat", [sc, sv, heard_n, valid, gap, "act/pwm", open_in], "valve_x", "valve/features", axis=1)
    g.part(gru_graph(valve, "valve", [("valve.out", None)], "Sigmoid", "open_prob", "valve", ""), "valve/", {"features": xv, "h": valve_h})
    open_out = g.n("Where", [playing, "valve/open_prob", "switch/zero"], "valve_out", "switch/valve_out")
    valve_h_out = g.n("Where", [playing, "valve/h_next", valve_h], "valve_h_next", "switch/valve_h")

    # ----- end: voice and written mass around the play head -> finished
    r_end, y_end = read(list(END_LOOK), "end")
    ep = g.n("Sigmoid", [g.n("Slice", [y_end, "read/c1", "read/c2", "read/ax"], "ey1", "end/voice_out")], "end_voice", "end/voice_prob")
    em = g.n("Div", [g.n("Slice", [r_end, g.c("end/m0", [V1 - 1], np.int64), g.c("end/m1", [V1], np.int64), "read/ax"], "mass", "end/mass"), mass_ref],
             "mass_rel", "end/mass_relative")
    xe = g.n("Concat", [g.n("Reshape", [g.n("Concat", [ep, em], "pm", "end/pairs", axis=1), g.c("end/row", [1, 2 * len(END_LOOK)], np.int64)],
                                        "end_row", "end/row_of_pairs"), end_extra], "end_x", "end/features", axis=1)
    g.part(mlp_graph([("x", layers_of(heads, "s8.end."), "y", "Sigmoid")], "endnet", ""), "end/", {"x": xe})
    end_out = g.n("Where", [playing, "end/y", g.c("switch/zero_e", [[0.0]])], "end_next", "switch/end_p")
    t_out = g.n("Where", [playing, g.n("Add", [t_in, "write/inc"], "t_plus", "act/t_plus_1"), t_in], "t_next", "switch/t_count")

    for name, shape in [(new_mode, [1, 1]), (pwm_out, [1, 1]), (open_out, [1, 1]), (fan, [1, 1]), (end_out, [1, 1]),
                        (heard, [1, 1]), (voiced, [1, 1]), (W_out, [V1, 2 * K]), (G_out, [1, GD]), (A_out, [1, 1]), (n_out, [1, 1]),
                        (t_out, [1, 1]), (act_h_out, [1, H_ACT]), (valve_h_out, [1, H_VALVE])]:
        g.out(name, shape)
    graph = helper.make_graph(g.nodes, "step8_view", g.ins, g.outs, g.inits)
    graph.doc_string = __doc__.split("\n\n")[0]
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="chikuwa-flute-robot")
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default="step8p6")
    ap.add_argument("--out", default="models/step8p6/onnx/step8_view.onnx")
    args = ap.parse_args()
    model = build(load_profiles()[args.step])
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    feeds = {i.name: rng.normal(0, .1, i.shape).astype(np.float32) for i in sess.get_inputs()}
    feeds["mode"][:] = 2; feeds["t"][:] = 100; feeds["n"][:] = 500; feeds["A"][:] = 50; feeds["mass_ref"][:] = 1
    res = sess.run(None, feeds)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(model.graph.node)} nodes); one tick runs: "
          + ", ".join(f"{o.name}={r.ravel()[0]:.3f}" for o, r in zip(sess.get_outputs()[:5], res[:5])))


if __name__ == "__main__":
    main()
