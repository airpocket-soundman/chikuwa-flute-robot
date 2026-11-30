"""Write a step's three networks (ear, actuator, valve) as ONNX graphs, for viewing in Netron.

No PyTorch needed: the graphs are built with the onnx package from the ``*_runtime.npz`` weights the UNO Q
runs, then checked with onnxruntime against the NumPy runtimes on random inputs.

    python scripts/export_step_models_onnx.py models/step4            # -> models/step4/onnx/*.onnx

* ear_*.onnx:      samples (1, 320) -> pitch_logits (1, 96), voiced_logit (1,)
* nn_*.onnx:       features (1, F), h (1, H) -> pwm (1, 1), h_next (1, H)      (one 10 ms step)
* valve_*.onnx:    features (1, F), h (1, H) -> open_prob (1, 1), h_next (1, H)
* mem_*.onnx:      the score memory's three MLPs side by side: encoder (ear code -> value written into W),
                   gate (ear code -> song summary and write weight), decoder (W read at an instant + summary ->
                   cents, voice)
* *_heads.onnx:    step8's conductor (buttons, end, mode -> idle / listen / play, fan) and end network

The recurrent networks are one GRUCell step: the hidden state goes out and comes back in on the next 10 ms.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flute_rl.yamabiko.ear_nn import BINS, FRAME, Ear  # noqa: E402

OPSET = 17


def _init(name, array):
    return numpy_helper.from_array(np.asarray(array, np.float32), name)


def _model(nodes, inputs, outputs, inits, name, doc):
    graph = helper.make_graph(nodes, name, inputs, outputs, inits)
    graph.doc_string = doc
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="chikuwa-flute-robot")
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def ear_graph(a, name):
    bins = int(a.get("ear.bins", BINS))                     # step5's wide ear records its bins
    low = float(a.get("ear.low_cents", -600.0))
    convs = sorted({k.split(".")[1] for k in a if k.startswith("ear.conv")}, key=lambda s: int(s[4:]))
    fcs = sorted({k.split(".")[1] for k in a if k.startswith("ear.fc")}, key=lambda s: int(s[2:]))
    inits = [numpy_helper.from_array(np.array([1], np.int64), "axis1"),
             _init("eps", np.array(1e-4)),
             numpy_helper.from_array(np.array([0], np.int64), "s0"),
             numpy_helper.from_array(np.array([bins], np.int64), "s96"),
             numpy_helper.from_array(np.array([bins + 1], np.int64), "s97")]
    nodes = [  # RMS normalisation, as EarNet.normalize
        helper.make_node("ReduceMean", ["samples"], ["mean"], keepdims=1, axes=[1], name="mean"),
        helper.make_node("Sub", ["samples", "mean"], ["centred"], name="remove_dc"),
        helper.make_node("Mul", ["centred", "centred"], ["sq"], name="square"),
        helper.make_node("ReduceMean", ["sq"], ["ms"], keepdims=1, axes=[1], name="mean_square"),
        helper.make_node("Sqrt", ["ms"], ["rms"], name="rms"),
        helper.make_node("Add", ["rms", "eps"], ["rms_eps"], name="rms_plus_eps"),
        helper.make_node("Div", ["centred", "rms_eps"], ["normalised"], name="normalise"),
        helper.make_node("Unsqueeze", ["normalised", "axis1"], ["x0"], name="to_1_channel"),
    ]
    x = "x0"
    for i, c in enumerate(convs):
        w = a[f"ear.{c}.w"]
        inits += [_init(f"{c}.weight", w), _init(f"{c}.bias", a[f"ear.{c}.b"])]
        nodes += [helper.make_node("Conv", [x, f"{c}.weight", f"{c}.bias"], [f"{c}_out"], name=f"conv{i + 1}",
                                   kernel_shape=[w.shape[2]], strides=[int(a[f"ear.{c}.stride"])]),
                  helper.make_node("Relu", [f"{c}_out"], [f"{c}_relu"], name=f"relu{i + 1}")]
        x = f"{c}_relu"
    nodes.append(helper.make_node("Flatten", [x], ["flat"], axis=1, name="flatten"))
    x = "flat"
    if int(a.get("ear.level", 0)):              # step5: the frame's level, (dBFS + 40) / 20
        inits += [_init("min_rms", np.array(1e-6)), _init("db_per_log10", np.array(20.0 / np.log(10.0))),
                  _init("forty", np.array(40.0)), _init("twenty", np.array(20.0))]
        nodes += [helper.make_node("Max", ["rms", "min_rms"], ["rms_floor"], name="level_floor"),
                  helper.make_node("Log", ["rms_floor"], ["ln_rms"], name="level_ln"),
                  helper.make_node("Mul", ["ln_rms", "db_per_log10"], ["db"], name="level_db"),
                  helper.make_node("Add", ["db", "forty"], ["db40"], name="level_offset"),
                  helper.make_node("Div", ["db40", "twenty"], ["level"], name="level_scale"),
                  helper.make_node("Concat", ["flat", "level"], ["flat_level"], axis=1, name="with_level")]
        x = "flat_level"
    for i, f in enumerate(fcs):
        inits += [_init(f"{f}.weight", a[f"ear.{f}.w"]), _init(f"{f}.bias", a[f"ear.{f}.b"])]
        nodes.append(helper.make_node("Gemm", [x, f"{f}.weight", f"{f}.bias"], [f"{f}_out"], transB=1, name=f"fc{i + 1}"))
        x = f"{f}_out"
        if i < len(fcs) - 1:
            nodes.append(helper.make_node("Relu", [x], [f"{f}_relu"], name=f"fc_relu{i + 1}"))
            x = f"{f}_relu"
    nodes += [helper.make_node("Slice", [x, "s0", "s96", "axis1"], ["pitch_logits"], name="pitch_bins"),
              helper.make_node("Slice", [x, "s96", "s97", "axis1"], ["voiced_2d"], name="voicing"),
              helper.make_node("Squeeze", ["voiced_2d", "axis1"], ["voiced_logit"], name="voiced_scalar")]
    return _model(nodes,
                  [helper.make_tensor_value_info("samples", TensorProto.FLOAT, [1, FRAME])],
                  [helper.make_tensor_value_info("pitch_logits", TensorProto.FLOAT, [1, bins]),
                   helper.make_tensor_value_info("voiced_logit", TensorProto.FLOAT, [1])],
                  inits, name,
                  f"Ear: last 20 ms (320 samples @16 kHz) -> {bins} pitch bins of 25 cent "
                  f"({low:+.0f}..{low + 25 * (bins - 1):+.0f} cent re A4) and a voicing logit.")


def gru_graph(a, prefix, head, out_act, out_name, name, doc):
    """inp Linear -> tanh -> GRUCell -> head -> out_act (one step).  head: list of (key, activation or None)."""
    w_in = a[f"{prefix}.inp.w"]
    hid = a[f"{prefix}.cell.w_hh"].shape[1]
    # PyTorch gates are (r, z, n); ONNX GRU wants (z, r, h)
    def zrh(m):
        r, z, n = np.split(m, 3, axis=0)
        return np.concatenate([z, r, n], 0)
    W = zrh(a[f"{prefix}.cell.w_ih"])[None]
    R = zrh(a[f"{prefix}.cell.w_hh"])[None]
    B = np.concatenate([zrh(a[f"{prefix}.cell.b_ih"]), zrh(a[f"{prefix}.cell.b_hh"])])[None]
    inits = [_init("inp.weight", w_in), _init("inp.bias", a[f"{prefix}.inp.b"]),
             _init("gru.W", W), _init("gru.R", R), _init("gru.B", B),
             numpy_helper.from_array(np.array([0], np.int64), "axis0")]
    nodes = [helper.make_node("Gemm", ["features", "inp.weight", "inp.bias"], ["inp_out"], transB=1, name="input_linear"),
             helper.make_node("Tanh", ["inp_out"], ["inp_tanh"], name="input_tanh"),
             helper.make_node("Unsqueeze", ["inp_tanh", "axis0"], ["seq"], name="as_sequence_of_1"),
             helper.make_node("Unsqueeze", ["h", "axis0"], ["h0"], name="h_as_layer_0"),
             helper.make_node("GRU", ["seq", "gru.W", "gru.R", "gru.B", "", "h0"], ["", "h_last"],
                              hidden_size=hid, linear_before_reset=1, name="GRUCell"),
             helper.make_node("Squeeze", ["h_last", "axis0"], ["h_next"], name="h_next")]
    x = "h_next"
    for i, (key, act) in enumerate(head):
        inits += [_init(f"head{i}.weight", a[f"{key}.w"]), _init(f"head{i}.bias", a[f"{key}.b"])]
        nodes.append(helper.make_node("Gemm", [x, f"head{i}.weight", f"head{i}.bias"], [f"head{i}_out"], transB=1,
                                      name=f"head{i + 1}"))
        x = f"head{i}_out"
        if act == "silu":
            nodes += [helper.make_node("Sigmoid", [x], [f"{x}_sig"], name=f"silu{i + 1}_sigmoid"),
                      helper.make_node("Mul", [x, f"{x}_sig"], [f"{x}_silu"], name=f"silu{i + 1}")]
            x = f"{x}_silu"
    nodes.append(helper.make_node(out_act, [x], [out_name], name=out_name))
    return _model(nodes,
                  [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, w_in.shape[1]]),
                   helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, hid])],
                  [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, 1]),
                   helper.make_tensor_value_info("h_next", TensorProto.FLOAT, [1, hid])],
                  inits, name, doc)


def mlp_graph(branches, name, doc):
    """Several MLPs side by side in one graph.  branches: (input name, [(w, b), ...], output name, last activation)."""
    nodes, inits, ins, outs = [], [], [], []
    for inp, layers, out, last in branches:
        x = inp
        ins.append(helper.make_tensor_value_info(inp, TensorProto.FLOAT, [1, layers[0][0].shape[1]]))
        for i, (w, b) in enumerate(layers):
            inits += [_init(f"{out}{i}.weight", w), _init(f"{out}{i}.bias", b)]
            y = out if (i == len(layers) - 1 and last is None) else f"{out}{i}_out"
            nodes.append(helper.make_node("Gemm", [x, f"{out}{i}.weight", f"{out}{i}.bias"], [y], transB=1, name=f"{out}_fc{i + 1}"))
            x = y
            if i < len(layers) - 1:
                nodes.append(helper.make_node("Relu", [x], [f"{x}_relu"], name=f"{out}_relu{i + 1}"))
                x = f"{x}_relu"
        if last is not None:
            nodes.append(helper.make_node(last, [x], [out], name=out))
        outs.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, layers[-1][0].shape[0]]))
    return _model(nodes, ins, outs, inits, name, doc)


def mlp_reference(layers, x):
    for i, (w, b) in enumerate(layers):
        x = w @ x + b
        if i < len(layers) - 1:
            x = np.maximum(x, 0)
    return x


def layers_of(a, prefix):
    names = sorted({k[:-2] for k in a if re.fullmatch(re.escape(prefix) + r"\d+\.w", k)},
                   key=lambda k: int(k[len(prefix):]))
    return [(a[n + ".w"], a[n + ".b"]) for n in names]


def gru_reference(a, prefix, head, out_act, x, h):
    sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    x = np.tanh(a[f"{prefix}.inp.w"] @ x + a[f"{prefix}.inp.b"])
    gi = a[f"{prefix}.cell.w_ih"] @ x + a[f"{prefix}.cell.b_ih"]
    gh = a[f"{prefix}.cell.w_hh"] @ h + a[f"{prefix}.cell.b_hh"]
    n_ = len(h)
    r, z = sig(gi[:n_] + gh[:n_]), sig(gi[n_:2 * n_] + gh[n_:2 * n_])
    h = (1 - z) * np.tanh(gi[2 * n_:] + r * gh[2 * n_:]) + z * h
    y = h
    for key, act in head:
        y = a[f"{key}.w"] @ y + a[f"{key}.b"]
        if act == "silu":
            y = y * sig(y)
    return (np.tanh(y) if out_act == "Tanh" else sig(y)), h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step_dir", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or args.step_dir / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    import onnxruntime as ort
    rng = np.random.default_rng(0)

    for path in sorted([*args.step_dir.glob("*_runtime.npz"), *args.step_dir.glob("*_heads.npz")]):
        a = {k: np.asarray(v) for k, v in np.load(path).items()}
        stem = path.name[:-len("_runtime.npz")] if path.name.endswith("_runtime.npz") else path.stem
        if any(k.startswith("ear.") for k in a):
            model = ear_graph(a, stem)
            x = rng.normal(0, .1, (1, FRAME)).astype(np.float32)
            got = ort.InferenceSession(model.SerializeToString()).run(None, {"samples": x})
            ref = Ear(a).forward(x[0])
            err = max(np.abs(got[0][0] - ref[0]).max(), abs(got[1][0] - ref[1]))
        elif "nn.cell.w_hh" in a or "valve.cell.w_hh" in a:
            if "nn.cell.w_hh" in a:
                prefix, head, act, oname = "nn", [("nn.head.0", "silu"), ("nn.head.2", None)], "Tanh", "pwm"
                free = bool(a.get("nn.inputs", [0, 0])[1])
                doc = ("Actuator: one 10 ms step. features = target window (10, normalised cents), voice window (10), "
                       "heard, heard valid, target-heard gap, previous pwm"
                       + ("" if free else ", twin position, twin velocity") + ", voice now"
                       + (", target position, heard position" if a["nn.inp.w"].shape[1] == 29 else "")
                       + (", the previous play's record (error, heard valid, pwm at 7 instants ahead; whether "
                          "there was one)" if int(a.get("nn.prev_play", 0)) else "")
                       + "; h = GRU state. -> pwm in [-1, 1], next state.")
            else:
                prefix, head, act, oname = "valve", [("valve.out", None)], "Sigmoid", "open_prob"
                doc = ("Valve (tonguing): one 10 ms step. features = target window (10), voice window (10), heard, "
                       "heard valid, gap, actuator pwm, twin position, twin velocity, valve before; h = GRU state. "
                       "-> probability the valve is open, next state.")
            model = gru_graph(a, prefix, head, act, oname, stem, doc)
            f, hid = a[f"{prefix}.inp.w"].shape[1], a[f"{prefix}.cell.w_hh"].shape[1]
            x = rng.normal(0, 1, (1, f)).astype(np.float32); h = rng.normal(0, .5, (1, hid)).astype(np.float32)
            got = ort.InferenceSession(model.SerializeToString()).run(None, {"features": x, "h": h})
            ref = gru_reference(a, prefix, head, act, x[0], h[0])
            err = max(np.abs(got[0][0] - ref[0]).max(), np.abs(got[1][0] - ref[1]).max())
        elif "mem.enc0.w" in a:
            branches = [("ear_code", layers_of(a, "mem.enc"), "value", None),
                        ("ear_code_g", layers_of(a, "mem.gen"), "summary_and_gate", None),
                        ("read_and_summary", layers_of(a, "mem.dec"), "cents_voice", None)]
            model = mlp_graph(branches, stem,
                              "Score memory. Listening, every 10 ms: the encoder writes value (x) position code into W "
                              "(V+1 x 2K), the gate adds to the song summary. Playing: W read at an instant "
                              "(position code . W) and the summary -> the decoder -> cents (scaled) and voice logit.")
            feeds = {n: rng.normal(0, 1, (1, l[0][0].shape[1])).astype(np.float32) for n, l, _, _ in branches}
            got = ort.InferenceSession(model.SerializeToString()).run(None, feeds)
            err = max(np.abs(g[0] - mlp_reference(l, feeds[n][0])).max() for g, (n, l, _, _) in zip(got, branches))
        elif "s8.cond.0.w" in a:
            branches = [("conductor_in", layers_of(a, "s8.cond."), "mode_and_fan", None),
                        ("end_in", layers_of(a, "s8.end."), "finished", "Sigmoid")]
            model = mlp_graph(branches, stem,
                              "step8 heads. Conductor: button, double press, end, song held, mode before (3) -> "
                              "idle / listen / play logits and the fan logit. End: voice probability and written "
                              "mass at 11 instants around the play head, distance to the end of the listening, the "
                              "highest voice after -> probability the song has finished.")
            feeds = {n: rng.normal(0, 1, (1, l[0][0].shape[1])).astype(np.float32) for n, l, _, _ in branches}
            got = ort.InferenceSession(model.SerializeToString()).run(None, feeds)
            ref_end = 1 / (1 + np.exp(-mlp_reference(branches[1][1], feeds["end_in"][0])))
            err = max(np.abs(got[0][0] - mlp_reference(branches[0][1], feeds["conductor_in"][0])).max(),
                      np.abs(got[1][0] - ref_end).max())
        else:
            continue
        dst = out / f"{stem}.onnx"
        onnx.save(model, dst)
        print(f"{dst}  max |onnx - numpy| = {err:.2e}")
        assert err < 1e-4, "ONNX graph disagrees with the NumPy runtime"


if __name__ == "__main__":
    main()
