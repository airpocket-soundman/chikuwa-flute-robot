"""step8 run as ONE ONNX graph (scripts/export_step8_run_onnx.py): every memory and every decision inside the graph.

    s8 = Step8Graph("models/step8p8/onnx/step8_run.onnx")
    out = s8.tick(frame, button)        # called every 10 ms, as flute_rl.yamabiko.step8.Step8

This class only carries the graph's state outputs into its next inputs and calls it every ``tick`` calls (the
networks' step: 2 = every 20 ms; a press runs it at once); the call between gives the same command.  The memory W
stays in ONNX Runtime's buffers (two of them, the output of one call is the input of the next).  The outputs are
those of Step8.tick: mode, fan, pwm, valve, end, and while the actuator plays t, heard and target.  Needs
onnxruntime (on the UNO Q: a copy of its wheel on ``sys.path``).
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np


def _onnxruntime():
    """onnxruntime, also from a copy of its wheel unpacked where ``YAMABIKO_ORT`` says (default ~/ort/lib): the UNO Q's
    Python has no pip."""
    try:
        import onnxruntime
        return onnxruntime
    except ImportError:
        where = os.environ.get("YAMABIKO_ORT", os.path.expanduser("~/ort/lib"))
        if where not in sys.path:
            sys.path.insert(0, where)
        import onnxruntime
        return onnxruntime

MODES = ("idle", "listen", "play")
CARRY = ["end_p", "G", "A", "hi", "lo", "H", "n", "tau", "t", "act_h", "valve_h", "pwm", "open", "cents_prev", "RAW", "VOI",
         "MAS", "key", "mass_ref", "RecP", "RecC", "has_prev", "played"]


class Step8Graph:
    def __init__(self, path, threads: int = 2, session=None):
        ort = _onnxruntime()
        self.ort = ort
        if session is None:
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.sess, self.path, self.threads = session, path, threads
        meta = session.get_modelmeta().custom_metadata_map
        self.k = int(meta.get("tick", 1))
        self.lead = int(meta.get("lead", 0))
        self.shapes = {i.name: [d if isinstance(d, int) else 1 for d in i.shape] for i in session.get_inputs()}
        self.outs = [o.name for o in session.get_outputs()]
        self.reset()

    def __deepcopy__(self, memo):                     # a fresh robot on the same graph (the simulator copies)
        return Step8Graph(self.path, self.threads, session=self.sess)

    def reset(self):
        self.st = {k: np.zeros(s, np.float32) for k, s in self.shapes.items()}
        self.st["hi"][:] = self.st["lo"][:] = -1e30
        self.W = [self.ort.OrtValue.ortvalue_from_numpy(np.zeros(self.shapes["W"], np.float32)) for _ in range(2)]
        self.wi = 0
        self.mode = 0
        self.plays = 0                                  # plays of the song held (the server's status)
        self._calls, self._last = 0, None
        self.io = self.sess.io_binding()

    @property
    def memory_n(self):
        return int(self.st["n"].ravel()[0])

    # ----- what the server reads of step8 (flute_rl.yamabiko.server: the song held, the mode, the plays)
    @property
    def memory(self):
        return SimpleNamespace(n=self.memory_n) if self.memory_n else None

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, value):                              # the server sets 0 for a session cut off before
        self._mode = int(value)
        if hasattr(self, "st"):
            self.st["mode"][:] = float(value)

    def _run(self, frame, button, double, shift, heard):
        st = self.st
        st["frame"][:] = 0.0 if frame is None else (np.asarray(frame, np.float32) / (32768.0 if np.asarray(frame).dtype.kind in "iu" else 1.0))
        st["button"][:], st["double"][:] = float(button), float(double)
        if "shift" in st:
            st["shift"][:] = float(shift)
        if "use_ext" not in st:                         # a sound-only graph: what it hears is the frame
            pass
        elif heard is not None:
            st["heard_ext"][:] = float(heard[0]) if np.isfinite(heard[0]) else 0.0
            st["heard_ext_ok"][:] = float(bool(heard[1]) and np.isfinite(heard[0]))
            st["use_ext"][:] = 1.0
        else:
            st["use_ext"][:] = 0.0
        io = self.io
        for k, v in st.items():
            if k != "W":
                io.bind_cpu_input(k, v)
        io.bind_ortvalue_input("W", self.W[self.wi])
        for o in self.outs:
            if o == "W_next":
                io.bind_ortvalue_output(o, self.W[1 - self.wi])
            else:
                io.bind_output(o)
        self.sess.run_with_iobinding(io)
        res = dict(zip(self.outs, io.copy_outputs_to_cpu()))
        io.clear_binding_inputs(); io.clear_binding_outputs()
        self.wi = 1 - self.wi
        t_before = float(st["t"].ravel()[0])
        for k in CARRY + (["past"] if "past" in st else []):     # past: a memory with context (the codes before)
            st[k][:] = res[k + "_next"]
        mode = int(round(float(res["mode_next"].ravel()[0])))
        if mode == 2 and self._mode != 2:
            self.plays = self.plays + 1 if float(res["has_prev_next"].ravel()[0]) > .5 else 1
        if mode == 1:
            self.plays = 0
        self.mode = mode
        out = {"mode": MODES[self.mode], "play": self.plays, "fan": float(res["fan"].ravel()[0]), "pwm": float(res["pwm_out"].ravel()[0]),
               "valve": bool(float(res["valve_out"].ravel()[0]) >= .5), "end": float(res["end_p_next"].ravel()[0]),
               "heard_pitch": (float(res["heard_cents"].ravel()[0]), float(res["heard_voiced"].ravel()[0]))}
        if self.mode == 2 and float(res["t_next"].ravel()[0]) > t_before:            # the actuator played this step
            out["t"] = int(t_before)
            out["target"] = (float(res["target_cents"].ravel()[0]), bool(float(res["target_voice"].ravel()[0]) >= .5))
            if heard is not None and "use_ext" in st:
                out["heard"] = (float(heard[0]), bool(heard[1]))
            else:
                h, v = out["heard_pitch"]
                out["heard"] = (h, v >= .5)
        return out

    def tick(self, frame, button=0, shift: float = 0.0, heard=None, double=0):
        """One 10 ms call (as Step8.tick)."""
        if self.k > 1:
            self._calls += 1
            if not (button or double) and self._calls % self.k != 1 and self._last is not None:
                return dict(self._last)
            self._calls = 1
        out = self._run(frame, button, double, shift, heard)
        self._last = {k: v for k, v in out.items() if k not in ("heard", "target", "t")}
        return out
