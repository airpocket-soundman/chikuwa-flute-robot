"""NumPy runtime of the twin skeleton + neural residual performer (UNO Q).

The UNO Q has no PyTorch.  This module replays :class:`ResidualTwinPerformer`
with plain NumPy: the closed-tube motor model of the twin, the pitch
observer and PD skeleton, the anticipation planner, the residual network and
the time-indexed song memory.  ``export`` writes everything a rig needs into
one ``.npz`` (network weights, the fitted twin, the controller constants);
``Runtime`` plays a target track one 10 ms step at a time:

    runtime.prepare(cents, voice)          # once per song (keeps the song memory on a repeat)
    pwm, valve = runtime.command(t)        # before the step
    runtime.observe(heard, valid)          # after the step, with what was heard

It matches the PyTorch performer to floating-point precision (see the test).
"""
from __future__ import annotations

import math

import numpy as np

from .features import PITCH_CENTER, PITCH_SCALE, PREV_LOOK, SONG_LOOKAHEAD, WINDOW, looks

A4 = 440.0
SPAN = 6


def _linear(name, module):
    return {f"{name}.w": module.weight.detach().cpu().numpy().astype(np.float32),
            f"{name}.b": module.bias.detach().cpu().numpy().astype(np.float32)}


def export(model, twin, row: int = 0):
    """Weights + one rig's twin + constants of ``model`` as a dict of arrays."""
    plant, det = model.plant, model.skeleton
    cfg, dcfg, pcfg = model.config, det.config, plant.config
    arrays = {}
    for index, layer in enumerate(model.planner):
        if hasattr(layer, "weight"):
            arrays.update(_linear(f"planner.{index}", layer))
    arrays.update({"cell.w_ih": model.cell.weight_ih.detach().cpu().numpy().astype(np.float32),
                   "cell.w_hh": model.cell.weight_hh.detach().cpu().numpy().astype(np.float32),
                   "cell.b_ih": model.cell.bias_ih.detach().cpu().numpy().astype(np.float32),
                   "cell.b_hh": model.cell.bias_hh.detach().cpu().numpy().astype(np.float32)})
    for index, layer in enumerate(model.head):
        if hasattr(layer, "weight"):
            arrays.update(_linear(f"head.{index}", layer))
    for index, layer in enumerate(model.writer.candidate):
        if hasattr(layer, "weight"):
            arrays.update(_linear(f"writer.candidate.{index}", layer))
    arrays.update(_linear("writer.gate", model.writer.gate))
    twin_values = {}
    for name, value in vars(twin).items():
        if value is not None:
            twin_values[name] = float(value[row])
    arrays["twin"] = np.array([twin_values[name] for name in TWIN_FIELDS], np.float64)
    arrays["constants"] = np.array([
        cfg.hidden, cfg.song_slot, cfg.song_rate, cfg.max_aim_offset, cfg.max_pwm_offset,
        dcfg.kp, dcfg.kd, dcfg.observer_gain, dcfg.observer_velocity_gain, dcfg.anticipation_speed,
        dcfg.anticipation_lag_steps, dcfg.hold_fraction, dcfg.note_threshold_cents, dcfg.homing_steps,
        pcfg.dt, pcfg.stroke_m, pcfg.temp_c, pcfg.effective_length_m, pcfg.min_length_m, pcfg.deadband,
        pcfg.max_velocity_strokes_s, 1.0 if pcfg.flute_model == "closed_tube" else 0.0,
        pcfg.low_cents, pcfg.pitch_span_cents, pcfg.feature_center, pcfg.feature_scale,
        pcfg.kinetic_deadband_ratio, pcfg.hold_u], np.float64)
    return arrays


TWIN_FIELDS = ("torque_gain", "torque_tau_s", "inertia", "coulomb_friction", "viscous_friction",
               "max_velocity_strokes_s", "flute_offset_cents", "flute_scale", "tube_offset_m", "temp_offset_c",
               "deadband", "hearing_delay_steps")
CONSTANTS = ("hidden", "song_slot", "song_rate", "max_aim_offset", "max_pwm_offset", "kp", "kd", "observer_gain",
             "observer_velocity_gain", "anticipation_speed", "anticipation_lag_steps", "hold_fraction",
             "note_threshold_cents", "homing_steps", "dt", "stroke_m", "temp_c", "effective_length_m",
             "min_length_m", "deadband", "max_velocity_strokes_s", "closed_tube", "low_cents", "pitch_span_cents",
             "feature_center", "feature_scale", "kinetic_deadband_ratio", "hold_u")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def period_ms(cents):
    return 1000.0 / (A4 * 2.0 ** (cents / 1200.0))


class Runtime:
    def __init__(self, arrays):
        self.a = {k: np.asarray(v) for k, v in arrays.items()}
        self.c = dict(zip(CONSTANTS, self.a["constants"].tolist()))
        self.c.setdefault("feature_center", PITCH_CENTER)     # runtimes exported before the field existed
        self.c.setdefault("feature_scale", PITCH_SCALE)
        self.c.setdefault("kinetic_deadband_ratio", 1.0)
        self.c.setdefault("hold_u", .01)
        self.center, self.scale = self.c["feature_center"], self.c["feature_scale"]
        self.song = None
        if "twin" not in self.a:          # a twin-free network's file: no twin, no motor model (NNRuntime)
            self.t = None
            return
        self.t = dict(zip(TWIN_FIELDS, self.a["twin"].tolist()))
        c, t = self.c, self.t
        self.hidden, self.slot = int(c["hidden"]), int(c["song_slot"])
        self.delay = int(min(max(t["hearing_delay_steps"], 0), SPAN - 1))
        self.heard_index = SPAN - 1 - self.delay
        self.band = min(t["deadband"] + .03, .6)
        # Flute coefficients of the twin: T(x) = a - b x in ms.
        a0 = period_ms(self.cents_at(0.0)); self.coef_a = a0; self.coef_b = max(a0 - period_ms(self.cents_at(1.0)), .2)
        self.ratio = t["max_velocity_strokes_s"] / c["max_velocity_strokes_s"]
        self.song = None

    # ----- twin physics ------------------------------------------------------
    def cents_at(self, position):
        c, t = self.c, self.t
        if c["closed_tube"] < .5:
            return c["low_cents"] + c["pitch_span_cents"] * position * t["flute_scale"] + t["flute_offset_cents"]
        speed = 331.3 + .606 * (c["temp_c"] + t["temp_offset_c"])
        length = max(c["effective_length_m"] + t["tube_offset_m"] - position * c["stroke_m"], c["min_length_m"])
        return 1200.0 * math.log2(speed / (4.0 * length) / A4) + t["flute_offset_cents"]

    def model_step(self, pwm):
        """One step of the twin's motor model (the same equations as the simulator)."""
        c, t = self.c, self.t
        pwm = min(max(pwm, -1.0), 1.0)
        if c["deadband"] > 0:
            band = t["deadband"]
            ratio = c["kinetic_deadband_ratio"]
            if ratio != 1.0:
                band *= ratio + (1.0 - ratio) * math.exp(-(self.velocity / .02) ** 2)
            pwm = math.copysign(max(abs(pwm) - band, 0.0) / (1.0 - band), pwm)
        alpha = min(c["dt"] / t["torque_tau_s"], 1.0)
        self.torque += alpha * (t["torque_gain"] * pwm - self.torque)
        friction = t["coulomb_friction"] * math.tanh(self.velocity / .015) + t["viscous_friction"] * self.velocity
        acceleration = (self.torque - friction) / t["inertia"]
        vmax = t["max_velocity_strokes_s"]
        self.velocity = min(max(self.velocity + c["dt"] * acceleration, -vmax), vmax)
        raw = self.position + c["dt"] * self.velocity
        self.position = min(max(raw, 0.0), 1.0)
        if (raw <= 0.0 and self.velocity < 0.0) or (raw >= 1.0 and self.velocity > 0.0):
            self.velocity = 0.0

    # ----- planning ----------------------------------------------------------
    def anticipate(self, aim, voice):
        c = self.c
        x = np.clip((self.coef_a - period_ms(aim)) / self.coef_b, 0.0, 1.0)
        result = aim.copy()
        starts, anchor = [0], float(aim[0])
        for i in range(1, len(aim)):
            if abs(float(aim[i]) - anchor) > c["note_threshold_cents"]:
                starts.append(i); anchor = float(aim[i])
        bounds = starts + [len(aim)]
        medians = [float(np.median(aim[bounds[k]:bounds[k + 1]])) for k in range(len(starts))]
        positions = [min(max((self.coef_a - period_ms(m)) / self.coef_b, 0.0), 1.0) for m in medians]
        steps_per_stroke = 1.0 / (c["anticipation_speed"] * self.ratio * c["dt"])
        for k in range(1, len(starts)):
            onset = starts[k]
            lead = int(round(c["anticipation_lag_steps"] + abs(positions[k] - positions[k - 1]) * steps_per_stroke))
            earliest = starts[k - 1] + int(c["hold_fraction"] * (onset - starts[k - 1]))
            result[max(earliest, onset - lead):onset] = medians[k]
        return result

    def prepare(self, cents, voice, keep_song_memory=True):
        """Set the target track (cents (T,), voice bool (T,)).  Call before each play."""
        self.cents = np.asarray(cents, np.float64); self.voice = np.asarray(voice, bool)
        steps = len(self.cents)
        upcoming, last = self.cents.copy(), float(self.cents[-1])
        for i in range(steps - 1, -1, -1):
            last = float(self.cents[i]) if self.voice[i] else last
            upcoming[i] = last
        self.aim = self.anticipate(upcoming, self.voice)
        if not (keep_song_memory and self.song is not None and self.song.shape[0] == steps):
            self.song = np.zeros((steps, self.slot), np.float32)
        # homing leaves the model pressed against the home stop
        self.position, self.velocity, self.torque = 0.0, 0.0, -self.t["torque_gain"]
        self.fast = np.zeros(self.hidden, np.float32)
        self.heard, self.valid, self.pwm = 0.0, False, 0.0
        self.x_history = np.zeros(SPAN); self.voice_history = np.zeros(SPAN, bool)
        self.step_index = 0

    # ----- one control step --------------------------------------------------
    def _window(self, t):
        steps = len(self.cents)
        ids = [min(t + k, steps - 1) for k in WINDOW]
        return np.concatenate([(self.cents[ids] - self.center) / self.scale, self.voice[ids].astype(np.float64)])

    def _read(self, t):
        steps = len(self.cents)
        return np.concatenate([self.song[min(t + k, steps - 1)] for k in SONG_LOOKAHEAD]).astype(np.float64)

    def _mlp(self, name, x, layers):
        for index in layers[:-1]:
            x = silu(self.a[f"{name}.{index}.w"] @ x + self.a[f"{name}.{index}.b"])
        index = layers[-1]
        return self.a[f"{name}.{index}.w"] @ x + self.a[f"{name}.{index}.b"]

    def command(self, t):
        c = self.c
        read = self._read(t)
        base_aim = min(max((self.coef_a - period_ms(self.aim[t])) / self.coef_b, 0.0), 1.0)
        planner_in = np.concatenate([self._window(t), read, [base_aim, self.position]])
        x_cmd = min(max(base_aim + c["max_aim_offset"] * math.tanh(self._mlp("planner", planner_in, (0, 2, 4))[0]), 0.0), 1.0)
        u = min(max(c["kp"] * (x_cmd - self.position) - c["kd"] * self.velocity, -1.0), 1.0)
        pwm_det = math.copysign(self.band + (1 - self.band) * abs(u), u) if abs(u) > c["hold_u"] else 0.0
        heard_n = (self.heard - self.center) / self.scale if self.valid else 0.0
        target_n = (self.cents[t] - self.center) / self.scale
        features = np.array([x_cmd, self.position, self.velocity, heard_n, float(self.valid),
                             (target_n - heard_n) if self.valid else 0.0, float(self.voice[t]), pwm_det, base_aim])
        x = np.concatenate([features, read]).astype(np.float32)
        gi = self.a["cell.w_ih"] @ x + self.a["cell.b_ih"]; gh = self.a["cell.w_hh"] @ self.fast + self.a["cell.b_hh"]
        h = self.hidden
        r = sigmoid(gi[:h] + gh[:h]); z = sigmoid(gi[h:2 * h] + gh[h:2 * h])
        n = np.tanh(gi[2 * h:] + r * gh[2 * h:])
        self.fast = ((1 - z) * n + z * self.fast).astype(np.float32)
        pwm = min(max(pwm_det + c["max_pwm_offset"] * math.tanh(self._mlp("head", self.fast, (0, 2))[0]), -1.0), 1.0)
        self._x_cmd, self.pwm, self._t = x_cmd, pwm, t
        self.model_step(pwm)
        return pwm, bool(self.voice[t])

    def observe(self, heard, valid):
        """What the rig heard after the command of the same step."""
        c, t = self.c, self._t
        self.heard, self.valid = float(heard) if valid else 0.0, bool(valid)
        self.x_history = np.concatenate([self.x_history[1:], [self.position]])
        self.voice_history = np.concatenate([self.voice_history[1:], [self.voice[t]]])
        usable = self.valid and bool(self.voice_history[self.heard_index])
        innovation = ((self.coef_a - period_ms(self.heard)) / self.coef_b - self.x_history[self.heard_index]) if usable else 0.0
        shift = c["observer_gain"] * innovation
        self.position = min(max(self.position + shift, 0.0), 1.0)
        self.velocity += c["observer_velocity_gain"] * innovation / c["dt"]
        self.x_history = np.clip(self.x_history + shift, 0.0, 1.0)
        then = max(0, t - 2)
        heard_n = (self.heard - self.center) / self.scale if self.valid else 0.0
        features = np.array([heard_n, float(self.valid), (self.cents[then] - self.center) / self.scale,
                             float(self.voice[then]), self._x_cmd, self.pwm], np.float32)
        x = np.concatenate([features, self.fast])
        proposal = np.tanh(self._mlp("writer.candidate", np.concatenate([x, self.song[then]]), (0, 2)))
        rate = c["song_rate"] * sigmoid(self.a["writer.gate.w"] @ x + self.a["writer.gate.b"])[0]
        self.song[then] = self.song[then] + rate * (proposal - self.song[then])


# ----- the network-only performer (nn_performer.NNTwinPerformer) -----------------------------------------

def export_nn(model, twin, row=0):
    """NumPy arrays of an NNTwinPerformer: the residual layout's constants and twin (for the motor model and
    the feature range) plus the network under ``nn.``.  Runtime classes: :func:`runtime_for`."""
    from .residual_performer import ResidualTwinPerformer
    arrays = export(ResidualTwinPerformer(model.plant).to(next(model.parameters()).device), twin, row)
    # a twin-free network (it reads the score and what it hears, nothing of a twin) is written without the twin
    keep = ("constants",) if (model.config.twin_free and not model.config.song_slot and not model.config.positions)         else ("twin", "constants")
    arrays = {k: v for k, v in arrays.items() if k in keep}
    arrays.update(_linear("nn.inp", model.inp))
    arrays.update({"nn.cell.w_ih": model.cell.weight_ih.detach().cpu().numpy().astype(np.float32),
                   "nn.cell.w_hh": model.cell.weight_hh.detach().cpu().numpy().astype(np.float32),
                   "nn.cell.b_ih": model.cell.bias_ih.detach().cpu().numpy().astype(np.float32),
                   "nn.cell.b_hh": model.cell.bias_hh.detach().cpu().numpy().astype(np.float32)})
    for index, layer in enumerate(model.head):
        if hasattr(layer, "weight"):
            arrays.update(_linear(f"nn.head.{index}", layer))
    if model.config.song_slot:
        for index, layer in enumerate(model.writer.candidate):
            if hasattr(layer, "weight"):
                arrays.update(_linear(f"nn.writer.candidate.{index}", layer))
        arrays.update(_linear("nn.writer.gate", model.writer.gate))
        arrays["nn.song"] = np.array([model.config.song_slot, model.config.song_rate], np.float64)
    arrays["nn.flags"] = np.array([model.config.valve, model.config.current, model.config.self_home], np.float64)
    arrays["nn.inputs"] = np.array([model.config.positions, model.config.twin_free], np.float64)
    arrays["nn.prev_play"] = np.array(int(model.config.prev_play))
    arrays["nn.tick"] = np.array(int(model.config.tick))          # 10 ms steps per network step (old files: 1)
    arrays["nn.raw_rests"] = np.array(int(model.config.raw_rests))  # the score's rests as recalled (old files: held)
    if model.config.record_keys:                                   # the practice record as a holographic memory
        arrays["nn.record_freqs"] = model.record_f.detach().cpu().numpy().astype(np.float64)
    if model.config.rig_memory:
        for index, layer in enumerate(model.rigmem.candidate):
            if hasattr(layer, "weight"):
                arrays.update(_linear(f"nn.rigmem.candidate.{index}", layer))
        arrays.update(_linear("nn.rigmem.gate", model.rigmem.gate))
        arrays["nn.rig"] = np.array([model.config.rig_memory, model.config.rig_rate], np.float64)
    return arrays


class NNRuntime(Runtime):
    """NNTwinPerformer on NumPy: the same calls as Runtime (prepare, command, observe, cents_at)."""

    def __init__(self, arrays):
        super().__init__(arrays)
        self.nn_hidden = self.a["nn.cell.w_hh"].shape[1]
        self.nn_slot, self.nn_rate = ((int(self.a["nn.song"][0]), float(self.a["nn.song"][1])) if "nn.song" in self.a
                                      else (0, 0.0))
        flags = self.a["nn.flags"] if "nn.flags" in self.a else np.zeros(3)
        self.nn_valve, self.nn_current, self.self_home = (bool(f) for f in flags)
        if "nn.inputs" in self.a:                  # written since step7
            self.nn_positions, self.nn_twin_free = bool(self.a["nn.inputs"][0]), bool(self.a["nn.inputs"][1])
            self.nn_positions = self.nn_positions and not self.nn_twin_free
        else:
            self.nn_positions = (self.a["nn.inp.w"].shape[1] - len(SONG_LOOKAHEAD) * self.nn_slot
                                 - (1 if self.nn_current else 0)) == 2 * len(WINDOW) + 9
            self.nn_twin_free = False
        self.current = 0.0
        self.song = None
        self.nn_prev = bool(self.a.get("nn.prev_play", 0))     # practice: the previous play's record
        self.rec = None
        # step7's rig memory: kept across plays (prepare does not clear it), reset_rig() for a new rig
        self.nn_rig, self.nn_rig_rate = ((int(self.a["nn.rig"][0]), float(self.a["nn.rig"][1])) if "nn.rig" in self.a
                                         else (0, 0.0))
        self.rig = np.zeros(self.nn_rig, np.float32)
        # the network's step in 10 ms steps (2: every 20 ms); ``cents``/``voice`` and ``t`` count its steps
        self.tick = int(self.a["nn.tick"]) if "nn.tick" in self.a else 1
        self.window, self.prev_look = looks(WINDOW, self.tick), looks(PREV_LOOK, self.tick)
        self.song_look = looks(SONG_LOOKAHEAD, self.tick)
        # the practice record as a holographic memory (nn.record_freqs): R (3, 2K) written every step, the previous
        # play's R read at the look-ahead's instants; else a table read exactly
        self.record_f = np.asarray(self.a["nn.record_freqs"], np.float64) if "nn.record_freqs" in self.a else None

    def record_code(self, steps):
        f = self.record_f
        angle = 2 * np.pi * np.asarray(steps, np.float64)[:, None] * (.01 * self.tick) * f[None]
        return np.concatenate([np.cos(angle), np.sin(angle)], 1) / np.sqrt(len(f))

    def prepare(self, cents, voice, keep_song_memory=True):
        self.cents = np.asarray(cents, np.float64); self.voice = np.asarray(voice, bool)
        self.position, self.velocity = 0.0, 0.0
        self.torque = 0.0 if (self.self_home or self.t is None) else -self.t["torque_gain"]
        self.current = 0.0
        self.fast = np.zeros(self.nn_hidden, np.float32)
        self.heard, self.valid, self.pwm = 0.0, False, 0.0
        if self.nn_slot and not (keep_song_memory and self.song is not None and self.song.shape[0] == len(self.cents)):
            self.song = np.zeros((len(self.cents), self.nn_slot), np.float32)
        if self.nn_prev:
            steps = len(self.cents)
            same = keep_song_memory and self.rec is not None and len(self.rec["err"]) == steps
            self.prev = self.rec if same else {"err": np.zeros(steps), "valid": np.zeros(steps), "pwm": np.zeros(steps)}
            self.prev_has = 1.0 if same else 0.0
            self.rec = {"err": np.zeros(steps), "valid": np.zeros(steps), "pwm": np.zeros(steps)}
            if self.record_f is not None:                 # the holographic record: this play's R from zero
                K2 = 2 * len(self.record_f)
                self.prev_R = self.rec_R if (same and getattr(self, "rec_R", None) is not None) else np.zeros((3, K2))
                self.rec_R = np.zeros((3, K2))

    def command(self, t):
        steps = len(self.cents)
        ids = [min(t + k, steps - 1) for k in self.window]
        heard_n = (self.heard - self.center) / self.scale * self.valid
        gap = ((self.cents[t] - self.center) / self.scale - heard_n) * self.valid
        now = [heard_n, float(self.valid), gap, self.pwm] + ([] if self.nn_twin_free else [self.position, self.velocity])
        x = np.concatenate([(self.cents[ids] - self.center) / self.scale, self.voice[ids].astype(np.float64),
                            now + [float(self.voice[t])]]
                           + ([[self.position_for(self.cents[t]),
                                self.position_for(self.heard) * self.valid if self.valid else 0.0]] if self.nn_positions else [])
                           + ([self.song[[min(t + k, steps - 1) for k in self.song_look]].reshape(-1)] if self.nn_slot else [])
                           + (self._prev_features(t) if self.nn_prev else [])
                           + ([[self.current]] if self.nn_current else [])
                           + ([self.rig] if self.nn_rig else [])
                           ).astype(np.float32)
        x = np.tanh(self.a["nn.inp.w"] @ x + self.a["nn.inp.b"])
        gi = self.a["nn.cell.w_ih"] @ x + self.a["nn.cell.b_ih"]; gh = self.a["nn.cell.w_hh"] @ self.fast + self.a["nn.cell.b_hh"]
        h = self.nn_hidden
        r = sigmoid(gi[:h] + gh[:h]); z = sigmoid(gi[h:2 * h] + gh[h:2 * h])
        n = np.tanh(gi[2 * h:] + r * gh[2 * h:])
        self.fast = ((1 - z) * n + z * self.fast).astype(np.float32)
        y = silu(self.a["nn.head.0.w"] @ self.fast + self.a["nn.head.0.b"])
        out = self.a["nn.head.2.w"] @ y + self.a["nn.head.2.b"]
        self.pwm = float(np.tanh(out[0]))
        if self.t is not None:                    # the twin's motor model runs in 10 ms steps (not in a twin-free file)
            for _ in range(self.tick):
                self.model_step(self.pwm)
        self._t = t
        valve = bool(out[1] >= 0.0) if self.nn_valve else bool(self.voice[t])     # sigmoid >= .5
        self.current = abs(self.pwm)              # until observe() hears the real one
        return self.pwm, valve

    def reset_rig(self):
        self.rig = np.zeros(self.nn_rig, np.float32)

    def _write_rig(self):
        t = self._t; then = max(0, t - 2)
        heard_n = (self.heard - self.center) / self.scale * self.valid
        position = 0.0 if self.nn_twin_free else self.position
        feats = np.array([heard_n, float(self.valid), (self.cents[then] - self.center) / self.scale,
                          float(self.voice[then]), position, self.pwm], np.float32)
        x = np.concatenate([feats, self.fast])
        proposal = np.tanh(self._mlp("nn.rigmem.candidate", np.concatenate([x, self.rig]), (0, 2)))
        rate = self.nn_rig_rate * sigmoid(self.a["nn.rigmem.gate.w"] @ x + self.a["nn.rigmem.gate.b"])[0] * float(self.valid)
        self.rig = (self.rig + rate * (proposal - self.rig)).astype(np.float32)

    def _prev_features(self, t):
        steps = len(self.cents)
        look = [min(t + k, steps - 1) for k in self.prev_look]
        if self.record_f is not None:                     # read back from the holographic record
            back = self.prev_R @ self.record_code(look).T                  # (3, looks)
            return [back[0], back[1], back[2], [self.prev_has]]
        return [self.prev["err"][look], self.prev["valid"][look], self.prev["pwm"][look], [self.prev_has]]

    def observe(self, heard, valid, current=None):
        """``current``: the motor current as a fraction of the full-PWM running current (the rig: isense_mv
        / CURRENT_FULL_MV), 0 when an end switch has cut it.  ``valid``: heard or not, or the ear's voicing
        probability (soft hearing, step8r4): every use of the heard pitch is weighted by it."""
        v = float(valid)
        self.heard, self.valid = (float(heard) if v > 0 else 0.0), v
        if self.nn_rig:
            self._write_rig()
        if self.nn_prev and self._t < len(self.rec["err"]):   # this play's record, for the next play (step8 may
            t = self._t                                          # play on past the song's end: not recorded)
            self.rec["err"][t] = ((self.heard - self.cents[t]) / self.scale) * self.valid
            self.rec["valid"][t] = float(self.valid)
            self.rec["pwm"][t] = self.pwm
            if self.record_f is not None:
                self.rec_R += np.outer([self.rec["err"][t], self.rec["valid"][t], self.pwm], self.record_code([t])[0])
        if current is not None:
            self.current = float(current)
        if self.nn_slot:
            t = self._t; then = max(0, t - 2)
            heard_n = (self.heard - self.center) / self.scale * self.valid
            feats = np.array([heard_n, float(self.valid), (self.cents[then] - self.center) / self.scale,
                              float(self.voice[then]), self.position, self.pwm], np.float32)
            x = np.concatenate([feats, self.fast])
            proposal = np.tanh(self._mlp("nn.writer.candidate", np.concatenate([x, self.song[then]]), (0, 2)))
            rate = self.nn_rate * sigmoid(self.a["nn.writer.gate.w"] @ x + self.a["nn.writer.gate.b"])[0]
            self.song[then] = self.song[then] + rate * (proposal - self.song[then])

    def position_for(self, cents):
        """Inverse of cents_at for the twin, clamped to the stroke."""
        c, t = self.c, self.t
        if c["closed_tube"] < .5:
            return min(max((cents - t["flute_offset_cents"] - c["low_cents"]) / (c["pitch_span_cents"] * t["flute_scale"]),
                           0.0), 1.0)
        speed = 331.3 + .606 * (c["temp_c"] + t["temp_offset_c"])
        length = speed / (4.0 * A4 * 2.0 ** ((cents - t["flute_offset_cents"]) / 1200.0))
        return min(max((c["effective_length_m"] + t["tube_offset_m"] - length) / c["stroke_m"], 0.0), 1.0)


def runtime_for(arrays):
    """The runtime class an exported file needs."""
    if "classic.gains" in arrays:                       # the classic deterministic performer (no network)
        from .classic_numpy import ClassicRuntime
        return ClassicRuntime(arrays)
    return NNRuntime(arrays) if "nn.inp.w" in arrays else Runtime(arrays)



# ----- a separate valve network beside the actuator runtime (valve_nn.ValveNN) ------------------------------

def export_valve(model):
    """NumPy arrays of a ValveNN (keys ``valve.*``)."""
    arrays = _linear("valve.inp", model.inp)
    arrays.update({"valve.cell.w_ih": model.cell.weight_ih.detach().cpu().numpy().astype(np.float32),
                   "valve.cell.w_hh": model.cell.weight_hh.detach().cpu().numpy().astype(np.float32),
                   "valve.cell.b_ih": model.cell.bias_ih.detach().cpu().numpy().astype(np.float32),
                   "valve.cell.b_hh": model.cell.bias_hh.detach().cpu().numpy().astype(np.float32)})
    arrays.update(_linear("valve.out", model.out))
    arrays["valve.twin_free"] = np.array(int(model.config.twin_free))
    arrays["valve.tick"] = np.array(int(getattr(model.config, "tick", 1)))
    return arrays


class WithValve:
    """An actuator runtime (Runtime or NNRuntime) and a valve network run side by side: the actuator's PWM,
    the valve network's air.  Same calls as Runtime (prepare, command, observe, cents_at)."""

    def __init__(self, actuator, valve_arrays):
        self.act = actuator
        self.v = {k: np.asarray(x) for k, x in valve_arrays.items()}
        self.hidden = self.v["valve.cell.w_hh"].shape[1]
        self.self_home = getattr(actuator, "self_home", False)
        self.twin_free = bool(self.v.get("valve.twin_free", 0))
        self.tick = int(self.v["valve.tick"]) if "valve.tick" in self.v else 1
        if self.tick != getattr(actuator, "tick", 1):
            raise ValueError(f"the valve network runs every {self.tick} steps, the actuator every {getattr(actuator, 'tick', 1)}")
        self.window = looks(WINDOW, self.tick)

    def cents_at(self, position):
        return self.act.cents_at(position)

    def prepare(self, cents, voice, keep_song_memory=True):
        self.act.prepare(cents, voice, keep_song_memory)
        self.cents = np.asarray(cents, np.float64); self.voice = np.asarray(voice, bool)
        self.h = np.zeros(self.hidden, np.float32)
        self.open = 0.0
        self.heard, self.valid = 0.0, False

    def command(self, t):
        position, velocity = self.act.position, self.act.velocity      # the twin's guess before this step
        pwm, _ = self.act.command(t)
        a = self.act
        steps = len(self.cents)
        ids = [min(t + k, steps - 1) for k in self.window]
        heard_n = (self.heard - a.center) / a.scale * self.valid
        gap = ((self.cents[t] - a.center) / a.scale - heard_n) * self.valid
        x = np.concatenate([(self.cents[ids] - a.center) / a.scale, self.voice[ids].astype(np.float64),
                            [heard_n, float(self.valid), gap, pwm]
                            + ([] if self.twin_free else [position, velocity]) + [self.open]]).astype(np.float32)
        x = np.tanh(self.v["valve.inp.w"] @ x + self.v["valve.inp.b"])
        gi = self.v["valve.cell.w_ih"] @ x + self.v["valve.cell.b_ih"]
        gh = self.v["valve.cell.w_hh"] @ self.h + self.v["valve.cell.b_hh"]
        h = self.hidden
        r = sigmoid(gi[:h] + gh[:h]); z = sigmoid(gi[h:2 * h] + gh[h:2 * h])
        n = np.tanh(gi[2 * h:] + r * gh[2 * h:])
        self.h = ((1 - z) * n + z * self.h).astype(np.float32)
        self.open = float(sigmoid(self.v["valve.out.w"] @ self.h + self.v["valve.out.b"])[0])
        return pwm, self.open >= .5

    def observe(self, heard, valid, *rest):
        v = float(valid)                               # heard or not, or the ear's voicing probability
        self.heard, self.valid = (float(heard) if v > 0 else 0.0), v
        self.act.observe(heard, valid, *rest)
