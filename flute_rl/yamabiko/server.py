"""UNO Q: one process owns the MCU link and takes commands from the PC (JSON lines over TCP).

    python3 scripts/yamabiko_server.py [--port 8765] [--max-pwm 1.0]

The PC reaches it through USB with ``adb forward tcp:8765 tcp:8765`` (flute_rl/yamabiko/remote.py does that).
Every request is one JSON object on one line, ``{"id": 1, "cmd": "actuator", "pwm": 0.3}``; every reply is
one line, ``{"id": 1, "ok": true, ...}`` or ``{"id": 1, "ok": false, "error": "..."}``.  ``help`` lists the
commands.

Safety: the outputs (actuator, valve, fan) belong to the connection that set them.  They go back to safe
(actuator 0, valve shut, fan off) when that connection closes or sends nothing for ``lease`` seconds
(default 2; remote.py sends a heartbeat).  While the server runs it sends the actuator / valve command every
10 ms, so the firmware's own 100 ms watchdog only fires if the server dies.  ``--max-pwm`` caps the actuator
(``limit`` changes the cap, up to 1.0).

On start the server sets the two GPIO lines arduino-router's unit sets (the MCU does not start its sketch
after a boot without them, and arduino-router is off), checks that mcu/yamabiko_fw answers and flashes
``build_fw`` (compiled on the UNO Q, see docs/yamabiko_real.md) if it does not.
"""
from __future__ import annotations

import base64
import json
import pathlib
import selectors
import socket
import subprocess
import time
import traceback

import numpy as np

from .hw import (FLAG_BUTTON, FLAG_FAN, FLAG_SERVO_SILENT, FLAG_TIMEOUT, FLAG_VALVE, PITCH_FRAME, SR, Link,
                 RealRig, heard_pitch)

STEP_S = 0.01
MOVING_MV = 3          # the current sense (0.1 ohm in the driver's GND leg) at or below this:
                       # the end switch cut it, or nothing is connected to J2
HOME = pathlib.Path("/home/arduino")
FLASH = [str(HOME / ".arduino15/packages/arduino/tools/remoteocd/0.0.4-rc.4/remoteocd"), "upload", "-f",
         str(HOME / ".arduino15/packages/arduino/hardware/zephyr/0.53.1/variants/arduino_uno_q_stm32u585xx/"
                    "flash_sketch.cfg"),
         str(HOME / "yamabiko/build_fw/yamabiko_fw.ino.elf-zsk.bin")]


# What arduino-router's unit does around its start: line 37 low puts the micro in a ready state, line 70 high
# ends the boot animation.  Without them (arduino-router is off) the sketch in flash does not run after a boot.
READY_LINES = ["gpioset", "-c", "/dev/gpiochip1", "-t0", "37=0", "70=1"]


def mcu_ready_lines(log=print):
    try:
        subprocess.run(READY_LINES, check=True, capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"could not set the MCU ready lines: {exc}")


def ask_info(link, timeout=1.0):
    """The firmware's two text lines (INFO ..., IO ...), or [] when it does not answer."""
    link.texts.clear()
    link.send(b"i")
    until = time.monotonic() + timeout
    while time.monotonic() < until and len(link.texts) < 2:
        link.poll(.05)
    return list(link.texts)


def ensure_firmware(link, log=print):
    if any(t.startswith("INFO fw yamabiko_fw") for t in ask_info(link)):
        return "running"
    log("yamabiko_fw does not answer: flashing build_fw")
    subprocess.run(FLASH, check=True, capture_output=True, env={"TMPDIR": "/tmp", "HOME": str(HOME), "PATH": "/usr/bin:/bin"})
    time.sleep(1.0)
    link.drain(.2)
    if any(t.startswith("INFO fw yamabiko_fw") for t in ask_info(link, 2.0)):
        return "flashed"
    raise RuntimeError("yamabiko_fw does not answer even after flashing (is arduino-router holding /dev/ttyHS1?)")


CURRENT_FULL_MV = 20.0   # isense_mv of the plunger running at full PWM (0.1 ohm shunt): the networks' scale
AUDIO_STALL_S = 0.5   # no audio this long while serving: restart the stream (see Server.audio_watch)

class Client:
    def __init__(self, sock, addr):
        self.sock, self.addr = sock, addr
        self.buf = b""
        self.out = bytearray()          # reply bytes the socket has not taken yet (a recording over Wi-Fi)
        self.last_seen = time.monotonic()


class Server:
    """The command loop.  ``link`` is a hw.Link (or anything with its interface, for tests)."""

    def __init__(self, link, host="127.0.0.1", port=8765, max_pwm=1.0, lease=2.0, log=print):
        self.link, self.max_pwm, self.lease, self.log = link, max_pwm, lease, log
        self.sel = selectors.DefaultSelector()
        self.listener = socket.create_server((host, port))
        self.listener.setblocking(False)
        self.port = self.listener.getsockname()[1]
        self.sel.register(self.listener, selectors.EVENT_READ, None)
        self.pwm, self.brake, self.valve = 0.0, False, False
        self.fan_on, self.fan_duty = False, 0.0
        self.owner: Client | None = None
        self.peak_hold, self.peak_seen = 0, None
        self.audio_seen_end, self.audio_seen_t, self.audio_restarts = None, time.monotonic(), 0
        self.jobs = []                     # (client, id, kind, data) finished in the loop
        self.practice = None               # (runtime, valve, target) and the runtime the last practice play used
        self.running = True
        self.next_step = time.monotonic()
        self.panel_out = []                # the touch panel's page, still to send (a few pieces per step)

    # ----- outputs ---------------------------------------------------------------------------------
    def safe(self, why=""):
        if self.pwm or self.valve or self.fan_on or self.brake:
            self.log(f"outputs to safe{': ' + why if why else ''}")
        self.pwm, self.brake, self.valve = 0.0, False, False
        # always: calibrate and play switch the fan on through the link, not through fan_on
        self.link.fan(False, 0.0)
        self.fan_on, self.fan_duty = False, 0.0
        self.link.command(0.0, False)
        self.owner = None
        ses = getattr(self, "step8_session", None)
        if ses is not None and not why.startswith("step8"):    # the owner went away, the server stops, ...
            self._step8_end(ses, why or "safe")

    def take(self, client):
        if self.owner is not None and self.owner is not client:
            raise RuntimeError("another connection is driving the outputs")
        self.owner = client

    # ----- commands -------------------------------------------------------------------------------
    def status(self):
        st = self.link.status
        cents, conf, db = heard_pitch(self.link.audio.latest(PITCH_FRAME))
        out = {"pwm": self.pwm, "brake": self.brake, "valve": self.valve, "fan": self.fan_on, "fan_duty": self.fan_duty,
               "max_pwm": self.max_pwm, "flip": self.link.flip, "mic_db": round(db, 1),
               "pitch_hz": round(440 * 2 ** (cents / 1200), 1) if np.isfinite(cents) else None,
               "pitch_conf": round(conf, 3), "audio_gaps": self.link.audio.gaps, "link_bad": self.link.bad}
        if st is not None:
            # applied_pwm is the firmware's own sign: -pwm when flip is on
            out.update({"mcu_ms": st.ms, "applied_pwm": st.pwm / 1000, "isense_mv": st.isense_mv,
                        "isense_peak_mv": st.isense_peak_mv, "fan_rpm": st.fan_rpm, "fan_resends": self.link.fan_resends, "status_bad": getattr(self.link, "status_bad", 0), "audio_bad": getattr(self.link, "audio_bad", 0), "button_count": st.buttons,
                        "button_held": bool(st.flags & FLAG_BUTTON), "valve_open": bool(st.flags & FLAG_VALVE),
                        "fan_switch": bool(st.flags & FLAG_FAN), "fw_timeout": bool(st.flags & FLAG_TIMEOUT),
                        "servo_answering": not st.flags & FLAG_SERVO_SILENT, "servo_pos": st.servo_pos,
                        "status_age_s": round(time.monotonic() - st.t_rx, 3),
                        # the highest motor current since the previous status request (any client), so a
                        # 20 ms pulse is not missed between polls
                        "isense_peak_hold_mv": max(self.peak_hold, st.isense_peak_mv),
                        "audio_restarts": self.audio_restarts})
            self.peak_hold = 0
        return out

    def handle(self, client, req):
        cmd = req.get("cmd")
        if cmd == "help":
            return {"commands": sorted(name[4:] for name in dir(self) if name.startswith("cmd_"))}
        fn = getattr(self, f"cmd_{cmd}", None)
        if fn is None:
            raise ValueError(f"unknown cmd {cmd!r} (try help)")
        return fn(client, req)

    def cmd_ping(self, client, req):
        return {"t": time.time()}

    def cmd_info(self, client, req):
        return {"lines": ask_info(self.link)}

    def cmd_status(self, client, req):
        return self.status()

    def cmd_panel(self, client, req):
        """The touch panel: show ``page_b64`` (with ``version``) if given, and hand over what it asked for since
        the last call (``events``, each a list of bytes).  Needs no ownership of the outputs."""
        if req.get("page_b64") is not None:              # sent a few pieces per 10 ms step (tick)
            self.panel_out = list(self.link.panel_frames(base64.b64decode(req["page_b64"]), int(req.get("version", 0))))
        events = [list(e) for e in getattr(self.link, "panel_events", [])]
        if events:
            self.link.panel_events.clear()
        return {"events": events}

    def cmd_actuator(self, client, req):
        pwm = float(req.get("pwm", 0.0))
        if abs(pwm) > self.max_pwm + 1e-9:
            raise ValueError(f"|pwm| {abs(pwm)} is over the cap {self.max_pwm} (raise it with limit)")
        self.take(client)
        self.pwm, self.brake = pwm, bool(req.get("brake", False))
        return {"pwm": self.pwm, "brake": self.brake}

    def cmd_limit(self, client, req):
        self.max_pwm = min(max(float(req["max_pwm"]), 0.0), 1.0)
        self.link.limit(self.max_pwm)
        if abs(self.pwm) > self.max_pwm:
            self.pwm = float(np.clip(self.pwm, -self.max_pwm, self.max_pwm))
        return {"max_pwm": self.max_pwm}

    def cmd_valve(self, client, req):
        self.take(client)
        self.valve = bool(req.get("open", False))
        return {"valve": self.valve}

    def cmd_valve_positions(self, client, req):
        self.link.valve_positions(int(req["open"]), int(req["closed"]), int(req.get("move_ms", 300)))
        return {}

    def cmd_fan(self, client, req):
        self.take(client)
        self.fan_on, self.fan_duty = bool(req.get("on", False)), float(np.clip(req.get("duty", .7), 0, 1))
        self.link.fan(self.fan_on, self.fan_duty)
        return {"fan": self.fan_on, "duty": self.fan_duty}

    def cmd_stop(self, client, req):
        if self.owner is not None and self.owner is not client and not req.get("force", False):
            raise RuntimeError("another connection is driving the outputs (force: true to stop anyway)")
        self.safe("stop")
        return {}

    def cmd_mic(self, client, req):
        audio = self.link.audio
        have = 0 if audio.base is None else audio.end - audio.base
        n = min(int(round(float(req.get("window_s", PITCH_FRAME / SR)) * SR)), have)
        if n < 64:
            raise RuntimeError("no audio from the MCU yet")
        x = audio.latest(n)
        cents, conf, db = heard_pitch(self.link.audio.latest(PITCH_FRAME))
        spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x))))
        lo = max(1, int(100 * len(x) / SR))
        return {"rms_db": round(20 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-9)), 1),
                "peak_db": round(20 * np.log10(max(float(np.abs(x).max()), 1e-9)), 1),
                "fft_peak_hz": round((int(np.argmax(spec[lo:])) + lo) * SR / len(x), 1),
                "pitch_hz": round(440 * 2 ** (cents / 1200), 1) if np.isfinite(cents) else None,
                "pitch_conf": round(conf, 3)}

    def cmd_record(self, client, req):
        seconds = float(req.get("seconds", 1.0))
        if not 0 < seconds <= 30:
            raise ValueError("seconds must be in (0, 30]")
        start = self.link.audio.end
        self.jobs.append((client, req.get("id"), "record", (start, start + int(round(seconds * SR)))))
        return None                                       # answered by the loop when the audio is in

    def cmd_audio_mark(self, client, req):
        """The microphone's sample index now: ``audio_span`` from it later reads what came since."""
        return {"index": int(self.link.audio.end), "sr": SR}

    def cmd_audio_span(self, client, req):
        """Samples from ``start`` (an ``audio_mark`` index) to ``stop`` (default: now), at most 60 s."""
        start = int(req["start"])
        stop = int(req.get("stop") or self.link.audio.end)
        if not 0 <= stop - start <= 60 * SR:
            raise ValueError("a span of 0..60 s")
        pcm = self.link.audio.span(start, stop)
        return {"pcm16_b64": base64.b64encode(pcm.astype("<i2").tobytes()).decode(), "sr": SR, "stop": stop}

    def buttons(self):
        """The board button's press count (None before the first status from the MCU)."""
        st = self.link.status
        return None if st is None else int(st.buttons)

    def cmd_calibrate(self, client, req):
        from .calibration import calibrate_real
        self.take(client)
        rig = self._rig(req)
        rig.ear = self._ear(req)                              # step5: the same ear as the play
        self.fan_on, self.fan_duty = True, float(req.get("fan", .7))
        self.link.fan(True, self.fan_duty)
        try:
            for _ in range(int(round(float(req.get("warmup_s", 3.0)) / STEP_S))):   # fan spin-up, valve shut
                rig.step(0.0, False)
            record = calibrate_real(rig, max_pwm=float(req.get("max_pwm", self.max_pwm)),
                                    sweep=float(req.get("sweep", 1.0)), homing_seconds=float(req.get("homing_seconds", 1.3)),
                                    plan=str(req.get("plan", "default")), max_cents=req.get("max_cents"))
        finally:
            self.safe("calibration done")
        drew = max(rig.log["isense_peak_mv"] or [0])
        if drew <= MOVING_MV:                            # the plunger never moved: the record is worthless
            raise RuntimeError(f"the actuator drew no current (peak {drew} mV over the whole run, 0.1 ohm shunt): "
                               "is the motor connected to J2?")
        out = req.get("out")
        if out:
            pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **record)
        valid = record["0/valid"][0]
        heard = record["0/heard"][0][valid]
        return {"steps": int(valid.size), "voiced": int(valid.sum()), "late_steps": rig.late_steps, "out": out,
                "pitch_cents": [float(heard.min()), float(heard.max())] if valid.any() else None}

    def cmd_play(self, client, req):
        from .residual_numpy import runtime_for
        self.take(client)
        # practice: the same runtime (and so its song memory) is kept for the next play of the same target
        key = (req["runtime"], req.get("valve_runtime"), req["target"])
        practising = bool(req.get("practice")) and self.practice is not None and self.practice[0] == key
        if practising:
            runtime = self.practice[1]
        else:
            runtime = runtime_for(dict(np.load(req["runtime"])))
            if req.get("valve_runtime"):               # a separate valve network beside the actuator's
                from .residual_numpy import WithValve
                runtime = WithValve(runtime, dict(np.load(req["valve_runtime"])))
        self.practice = (key, runtime) if req.get("practice") else None
        target = np.load(req["target"])
        cents, voice = target["cents"].astype(np.float64), target["voice"].astype(bool)
        rig = self._rig(req)
        rig.ear = self._ear(req)                              # step3: the ear network instead of YIN
        # the button's count before anything moves: a press during the fan's warm-up or the homing stops the
        # play too (taken after them, a press there was missed and pressed again, and the spare press then
        # started the next play)
        pressed = self.buttons() if req.get("stop_on_button") else None

        def pressed_now():
            return pressed is not None and self.buttons() not in (None, pressed)
        self.fan_on, self.fan_duty = True, float(req.get("fan", .7))
        self.link.fan(True, self.fan_duty)
        # the fan spins up with the valve shut (no sound) before the first note; the steps keep the
        # firmware's 100 ms command watchdog fed
        for _ in range(int(round(float(req.get("warmup_s", 3.0)) / STEP_S))):
            if pressed_now():
                break
            rig.step(0.0, False)
        # heard above this is the flute overblowing, not a position the twin knows: count it as not heard
        max_cents = float(req.get("max_cents", cents[voice].max() + 250 if voice.any() else np.inf))
        errors, records = [], {}
        try:
            shift = float(req.get("shift_cents", 0.0))   # today's offset, measured by cmd_tune
            cents = cents + shift
            max_cents += shift
            self_home = getattr(runtime, "self_home", False)
            if self_home:
                # every actuator command from the network: it gets a rest before the song (the target held
                # at its first note, voice off) to home the plunger and open the valve itself
                lead = int(round(float(req.get("lead_seconds", 1.6)) / STEP_S))
                cents = np.r_[np.full(lead, cents[0]), cents]
                voice = np.r_[np.zeros(lead, bool), voice]
            stopped = False
            for play in range(int(req.get("repeats", 1))):
                if stopped:
                    break
                rig.resync()
                if not self_home:
                    for _ in range(int(round(float(req.get("homing_seconds", 1.3)) / STEP_S))):
                        if pressed_now():
                            break                               # the first step of the song stops it
                        rig.step(-1.0, False)
                if play == 0 and req.get("relative", False) and "shift_cents" not in req:
                    # a relative melody copy: sound the home note, and move the whole target by how far the
                    # flute sounds from the twin's home today (the plunger stays pressed home meanwhile)
                    heard_home = []
                    for k in range(int(round(float(req.get("listen_seconds", .8)) / STEP_S))):
                        h = float(rig.step(-.3, True)["heard"][0])
                        if k * STEP_S > .3 and np.isfinite(h) and h <= max_cents:
                            heard_home.append(h)
                    rig.step(0.0, False)
                    if len(heard_home) >= 10:
                        shift = float(np.clip(np.median(heard_home) - runtime.cents_at(0.0), -150, 150))
                        cents = cents + shift
                        max_cents += shift
                runtime.prepare(cents, voice, keep_song_memory=play > 0 or practising)
                pwm_log, heard_log, valid_log, valve_log = [], [], [], []
                audio_start = self.link.audio.end
                for t in range(len(cents)):
                    if pressed_now():                           # the board button (or the panel's stop)
                        stopped = True
                        self.log("play stopped by the button")
                        break
                    pwm, valve = runtime.command(t)
                    h = float(rig.step(pwm, valve)["heard"][0]); ok = bool(np.isfinite(h)) and h <= max_cents
                    if self_home:
                        runtime.observe(h if ok else 0.0, ok, max(rig.log["isense_mv"][-1], 0) / CURRENT_FULL_MV)
                    else:
                        runtime.observe(h if ok else 0.0, ok)
                    valve_log.append(bool(valve))
                    pwm_log.append(pwm); heard_log.append(h if ok else 0.0); valid_log.append(ok)
                heard, valid = np.array(heard_log), np.array(valid_log)
                n = len(heard)                                  # shorter when the button stopped it
                mask = valid & voice[:n]
                errors.append(float(np.abs(heard[mask] - cents[:n][mask]).mean()) if mask.any() else None)
                records.update({f"{play}/pwm": np.array(pwm_log, np.float32)[None],
                                f"{play}/heard": heard.astype(np.float32)[None], f"{play}/valid": valid[None],
                                f"{play}/valve": np.array(valve_log, np.float32)[None],
                                f"{play}/target_cents": cents[:n].astype(np.float32)[None], f"{play}/target_voice": voice[:n][None],
                                f"{play}/pcm": self.link.audio.span(audio_start, self.link.audio.end)})
        finally:
            self.safe("play done")
        out = req.get("out")
        if out:
            pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, count=len(errors), shift_cents=shift, sr=SR, **records)
        return {"heard_error_cents": errors, "late_steps": rig.late_steps, "out": out, "shift_cents": shift,
                "stopped": stopped, "practised": practising,
                # a step learns from practice with a song memory (nn_slot) or the previous play's record (nn_prev)
                "song_memory": bool(getattr(getattr(runtime, "act", runtime), "nn_slot", 0)
                                    or getattr(getattr(runtime, "act", runtime), "nn_prev", False))}

    # ----- step8 / step8p: one object run inside the loop every 10 ms ------------------------------------
    # The object (flute_rl/yamabiko/step8.py) hears the microphone's last 20 ms itself and gives the PWM, the
    # valve and the fan.  It runs in the server's own 10 ms step, so the connection that started it can still
    # send "finish" (the listening ends: play what was heard) and "stop" while it runs.  The board's button
    # stops it (it stops everything).  The object is kept for the next start (the song and the actuator's record
    # of its last play: "again" is practice) and made anew when the networks asked for change.

    def cmd_step8_start(self, client, req):
        """``start``: "listen" or "again"; the runtimes' paths (ear_runtime, memory_runtime, runtime,
        valve_runtime, heads); ``shift_cents``; ``out`` (where the play's record goes); ``max_seconds``;
        ``clip_pcm16_b64`` (optional, 16 kHz): a recorded whistle heard in place of the microphone while it
        listens, the listening ended by itself when the clip ends (to compare versions on the same whistle);
        ``end_on_silence_s`` (optional): the listening ends by itself once the whistle has sounded for
        ``min_voiced_s`` (0.3 s) and then nothing voiced was heard for that long; ``listen_only``: the session
        ends when the listening ends (the song held, nothing played), "again" plays it."""
        from .step8 import Step8
        self.take(client)
        key = tuple(req.get(k) for k in ("ear_runtime", "memory_runtime", "runtime", "valve_runtime", "heads", "key_practice", "graph"))
        held = getattr(self, "step8_held", None)
        if (held is None or held[0] != key) and req.get("graph"):     # the whole step8 as one ONNX graph (step8p8 on)
            from .step8_onnx import Step8Graph
            held = (key, Step8Graph(req["graph"]))
            self.step8_held = held
        elif held is None or held[0] != key:
            from .ear_nn import Ear
            load = lambda path: dict(np.load(path))            # noqa: E731
            held = (key, Step8(Ear(load(req["ear_runtime"])), load(req["memory_runtime"]), load(req["runtime"]),
                               load(req["valve_runtime"]), load(req["heads"]),
                               key_practice=load(req["key_practice"]) if req.get("key_practice") else None))
            self.step8_held = held
        s8 = held[1]
        again = req.get("start", "listen") == "again"
        if again and (s8.memory is None or s8.memory.n < 10):
            raise ValueError("no song held: listen first")
        if s8.mode != 0:
            s8.mode = 0                                         # a session cut off before: start from idle
        self.link.start()
        self.step8_session = {
            "s8": s8, "shift": float(req.get("shift_cents", 0.0)), "out": req.get("out"),
            "until": time.monotonic() + float(req.get("max_seconds", 150.0)),
            "input": (0, 1) if again else (1, 0), "pressed": self.buttons(), "fan": None, "modes": [],
            "stopped": None, "audio_start": None, "late": 0,
            "listen_out": req.get("listen_out"), "listen_start": None, "listen_saved": False,
            "silence_s": float(req["end_on_silence_s"]) if req.get("end_on_silence_s") and not again else None,
            "min_voiced_s": float(req.get("min_voiced_s", .3)), "voiced": 0, "quiet": 0,
            "listen_only": bool(req.get("listen_only")) and not again,
            "clip": (np.frombuffer(base64.b64decode(req["clip_pcm16_b64"]), "<i2")
                     if req.get("clip_pcm16_b64") and not again else None), "clip_pos": 320,
            "log": {k: [] for k in ("heard", "valid", "target_cents", "target_voice", "pwm", "valve")}}
        self.step8_result = None
        return {"started": True, "start": "again" if again else "listen"}

    def cmd_step8_finish(self, client, req):
        """The listening ends: the object plays what it heard (as the button of step8 did)."""
        ses = getattr(self, "step8_session", None)
        if ses is None:
            raise ValueError("step8 is not running")
        if ses["s8"].mode == 1:
            ses["input"] = (1, 0)
            ses["finish"] = True
        return {"mode": ("idle", "listen", "play")[ses["s8"].mode]}

    def cmd_step8_stop(self, client, req):
        ses = getattr(self, "step8_session", None)
        if ses is not None:
            self._step8_end(ses, "stop")
        return {"stopped": ses is not None}

    def cmd_step8_status(self, client, req):
        """While it runs: mode, plays, the play head; once it ended: ``result`` (once)."""
        ses = getattr(self, "step8_session", None)
        if ses is not None:
            s8 = ses["s8"]
            return {"active": True, "mode": ("idle", "listen", "play")[s8.mode], "plays": int(s8.plays),
                    "listened_steps": int(s8.memory.n) if s8.memory is not None else 0,
                    "t": len(ses["log"]["pwm"])}
        result, self.step8_result = getattr(self, "step8_result", None), None
        return {"active": False, "result": result}

    def _step8_step(self):
        """One 10 ms step of the running object (called by tick, in place of the plain command)."""
        ses = self.step8_session
        s8 = ses["s8"]
        if time.monotonic() > ses["until"]:
            return self._step8_end(ses, "time")
        b, d = ses["input"]
        ses["input"] = (0, 0)
        now = self.buttons()
        if ses["pressed"] is not None and now not in (None, ses["pressed"]):
            self.log("step8 stopped by the board button")
            return self._step8_end(ses, "button")
        frame = self.link.audio.latest(320)
        clip = ses["clip"]
        if clip is not None and (s8.mode == 1 or (b and s8.mode == 0)):   # listening to the recorded whistle
            if ses["clip_pos"] <= len(clip):
                frame = clip[ses["clip_pos"] - 320:ses["clip_pos"]]
                ses["clip_pos"] += 160
            elif s8.mode == 1 and not ses.get("clip_done"):
                ses["clip_done"] = True
                ses["input"] = (1, 0)                    # the clip has ended: finish listening (next step)
                frame = np.zeros(320, np.int16)
            else:
                frame = np.zeros(320, np.int16)
        if ses["listen_only"] and s8.mode == 1 and ses.get("finish"):
            return self._step8_end(ses, "listened")      # the song is held; nothing played (step8_start "again")
        out = s8.tick(frame, button=b, double=d, shift=ses["shift"])
        ses["modes"].append(out["mode"])
        if ses["silence_s"] and out["mode"] == "listen" and "voiced" in out:
            if out["voiced"]:
                ses["voiced"], ses["quiet"] = ses["voiced"] + 1, 0
            else:
                ses["quiet"] += 1
            if ses["voiced"] * .01 >= ses["min_voiced_s"] and ses["quiet"] * .01 >= ses["silence_s"]:
                ses["silence_s"] = None
                ses["input"], ses["finish"] = (1, 0), True     # finish listening on the next step
        self._step8_listened(ses, out["mode"])
        fan = round(float(out["fan"]), 2) if out["mode"] == "play" else 0.0
        ses["fan_sent"] = ses.get("fan_sent", 0) + 1
        if fan != ses["fan"] or (fan > .05 and ses["fan_sent"] >= 50):   # again every 0.5 s while on: the
            self.fan_on, self.fan_duty = fan > .05, fan                   # firmware's watchdog switches it off
            self.link.fan(fan > .05, fan)
            ses["fan"], ses["fan_sent"] = fan, 0
        self.pwm, self.valve, self.brake = float(out["pwm"]), bool(out["valve"]), False
        self.link.command(self.pwm, self.valve, False)
        if "t" in out:
            if ses["audio_start"] is None:
                ses["audio_start"] = self.link.audio.end
            log = ses["log"]
            h = out.get("heard", (float("nan"), False))
            tc, tv = out["target"]
            log["heard"].append(h[0] if h[1] else 0.0); log["valid"].append(bool(h[1]))
            log["target_cents"].append(tc); log["target_voice"].append(tv)
            log["pwm"].append(out["pwm"]); log["valve"].append(out["valve"])
        if out["mode"] == "idle" and len(ses["modes"]) > 1:
            self._step8_end(ses, None)

    def _step8_listened(self, ses, mode):
        """The whistle it listened to, saved as the whistle copy saves one (data for the ear and the memory)."""
        if mode == "listen" and ses["listen_start"] is None:
            ses["listen_start"] = self.link.audio.end
        elif mode != "listen" and ses["listen_start"] is not None and not ses["listen_saved"] and ses["listen_out"]:
            ses["listen_saved"] = True
            pcm = self.link.audio.span(ses["listen_start"], self.link.audio.end)
            if len(pcm) > SR // 2:
                try:
                    pathlib.Path(ses["listen_out"]).parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(ses["listen_out"], pcm=pcm, sr=SR)
                except OSError as exc:
                    self.log(f"step8: could not save the whistle: {exc}")

    def _step8_end(self, ses, why):
        """The object is idle again (or stopped): outputs to safe, the play's record written, the result kept."""
        self.step8_session = None
        self._step8_listened(ses, "idle")
        ses["s8"].mode = 0
        self.safe(f"step8 {why or 'done'}")
        log = ses["log"]
        heard, valid = np.array(log["heard"], np.float32), np.array(log["valid"], bool)
        tc, tv = np.array(log["target_cents"], np.float32), np.array(log["target_voice"], bool)
        m = valid & tv
        out_path = ses["out"] if len(heard) else None
        if out_path:
            pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_path, count=1, shift_cents=ses["shift"], sr=SR, **{
                "0/heard": heard[None], "0/valid": valid[None], "0/target_cents": tc[None], "0/target_voice": tv[None],
                "0/pwm": np.array(log["pwm"], np.float32)[None], "0/valve": np.array(log["valve"], np.float32)[None],
                "0/pcm": self.link.audio.span(ses["audio_start"], self.link.audio.end)
                if ses["audio_start"] else np.zeros(0, np.int16)})
        s8 = ses["s8"]
        if why == "listened":
            why = None
        self.step8_result = {"played": bool(len(heard)), "plays": int(s8.plays), "stopped": why,
                             "listened_steps": int(s8.memory.n) if s8.memory is not None else 0,
                             "heard_error_cents": float(np.abs(heard[m] - tc[m]).mean()) if m.any() else None,
                             "out": out_path, "shift_cents": ses["shift"], "modes": sorted(set(ses["modes"]))}

    def cmd_tune(self, client, req):
        """Today's flute: the home note and one sweep out to the far end and back at ``pwm`` (the end switch
        cuts the current).  Returns the heard track, the home and top pitch, and ``shift_cents``: how far the
        home note sounds from the runtime's twin (plays take it as ``shift_cents``)."""
        from .residual_numpy import runtime_for
        self.take(client)
        rig = self._rig(req)
        rig.ear = self._ear(req)                              # step5: the same ear as the play
        pressed = self.buttons() if req.get("stop_on_button") else None   # before the warm-up, as cmd_play
        self.fan_on, self.fan_duty = True, float(req.get("fan", .8))
        self.link.fan(True, self.fan_duty)
        pwm = float(req.get("pwm", .6))
        heard, phase = [], []

        def step(command, valve, name):
            if pressed is not None and self.buttons() not in (None, pressed):
                raise RuntimeError("stopped with the button")
            h = float(rig.step(command, valve)["heard"][0])
            heard.append(h if np.isfinite(h) else None); phase.append(name)
            return rig.log["isense_peak_mv"][-1]

        try:
            for _ in range(int(round(float(req.get("warmup_s", 3.0)) / STEP_S))):
                if pressed is not None and self.buttons() not in (None, pressed):
                    raise RuntimeError("stopped with the button")
                rig.step(0.0, False)
            for _ in range(int(round(1.3 / STEP_S))):
                if pressed is not None and self.buttons() not in (None, pressed):
                    raise RuntimeError("stopped with the button")
                rig.step(-1.0, False)
            for _ in range(80):
                step(-.3, True, "home")
            drew = 0
            for direction, name in ((1, "out"), (-1, "in")):
                moving = False                          # the current seen on this run: only then does its end
                for k in range(500):                    # 5 s at most; the end switch cuts the current
                    peak = step(direction * pwm, True, name)
                    drew = max(drew, peak)
                    moving = moving or peak > MOVING_MV
                    if k > 30 and moving and 0 <= peak <= MOVING_MV:
                        break                           # the end switch cut it: this way is done
                for _ in range(30):
                    step(0.0, True, name + "_end")
        finally:
            self.safe("tune done")
        if drew <= MOVING_MV:                            # no current at all: without this the run ends at once
            raise RuntimeError(f"the actuator drew no current (peak {drew} mV over the whole run, 0.1 ohm shunt): "
                               "is the motor connected to J2?")
        home = [h for h, p in zip(heard, phase) if p == "home" and h is not None][20:]
        if len(home) < 10:
            raise RuntimeError("the home note was not heard: is the flute sounding?")
        home_cents = float(np.median(home))
        top = [h for h, p in zip(heard, phase) if p == "out_end" and h is not None]
        sweep = [h for h, p in zip(heard, phase) if p in ("out", "in") and h is not None]
        twin_home = home_cents
        if req.get("runtime"):
            try:
                twin_home = float(runtime_for(dict(np.load(req["runtime"]))).cents_at(0.0))
            except (TypeError, KeyError):              # a sound-only step's runtime holds no twin: no shift
                pass
        return {"heard": [None if h is None else round(h, 1) for h in heard], "phase": phase,
                "home_cents": home_cents, "top_cents": float(np.median(top)) if top else None,
                "sweep_max_cents": float(np.percentile(sweep, 98)) if sweep else None,
                "shift_cents": float(np.clip(home_cents - twin_home, -150, 150))}

    @staticmethod
    def _ear(req):
        """The ear a request asks for: None for YIN, or an ear_nn.Ear with ``ear="nn"`` and ``ear_runtime``."""
        kind = req.get("ear", "yin")
        if kind == "yin":
            return None
        if kind != "nn":
            raise ValueError(f"unknown ear {kind!r} (yin or nn)")
        from .ear_nn import Ear
        return Ear(dict(np.load(req["ear_runtime"])))

    def _rig(self, req):
        rig = RealRig(self.link, flip=bool(req.get("flip", False)), max_pwm=min(float(req.get("max_pwm", self.max_pwm)),
                                                                                self.max_pwm))
        rig.start()
        return rig

    # ----- loop -----------------------------------------------------------------------------------
    def reply(self, client, rid, ok, payload=None, error=None):
        msg = {"id": rid, "ok": ok}
        if ok:
            msg.update(payload or {})
        else:
            msg["error"] = error
        client.out += (json.dumps(msg) + "\n").encode()
        self.flush(client)

    def flush(self, client):
        """Send what the socket takes now; the rest waits for EVENT_WRITE, so the 10 ms loop never blocks."""
        try:
            while client.out:
                n = client.sock.send(client.out[:262144])
                del client.out[:n]
        except (BlockingIOError, InterruptedError):
            pass
        except OSError:
            self.drop(client)
            return
        try:
            self.sel.modify(client.sock, selectors.EVENT_READ | (selectors.EVENT_WRITE if client.out else 0), client)
        except (KeyError, ValueError):
            pass

    def drop(self, client):
        try:
            self.sel.unregister(client.sock)
        except (KeyError, ValueError):
            pass
        client.sock.close()
        if self.owner is client:
            self.safe("connection closed")

    def accept(self):
        sock, addr = self.listener.accept()
        sock.setblocking(False)
        client = Client(sock, addr)
        self.sel.register(sock, selectors.EVENT_READ, client)

    def read(self, client):
        try:
            data = client.sock.recv(65536)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            data = b""
        if not data:
            self.drop(client)
            return
        client.last_seen = time.monotonic()
        client.buf += data
        while b"\n" in client.buf:
            line, client.buf = client.buf.split(b"\n", 1)
            if not line.strip():
                continue
            rid = None
            try:
                req = json.loads(line)
                rid = req.get("id")
                result = self.handle(client, req)
                if result is not None:
                    self.reply(client, rid, True, result)
            except Exception as exc:      # noqa: BLE001  (every error goes back to the caller)
                self.reply(client, rid, False, error=f"{type(exc).__name__}: {exc}")
                if not isinstance(exc, (ValueError, RuntimeError, KeyError)):
                    self.log(traceback.format_exc())

    def finish_jobs(self):
        for job in list(self.jobs):
            client, rid, kind, (start, stop) = job
            if self.link.audio.end >= stop:
                self.jobs.remove(job)
                pcm = self.link.audio.span(start, stop)
                self.reply(client, rid, True, {"sr": SR, "samples": int(pcm.size),
                                               "pcm16_b64": base64.b64encode(pcm.astype("<i2").tobytes()).decode()})

    def tick(self):
        for key, events in self.sel.select(timeout=0):
            if key.data is None:
                self.accept()
                continue
            if events & selectors.EVENT_WRITE:
                self.flush(key.data)
            if events & selectors.EVENT_READ and key.data.sock.fileno() >= 0:
                self.read(key.data)
        if self.owner is not None and time.monotonic() - self.owner.last_seen > self.lease:
            self.safe(f"no message for {self.lease} s")
        now = time.monotonic()
        if now >= self.next_step:
            if getattr(self, "step8_session", None) is not None:
                self._step8_step()                              # step8 runs: it gives the command
            else:
                self.link.command(self.pwm, self.valve, self.brake)
            if self.panel_out:                                  # the panel's page: one piece per step (three
                self.link.send(self.panel_out.pop(0))           # back to back lost pieces in the MCU)
            self.next_step = max(self.next_step + STEP_S, now - STEP_S)
        self.link.poll(max(0.0, min(.002, self.next_step - time.monotonic())))
        st = self.link.status
        if st is not None and st.t_rx != self.peak_seen:
            self.peak_seen = st.t_rx
            self.peak_hold = max(self.peak_hold, st.isense_peak_mv)
        self.audio_watch(now)
        self.finish_jobs()

    def audio_watch(self, now):
        """Restart the stream when no audio came for AUDIO_STALL_S.  The command bytes have no framing, so
        one lost byte can make the firmware read a data byte as 'X' (stop streaming): pwm 0.6 is 0x0258,
        and 0x58 is 'X'.  Recordings waiting on the old stream are answered with an error."""
        a = self.link.audio
        if a.end != self.audio_seen_end:
            self.audio_seen_end, self.audio_seen_t = a.end, now
            return
        if now - self.audio_seen_t < AUDIO_STALL_S:
            return
        self.audio_restarts += 1
        self.log(f"no audio for {AUDIO_STALL_S} s: restarting the stream ({self.audio_restarts})")
        self.link.start()
        self.audio_seen_end, self.audio_seen_t = None, now
        for client, rid, kind, _ in self.jobs:
            self.reply(client, rid, False, error="RuntimeError: the audio stream restarted")
        self.jobs.clear()

    def serve(self):
        self.link.limit(self.max_pwm)
        self.link.start()
        self.log(f"yamabiko server on port {self.port}, max pwm {self.max_pwm}, lease {self.lease} s"
                 + (", ACTUATOR SIGN FLIPPED" if self.link.flip else ""))
        try:
            while self.running:
                self.tick()
        finally:
            self.safe("server stopping")
            self.link.stop()

    def close(self):
        for key in list(self.sel.get_map().values()):
            key.fileobj.close()
        self.sel.close()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 lets the PC connect over Wi-Fi without adb (no authentication: trusted LAN only)")
    ap.add_argument("--dev", default="/dev/ttyHS1")
    ap.add_argument("--max-pwm", type=float, default=1.0)
    ap.add_argument("--lease", type=float, default=2.0)
    ap.add_argument("--no-flash", action="store_true", help="do not flash build_fw when the firmware is silent")
    ap.add_argument("--wait", type=float, default=0.0, help="keep trying to open the link this long (at boot)")
    ap.add_argument("--flip", action="store_true",
                    help="reverse the actuator's sign for a motor wired the other way round (or YAMABIKO_FLIP=1)")
    args = ap.parse_args(argv)
    until = time.monotonic() + args.wait
    while True:
        try:
            link = Link(args.dev, flip=True if args.flip else None)   # None: YAMABIKO_FLIP decides
            break
        except OSError as exc:              # e.g. arduino-router still holds /dev/ttyHS1
            if time.monotonic() >= until:
                raise SystemExit(f"cannot open {args.dev}: {exc} (stop arduino-router)")
            print(f"cannot open {args.dev} yet: {exc}", flush=True)
            time.sleep(5)
    mcu_ready_lines()
    time.sleep(.5)
    if not args.no_flash:
        print(f"firmware: {ensure_firmware(link)}", flush=True)
    server = Server(link, host=args.host, port=args.port, max_pwm=args.max_pwm, lease=args.lease,
                    log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
    try:
        server.serve()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        link.close()
