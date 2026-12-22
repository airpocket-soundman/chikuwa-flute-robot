"""The real Yamabiko No.1 rig, driven through the MCU firmware (mcu/yamabiko_fw) from the UNO Q's Linux side.

`RealRig.step(pwm, valve)` has the same meaning as `Rig.step` of the simulator for one rig: it sends the
command, waits for the end of the 10 ms control step and returns what was heard. So the controllers of
control.py run on the real rig unchanged, and the logs of the real rig have the same shape as the
simulator's (for scripts/yamabiko_fit.py).

What the simulator knows and the real rig does not: the plunger position and the true pitch. `out["x"]` is
NaN, `out["cents"]` / `out["sounding"]` are what was heard. The delay from the sound to `heard` is whatever
the real chain adds (MCU, link, the pitch window); nothing is added here.

Needs numpy (Debian: `sudo apt install python3-numpy`). The firmware owns Serial1 (/dev/ttyHS1):
arduino-router must be stopped.
"""
from __future__ import annotations

import json
import binascii
import os
import select
import struct
import time
from dataclasses import dataclass, replace

import numpy as np

from ..pitch import yin_frame
from ..sim import DT, hz_to_cents

SR = 16000             # stream rate of the firmware [Hz]
CMD_SYNC = 0xA5        # first byte of every command frame to the firmware
MAGIC = b"\xa5\x5a"     # a packet with an 8-bit sum (firmware before 2026-12-10)
MAGIC_CRC = b"\xa5\x5b" # a packet with a CRC-16 (binascii.crc_hqx, init 0xFFFF)
CMD_SYNC_CRC = 0xA6    # a command frame with a CRC-16 (that firmware takes both)
PITCH_FRAME = 320      # 20 ms window for the pitch heard at each step
PITCH_FMIN, PITCH_FMAX = 300.0, 4000.0   # the first rig's home sounds 400..421 Hz
RMS_GATE_DB = -60.0    # quieter windows count as silence (the room is about -64 dBFS)
STATUS = struct.Struct("<IIHHHBBhhH")
STATUS_STEPPER = struct.Struct("<IIHHHBBhhHh")   # a firmware built with ACT_STEPPER: act_pos at the end
FLAG_BUTTON, FLAG_VALVE, FLAG_FAN, FLAG_TIMEOUT, FLAG_SERVO_SILENT = 1, 2, 4, 8, 16
FLAG_HOMED, FLAG_HOMING = 32, 64                # the stepper only


@dataclass
class Status:
    ms: int
    frame48: int
    isense_mv: int
    isense_peak_mv: int
    fan_rpm: int
    buttons: int
    flags: int
    pwm: int
    servo_pos: int
    cmd_age_ms: int
    t_rx: float
    act_pos: int | None = None      # the stepper: 0..1000 of the stroke, -1 before home; None: the DC actuator


def next_packet(b):
    """The first whole packet in ``b``: ((type, payload) or None, bytes used, bytes skipped as bad, crc?).
    A5 5A ... sum(u8) is the old firmware's packet, A5 5B ... crc(u16) the new one's (CRC-16/CCITT-FALSE of
    type, len and payload).  Bytes before a packet, and a packet that fails its check, count as bad."""
    i, bad = 0, 0
    while True:
        j = b.find(SYNC_BYTE, i)
        if j < 0:
            keep = 1 if len(b) and b[-1] == 0xA5 else 0
            return None, len(b) - keep, bad + max(0, len(b) - keep - i), False
        bad += j - i
        i = j
        if len(b) < i + 5:
            return None, i, bad, False
        kind = b[i + 1]
        n = b[i + 3] | (b[i + 4] << 8)
        if kind not in (0x5A, 0x5B) or n > 4096:
            bad += 1
            i += 1
            continue
        tail = 2 if kind == 0x5B else 1
        if len(b) < i + 5 + n + tail:
            return None, i, bad, False
        body = bytes(b[i + 2:i + 5 + n])
        if kind == 0x5B:
            ok = binascii.crc_hqx(body, 0xFFFF) == (b[i + 5 + n] | (b[i + 6 + n] << 8))
        else:
            ok = (sum(body) & 0xFF) == b[i + 5 + n]
        if not ok:
            bad += 1
            i += 1
            continue
        return (chr(body[0]), body[3:]), i + 5 + n + tail, bad, kind == 0x5B


SYNC_BYTE = bytes([0xA5])


class Audio:
    """The 16 kHz stream, kept whole (gaps filled with zeros), indexed by the firmware's sample index."""

    def __init__(self, seconds: float = 900.0):
        self.buf = np.zeros(int(seconds * SR), np.int16)
        self.reset()

    def reset(self) -> None:
        """Forget the stream (the firmware numbers the samples from 0 again after every 'S')."""
        self.base = None      # sample index of buf[0]
        self.end = 0          # one past the newest sample (sample index)
        self.gaps = 0

    def add(self, first: int, samples: np.ndarray) -> None:
        n = len(samples)
        if n == 0:
            return            # nothing to keep (an empty piece must not move the end on its own)
        if self.base is not None and (first < self.end - n or first - self.end > len(self.buf) // 2):
            # the index went back (the stream was restarted) or jumped further ahead than the buffer could
            # bridge: start again from this piece (2026-12-10: a jump left `end` past the buffer and the next
            # piece's shift copied nothing, "could not broadcast ... (0,) into (7200000,)", the server died)
            self.reset()
        if self.base is None:
            self.base = first
            self.end = first
        if first > self.end:
            self.gaps += 1
        i0, i1 = first - self.base, first - self.base + n
        if i1 > len(self.buf):  # full: keep the newest half, this piece included
            half = len(self.buf) // 2
            shift = i1 - half
            keep = min(max(0, (self.end - self.base) - shift), half)
            self.buf[:keep] = self.buf[shift:shift + keep]
            self.buf[keep:] = 0   # what follows is a gap until written (the stream is kept with zeros there)
            self.base += shift
            i0, i1 = first - self.base, first - self.base + n
        if i0 >= 0:
            self.buf[i0:i1] = samples
        else:                 # older than the buffer: keep the part that still fits
            self.buf[:i1] = samples[-i0:]
        self.end = max(self.end, first + n)

    def latest(self, n: int) -> np.ndarray:
        """The newest n samples as floats in [-1, 1)."""
        if self.base is None or self.end - self.base < n:
            return np.zeros(n)
        i1 = self.end - self.base
        return self.buf[i1 - n:i1].astype(float) / 32768.0

    def span(self, start: int, stop: int) -> np.ndarray:
        """Samples [start, stop) by sample index, as int16 (zeros where not kept)."""
        out = np.zeros(max(0, stop - start), np.int16)
        if self.base is None:
            return out
        a, b = max(start, self.base), min(stop, self.end)
        if b > a:
            out[a - start:b - start] = self.buf[a - self.base:b - self.base]
        return out


class Link:
    """The firmware's packet link (see the protocol at the top of mcu/yamabiko_fw/yamabiko_fw.ino).

    ``flip`` reverses the actuator's sign on its way to the firmware, for a motor wired the other way round
    (2026-12-09: the plunger's own connector could not be turned round, so the sign is turned here instead).
    This is the one place the sign is flipped -- every command of the server and of RealRig goes through
    :meth:`command` -- and ``YAMABIKO_FLIP=1`` in the environment sets it for anything that opens a link.
    """

    def __init__(self, dev: str = "/dev/ttyHS1", baud: int = 921600, flip: bool | None = None):
        import fcntl  # Linux only; the rest of this module also loads on the PC
        import termios
        self.fd = os.open(dev, os.O_RDWR | os.O_NOCTTY)
        fcntl.ioctl(self.fd, termios.TIOCEXCL)  # nobody else (arduino-router) may open it while we have it
        attr = termios.tcgetattr(self.fd)
        attr[0] = attr[1] = attr[3] = 0
        attr[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attr[4] = attr[5] = getattr(termios, f"B{baud}")
        attr[6][termios.VMIN] = 1
        attr[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attr)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        self.buf = bytearray()
        self.bad = 0
        self.crc_link = False                   # the firmware sends A5 5B packets with a CRC-16 (and takes A6)
        self.audio = Audio()
        self.status: Status | None = None
        self.status_bad = 0                     # status packets dropped as corrupt (see _take_status)
        self.audio_bad, self._au_rejects = 0, 0  # audio pieces dropped as corrupt (see _take_audio)
        self._btn_stable: int | None = None     # the board button's press count, once confirmed
        self._btn_cand, self._btn_n, self._st_rejects = None, 0, 0
        self.texts: list[str] = []
        self.panel_events: list[bytes] = []     # what the touch panel asked for ('U' packets)
        self.fan_wanted = (False, 0.0)          # the fan as last asked for (``fan``)
        self.fan_resent_at = 0.0
        self.fan_resends = 0                    # times the fan was switched on again (it had been switched off)
        self.flip = (os.environ.get("YAMABIKO_FLIP", "") not in ("", "0")) if flip is None else bool(flip)

    def close(self) -> None:
        os.close(self.fd)

    # ---- commands
    def send(self, data: bytes) -> None:
        """One command, framed for yamabiko_fw: A6, the command and its payload, their CRC-16 -- once the
        firmware showed it has the CRC (its packets come as A5 5B); before that A5 ... and the 8-bit sum."""
        if self.crc_link:
            frame = bytes([CMD_SYNC_CRC]) + data + struct.pack("<H", binascii.crc_hqx(data, 0xFFFF))
        else:
            frame = bytes([CMD_SYNC]) + data + bytes([sum(data) & 0xFF])
        while frame:
            frame = frame[os.write(self.fd, frame):]

    def start(self) -> None:
        self.send(b"S")
        self.audio.reset()            # a packet of the old stream still on its way resets it again (Audio.add)

    def stop(self) -> None:
        self.send(b"X")

    def command(self, pwm: float, valve: bool, brake: bool = False) -> None:
        """``pwm`` as the control asks for it: + raises the pitch.  With ``flip`` the firmware gets -pwm."""
        if self.flip:
            pwm = -float(pwm)
        p = int(round(max(-1.0, min(1.0, float(pwm))) * 1000.0))
        self.send(b"C" + struct.pack("<hB", p, (1 if valve else 0) | (2 if brake else 0)))
        self.keep_fan()

    def move(self, position: float, valve: bool) -> None:
        """The stepper: where the plunger is to stand, 0 (home, the low end) .. 1 of the stroke.  Send it every
        control step in place of ``command``; the firmware ignores the place until home has been found."""
        p = int(round(max(0.0, min(1.0, float(position))) * 1000.0))
        self.send(b"M" + struct.pack("<HB", p, 1 if valve else 0))
        self.keep_fan()

    def home(self) -> None:
        """The stepper: find home by driving into the low stop.  Sent once; then ``move(0, False)`` every
        control step (ignored until home is found) keeps the 100 ms watchdog from breaking it off."""
        self.send(b"H")

    def stepper_limits(self, stroke: int = 0, vel: int = 0, accel: int = 0) -> None:
        """Stroke [microsteps], top speed [microsteps/s], acceleration [microsteps/s per ms]; 0 keeps one."""
        self.send(b"Z" + struct.pack("<HHH", stroke, vel, accel))

    def fan(self, on: bool, duty: float) -> None:
        self.fan_wanted = (bool(on), float(duty))
        self.send(b"F" + struct.pack("<BH", 1 if on else 0, int(round(max(0.0, min(1.0, duty)) * 1000))))

    def keep_fan(self) -> None:
        """The fan on again if the firmware switched it off.  When no command comes for 100 ms (the UNO Q's
        Python stalls now and then) the firmware stops everything; the next command brings the actuator and the
        valve back, but the fan stays off until it is asked for again: the step8 loop asked every 0.5 s, the
        array plays only at their start, and the air stopped in the middle of plays (2026-11-27)."""
        on, duty = self.fan_wanted
        st = self.status
        if not on or st is None or st.flags & FLAG_FAN:
            return
        now = time.monotonic()
        if now - self.fan_resent_at >= .05:           # the status comes every 10 ms: not again before it shows
            self.fan_resent_at = now
            self.fan_resends += 1
            self.send(b"F" + struct.pack("<BH", 1, int(round(max(0.0, min(1.0, duty)) * 1000))))

    def valve_positions(self, open_pos: int, closed_pos: int, move_ms: int) -> None:
        self.send(b"K" + struct.pack("<HHH", open_pos, closed_pos, move_ms))

    @staticmethod
    def panel_frames(page: bytes, version: int) -> list:
        """The commands that show ``page`` on the touch panel: 32-byte pieces into the MCU's spare page, then
        the switch to it.  The server sends a few every 10 ms step (sent at once, a page with its graph held the
        commands up ~100 ms, the firmware's watchdog stopped the fan and nothing switched it on again)."""
        frames = []
        for off in range(0, len(page), 32):
            piece = page[off:off + 32]
            frames.append(b"U" + struct.pack("<H", off) + piece + bytes(32 - len(piece)))
        frames.append(b"V" + struct.pack("<HH", len(page), version & 0xFFFF))
        return frames

    def panel(self, page: bytes, version: int) -> None:
        """All of panel_frames at once, paced (tests and tools; the server spreads them over its steps)."""
        for frame in self.panel_frames(page, version):
            self.send(frame)
            time.sleep(.002)          # sent back to back, the pieces overran the MCU's receive buffer

    def limit(self, max_pwm: float) -> None:
        self.send(b"L" + struct.pack("<H", int(round(max(0.0, min(1.0, max_pwm)) * 1000))))

    # ---- receiving
    def _packet(self):
        typ_payload, used, bad, crc = next_packet(self.buf)
        self.bad += bad
        del self.buf[:used]
        if crc:
            self.crc_link = True
        return typ_payload

    def poll(self, timeout: float) -> None:
        """Take in everything that arrives within `timeout` seconds (returns early once something came)."""
        if not select.select([self.fd], [], [], max(0.0, timeout))[0]:
            return
        self.buf += os.read(self.fd, 65536)
        t = time.monotonic()
        while (p := self._packet()) is not None:
            typ, payload = p
            if typ == "A":
                _, first = struct.unpack_from("<HI", payload)
                self._take_audio(first, np.frombuffer(payload[6:], np.int16))
            elif typ == "Y" and len(payload) == STATUS.size:
                self._take_status(Status(*STATUS.unpack(payload), t))
            elif typ == "Y" and len(payload) == STATUS_STEPPER.size:
                *fields, act_pos = STATUS_STEPPER.unpack(payload)
                self._take_status(Status(*fields, t, act_pos))
            elif typ == "T":
                self.texts.append(payload.decode(errors="replace"))
            elif typ == "U":
                self.panel_events.append(payload)

    def _take_audio(self, first: int, samples: np.ndarray) -> None:
        """Keep an audio piece unless its sample index is far from where the stream is (a corrupt piece that got
        through the checksum: its index had jumped by millions and the stream was thrown away with it).  A new
        stream (after 'S' the firmware counts from 0) is taken at once; after 50 pieces in a row far from the
        stream it is taken as restarted as well."""
        a = self.audio
        if a.base is not None and abs(first - a.end) > SR and first >= SR and self._au_rejects < 50:
            # (an index within the first second is a new stream, after 'S': taken at once, Audio.add restarts)
            self._au_rejects += 1
            self.audio_bad += 1
            return
        self._au_rejects = 0
        a.add(first, samples)

    BUTTON_CONFIRM = 3      # status packets (10 ms apart) in a row that must show a new press count

    def _take_status(self, st: Status) -> None:
        """Keep a status packet unless it is a corrupt one that got through the one-byte checksum.

        2026-12-10: with the link dropping ~1000 bytes a second, now and then a corrupt 'Y' packet passed the
        checksum with another press count, and the server and the page took it for the board button: a
        recording stopped in the middle of the whistle ("step8 stopped by the board button", 12 times in a
        quarter of an hour).  A status whose MCU clock does not follow the last one's is dropped (after 50 in a
        row the clock is taken as restarted), and a new press count counts only once it came BUTTON_CONFIRM
        times in a row (a real press stays; a press arrives 30 ms later)."""
        last = self.status
        if last is not None:
            dt_ms = (st.t_rx - last.t_rx) * 1000.0
            if not (0 <= st.ms - last.ms <= dt_ms + 250.0) and self._st_rejects < 50:
                self._st_rejects += 1
                self.status_bad += 1
                return
        self._st_rejects = 0
        if self._btn_stable is None:
            self._btn_stable = st.buttons
        elif st.buttons == self._btn_stable:
            self._btn_cand, self._btn_n = None, 0
        elif st.buttons == self._btn_cand:
            self._btn_n += 1
            if self._btn_n >= self.BUTTON_CONFIRM:
                self._btn_stable, self._btn_cand, self._btn_n = st.buttons, None, 0
        else:
            self._btn_cand, self._btn_n = st.buttons, 1
        if st.buttons != self._btn_stable:
            st = replace(st, buttons=self._btn_stable)
        self.status = st

    def drain(self, seconds: float) -> None:
        until = time.monotonic() + seconds
        while (left := until - time.monotonic()) > 0:
            self.poll(left)


HIGHPASS_HZ = 250.0    # the fan at 80 % rumbles at 50..110 Hz, 16 dB under the flute: enough to fail YIN


def highpass(x: np.ndarray, sr: int = SR, cutoff: float = HIGHPASS_HZ) -> np.ndarray:
    """The window without its content below ``cutoff`` (FFT bins zeroed; NumPy only, for the UNO Q)."""
    spectrum = np.fft.rfft(x - x.mean())
    spectrum[:int(np.ceil(cutoff * len(x) / sr))] = 0.0
    return np.fft.irfft(spectrum, len(x))


def heard_pitch(x: np.ndarray, sr: int = SR) -> tuple[float, float, float]:
    """(cents or NaN, YIN confidence, level [dBFS]) of one window."""
    rms = float(np.sqrt(np.mean(x * x)))
    db = 20.0 * np.log10(max(rms, 1e-9))
    if db < RMS_GATE_DB:
        return float("nan"), 0.0, db
    f0, conf = yin_frame(highpass(x, sr), sr, PITCH_FMIN, PITCH_FMAX)
    return (float(hz_to_cents(f0)) if np.isfinite(f0) else float("nan")), conf, db


class RealRig:
    """One real rig with the step interface of the simulator's Rig (arrays of shape (1,))."""

    LOG_KEYS = ("t_step", "pwm", "valve", "heard", "conf", "level_db", "isense_mv", "isense_peak_mv",
                "fan_rpm", "servo_pos", "sample", "late_ms")

    def __init__(self, link: Link, flip: bool = False, max_pwm: float = 1.0, pitch_enabled: bool = True):
        self.link, self.max_pwm, self.pitch_enabled = link, max_pwm, pitch_enabled
        if flip:                                 # the sign lives in the link, so one flip cannot undo another
            link.flip = True
        self.ear = None   # an ear_nn.Ear to hear with instead of YIN (step3)
        self.t_next = None
        self.late_steps = 0
        self.log = {k: [] for k in self.LOG_KEYS}
        self.t0 = None

    def start(self) -> None:
        self.link.limit(self.max_pwm)
        self.link.start()
        until = time.monotonic() + 2.0
        while self.link.audio.base is None and time.monotonic() < until:
            self.link.poll(0.05)
        if self.link.audio.base is None:
            raise RuntimeError("no audio from the MCU: is mcu/yamabiko_fw flashed and arduino-router stopped?")
        self.link.drain(0.1)                     # the first 20 ms after a restart are unsettled
        self.t_next = time.monotonic() + DT
        self.t0 = time.monotonic()

    @property
    def flip(self) -> bool:
        return self.link.flip

    def send(self, pwm: float, valve: bool) -> None:
        self.link.command(pwm, valve)

    def step(self, pwm, valve) -> dict:
        p = float(np.asarray(pwm).reshape(-1)[0])
        v = bool(np.asarray(valve).reshape(-1)[0])
        self.send(p, v)
        while (left := self.t_next - time.monotonic()) > 0:
            self.link.poll(left)
        late = -left
        if late > DT:                            # fell behind by a whole step: start counting afresh
            self.late_steps += 1
            self.t_next = time.monotonic()
        self.t_next += DT
        if self.pitch_enabled and self.ear is not None:
            frame = self.link.audio.latest(PITCH_FRAME)
            cents, conf = self.ear.hear(frame)
            db = 20.0 * np.log10(max(float(np.sqrt(np.mean(frame * frame))), 1e-9))
            if db < RMS_GATE_DB:
                cents = float("nan")
        elif self.pitch_enabled:
            cents, conf, db = heard_pitch(self.link.audio.latest(PITCH_FRAME))
        else:
            # E2E path: the raw 16 kHz PCM is consumed directly by the model.
            # Skipping YIN also leaves more of the 10 ms control budget for inference.
            cents, conf, db = float("nan"), 0.0, float("nan")
        st = self.link.status
        row = {"t_step": time.monotonic() - self.t0, "pwm": p, "valve": v, "heard": cents, "conf": conf,
               "level_db": db, "isense_mv": st.isense_mv if st else -1, "isense_peak_mv": st.isense_peak_mv if st else -1,
               "fan_rpm": st.fan_rpm if st else -1, "servo_pos": st.servo_pos if st else -1,
               "sample": self.link.audio.end, "late_ms": 1000.0 * late}
        for k in self.LOG_KEYS:
            self.log[k].append(row[k])
        h = np.array([cents])
        return {"x": np.array([np.nan]), "cents": h, "sounding": np.isfinite(h), "overblown": np.zeros(1, bool),
                "measured": h, "heard": h}

    def resync(self) -> None:
        """Restart the step clock (after waiting outside the control loop)."""
        self.t_next = time.monotonic() + DT

    def safe(self) -> None:
        """Plunger stopped, air shut."""
        try:
            self.link.command(0.0, False)
        except OSError:
            pass


class SessionLog:
    """Everything of one run on the real rig, saved as one .npz that scripts/yamabiko_fit.py reads.

    Per step: the RealRig log plus the schedule (target, aim, homing, song) and the controller's name.
    The audio of the whole run is kept too, so the pitch can be estimated again offline."""

    def __init__(self, meta: dict):
        self.meta = dict(meta)
        self.rows: dict[str, list] = {"target": [], "aim": [], "homing": [], "song": [], "sched_valve": []}
        self.whistles: list[np.ndarray] = []

    def add_step(self, target: float, aim: float, homing: bool, song: int, sched_valve: bool) -> None:
        for k, v in (("target", target), ("aim", aim), ("homing", homing), ("song", song), ("sched_valve", sched_valve)):
            self.rows[k].append(v)

    def save(self, path, rig: RealRig) -> None:
        arrays = {k: np.asarray(v) for k, v in rig.log.items()}
        arrays.update({k: np.asarray(v) for k, v in self.rows.items()})
        s = arrays["sample"]
        if len(s):
            start = int(s[0]) - PITCH_FRAME
            arrays["audio"] = rig.link.audio.span(start, int(s[-1]))
            arrays["audio_start"] = np.array(start)
        for i, w in enumerate(self.whistles):
            arrays[f"whistle_{i}"] = w
        meta = {**self.meta, "late_steps": rig.late_steps, "audio_gaps": rig.link.audio.gaps, "link_bad": rig.link.bad,
                "sr": SR, "dt": DT, "pitch_frame": PITCH_FRAME}
        np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def hold(rig: RealRig, log: "SessionLog", seconds: float, valve: bool = False, song: int = -1) -> None:
    """Plunger stopped (pwm 0) for a while, still stepping and logging (fan noise, rests between songs)."""
    for _ in range(int(round(seconds / DT))):
        rig.step(0.0, valve)
        log.add_step(float("nan"), float("nan"), False, song, valve)


def play_song(rig: RealRig, ctrl, sched, k: int, log: SessionLog, first: bool, explore=None) -> None:
    """One song on the real rig, stepped like session.run_session: homing (plunger out, valve shut), then
    the controller. `first`: the controller is begun here (power on); later songs keep its state.
    `explore(pwm) -> pwm` perturbs the controller's command (data collection); the controller is told
    what was actually sent."""
    if first:
        ctrl.begin(sched, rig)
    else:
        ctrl.sched = sched
    ctrl.song_start(k)
    for t in range(sched.T):
        home = bool(sched.homing[t])
        if home:
            pwm, valve = np.full(1, -1.0), np.zeros(1, bool)
        else:
            pwm = np.asarray(ctrl.act(t), dtype=float).reshape(1)
            if explore is not None:
                pwm = np.clip(explore(pwm), -1.0, 1.0)
            valve = sched.valve[:, t]
        out = rig.step(pwm, valve)
        ctrl.update(t, pwm, out)
        if home and (t + 1 == sched.T or not sched.homing[t + 1]):
            ctrl.homed()
        log.add_step(float(sched.target[0, t]), float(sched.aim[0, t]), home, k, bool(sched.valve[0, t]))
