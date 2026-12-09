"""step8 (first stage, 8a): the whole robot as one object called every 10 ms.

    out = Step8(profile).tick(frame, button)     # frame: the last 320 microphone samples, button: 0 / 1
    out = step8.tick(frame, double=1)            # a double press: play the song heard last again (practice)

Inside, the networks trained in steps 5 to 7 are joined, and two small new ones decide what to do:

  ear (step5)        every frame -> pitch heard, and its hidden code
  memory (step6)     while listening the code is written into W; while playing the score is read back from it
  actuator + valve   (step7) PWM and air from the score read back, the pitch heard and what they did before
  conductor          a tiny MLP: button, double press, "finished", whether a song is held and the mode it
                     chose before -> idle / listen / play, and the fan's duty (the first heads had no double
                     press and no song input: both kinds load)
  end                a small MLP: from how much was written around the play head and whether it sounded,
                     "the song has finished"

Practice (step8p, on step7_practice's actuator): a double press while idle plays the song heard last again,
and the actuator is kept from the play before with its record of that play (where it was off, what it heard,
the PWM it gave), which it reads to play better; listening to a new song starts over.

Nothing between listening and playing is an array: the actuator's look-ahead reads the memory at the instants it
needs (each read once, then kept).  Still rules for now (as the plan says, kept outside the networks first):
the fan's spin-up time and homing before the song (``WARM_STEPS`` with the valve shut, then ``HOMING_STEPS`` at
full reverse), the lead before the first note and the shift measured by calibration.  The safety limits stay
in the server and the firmware.

For the simulator, ``tick(..., heard=(cents, valid))`` replaces the ear's hearing while playing (the simulator
gives the pitch, not the sound, as scripts/yamabiko_compare_sim.py).

``tick`` is still called every 10 ms.  Networks of a longer step (``nn.tick`` 2 in the actuator's file, a memory
of ``mem.step_s`` 0.02: every 20 ms) run on every second call; the call between gives the same PWM and air.  A
press runs them at once (the next run is a step on from it).  The step counts below are in 10 ms steps and are turned into the networks'
steps (the same stretches of time).
"""
from __future__ import annotations

import numpy as np

from .ear_nn import decode
from .features import looks, ticks
from .residual_numpy import WithValve, runtime_for, sigmoid
from .score_memory import MemoryRuntime

IDLE, LISTEN, PLAY = 0, 1, 2
MODES = ("idle", "listen", "play")
LEAD_STEPS, TAIL_STEPS = 60, 60          # as score_from_recording
WARM_STEPS, HOMING_STEPS = 300, 130      # as the server: fan spin-up (valve shut), then homing at full reverse
END_LOOK = (-80, -60, -40, -20, 0, 10, 20, 40, 60, 80, 120)   # instants around the play head the end network reads
KEY_PRACTICE_MIN = 80.0                  # cents: key practice's smaller corrections are not used
MAX_PLAY_STEPS = 60 * 100                # a listening longer than this is cut (a limit, as the plan's 60 s)


def end_features(reads, u, mass_ref, n=None, ahead=None, end_look=END_LOOK, per_s=100):
    """The end network's input at play head ``u`` (memory instants): voice probability and the written mass
    (relative to the middle of the song) at ``u + END_LOOK`` (not before 0).  ``reads(i)`` -> (cents, prob, mass).
    With ``n`` (heads from step8p4 on): also how far the play head is from the end of the listening (in 1 s,
    within +-5) and ``ahead``, the highest voice probability after the window (from u + 121 to the end of the
    listening): a rest longer than the window inside a song looked like its end (step8p3 stopped a held-out
    song 5 s early)."""
    f = []
    for o in end_look:
        _, p, m = reads(max(u + o, 0))
        f += [p, m / mass_ref]
    if n is not None:
        f += [float(np.clip((u - n) / per_s, -5.0, 5.0)), float(ahead)]
    return np.array(f, np.float32)


def self_homing(actuator_arrays) -> bool:
    """Whether the actuator homes the plunger itself (NNConfig.self_home, the third of ``nn.flags``)."""
    flags = actuator_arrays.get("nn.flags")
    return flags is not None and len(np.ravel(flags)) > 2 and bool(np.ravel(flags)[2])


def ahead_of(probs):
    """For every instant i: the highest of ``probs`` after i + max(END_LOOK) (0 past the end)."""
    out = np.zeros(len(probs) + 1)
    for i in range(len(probs) - 1, -1, -1):
        out[i] = max(out[i + 1], probs[i])
    return out


class Recalled:
    """The score as the actuator sees it (index t of its time, ``LEAD_STEPS`` before the song), read from the
    memory only when first asked for.  Supports ``len`` and integer or list indexing, as the arrays it stands
    in for."""

    def __init__(self, memory, listened, shift, field, adjust=0.0, lead=LEAD_STEPS, tail=TAIL_STEPS, raw_rests=False):
        self.memory, self.n, self.shift, self.field = memory, listened, shift, field
        self.lead, self.tail = lead, tail
        self.raw_rests = raw_rests                 # the actuator ignores the rests' pitch itself (nn.raw_rests)
        self.cache = memory_cache(memory)
        self.adjust = adjust                       # key practice: cents added to the memory's key (key2 memories)

    def __len__(self):
        return self.lead + self.n + self.tail

    def _last_voiced(self, i):
        """The instant whose pitch instant ``i`` plays: ``i`` in a note, the last note's in a rest (the first
        note's before it), as the rule's score holds a rest at the previous pitch.  The memory's pitch in a
        rest means nothing (some 200 cent off): played, the slider went there in every rest and back after
        (in the simulator 0.55 -> 0.81 of settled note time within 25 cent in key, the rule's score 0.84)."""
        held = self.memory.__dict__.setdefault("_held", {})
        if i in held:
            return held[i]
        path, j = [], i
        while j >= 0 and j not in held and self.cache(j)[1] < .5:
            path.append(j); j -= 1
        if j < 0:                                     # before the first note: the first note
            k = 0
            while k < self.n - 1 and self.cache(k)[1] < .5:
                k += 1
            src = k
        elif j in held:
            src = held[j]
        else:
            src = held[j] = j
        for k in path:
            held[k] = src
        return held[i]

    def _one(self, t):
        u = int(t) - self.lead
        i = min(max(u, 0), self.n - 1)
        if self.field == "cents":
            held = getattr(self.memory, "_hold_cents", None)
            if held is not None and not self.raw_rests and not self.adjust:     # the memory's hold head
                return float(held[i]) + self.shift
            if not self.raw_rests:
                i = self._last_voiced(i)
            cents, p, _ = self.cache(i)
            if self.adjust and getattr(self.memory, "_rawvals", None) is not None:   # the key moved by practice
                raw = self.memory._rawvals[0][i]
                cents = min(max(raw + self.memory._song_shift[1] + self.adjust, self.memory.low), self.memory.high)
            return cents + self.shift
        cents, p, _ = self.cache(i)
        if self.field == "voice_p":                  # the probability itself (an actuator trained on it)
            return float(p) if 0 <= u < self.n else 0.0
        return bool(0 <= u < self.n and p >= .5)

    def __getitem__(self, idx):
        if np.ndim(idx) == 0:
            return self._one(idx)
        return np.array([self._one(i) for i in idx], bool if self.field == "voice" else np.float64)


def memory_cache(memory):
    """memory.read(i) remembered per instant (shared by every view of the same memory)."""
    if not hasattr(memory, "_reads"):
        memory._reads = {}

    def read(i):
        i = int(i)
        if i not in memory._reads:
            memory._reads[i] = memory.read(i)
        return memory._reads[i]
    return read


class Step8:
    def __init__(self, ear, memory_arrays, actuator_arrays, valve_arrays, heads, max_cents_above: float = 250.0,
                 key_practice=None, soft_voice=False, start_fill=True, soft_hearing=False, soft_valve=False):
        self.ear = ear
        from .key_practice import KeyPractice
        self.key_practice = KeyPractice(key_practice) if key_practice is not None else None
        self.memory_arrays = memory_arrays
        self.actuator_arrays, self.valve_arrays = actuator_arrays, valve_arrays
        self.h = {k: np.asarray(v) for k, v in heads.items()}
        self.high = float(memory_arrays["mem.high"])
        self.max_cents_above = max_cents_above
        self.soft_voice = soft_voice
        self.soft_hearing = soft_hearing        # the networks read the ear's voicing probability, not >= .5
        self.soft_valve = soft_valve            # the valve reads the memory's voice probability, not >= .5
        self.start_fill = start_fill          # the rule filling the song's start with its first note
        # the networks' step in 10 ms steps: the actuator's, the valve's and the memory's must agree
        k = int(actuator_arrays["nn.tick"]) if "nn.tick" in actuator_arrays else 1
        kv = int(valve_arrays["valve.tick"]) if "valve.tick" in valve_arrays else 1
        km = int(round(float(memory_arrays["mem.step_s"]) / .01)) if "mem.step_s" in memory_arrays else 1
        if not k == kv == km:
            raise ValueError(f"steps of 10 ms: actuator {k}, valve {kv}, memory {km}: they must agree")
        self.k = k
        self.lead, self.tail = ticks(LEAD_STEPS, k), ticks(TAIL_STEPS, k)
        self.warm, self.homing = ticks(WARM_STEPS, k), -(-HOMING_STEPS // k)
        if self_homing(actuator_arrays):               # the actuator homes the plunger itself: the homing's time
            self.lead, self.homing = self.lead + self.homing, 0   # is a longer rest before the song, its to play
        self.end_look = looks(END_LOOK, k)
        self.per_s = 100 // k                          # the networks' steps in a second
        self.max_listen = MAX_PLAY_STEPS // k
        self.reset()

    @classmethod
    def from_profile(cls, profile: dict):
        from .ear_nn import Ear
        load = lambda p: dict(np.load(p))
        return cls(Ear(load(profile["ear_runtime_path"])), load(profile["memory_runtime_path"]),
                   load(profile["runtime_path"]), load(profile["valve_runtime_path"]), load(profile["heads_path"]),
                   key_practice=load(profile["key_practice_path"]) if profile.get("key_practice_path") else None,
                   soft_voice=bool(profile.get("soft_voice")),
                   soft_hearing=bool(profile.get("soft_hearing")), soft_valve=bool(profile.get("soft_valve")),
                   max_cents_above=float("inf") if profile.get("top_cut") is False else 250.0,
                   start_fill=profile.get("start_fill") is not False)

    def reset(self):
        self.mode = IDLE
        self.end_p = 0.0
        self.memory = None
        self.player = None
        self.played = None          # (memory, shift) the player last played: the same again is practice
        self.plays = 0              # plays of the song held (1 = the first)
        self.key_adjust = 0.0       # key practice: cents the key has been moved by, for the song held
        self.tau = 0
        self._calls, self._last = 0, None              # networks of a longer step: the call between

    # ----- the two new small networks ----------------------------------------------------------------
    def conductor(self, button, double=0):
        h = self.h
        has_song = float(self.memory is not None and self.memory.n >= 10)
        if h["s8.cond.0.w"].shape[1] == 7:                     # with the double press (practice)
            x = np.r_[float(button), float(double), self.end_p, has_song, np.eye(3)[self.mode]].astype(np.float32)
        else:
            x = np.r_[float(button) or float(double), self.end_p, np.eye(3)[self.mode]].astype(np.float32)
        y = np.maximum(h["s8.cond.0.w"] @ x + h["s8.cond.0.b"], 0.0)
        out = h["s8.cond.2.w"] @ y + h["s8.cond.2.b"]
        return int(np.argmax(out[:3])), float(sigmoid(out[3]))

    def end_net(self, u):
        if self.h["s8.end.0.w"].shape[1] == 2 * len(END_LOOK) + 2:      # heads with the listening's end
            n = self.memory.n
            if getattr(self, "_ahead", None) is None or len(self._ahead) != n + 1:
                self._ahead = ahead_of([self.reads(i)[1] for i in range(n)])
            j = min(max(u + max(self.end_look) + 1, 0), n)
            x = end_features(self.reads, u, self.mass_ref, n, self._ahead[j], self.end_look, self.per_s)
        else:
            x = end_features(self.reads, u, self.mass_ref, end_look=self.end_look, per_s=self.per_s)
        y = np.maximum(self.h["s8.end.0.w"] @ x + self.h["s8.end.0.b"], 0.0)
        return float(sigmoid(self.h["s8.end.2.w"] @ y + self.h["s8.end.2.b"])[0])

    # ----- every 10 ms -----------------------------------------------------------------------------------
    def tick(self, frame, button=0, shift: float = 0.0, heard=None, double=0):
        if self.k > 1:                                 # networks of a longer step: every k-th call runs them
            self._calls += 1
            if not (button or double) and self._calls % self.k != 1 and self._last is not None:
                return dict(self._last)
            self._calls = 1                            # a press runs them at once; the next run k calls on
            out = self._tick(frame, button, shift, heard, double)
            self._last = {k: v for k, v in out.items() if k not in ("heard", "target", "t")}
            return out
        return self._tick(frame, button, shift, heard, double)

    def _tick(self, frame, button=0, shift: float = 0.0, heard=None, double=0):
        mode, fan = self.conductor(button, double)
        if mode != self.mode:
            self.end_p = 0.0
            if mode == LISTEN:
                self.memory = MemoryRuntime(self.memory_arrays)
                self.player, self.played, self.plays = None, None, 0     # a new song: practice starts over
            if mode == PLAY:
                self._start_play(shift)
            self.mode = mode
        out = {"mode": MODES[self.mode], "fan": fan, "pwm": 0.0, "valve": False, "end": self.end_p, "play": self.plays}
        hear = self.mode == LISTEN or (self.mode == PLAY and heard is None)
        if hear and frame is not None:
            x = np.asarray(frame)
            x = x / 32768.0 if x.dtype.kind in "iu" else x
            (logits, v), code = self.ear._run(x)
            cents, p = decode(logits, v, self.ear.low_cents)
            if self.mode == LISTEN:
                if self.memory.n < self.max_listen:
                    self.memory.listen(code)
                out["voiced"] = bool(p >= self.ear.threshold)   # the server's end of the listening on silence
            elif heard is None:
                heard = (cents, float(p) if self.soft_hearing else p >= self.ear.threshold)
        if self.mode == PLAY and self.player is not None:
            out.update(self._play_step(heard))
            if heard is not None:
                out["heard"] = (float(heard[0]), bool(float(heard[1]) >= .5))
            if "t" in out:                               # the score at the play head (for the page's graphs)
                out["target"] = (float(self.player.cents[out["t"]]), bool(float(self.player.voice[out["t"]]) >= .5))
        return out

    def _start_play(self, shift):
        self.tau = 0
        if self.memory is None or self.memory.n < 10:
            self.player = None
            return
        n = self.memory.n
        self.reads = memory_cache(self.memory)
        self.mass_ref = None          # read once the reads ahead are done (a read now made the whole W: ~20 s on the UNO Q)
        self._mid = n // 2
        again = self.player is not None and self.played == (id(self.memory), shift)
        if not again:
            self.key_adjust = 0.0
        elif self.key_practice is not None:            # key practice: the last play moves the key of this one
            self.key_adjust += self._key_correction(shift)
        if not again:
            self.player = WithValve(runtime_for(dict(self.actuator_arrays)), dict(self.valve_arrays))
        raw = bool(int(self.actuator_arrays["nn.raw_rests"])) if "nn.raw_rests" in self.actuator_arrays else False
        cents = Recalled(self.memory, n, shift, "cents", self.key_adjust, self.lead, self.tail, raw)
        voice = Recalled(self.memory, n, shift, "voice", lead=self.lead, tail=self.tail)
        # practice: the same song again keeps the actuator's record of the play before (step7_practice reads it)
        self.player.prepare(np.zeros(len(cents)), np.zeros(len(cents), bool), keep_song_memory=again)
        self.played = (id(self.memory), shift)
        self.plays = self.plays + 1 if again else 1
        for part in (self.player, self.player.act):           # the look-ahead reads the memory, no array
            part.cents, part.voice = cents, voice
        if self.soft_voice:                                    # the actuator reads the voice probability
            self.player.act.voice = Recalled(self.memory, n, shift, "voice_p", lead=self.lead, tail=self.tail)
        if self.soft_valve:                                    # and the valve too (step8r4)
            self.player.voice = Recalled(self.memory, n, shift, "voice_p", lead=self.lead, tail=self.tail)
        self.max_cents = self.high + shift + self.max_cents_above
        self.t = 0
        # the reads the play will make (the song, its tail and what the end network looks past it), done ahead
        # in pieces while the fan spins up, as one convolution (one read per instant at 10 ms was too slow on the
        # UNO Q): the kernel in pieces, then the convolution, then the decoding in pieces.  Kept for the next play.
        self._upto = n + 4 * self.tail + max(self.end_look) + 1
        if all(i in self.memory._reads for i in range(self._upto)):
            self._stage = None
        else:
            self._stage = "kernel"
            self._lags = self.memory.kernel_lags(self._upto)
            self._g, self._parts, self._next, self._raw = [], [], 0, []
            width = len(self.memory._V[0])
            self._cols = [slice(c, min(c + 16, width)) for c in range(0, width, 16)]   # the convolution in pieces
            budget = max(1, self.warm - 40 // self.k - len(self._cols))
            self._lags_per_tick = max(1, -(-len(self._lags) // (budget // 3)))
            self._rows_per_tick = max(1, -(-self._upto // (2 * budget // 3)))

    def _key_correction(self, shift):
        """Cents to move the key by, from the play just ended (the actuator's record of it: heard - score) and the
        score as the memory gives it (key2 memories: its pitch before the range's clamp)."""
        from .key_practice import features
        act = getattr(self.player, "act", self.player)
        rec, rawvals = getattr(act, "rec", None), getattr(self.memory, "_rawvals", None)
        if rec is None or rawvals is None:
            return 0.0
        played = self.player.cents                      # the score of the play just ended (with its key)
        T = len(rec["err"])
        u = np.arange(T) - self.lead
        i = np.clip(u, 0, self.memory.n - 1)
        inside = (u >= 0) & (u < self.memory.n)
        moved = rawvals[0][i] + self.memory._song_shift[1] + self.key_adjust
        cents = np.clip(moved, self.memory.low, self.memory.high)
        voice = (rawvals[1][i] >= .5) & inside
        pitch = cents + np.asarray(rec["err"]) * act.scale
        del played
        x = features(pitch, np.asarray(rec["valid"]) > .5, cents, voice, moved, inside, self.memory.low, self.memory.high)
        c = float(np.clip(self.key_practice.correction(x), -400.0, 400.0))
        # only a key well off is moved: with the key read by the rule's sum (mem_18, about 13 cent off) the small
        # corrections moved a right key away (step8p4 on the rig: 0.73 -> 0.63 from the 1st play to the 2nd)
        return c if abs(c) >= KEY_PRACTICE_MIN else 0.0

    def _prefetch(self, all_now=False):
        """A piece of the reads ahead (all that is left with ``all_now``)."""
        while self._stage is not None:
            if self._stage == "kernel":
                k = len(self._lags) if all_now else self._lags_per_tick
                done = sum(len(x) for x in self._g)
                self._g.append(self.memory.kernel(self._lags[done:done + k]))
                if done + k >= len(self._lags):
                    self._g = np.concatenate(self._g)
                    self._stage = "convolve"
            elif self._stage == "convolve":
                todo = self._cols[len(self._parts):] if all_now else self._cols[len(self._parts):len(self._parts) + 1]
                for cols in todo:
                    self._parts.append(self.memory.reads_from_kernel(self._g, self._upto, cols))
                if len(self._parts) == len(self._cols):
                    self._rows = np.concatenate(self._parts, 1)
                    self._stage = "decode"
            else:
                k = self._upto if all_now else self._rows_per_tick
                a, b = self._next, min(self._next + k, self._upto)
                if getattr(self.memory, "key2_bins", 0):          # key2: pitch before the key, the key at the end
                    self._raw.append(self.memory.decode_raw_many(self._rows[a:b]))
                else:
                    for i, r in zip(range(a, b), self.memory.decode_many(self._rows[a:b])):
                        self.memory._reads.setdefault(i, r)
                self._next = b
                if b >= self._upto:
                    if getattr(self.memory, "key2_bins", 0):
                        raw, voice, mass = (np.concatenate(x) for x in zip(*self._raw))
                        n = self.memory.n
                        shift = self.memory.shift_from_raw(raw[:n], voice[:n])
                        cents = np.clip(raw + shift, self.memory.low, self.memory.high)
                        self.memory._rawvals = (raw, voice)          # for key practice (the pitch before the key)
                        if "mem.hold.0.w" in self.memory.a and n:     # the memory's hold head: the rests' pitch
                            from .score_memory import hold_pitch
                            self.memory._hold_cents = np.clip(hold_pitch(self.memory.a, raw[:n], voice[:n], self.start_fill) + shift,
                                                        self.memory.low, self.memory.high)
                        for i in range(self._upto):
                            self.memory._reads.setdefault(i, (float(cents[i]), float(voice[i]), float(mass[i])))
                    self._stage = None
            if not all_now:
                return

    def _play_step(self, heard):
        tau = self.tau; self.tau += 1
        if tau < self.warm:
            self._prefetch()
            return {"pwm": 0.0, "valve": False}
        if self._stage is not None:                      # a short warm-up: the rest now
            self._prefetch(all_now=True)
        if self.mass_ref is None:
            self.mass_ref = max(self.reads(self._mid)[2], 1e-6)
        if tau < self.warm + self.homing:
            return {"pwm": -1.0, "valve": False}
        if self.t > 0 and heard is not None:
            h, ok = heard
            if self.soft_hearing:                        # the probability, the pitch whatever it is
                v = float(ok) if (np.isfinite(h) and h <= self.max_cents) else 0.0
                self.player.observe(h if v > 0 else 0.0, v)
            else:
                ok = bool(ok) and np.isfinite(h) and h <= self.max_cents
                self.player.observe(h if ok else 0.0, ok)
        t = self.t
        if t >= len(self.player.cents) + 4 * self.tail:     # a limit, in case the end network never fires
            self.end_p = 1.0
            return {"pwm": 0.0, "valve": False, "end": 1.0, "t": t}
        pwm, valve = self.player.command(t)
        self.end_p = self.end_net(t - self.lead)
        self.t += 1
        return {"pwm": float(pwm), "valve": bool(valve), "end": self.end_p, "t": t}
