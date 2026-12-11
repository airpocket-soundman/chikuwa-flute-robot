"""What the controller hears, made from sound: the flute's waveform rendered on the GPU and heard by step8's ear.

``EarListener`` has ``AudibleListener``'s interface (``initial_state`` / ``step``), so a closed-loop training
(nn_performer.perform, valve_nn.play_with_valve) hears the flute through the same ear network the rig uses,
instead of the pitch with a noise model.  Per rig and every 10 ms:

* the pitch and sounding the flute emitted ``hearing_delay_steps`` ago (the rig's acoustic and transport delay)
* rendered as 160 samples at 16 kHz: three harmonics with phase carried on, an onset envelope of 20 ms, breath
  noise (e2e_audio.RawSelfAudio's sound) at a level drawn from the rig's recordings
* over the rig's own background (``bank``: fan, motor and room, scripts/yamabiko_noise_bank.py)
* the ear (frozen) reads the latest 320 samples: its pitch (decode: the weighted mean of the bins around the
  best) and whether it heard a note (voicing probability >= ``threshold``; with ``soft`` the probability itself,
  and the pitch the ear decodes every step, as step8r4's graph reads them: no 0/1 cut between the ear and the
  networks).

No gradient flows through what is heard (the ear's argmax), as on the rig; the play's loss still reaches the
actuator through the plant.  ``physical_plant.listener_for`` makes one when ``physical_plant.LISTENER`` is set.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .ear_nn import bin_cents

SAMPLE_RATE, HOP, FRAME = 16_000, 160, 320


@dataclass
class EarListenerState:
    history_cents: torch.Tensor      # (B, Q) emitted pitch, last Q steps
    history_sounding: torch.Tensor   # (B, Q)
    last_cents: torch.Tensor         # (B,) the last pitch heard
    phase: torch.Tensor              # (B,)
    env: torch.Tensor                # (B,)
    buf: torch.Tensor                # (B, FRAME) the microphone's latest samples
    at: torch.Tensor                 # (B,) where each rig is in the background bank
    gain: torch.Tensor               # (B,)
    harm: torch.Tensor               # (B, 3)


class EarListener:
    def __init__(self, config, ear, bank=None, level=(.03, .15), threshold=.5, low_cents=None, soft=False, grad=False):
        self.config, self.ear, self.soft, self.grad = config, ear, soft, grad
        self.queue = max(1, config.hearing_delay_steps + config.hearing_delay_jitter + 1)
        self.bank = bank                              # torch (N,) float32 on the ear's device, or None
        self.level, self.threshold = level, threshold
        low = ear.config.low_cents if low_cents is None else low_cents
        self.centres = torch.tensor(bin_cents(low, ear.config.bins), dtype=torch.float32)
        self.n = torch.arange(1, HOP + 1, dtype=torch.float32)
        self.a = 1.0 - math.exp(-1.0 / (0.02 * SAMPLE_RATE))

    def initial_state(self, batch, device, dtype=torch.float32, generator=None) -> EarListenerState:
        r = lambda *s: torch.rand(*s, device=device, generator=generator)
        lo, hi = self.level
        rms = torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * r(batch))
        harm = torch.stack([torch.ones(batch, device=device), .05 + .3 * r(batch), .01 + .14 * r(batch)], 1)
        gain = rms / (.25 * (harm.pow(2).sum(1) / 2).sqrt())
        at = (r(batch) * (len(self.bank) - HOP - 1)).long() if self.bank is not None else torch.zeros(batch, dtype=torch.long, device=device)
        z = torch.zeros(batch, device=device, dtype=dtype)
        return EarListenerState(torch.zeros(batch, self.queue, device=device, dtype=dtype),
                                torch.zeros(batch, self.queue, device=device, dtype=torch.bool), z.clone(),
                                z.clone(), z.clone(), torch.zeros(batch, FRAME, device=device), at, gain, harm)

    def decode(self, logits, vlogit):
        best = logits.argmax(1)
        bins = logits.shape[1]
        idx = (best[:, None] + torch.arange(-2, 3, device=logits.device)[None]).clamp(0, bins - 1)
        ok = (best[:, None] + torch.arange(-2, 3, device=logits.device)[None] >= 0) & \
             (best[:, None] + torch.arange(-2, 3, device=logits.device)[None] < bins)
        lg = logits.gather(1, idx)
        w = torch.exp(lg - lg.max(1, keepdim=True).values) * ok
        cents = (w * self.centres.to(logits.device)[idx]).sum(1) / w.sum(1)
        return cents, torch.sigmoid(vlogit)

    def step(self, cents, sounding, params, state: EarListenerState, generator=None):
        """``grad`` (step9, with ``soft``): the gradient flows from what is heard back through the ear (its weights
        as they are) and the rendered sound to the pitch the flute emitted, so a network learns how what it does
        changes what it will hear.  Otherwise nothing of it carries a gradient, as on the rig."""
        if self.grad:
            return self._step(cents, sounding, params, state, generator)
        with torch.no_grad():
            return self._step(cents, sounding, params, state, generator)

    def _step(self, cents, sounding, params, state: EarListenerState, generator=None):
        device = cents.device
        history_cents = torch.cat([state.history_cents[:, 1:], (cents if self.grad else cents.detach())[:, None]], 1)
        history_sounding = torch.cat([state.history_sounding[:, 1:], sounding[:, None]], 1)
        delay = (torch.zeros_like(cents, dtype=torch.long) if params.hearing_delay_steps is None
                 else params.hearing_delay_steps.clamp(0, self.queue - 1))
        index = (self.queue - 1 - delay)[:, None]
        c = history_cents.gather(1, index)[:, 0].float()
        s = history_sounding.gather(1, index)[:, 0]
        f = torch.where(s, 440.0 * 2.0 ** (c / 1200.0), torch.zeros_like(c))
        n = self.n.to(device)
        phase = state.phase[:, None] + 2.0 * math.pi * f[:, None] * n[None] / SAMPLE_RATE
        y = sum(state.harm[:, k, None] * torch.sin((k + 1) * phase) for k in range(3))
        target = s.float()[:, None]
        decay = (1.0 - self.a) ** n[None]
        env = target + (state.env[:, None] - target) * decay
        noise = torch.randn(y.shape, device=device, generator=generator)
        y = state.gain[:, None] * env * (.25 * y + .03 * noise)
        at = state.at
        if self.bank is not None:
            wrap = at + HOP >= len(self.bank)
            at = torch.where(wrap, torch.zeros_like(at), at)
            y = y + self.bank[at[:, None] + torch.arange(HOP, device=device)[None]]
            at = at + HOP
        buf = torch.cat([state.buf[:, HOP:], y.float()], 1)
        self.code = self.ear.embed(buf)               # the ear's code of the frame just heard (step9's shortcut)
        out = self.ear.fc[2](self.code)
        logits, v = out[:, :self.ear.config.bins], out[:, self.ear.config.bins]
        heard, p = self.decode(logits, v)
        if self.soft:                                 # the probability, and the pitch decoded whatever it is
            heard = heard.to(cents.dtype)
            new = EarListenerState(history_cents, history_sounding, heard, torch.remainder(phase[:, -1], 2 * math.pi),
                                   env[:, -1], buf, at, state.gain, state.harm)
            return heard, p.to(cents.dtype), new
        valid = p >= self.threshold
        heard = torch.where(valid, heard.to(cents.dtype), state.last_cents)
        new = EarListenerState(history_cents, history_sounding, heard, torch.remainder(phase[:, -1], 2 * math.pi),
                               env[:, -1], buf, at, state.gain, state.harm)
        return heard, valid, new


def ear_listener_factory(ear_path, bank_path=None, device="cuda", soft=False, grad=False):
    """A ``physical_plant.LISTENER``: config -> EarListener with the ear of ``ear_path`` (frozen) and the
    background of ``bank_path`` (its .json gives the flute's level); ``soft``: the voicing probability."""
    import json
    import pathlib
    from .ear_nn import EarConfig, torch_model
    ck = torch.load(ear_path, map_location=device, weights_only=False)
    cfg = {k: (tuple(v) if k == "channels" else v) for k, v in ck["config"].items()}
    ear = torch_model(EarConfig(**cfg)).to(device).eval()
    ear.load_state_dict(ck["state_dict"])
    for q in ear.parameters():
        q.requires_grad_(False)
    bank, level = None, (.03, .15)
    if bank_path:
        bank = torch.tensor(np.load(bank_path), device=device)
        level = tuple(json.loads(pathlib.Path(bank_path).with_suffix(".json").read_text())["rms_open_p10_p90"])
    return lambda config: EarListener(config, ear, bank, level, soft=soft, grad=grad)
