"""The reference ear: a whistle's pitch and where it sounds, found offline with the whole recording in hand.

The evaluation's and the teachers' transcription, more exact than ``whistle.whistle_track`` (YIN on 40 ms frames
behind a fixed -55 dB gate), which takes the notes long and loses the short rests.  A whistle is nearly a sine, so:

* the pitch is the strongest spectral line in the whistle's band of a short Hann frame (20 ms), zero padded,
  refined by a parabola through the log spectrum - no period search, no octave errors, a few cents exact;
* a frame sounds when that line stands out of the recording's own noise (and a note, once begun, goes on through
  weaker frames while the line stays where it was)
* in detail: it stands out of the recording's own noise (the floor of the line's level over the
  recording's quiet frames) and of the frame's own spectrum (a tone, not a burst of breath), and is not more than
  ``below_db`` under the note it belongs to: a note's faint tail and the room's echo are not the note;
* nothing is bridged: only blips shorter than ``min_note`` frames are dropped and lone holes of ``fill`` frames
  inside a steady note are filled.

One value every ``STEP_S`` (10 ms), at the same instants as ``whistle_track`` (frame i is centred at
i * 10 ms + 20 ms).  NumPy only; not for the rig's real-time loop.
"""
from __future__ import annotations

import numpy as np

STEP_S = .01
WINDOW, NFFT = 320, 2048


def _runs(mask):
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def lines(pcm, sr: int = 16000, fmin: float = 500.0, fmax: float = 4000.0, centre_offset: int = 320):
    """Per 10 ms frame: the strongest line's (cents re A4, level dB, crest dB over the band's median, the share of
    the frame's power above 150 Hz within 120 Hz of the line)."""
    x = np.asarray(pcm, np.float64)
    if x.dtype.kind in "iu" or np.abs(x).max() > 2:
        x = x / 32768.0
    hop = int(round(sr * STEP_S))
    count = max(0, (len(x) - 2 * centre_offset) // hop + (1 if len(x) > 2 * centre_offset else 0))
    count = len(range(0, max(0, len(x) - 2 * centre_offset), hop))        # as whistle_track's frames
    pad = np.r_[np.zeros(WINDOW), x, np.zeros(WINDOW + NFFT)]
    centres = np.arange(count) * hop + centre_offset + WINDOW
    idx = centres[:, None] - WINDOW // 2 + np.arange(WINDOW)[None]
    win = np.hanning(WINDOW)
    frames = pad[idx]
    frames = (frames - frames.mean(1, keepdims=True)) * win
    spec = np.abs(np.fft.rfft(frames, NFFT, axis=1)) / (win.sum() / 2)      # a sine of amplitude 1 reads 1
    lo, hi = int(np.ceil(fmin * NFFT / sr)), int(np.floor(fmax * NFFT / sr))
    band = spec[:, lo:hi + 1]
    k = band.argmax(1)
    rows = np.arange(count)
    logs = np.log(np.maximum(spec, 1e-12))
    kk = np.clip(k + lo, 1, spec.shape[1] - 2)
    a, b, c = logs[rows, kk - 1], logs[rows, kk], logs[rows, kk + 1]
    shift = np.clip(.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-9), -.5, .5)
    hz = (kk + shift) * sr / NFFT
    level = 20 * np.log10(np.maximum(band.max(1), 1e-9))
    crest = level - 20 * np.log10(np.maximum(np.median(band, 1), 1e-9))
    peak = (spec[rows, kk] >= spec[rows, kk - 1]) & (spec[rows, kk] >= spec[rows, kk + 1])   # not a slope at the band's edge
    near = np.abs(np.arange(spec.shape[1])[None] - kk[:, None]) <= int(round(120 * NFFT / sr))
    power = spec ** 2
    wide = power[:, int(np.ceil(150 * NFFT / sr)):]
    purity = (power * near).sum(1) / np.maximum(wide.sum(1), 1e-18)       # a whistle is one line; a voice is many
    crest = np.where(peak, crest, 0.0)
    return 1200 * np.log2(hz / 440.0), level, crest, purity


def reference_track(pcm, sr: int = 16000, fmin: float = 500.0, fmax: float = 4000.0, above_floor_db: float = 12.0,
                    crest_db: float = 18.0, below_db: float = 20.0, min_note: int = 3, fill: int = 1,
                    jump_cents: float = 250.0, floor_db: float = -70.0,
                    purity_min: float = .5) -> np.ndarray:
    """Pitch every 10 ms in cents re A4 (NaN where nothing whistles), as ``whistle_track`` but exact in time."""
    cents, level, crest, purity = lines(pcm, sr, fmin, fmax)
    if not len(cents):
        return cents
    noise = max(float(np.percentile(level, 10)), floor_db)                 # the recording's quiet
    voiced = (level > noise + above_floor_db) & (crest > crest_db) & (purity > purity_min)
    weak = (level > noise + above_floor_db / 2) & (crest > crest_db - 6) & (purity > purity_min / 2)   # a note goes on through weaker frames
    for step in (1, -1):                                                    # while the line stays where it was
        order = range(1, len(voiced)) if step == 1 else range(len(voiced) - 2, -1, -1)
        for i in order:
            j = i - step
            if voiced[j] and not voiced[i] and weak[i] and abs(cents[i] - cents[j]) < 80:
                voiced[i] = True
    for a, b in _runs(~voiced):                                             # lone holes inside a steady note
        if a > 0 and b < len(voiced) and b - a <= fill and abs(cents[a - 1] - cents[b]) < 50 \
                and level[a:b].min() > max(level[a - 1], level[b]) - 6:
            voiced[a:b] = True
    for a, b in _runs(voiced):                                              # a note's faint tail is not the note
        top = np.percentile(level[a:b], 90)
        voiced[a:b] &= level[a:b] > top - below_db
    for a, b in _runs(voiced):                                              # a line far from its neighbours: noise
        seg = cents[a:b]
        med = np.median(seg)
        if b - a >= 3:
            local = np.array([np.median(seg[max(0, i - 2):i + 3]) for i in range(b - a)])
            voiced[a:b] &= np.abs(seg - local) < jump_cents
    for a, b in _runs(voiced):
        if b - a < min_note:
            voiced[a:b] = False
    return np.where(voiced, cents, np.nan)
