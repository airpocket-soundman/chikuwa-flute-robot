"""Input layout shared by the PyTorch performers and their NumPy runtime (no torch here, the UNO Q has none).

The look-aheads are written in 10 ms steps.  A network that runs every ``tick`` steps of 10 ms (``tick`` 2: every
20 ms) sees the same stretches of time: ``looks(WINDOW, 2)`` = (0, 2, 3, 5, 8, 10, 15, 20, 28, 35) of its ticks.
"""

PITCH_CENTER, PITCH_SCALE = 1300.0, 600.0           # normalised pitch = (cents - centre) / scale
WINDOW = (0, 3, 6, 10, 15, 20, 30, 40, 55, 70)      # steps ahead of the target track the planner sees
SONG_LOOKAHEAD = (0, 5, 10, 20)                     # steps ahead of the song memory that are read
PREV_LOOK = (0, 3, 6, 10, 15, 20, 30)                # steps ahead read from the previous play's record (practice)
BASE_DT = 0.01                                      # the rig's control step [s]; a network's tick is a multiple


def ticks(steps, tick=1):
    """``steps`` of 10 ms in ticks of ``tick`` steps (rounded half up, as the look-aheads)."""
    return int(steps) // tick + (1 if 2 * (int(steps) % tick) >= tick else 0) if tick > 1 else int(steps)


def looks(offsets, tick=1):
    """Look-ahead offsets of 10 ms steps in ticks of ``tick`` steps: the same stretches of time."""
    return tuple(ticks(k, tick) for k in offsets)
