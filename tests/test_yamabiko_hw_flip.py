"""The actuator's sign reversed in software, for a motor wired the other way round (2026-12-09).

The sign is turned in one place, ``hw.Link.command``, which every command of the server and of RealRig goes
through, so a flip on the rig cannot be undone by a second flip somewhere else.
"""
import os
import pathlib
import struct
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flute_rl.yamabiko.hw import Link, RealRig  # noqa: E402


def link(flip=None):
    """A Link without a serial port: ``send`` keeps the frames instead of writing them."""
    out = Link.__new__(Link)
    out.sent = []
    out.send = out.sent.append
    out.fan_wanted, out.fan_resent_at, out.fan_resends, out.status = (False, 0.0), 0.0, 0, None
    out.flip = (os.environ.get("YAMABIKO_FLIP", "") not in ("", "0")) if flip is None else bool(flip)
    return out


def pwm_of(frame):
    assert frame[:1] == b"C"
    return struct.unpack("<hB", frame[1:])[0] / 1000.0


def test_the_firmware_gets_the_other_sign():
    plain, flipped = link(False), link(True)
    for rig in (plain, flipped):
        rig.command(.6, True)
        rig.command(-1.0, False)
    assert [pwm_of(f) for f in plain.sent] == [.6, -1.0]
    assert [pwm_of(f) for f in flipped.sent] == [-.6, 1.0]


def test_real_rig_asks_the_link_and_does_not_flip_twice():
    bus = link(False)
    rig = RealRig(bus, flip=True)                  # a script's --flip sets the link's sign
    assert bus.flip and rig.flip
    RealRig(bus, flip=True)                        # and a second one does not turn it back
    assert bus.flip
    rig.send(.4, False)
    assert pwm_of(bus.sent[-1]) == -.4


@pytest.mark.parametrize("value,wanted", [("1", True), ("0", False), ("", False)])
def test_the_environment_sets_it(monkeypatch, value, wanted):
    monkeypatch.setenv("YAMABIKO_FLIP", value)
    assert link().flip is wanted
