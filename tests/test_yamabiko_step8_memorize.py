"""step8 on the command server for the talk's demo: the listening ends by itself on silence and, with
``listen_only``, the song is held without playing; "again" then plays it."""
import base64
import pathlib
import sys
import threading
import time

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from flute_rl.yamabiko.profiles import load_profiles  # noqa: E402
from flute_rl.yamabiko.remote import Remote  # noqa: E402
from flute_rl.yamabiko.server import Server  # noqa: E402
from test_yamabiko_server import FakeLink  # noqa: E402

STEP = "step8p7"
pytestmark = pytest.mark.skipif(STEP not in load_profiles(), reason=f"no models/{STEP}")
SR = 16000


def whistle_then_silence(tone_s=1.5, quiet_s=4.0):
    n = np.arange(int(tone_s * SR))
    hz = np.where(n < len(n) // 2, 1500.0, 1800.0)
    tone = (9000 * np.sin(2 * np.pi * np.cumsum(hz) / SR)).astype(np.int16)
    return np.r_[tone, np.zeros(int(quiet_s * SR), np.int16)]


def runtimes(p):
    return {k: p[k + "_path"] for k in ("ear_runtime", "memory_runtime", "runtime", "valve_runtime", "heads")}


def wait_result(rig, limit_s):
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit_s:
        st = rig.call("step8_status")
        if not st["active"]:
            return st["result"], time.monotonic() - t0
        time.sleep(.05)
    raise AssertionError("step8 did not end")


def test_memorize_ends_on_silence_then_again_plays(tmp_path):
    p = load_profiles()[STEP]
    link = FakeLink()
    srv = Server(link, port=0, max_pwm=1.0, lease=5.0, log=lambda s: None)
    threading.Thread(target=srv.serve, daemon=True).start()
    try:
        with Remote(port=srv.port, forward=False) as rig:
            clip = whistle_then_silence()
            rig.call("step8_start", start="listen", **runtimes(p), out=str(tmp_path / "listen.npz"), max_seconds=20,
                     clip_pcm16_b64=base64.b64encode(clip.tobytes()).decode(), end_on_silence_s=.6, listen_only=True)
            result, took = wait_result(rig, 10)
            assert result["stopped"] is None and not result["played"]
            assert took < 1.5 + 4.0 - .5                           # before the clip's own end
            assert result["listened_steps"] >= 10
            assert link.pwm == 0 and not link.valve                 # nothing played

            rig.call("step8_start", start="again", **runtimes(p), out=str(tmp_path / "play1.npz"), max_seconds=20)
            t0 = time.monotonic()
            while rig.call("step8_status").get("mode") != "play":
                assert time.monotonic() - t0 < 2
                time.sleep(.02)
            while rig.call("step8_status").get("t", 0) < 30:           # past the warm-up: the play's record
                assert time.monotonic() - t0 < 8
                time.sleep(.05)
            rig.call("step8_stop")
            result, _ = wait_result(rig, 3)
            assert result["played"] and result["stopped"] == "stop"
    finally:
        srv.running = False
        srv.close()
