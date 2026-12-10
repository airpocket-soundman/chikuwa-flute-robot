"""The play page: the versions it offers, and that a step8 recording does not run into a play (2026-12-09).

Recording keeps what was heard and stops there (the server's ``listen_only``); "again" (practice) is what
plays it.  Only the web page's choices are checked here; the server's side is in test_yamabiko_step8_memorize.
"""
import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flute_rl.yamabiko.profiles import load_profiles  # noqa: E402


def web():
    spec = importlib.util.spec_from_file_location("yamabiko_web", ROOT / "scripts" / "yamabiko_web.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROFILES = load_profiles()
MARKED = any(p.get("shown") for p in PROFILES.values())       # profiles marked "shown" are what the page offers
STEP8 = [n for n, p in PROFILES.items() if p.get("heads_path") and (p.get("shown") or not MARKED)]
pytestmark = pytest.mark.skipif(not STEP8 or "classic" not in PROFILES, reason="no step8 or classic in models/")


def test_shown_profiles_is_the_newest_step8_and_classic():
    m = web()
    if MARKED:
        assert list(m.shown_profiles(PROFILES)) == [n for n, p in PROFILES.items() if p.get("shown")]
    else:
        assert list(m.shown_profiles(PROFILES)) == [STEP8[-1], "classic"]
    assert m.shown_profiles(PROFILES, "all") == PROFILES
    assert list(m.shown_profiles(PROFILES, f"classic,{STEP8[-1]}")) == ["classic", STEP8[-1]]
    with pytest.raises(SystemExit):
        m.shown_profiles(PROFILES, "no_such_step")


def job(m):
    """A WhistleJob that records what _launch was asked to run instead of running it."""
    calls = []
    job = m.WhistleJob.__new__(m.WhistleJob)
    job.profiles = m.shown_profiles(PROFILES)
    job.step = STEP8[-1]
    job.collect = False
    job.tuning = {"home_cents": 0.0}                   # calibrated (a recording asks for it first)
    job.state = {}
    job._launch = lambda target, *args, **kw: calls.append((target.__name__, args)) or {"started": True}
    return job, calls


def test_recording_a_step8_song_only_listens():
    m = web()
    j, calls = job(m)
    j.start()
    assert calls == [("_step8", (j.profiles[STEP8[-1]], "listen", m.SILENCE_S))]   # silence: listen only, no play
    j.step = "classic"                                 # the comparison keeps the old way (record, then play)
    calls.clear()
    j.start()
    assert calls == [("_run", (False, j.profiles["classic"]))]


def test_the_newest_step8_is_where_it_starts(tmp_path, monkeypatch):
    m = web()
    monkeypatch.setattr(m, "STEP_FILE", tmp_path / "web_step.txt")       # nothing chosen before
    j = m.WhistleJob(None, 0, m.shown_profiles(PROFILES))
    assert j.step == STEP8[-1]


def test_tune_says_so_when_the_actuator_draws_no_current():
    """A dead actuator used to read as "the end switch cut the current": every sweep ended after 0.3 s and the
    run finished wherever the plunger had been left (2026-12-09, a motor whose lead was open)."""
    import threading

    sys.path.insert(0, str(ROOT / "tests"))
    from flute_rl.yamabiko.remote import Remote, RemoteError
    from flute_rl.yamabiko.server import Server
    from test_yamabiko_server import FakeLink

    class NoCurrent(FakeLink):
        def poll(self, timeout):
            super().poll(timeout)
            self.status.isense_mv = self.status.isense_peak_mv = 0

    link = NoCurrent()
    srv = Server(link, port=0, max_pwm=1.0, lease=5.0, log=lambda s: None)
    threading.Thread(target=srv.serve, daemon=True).start()
    try:
        with Remote(port=srv.port, forward=False) as rig:
            with pytest.raises(RemoteError, match="no current"):
                rig.call("tune", warmup_s=0.0, pwm=.6, timeout=60)
    finally:
        srv.running = False
    assert link.pwm == 0 and not link.valve                      # left safe
