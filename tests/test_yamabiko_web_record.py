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
STEP8 = [n for n, p in PROFILES.items() if p.get("heads_path")]
pytestmark = pytest.mark.skipif(not STEP8 or "classic" not in PROFILES, reason="no step8 or classic in models/")


def test_shown_profiles_is_the_newest_step8_and_classic():
    m = web()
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
