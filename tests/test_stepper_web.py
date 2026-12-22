import importlib.util
import pathlib
import time

spec = importlib.util.spec_from_file_location(
    "stepper_web", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "yamabiko_stepper_web.py")
web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web)


def idle(s, limit=3.0):
    t = time.monotonic()
    while (s.busy or not s.ready) and time.monotonic() - t < limit:
        time.sleep(.01)
    assert s.ready and not s.busy


def make():
    s = web.Stepper(web.FakePort())
    idle(s)
    return s


def test_blind_moves_are_short_and_slow():
    s = make()
    assert s.do({"op": "goto", "mm": 50})                      # no place yet
    assert s.do({"op": "jog", "mm": 80, "speed": 150}) is None
    assert s.port.sent[-1].split()[:3] == ["J", str(round(10 / web.STEP_MM)), str(round(20 / web.STEP_MM))]


def test_moves_stay_in_the_range():
    s = make()
    s.do({"op": "origin", "mm": web.RANGE_MM - 5})
    assert s.do({"op": "jog", "mm": 10, "speed": 150, "accel": 1e9}) is None
    assert s.port.sent[-1].split()[1] == str(round(web.RANGE_MM / web.STEP_MM) - round((web.RANGE_MM - 5) / web.STEP_MM))
    assert int(s.port.sent[-1].split()[3]) == round(web.MAX_ACCEL / web.STEP_MM)
    assert s.do({"op": "jog", "mm": -1})                       # still moving
    idle(s)
    assert abs(s.state()["mm"] - web.RANGE_MM) < .02
    assert s.do({"op": "hold", "mm": 1})                       # at the end already
    assert s.do({"op": "trips", "mm": 5, "count": 2})          # would leave the range
    assert s.do({"op": "trips", "mm": -5, "count": 2}) is None


def test_a_held_button_stops_when_the_page_goes_quiet():
    s = make()
    s.do({"op": "origin", "mm": 0})
    assert s.do({"op": "hold", "mm": 1, "speed": 20}) is None
    for _ in range(5):
        time.sleep(.2)
        s.do({"op": "alive"})
    assert s.busy
    idle(s, 1.5)
    assert s.port.sent[-1] == "X" and 15 < s.state()["mm"] < 45


def test_the_page_and_the_sketch_have_the_same_range():
    sketch = (pathlib.Path(__file__).resolve().parents[1] / "mcu/stepper_jog/stepper_jog.ino").read_text(encoding="utf8")
    words = {w[1]: int(w[2].rstrip("L")) for w in map(str.split, sketch.splitlines()) if w[:1] == ["#define"]}
    assert words["STROKE"] == round(web.RANGE_MM / web.STEP_MM) <= words["MAX_STEPS"]
    assert "@" not in web.PAGE.replace("@media", "")
