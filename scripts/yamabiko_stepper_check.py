"""The stepper firmware (mcu/yamabiko_fw built with ACT_STEPPER) checked on the UNO Q, yamabiko_server.py stopped:
home, then moves, each with the time it took and where the MCU's count says it stands.  Build it with STEP_DRY as
well to run all of this with the motor let go.  No fan, no sound.

    python3 scripts/yamabiko_stepper_check.py [--live]     --live: needed when the build drives the motor
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flute_rl.yamabiko.hw import FLAG_HOMED, FLAG_HOMING, Link  # noqa: E402

STROKE = 7000


def step_line(link):
    link.texts.clear()
    link.send(b"i")
    link.drain(.05)
    line = next((t for t in link.texts if t.startswith("STEP")), "")
    words = line.split()
    return {words[i]: int(words[i + 1]) for i in range(1, len(words) - 1, 2)}


def run(link, send, done, limit):
    """`send` every 10 ms until `done(status)`; the seconds it took (None: not within `limit`)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        send()
        t1 = time.monotonic() + .01
        while time.monotonic() < t1:
            link.poll(t1 - time.monotonic())
        if time.monotonic() - t0 > .05 and link.status and done(link.status):
            return time.monotonic() - t0
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    link = Link()
    link.drain(.3)
    st = step_line(link)
    print("start", st)
    if not st:
        raise SystemExit("no STEP line: not a firmware with ACT_STEPPER")
    if not st.get("dry") and not args.live:
        raise SystemExit("this build drives the motor: --live to go on")
    link.send(b"M" + bytes([0xF4, 1, 0]))             # half way, before home: must be ignored
    link.drain(.3)
    print("move before home: pos", step_line(link)["pos"], "(0 expected)")
    link.home()
    for _ in range(3):                                # the count on the way, against 1600 microsteps/s
        link.move(0, False)
        a = step_line(link)["pos"]
        t0 = time.monotonic()
        run(link, lambda: link.move(0, False), lambda s: False, .9)
        t0 = time.monotonic() - t0
        b = step_line(link)["pos"]
        print(f"crawling: {(b - a) / (t0 + .05):.0f} microsteps/s")
    t = run(link, lambda: link.move(0, False), lambda s: s.flags & FLAG_HOMED and not s.flags & FLAG_HOMING, 8.0)
    print("home", t and round(t, 2), "s", step_line(link)["pos"])
    if t is None:
        raise SystemExit("home not found")
    bad = 0
    for goal in (1.0, 0.0, .5, .599, .5, .51, .5, 0.0):
        want = int(goal * 1000 + .5) * STROKE // 1000
        t = run(link, lambda: link.move(goal, False), lambda s: abs(s.act_pos - round(goal * 1000)) <= 1, 4.0)
        run(link, lambda: link.move(goal, False), lambda s: False, .15)
        at = step_line(link)
        ok = t is not None and abs(at["pos"] - want) <= 1 and at["vel"] == 0
        bad += not ok
        print(f"to {goal:5.3f}: {t and round(t * 1000)} ms, pos {at['pos']} for {want}, vel {at['vel']}", "" if ok else "  <-- WRONG")
    # the controller goes quiet in the middle of a fast move: it has to come down the ramp and stay
    run(link, lambda: link.move(1.0, False), lambda s: False, .4)
    link.drain(.3)
    a = step_line(link)
    link.drain(.3)
    b = step_line(link)
    ok = a["vel"] == 0 and a["pos"] == b["pos"] and 500 < a["pos"] < STROKE
    bad += not ok
    print("quiet mid-move: stands at", a["pos"], b["pos"], "" if ok else "  <-- WRONG")
    link.close()
    print("ALL OK" if not bad else f"{bad} WRONG")
    return bad


if __name__ == "__main__":
    sys.exit(main())
