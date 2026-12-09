"""PC: move the linear actuator and nothing else -- no fan, no valve, no network of any kind.

    python scripts/yamabiko_jog.py low                  # toward the low note (pwm < 0) until the end stop
    python scripts/yamabiko_jog.py high --seconds 1.5   # toward the high note (pwm > 0) for 1.5 s
    python scripts/yamabiko_jog.py pwm -0.4 --seconds 3 --no-stop-at-end
    python scripts/yamabiko_jog.py off                  # outputs to safe (actuator 0, valve shut, fan off)

The command goes straight to the firmware's 'C' packet (flute_rl/yamabiko/hw.Link.command): the sign is the
PWM of the H bridge, + raises the pitch (the tube gets shorter).  Every 0.1 s it prints the current through the
0.1 ohm shunt in the driver's GND leg, so a motor that is not connected (0 mV) is told apart from one resting
against an end stop (the switch cuts the current) and from one running (tens of mV).

Needs the command server on the UNO Q.  ``--host`` for Wi-Fi (no adb needed), else it forwards over adb.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flute_rl.yamabiko.remote import Remote  # noqa: E402

MOVING_MV = 3          # at or below: the end switch cut the current, or nothing is connected (server.MOVING_MV)


def jog(rig, pwm, seconds, stop_at_end=True, period=.1):
    """Hold ``pwm`` for ``seconds``, or until the current stops flowing after it has flowed."""
    rig.limit(max(abs(pwm), .05))
    rig.actuator(pwm)
    t0, moved, peak, why = time.monotonic(), False, 0, "the time was up"
    try:
        while True:
            t = time.monotonic() - t0
            st = rig.status()
            mv, now = st.get("isense_mv", -1), st.get("isense_peak_mv", -1)
            peak = max(peak, now)
            moved = moved or now > MOVING_MV
            print(f"  {t:5.2f} s  pwm {st.get('applied_pwm', 0):+.2f}  isense {mv:4d} mV (peak {now:4d})", flush=True)
            if t >= seconds:
                break
            if stop_at_end and moved and now <= MOVING_MV:
                why = f"the end stop cut the current after {t:.2f} s"
                break
            time.sleep(period)
    finally:
        rig.actuator(0.0)
    if peak <= MOVING_MV:
        print(f"no current at all (peak {peak} mV): the motor is not connected to J2 -- it did not move")
    else:
        print(f"stopped: {why} (peak {peak} mV)")
    return peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("where", choices=["low", "high", "pwm", "off"])
    ap.add_argument("value", nargs="?", type=float, default=None, help='the PWM for "pwm" (-1..1)')
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--speed", type=float, default=1.0, help='|PWM| for "low" and "high" (default full)')
    ap.add_argument("--no-stop-at-end", action="store_true", help="keep pushing after the end switch cuts the current")
    ap.add_argument("--host", default=None, help="the UNO Q over Wi-Fi, e.g. 192.168.50.160 (else adb)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    kw = {"host": args.host, "forward": False} if args.host else {}
    with Remote(port=args.port, **kw) as rig:
        if args.where == "off":
            rig.stop(force=True)
            print("outputs to safe")
            return
        pwm = {"low": -abs(args.speed), "high": abs(args.speed)}.get(args.where)
        if pwm is None:
            if args.value is None:
                raise SystemExit('give the PWM: yamabiko_jog.py pwm -0.4')
            pwm = args.value
        st = rig.status()
        if st.get("flip"):
            print("note: the server runs with the actuator's sign flipped (--flip)")
        print(f"{args.where} at pwm {pwm:+.2f} for up to {args.seconds} s (fan off, valve shut)")
        jog(rig, pwm, args.seconds, not args.no_stop_at_end)


if __name__ == "__main__":
    main()
