"""Talk to mcu/stepper_jog on the UNO Q (stop yamabiko_server.py first): python3 jog.py "?" "J 200 400 2000" ..."""
import os
import select
import sys
import termios
import time

fd = os.open("/dev/ttyHS1", os.O_RDWR | os.O_NOCTTY)
a = termios.tcgetattr(fd)
a[0] = a[1] = a[3] = 0
a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
a[4] = a[5] = termios.B921600
termios.tcsetattr(fd, termios.TCSANOW, a)
termios.tcflush(fd, termios.TCIOFLUSH)
for cmd in sys.argv[1:]:
    os.write(fd, (cmd + "\n").encode())
    out, end = b"", time.monotonic() + (15 if cmd[0] in "JDGR" else 2)
    while b"\n" not in out and time.monotonic() < end:
        if select.select([fd], [], [], .1)[0]:
            out += os.read(fd, 256)
    print(cmd, "->", out.decode(errors="replace").strip() or "NO ANSWER", flush=True)
    if not out:
        os.write(fd, b"X\n")
        sys.exit(1)
    time.sleep(.6)
