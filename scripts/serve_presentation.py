"""PC: the talk's slides (presentation/index.html and presenter.html), and /api/* passed on to the rig's page.

    python scripts/serve_presentation.py [--port 8790] [--rig http://<UNO Q address>:8080]
    # then open http://127.0.0.1:8790/presentation/index.html (P opens the presenter window)

The repository root is served (the slides take pictures and videos from media/ and docs/) without caching, so
an edited slide shows on reload.  The slides' live demo calls the rig's whistle page
(scripts/yamabiko_web.py on the UNO Q: /api/whistle/memorize, /replay, /status, /plays); its requests go
through here, so the slides and the rig share one origin (no CORS) and the camera works on localhost.
Without --rig the demo shows "接続できません".  Only the Python standard library.

Why it stopped is kept in runs/presentation/serve_<port>.log (--log to move it): the start (pid, parent pid,
arguments), a line a minute while it runs, the demo's calls to the rig that fail and the ones that change
something (memorize, replay, step...), errors with their traceback, a signal or Ctrl+C, and how it ended.  A
run killed from outside (the app stopping its preview, Task Manager, taskkill /F) cannot write its end: the
next start says so, with the last minute it was seen alive.
"""
from __future__ import annotations

import argparse
import atexit
import logging
import os
import signal
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("slides")
COUNTS = {"requests": 0, "api": 0, "api_failed": 0, "errors": 0}
END = {"why": ""}


class Handler(SimpleHTTPRequestHandler):
    rig = ""

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        return

    def _proxy(self) -> None:
        COUNTS["api"] += 1
        if not self.rig:
            return self._reply(502, b'{"error":"no rig (start with --rig http://<UNO Q>:8080)"}')
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        req = urllib.request.Request(self.rig.rstrip("/") + self.path, data=body, method=self.command,
                                     headers={"Content-Type": self.headers.get("Content-Type", "application/json")})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                data = r.read()
                self._reply(r.status, data, r.headers.get("Content-Type", "application/json"))
                if self.command != "GET":
                    log.info("rig %s %s -> %d in %.2f s %s", self.command, self.path, r.status,
                             time.monotonic() - t0, (body or b"")[:200].decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            COUNTS["api_failed"] += 1
            data = exc.read()
            log.warning("rig %s %s -> HTTP %d: %s", self.command, self.path, exc.code,
                        data[:300].decode("utf-8", "replace"))
            self._reply(exc.code, data, exc.headers.get("Content-Type", "application/json"))
        except (urllib.error.URLError, OSError) as exc:
            COUNTS["api_failed"] += 1
            log.warning("rig %s %s unreachable after %.2f s: %s", self.command, self.path, time.monotonic() - t0, exc)
            self._reply(502, ('{"error":"rig unreachable: %s"}' % str(exc).replace('"', "'")).encode())

    def _reply(self, code: int, data: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        COUNTS["requests"] += 1
        if self.path.startswith("/api/"):
            return self._proxy()
        if self.path in ("/", "/index.html"):
            self.send_response(302)
            self.send_header("Location", "/presentation/index.html")
            return self.end_headers()
        super().do_GET()

    def do_POST(self) -> None:
        COUNTS["requests"] += 1
        if self.path.startswith("/api/"):
            return self._proxy()
        self._reply(404, b"{}")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR lets a second server take a port in use without an error (both then answer):
    # ask for the port alone there, so a second start fails and says so.
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self) -> None:
        if sys.platform == "win32":
            import socket
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return  # the browser dropped a video it was loading (a seek, a slide change): normal
        COUNTS["errors"] += 1
        log.error("error serving %s:\n%s", client_address, traceback.format_exc().rstrip())


def last_run(path: Path) -> str:
    """How the previous run in this log ended, when it did not say so itself."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    starts = [i for i, l in enumerate(lines) if " start pid " in l]
    for start, stop in reversed(list(zip(starts, starts[1:] + [len(lines)]))):
        run = lines[start:stop]
        if any(" end: could not listen" in l for l in run):
            continue  # a start that found the port taken: look at the run before it
        if any(" end: " in l for l in run[1:]):
            return ""  # it said how it ended
        seen = next((l[:19] for l in reversed(run) if l[:4].isdigit()), "?")
        pid = lines[start].split(" start ", 1)[1].split(" port ", 1)[0]
        return (f"the previous run (started {lines[start][:19]}, {pid}) wrote no end: it was killed "
                f"from outside (the app stopping its preview, taskkill /F, a shutdown), last seen alive {seen}")
    return ""


def heartbeat(stop: threading.Event, every: float) -> None:
    t0 = time.monotonic()
    while not stop.wait(every):
        log.info("alive %.0f min: %d requests, %d to the rig (%d failed), %d errors",
                 (time.monotonic() - t0) / 60, COUNTS["requests"], COUNTS["api"], COUNTS["api_failed"], COUNTS["errors"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--rig", default="", help="the rig's whistle page, e.g. http://192.168.1.50:8080")
    parser.add_argument("--log", type=Path, default=None, help="default runs/presentation/serve_<port>.log")
    parser.add_argument("--heartbeat", type=float, default=60.0, help="seconds between the 'alive' lines")
    args = parser.parse_args()

    path = args.log or ROOT / "runs" / "presentation" / f"serve_{args.port}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    note = last_run(path)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)
    log.info("start pid %d (parent %d) port %d rig %s python %s: %s", os.getpid(), os.getppid(), args.port,
             args.rig or "(none)", sys.version.split()[0], " ".join(sys.argv))

    def on_exit() -> None:
        log.info("end: %s", END["why"] or "the interpreter exited (no signal seen)")
        logging.shutdown()

    atexit.register(on_exit)

    def on_signal(num, frame) -> None:
        END["why"] = f"signal {signal.Signals(num).name}"
        log.warning("received %s, stopping", signal.Signals(num).name)
        raise KeyboardInterrupt

    for name in ("SIGINT", "SIGTERM", "SIGBREAK", "SIGHUP"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), on_signal)
            except (OSError, ValueError):
                pass

    def on_thread_error(a: threading.ExceptHookArgs) -> None:
        log.error("thread %s died:\n%s", a.thread.name if a.thread else "?",
                  "".join(traceback.format_exception(a.exc_type, a.exc_value, a.exc_traceback)).rstrip())

    threading.excepthook = on_thread_error
    handler = type("RigHandler", (Handler,), {"rig": args.rig})
    try:
        server = Server((args.bind, args.port), partial(handler, directory=str(ROOT)))
    except OSError as exc:
        END["why"] = f"could not listen on {args.bind}:{args.port} ({exc}): another server already has the port?"
        log.error(END["why"])
        sys.exit(1)
    if note:  # only now: with the port taken, the run before is surely gone
        log.warning(note)
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop, args.heartbeat), name="heartbeat", daemon=True).start()
    print(f"slides on http://{args.bind}:{args.port}/presentation/index.html, rig: {args.rig or '(none)'}, "
          f"log: {path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        END["why"] = END["why"] or "Ctrl+C"
    except BaseException:
        END["why"] = "crashed:\n" + traceback.format_exc().rstrip()
        raise
    finally:
        stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
