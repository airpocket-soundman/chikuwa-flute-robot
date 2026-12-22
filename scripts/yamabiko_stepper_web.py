"""A page to move the stepper actuator by hand.  Runs on the UNO Q with mcu/stepper_jog on the MCU and
yamabiko_server.py stopped (both want /dev/ttyHS1).  No fan and no sound.

    python3 scripts/yamabiko_stepper_web.py [--port 8090]        then http://<UNO Q>:8090/
    python scripts/yamabiko_stepper_web.py --fake --host 127.0.0.1     the page alone on a PC, nothing moves

The place is counted, not measured: after a stall it is wrong until it is set again on the page.  A held button
moves only while the page keeps saying so (HOLD_S); like the play page there is no password, home LAN only.
"""
import argparse
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STEP_MM = 12 / 800            # 12 mm a turn, 800 microsteps a turn
RANGE_MM = 130.0              # STROKE of mcu/stepper_jog; 115 mm of it had been run before (docs/stepper.md)
MAX_MM_S = 150.0
MAX_ACCEL = 6000.0            # mm/s^2: the last that kept its place without the plunger (docs/stepper.md)
BLIND_MM_S = 20.0             # while the place is not known: slow, and
BLIND_MM = 10.0               # a click no further than this
FAR_MM = 119.0                # a held button without a known place: up to the sketch's longest move
HOLD_S = 0.7


class SerialPort:
    def __init__(self, dev="/dev/ttyHS1"):
        import termios
        self.fd = os.open(dev, os.O_RDWR | os.O_NOCTTY)
        a = termios.tcgetattr(self.fd)
        a[0] = a[1] = a[3] = 0
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        a[4] = a[5] = termios.B921600
        a[6][termios.VMIN], a[6][termios.VTIME] = 0, 1
        termios.tcsetattr(self.fd, termios.TCSANOW, a)
        termios.tcflush(self.fd, termios.TCIOFLUSH)

    def write(self, text):
        os.write(self.fd, text.encode())

    def read(self):
        return os.read(self.fd, 256).decode(errors="replace")


class FakePort:
    """Answers like the sketch, for the page on a PC and the tests."""

    def __init__(self):
        self.out, self.move, self.sent = "", None, []

    def write(self, text):
        self.sent.append(text.strip())
        for line in text.split("\n"):
            w = line.split()
            if not w:
                continue
            if w[0] == "?":
                self.out += "stepper_jog, cycles/us 160\n"
            elif w[0] == "O":
                self.out += "ORIGIN SET\n"
            elif w[0] == "J":
                n, v = int(w[1]), int(w[2])
                self.move = (time.monotonic(), n, v)
            elif w[0] == "R":
                self.move = (time.monotonic(), 0, 1)
                self.trips = int(w[2])
            elif w[0] == "X":
                if self.move:
                    t0, n, v = self.move
                    done = min(abs(n), int((time.monotonic() - t0) * v))
                    self.finish(done if n > 0 else -done, n)
                else:
                    self.out += "OFF\n"

    def finish(self, done, n):
        self.move = None
        self.out += f"DONE {done} of {n} in 1 ms, worst late 0 us, pos 0\n"

    def read(self):
        time.sleep(.02)
        if self.move and time.monotonic() - self.move[0] > abs(self.move[1]) / self.move[2] + .1:
            self.finish(self.move[1], self.move[1])
        out, self.out = self.out, ""
        return out


class Stepper:
    def __init__(self, port):
        self.port = port
        self.lock = threading.RLock()
        self.steps = 0
        self.known = False
        self.busy = False
        self.ready = False
        self.held = None               # time of the last sign of life of a held button
        self.note = ""
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._watch, daemon=True).start()
        self.port.write("X\n?\n")

    def _reader(self):
        buf = ""
        while True:
            buf += self.port.read()
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                self._line(line.strip())

    def _line(self, line):
        with self.lock:
            if line.startswith("stepper_jog"):
                self.ready = True
            m = re.match(r"DONE (-?\d+) of ", line)
            if m:
                self.steps += int(m[1])
            if line.startswith(("DONE", "OUT OF RANGE", "NO ORIGIN")):
                self.busy, self.held = False, None
                if not line.startswith("DONE"):
                    self.note = line

    def _watch(self):
        while True:
            time.sleep(.05)
            with self.lock:
                if self.held is not None and time.monotonic() - self.held > HOLD_S:
                    self.held = None
                    self.port.write("X\n")
                    self.note = "ページからの合図が途切れたので止めました"

    def state(self):
        with self.lock:
            return {"mm": round(self.steps * STEP_MM, 2) if self.known else None, "busy": self.busy,
                    "ready": self.ready, "note": self.note, "range": RANGE_MM}

    def _speed(self, d):
        v = min(max(float(d.get("speed", 20)), 5.0), MAX_MM_S)
        a = min(max(float(d.get("accel", 300)), 100.0), MAX_ACCEL)
        if not self.known:
            v = min(v, BLIND_MM_S)
        return round(v / STEP_MM), round(a / STEP_MM)

    def do(self, d):
        """One order from the page; an error text, or None."""
        op = d.get("op")
        with self.lock:
            if op == "stop":
                self.held = None
                self.port.write("X\n")
                return None
            if op == "alive":
                if self.held is not None:
                    self.held = time.monotonic()
                return None
            if not self.ready:
                self.port.write("?\n")
                return "MCU にテスト用のプログラム(stepper_jog)が入っていません"
            if self.busy:
                return "動いている間は次の命令を受け付けません"
            self.note = ""
            if op == "origin":
                mm = min(max(float(d["mm"]), 0.0), RANGE_MM)
                self.steps, self.known = round(mm / STEP_MM), True
                return None
            if op == "forget":
                self.known = False
                return None
            v, a = self._speed(d)
            if op == "trips":
                if not self.known:
                    return "先に基準の位置を決めてください"
                n, count = round(float(d["mm"]) / STEP_MM), min(max(int(d["count"]), 1), 20)
                if n == 0 or not 0 <= self.steps + n <= round(RANGE_MM / STEP_MM):
                    return f"往復の先が 0〜{RANGE_MM:g} mm の外に出ます"
                self.busy = True
                self.port.write(f"O {self.steps}\nR {n} {count} {v} {a}\n")
                return None
            if op == "goto":
                if not self.known:
                    return "先に基準の位置を決めてください"
                target = float(d["mm"])
            elif op in ("jog", "hold"):
                mm = float(d["mm"])
                if op == "hold":
                    mm = (RANGE_MM + 1 if self.known else FAR_MM) * (1 if mm > 0 else -1)
                elif not self.known:
                    mm = min(max(mm, -BLIND_MM), BLIND_MM)
                target = self.steps * STEP_MM + mm
            else:
                return "知らない命令です"
            if self.known:
                target = min(max(target, 0.0), RANGE_MM)
            n = round(target / STEP_MM) - self.steps
            if n == 0:
                return "範囲の端なので、これ以上は動きません" if op != "goto" else None
            self.busy = True
            self.held = time.monotonic() if op == "hold" else None
            self.port.write(f"J {n} {v} {a}\n")
        return None


PAGE = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>アクチュエーター手動操作</title>
<style>
:root{color-scheme:light dark;--bg:#f4f5f3;--card:#fff;--ink:#1c2321;--sub:#5c6663;--line:#d5dad7;--go:#0d6b5c;--goink:#fff;--stop:#c62828}
@media(prefers-color-scheme:dark){:root{--bg:#141817;--card:#1e2422;--ink:#e8edeb;--sub:#9ba6a2;--line:#38413e;--go:#3fb8a2;--goink:#06211c;--stop:#e5534b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,"Yu Gothic UI",sans-serif}
main{max-width:640px;margin:0 auto;padding:16px 16px 110px}h1{font-size:20px;margin:0 0 12px}h2{font-size:15px;margin:0 0 8px}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:12px}
#mm{font-size:40px;font-weight:700;font-variant-numeric:tabular-nums;line-height:1.2}#st{color:var(--sub)}
.bar{position:relative;height:12px;border-radius:6px;background:var(--line);margin:12px 0 4px}.bar i{position:absolute;top:-4px;width:8px;height:20px;margin-left:-4px;border-radius:3px;background:var(--go)}
.row{display:flex;gap:8px;flex-wrap:wrap}#jogs{display:grid;grid-template-columns:repeat(3,1fr)}.ends{display:flex;justify-content:space-between;color:var(--sub);font-size:13px}
button{flex:1 1 0;min-width:64px;min-height:46px;border:1px solid var(--line);border-radius:8px;background:transparent;color:inherit;font:inherit;cursor:pointer;touch-action:manipulation}
button.go{background:var(--go);color:var(--goink);border-color:var(--go);font-weight:600}button:disabled{opacity:.4;cursor:default}
button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid var(--go);outline-offset:2px}
.hold{min-height:84px;font-size:18px;touch-action:none;user-select:none;-webkit-user-select:none}
label{display:block;margin:4px 0}input[type=range]{width:100%;accent-color:var(--go)}input[type=number],select{font:inherit;padding:8px;border:1px solid var(--line);border-radius:8px;background:transparent;color:inherit;width:110px}
select{width:100%;background:var(--card)}.sub{color:var(--sub);font-size:14px;margin:8px 0 0}
#stopbar{position:fixed;left:0;right:0;bottom:0;padding:12px 16px;background:var(--bg);border-top:1px solid var(--line)}#stop{display:block;width:100%;max-width:608px;margin:0 auto;min-height:60px;background:var(--stop);border-color:var(--stop);color:#fff;font-size:20px;font-weight:700}
#msg{min-height:1.6em;color:var(--stop);margin:4px 0 0}
</style><main><h1>アクチュエーター手動操作</h1>
<section><div id="mm">--</div><div id="st" aria-live="polite">接続中</div>
<div class="bar"><i id="dot" hidden></i></div><div class="ends"><span>0 mm 低音側</span><span>@RANGE@ mm 高音側</span></div><p id="msg" role="alert"></p></section>
<section><h2>押している間だけ動かす</h2><div class="row"><button class="go hold" data-hold="-1">◀ 低音側</button><button class="go hold" data-hold="1">高音側 ▶</button></div>
<h2 style="margin-top:16px">決まった距離だけ動かす(mm)</h2><div class="row" id="jogs"></div></section>
<section><h2>速さ</h2><label>速度 <b id="vv">20</b> mm/秒<input type="range" id="speed" min="5" max="150" step="5" value="20"></label>
<label>加速<select id="accel"><option value="300">ゆっくり(0.3 m/s²)</option><option value="1500">普通(1.5 m/s²)</option><option value="6000">最大(6 m/s²)</option></select></label>
<p class="sub" id="cap"></p></section>
<section><h2>基準の位置</h2><div class="row"><button data-origin="0">今の位置を 0 mm(低音側)にする</button><button data-origin="@RANGE@">今の位置を @RANGE@ mm(高音側)にする</button></div>
<div class="row" style="margin-top:8px"><button id="forget">位置がずれた(基準を取り消す)</button></div>
<p class="sub">位置はパルスの数で、実測ではありません。脱調したら基準を取り消して、決め直してください。</p></section>
<section><h2>位置を指定して動かす</h2><div class="row"><input type="number" id="to" min="0" max="@RANGE@" step="0.5" value="50" aria-label="行き先 mm"><button class="go need" id="goto">この位置へ</button></div>
<div class="row" style="margin-top:8px">@PLACES@</div>
<h2 style="margin-top:16px">往復させる</h2><div class="row"><label>距離 mm <input type="number" id="tm" min="-@RANGE@" max="@RANGE@" step="0.5" value="10"></label><label>回数 <input type="number" id="tn" min="1" max="20" value="5"></label></div>
<div class="row"><button class="go need" id="trips">今の位置から往復</button></div></section></main>
<div id="stopbar"><button id="stop">止める</button></div>
<script>
const $=i=>document.getElementById(i);let S={},alive=null,seq=0;
async function send(o){try{const r=await fetch('cmd',{method:'POST',headers:{'Content-Type':'application/json','X-Stepper':'1'},body:JSON.stringify({speed:+$('speed').value,accel:+$('accel').value,...o})});const j=await r.json();if(j.error)$('msg').textContent=j.error;else if(o.op!='alive'&&o.op!='stop')$('msg').textContent='';show(j.state);return !j.error}catch(e){$('msg').textContent='UNO Q につながりません';return false}}
function show(s){S=s;speeds();const k=s.mm!==null;$('mm').textContent=k?s.mm.toFixed(1)+' mm':'位置は未設定';$('st').textContent=!s.ready?'テスト用プログラムの応答を待っています':s.busy?'動作中(表示は動く前の位置)':'停止中';
$('dot').hidden=!k;if(k)$('dot').style.left=Math.min(100,Math.max(0,s.mm/s.range*100))+'%';if(s.note)$('msg').textContent=s.note;
document.querySelectorAll('main button').forEach(b=>{if(!b.dataset.hold)b.disabled=!s.ready||s.busy||(b.classList.contains('need')&&!k)})}
function speeds(){const v=+$('speed').value,k=S.mm!=null,c=!k&&v>20;$('vv').textContent=c?'20(選択は '+v+')':v;$('cap').textContent=c?'基準の位置が未設定なので、20 mm/秒に抑えています。下の「基準の位置」を決めると、選んだ速度で動きます。':'仕様の最高速は80 mm/秒です。短い距離では、加速が「ゆっくり」だと選んだ速度に届きません。';$('cap').style.color=c?'var(--stop)':''}
async function poll(){try{show(await(await fetch('state')).json())}catch(e){$('st').textContent='UNO Q につながりません'}setTimeout(poll,S.busy?150:600)}
for(const d of [-10,-1,-0.1,0.1,1,10]){const b=document.createElement('button');b.textContent=(d>0?'+':'−')+Math.abs(d);b.onclick=()=>send({op:'jog',mm:d});$('jogs').append(b)}
async function release(){if(alive===null)return;clearInterval(alive);alive=null;seq++;await send({op:'stop'})}
document.querySelectorAll('[data-hold]').forEach(b=>{const start=async()=>{if(alive!==null)return;const me=++seq;alive=setInterval(()=>send({op:'alive'}),200);const ok=await send({op:'hold',mm:+b.dataset.hold});if(me!==seq){if(ok)send({op:'stop'})}else if(!ok){clearInterval(alive);alive=null}};
b.addEventListener('pointerdown',e=>{if(e.button)return;b.setPointerCapture(e.pointerId);start()});for(const n of ['pointerup','pointercancel','lostpointercapture','blur'])b.addEventListener(n,release);
b.addEventListener('contextmenu',e=>e.preventDefault());b.addEventListener('keydown',e=>{if((e.key==' '||e.key=='Enter')&&!e.repeat){e.preventDefault();start()}});b.addEventListener('keyup',release)});
addEventListener('blur',release);document.addEventListener('visibilitychange',()=>{if(document.hidden)release()});
$('speed').oninput=speeds;$('stop').onclick=()=>{release();send({op:'stop'})};
document.querySelectorAll('[data-origin]').forEach(b=>b.onclick=()=>send({op:'origin',mm:+b.dataset.origin}));$('forget').onclick=()=>send({op:'forget'});
$('goto').onclick=()=>send({op:'goto',mm:+$('to').value});document.querySelectorAll('[data-to]').forEach(b=>b.onclick=()=>send({op:'goto',mm:+b.dataset.to}));
$('trips').onclick=()=>send({op:'trips',mm:+$('tm').value,count:+$('tn').value});poll();
</script></html>"""
PAGE = PAGE.replace("@RANGE@", f"{RANGE_MM:g}").replace("@PLACES@", "".join(
    f'<button class="need" data-to="{RANGE_MM * k / 4:g}">{RANGE_MM * k / 4:g}</button>' for k in range(5)))


def handler(stepper):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, code, body, kind="application/json"):
            body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, PAGE, "text/html")
            elif self.path == "/state":
                self.reply(200, json.dumps(stepper.state()))
            else:
                self.reply(404, "{}")

        def do_POST(self):
            body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 4096))
            if self.path != "/cmd" or self.headers.get("X-Stepper") != "1":   # another site's page cannot send it
                return self.reply(403, "{}")
            try:
                error = stepper.do(json.loads(body))
            except (ValueError, KeyError, TypeError, OverflowError, AttributeError):
                error = "命令の値が正しくありません"
            self.reply(200, json.dumps({"error": error, "state": stepper.state()}))

        def log_message(self, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    stepper = Stepper(FakePort() if args.fake else SerialPort())
    print(f"stepper page on port {args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), handler(stepper)).serve_forever()


if __name__ == "__main__":
    main()
