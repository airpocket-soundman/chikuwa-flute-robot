"""PC: make the step8p6 video (about 4 minutes): the technical context first, then the art context.

    python scripts/make_step8_video.py --out media/step8/step8p6_overview.mp4

The same tools as scripts/make_step1_video.py (its drawing helpers are reused): slides drawn with Pillow,
narration by Microsoft's neural voice ja-JP-NanamiNeural through edge-tts (the narration text goes to
Microsoft's speech service), subtitles burnt in, ffmpeg from imageio-ffmpeg.  The material in media/step8/assets:

- sch_{idle,listen,play}.mp4   the diagram of docs/step8-flow.html in each mode, signals moving along the paths
- nnbig_{idle,listen,play}.png the networks joined in series drawn by Netron, the parts a mode uses lit;
                               nn_boxes.json where each part sits (the camera moves to them)
- fleet128.mp4                 the twin learning viewer (docs/twin_viewer/fleet.html): 128 rigs playing, the camera
                               flying to one, the viewer's own sound that follows the camera
- twin_detail.mp4              the detailed model of one rig (docs/twin_viewer/detail.html), a screen recording
and the photos and the step1 demo videos of media/step1 (the rig playing, 2026-11-22).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_step1_video as v1  # noqa: E402
from make_step1_video import (ACC, BG, CARD, FG, H, MUTE, ORANGE, SUB_TOP, W, box, canvas, duration,  # noqa: E402
                              font, label, photo, run, say)

STEP1 = ROOT / "media/step1"
ASSETS = ROOT / "media/step8/assets"
BLUE, DARK = (24, 95, 165), (17, 24, 39)
VENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-r", "30"]
AENC = ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "160k"]
FIT = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x111318,fps=30,setsar=1"


# ----- overlays: the subtitle band and a title label ----------------------------------------------------
def overlay_png(path, text=None, title=None):
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if title:
        f = font(40, True)
        tw = d.textlength(title, font=f)
        d.rounded_rectangle([40, 36, 40 + tw + 48, 36 + 40 + 32], 12, fill=(17, 24, 39, 215))
        d.text((64, 50), title, font=f, fill=(255, 255, 255))
    if text:
        v1.subtitle_band(d, text)
    im.save(path)


# ----- one segment: a picture (still, clip or made to length) with narration lines and subtitles ---------------
def segment(tmp, name, lines, visual, title=None, base_audio=None, min_dur=0.0, fixed=None):
    """``lines``: "shown" or "shown|spoken" (spoken "-": a subtitle without voice, "shown|-|seconds").
    ``visual(T)`` -> (ffmpeg inputs, filter making [vb] from them) for a segment T seconds long.
    ``base_audio``: (input index, volume) of a clip's own sound kept under the voice.  ``fixed``: the length."""
    t, items = .35, []
    for k, line in enumerate(lines):
        shown, _, rest = line.partition("|")
        spoken, _, secs = rest.partition("|")
        if spoken == "-":
            items.append((shown, None, t, t + float(secs or 4)))
            t += float(secs or 4) + .1
            continue
        mp3 = tmp / f"{name}_{k}.mp3"
        say(spoken or shown, mp3)
        d = duration(mp3)
        items.append((shown, mp3, t, t + d))
        t += d + .2
    T = fixed or max(min_dur, t + .45)
    inputs, vf = visual(T)
    n_vis = sum(1 for a in inputs if a == "-i")
    args, filt, audios = list(inputs), [vf], []
    idx = n_vis
    for k, (shown, mp3, a, b) in enumerate(items):
        png = tmp / f"{name}_sub{k}.png"
        overlay_png(png, shown, title)
        args += ["-loop", "1", "-framerate", "30", "-i", png]
        prev = "vb" if k == 0 else f"vs{k - 1}"
        end = b + (.25 if k < len(items) - 1 else 10)
        filt.append(f"[{prev}][{idx}:v]overlay=0:0:enable='between(t,{a:.2f},{min(end, items[k + 1][2] if k + 1 < len(items) else T):.2f})'[vs{k}]")
        idx += 1
    vout = f"vs{len(items) - 1}" if items else "vb"
    if title and not items:
        png = tmp / f"{name}_title.png"; overlay_png(png, None, title)
        args += ["-loop", "1", "-framerate", "30", "-i", png]
        filt.append(f"[vb][{idx}:v]overlay=0:0[vt]"); vout = "vt"; idx += 1
    for k, (shown, mp3, a, b) in enumerate(items):
        if mp3 is None:
            continue
        args += ["-i", mp3]
        ms = int(a * 1000)
        filt.append(f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms}[a{k}]")
        audios.append(f"[a{k}]"); idx += 1
    if base_audio is not None:
        i, vol = base_audio
        filt.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,volume={vol}[ab]")
        audios.append("[ab]")
    if audios:
        filt.append(f"{''.join(audios)}amix=inputs={len(audios)}:normalize=0:duration=longest,apad[aout]")
    else:
        filt.append("anullsrc=r=48000:cl=stereo[aout]")
    out = tmp / f"{name}.mp4"
    run([*args, "-filter_complex", ";".join(filt), "-map", f"[{vout}]", "-map", "[aout]", "-t", f"{T:.2f}",
         *VENC, *AENC, out])
    print(f"{name}: {T:.1f} s", flush=True)
    return out


def still(png):
    return lambda T: (["-loop", "1", "-framerate", "30", "-i", png], "[0:v]format=yuv420p,setsar=1[vb]")


def clip(path, start=0.0, loop=True):
    def make(T):
        return ([*(["-stream_loop", "-1"] if loop else []), "-ss", f"{start}", "-i", path], f"[0:v]{FIT},format=yuv420p[vb]")
    return make


def on_slide(png, video, xy, size):
    """A looping video placed on a slide."""
    def make(T):
        return (["-loop", "1", "-framerate", "30", "-i", png, "-stream_loop", "-1", "-i", video],
                f"[1:v]scale={size[0]}:{size[1]},fps=30[cv];[0:v][cv]overlay={xy[0]}:{xy[1]}:shortest=0,format=yuv420p,setsar=1[vb]")
    return make


# ----- the Netron drawing, a camera moving between its parts ----------------------------------------------------
def netron_pan(tmp, mode, parts):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    boxes = json.loads((ASSETS / "nn_boxes.json").read_text())

    def make(T):
        src = Image.open(ASSETS / f"nnbig_{mode}.png").convert("RGB")
        iw, ih = src.size
        full_h = ih * 1.03
        pad = int(full_h * 16 / 9 / 2) + 50
        big = Image.new("RGB", (iw + 2 * pad, ih + 2 * pad), (59, 59, 59)); big.paste(src, (pad, pad))
        levels = [(1.0, big), (.5, big.resize((big.width // 2, big.height // 2), Image.LANCZOS)),
                  (.25, big.resize((big.width // 4, big.height // 4), Image.LANCZOS))]
        keys = [(iw / 2, ih / 2, full_h)]
        for p in parts:
            x0, y0, x1, y1 = boxes[p]
            keys.append(((x0 + x1) / 2, (y0 + y1) / 2, max(y1 - y0, (x1 - x0) * 9 / 16) * 1.18))
        n = len(keys) - 1
        frames = int(T * 30)
        out = tmp / f"pan_{mode}.mp4"
        proc = subprocess.Popen([v1.ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{W}x{H}", "-r", "30", "-i", "-", *VENC, str(out)], stdin=subprocess.PIPE)
        ease = lambda u: u * u * (3 - 2 * u)  # noqa: E731
        for f in range(frames):
            u = f / max(frames - 1, 1) * n                       # each leg: 40 % moving, 60 % holding
            k = min(int(u), n - 1); w = u - k
            w = ease(min(w / .4, 1.0))
            (ax, ay, ah), (bx, by, bh) = keys[k], keys[k + 1]
            cx, cy = ax + (bx - ax) * w, ay + (by - ay) * w
            h = ah * (bh / ah) ** w                               # zoom evenly (log scale)
            wv = h * 16 / 9
            enough = [(s, im) for s, im in levels if wv * s >= W]     # the smallest copy still sharper than the frame
            scale, img = min(enough, key=lambda x: x[0]) if enough else levels[0]
            box_ = [(cx - wv / 2 + pad) * scale, (cy - h / 2 + pad) * scale, (cx + wv / 2 + pad) * scale, (cy + h / 2 + pad) * scale]
            fr = img.crop(tuple(int(round(v)) for v in box_)).resize((W, H), Image.BILINEAR)
            proc.stdin.write(fr.tobytes())
        proc.stdin.close(); proc.wait()
        return (["-i", out], "[0:v]format=yuv420p,setsar=1[vb]")
    return make


# ----- slides ------------------------------------------------------------------------------------------------------
def dark_photo(path, alpha=150):
    from PIL import Image
    im = photo(path, (W, H)).convert("RGBA")
    im.alpha_composite(Image.new("RGBA", (W, H), (10, 14, 22, alpha)))
    return im.convert("RGB")


def slides(tmp):
    from PIL import Image, ImageDraw
    s = {}

    im = dark_photo(STEP1 / "装置全景.jpg", 120); d = ImageDraw.Draw(im)
    d.text((90, 560), "やまびこ1号", font=font(110, True), fill=(255, 255, 255))
    d.text((96, 710), "口笛を聴いて、笛で吹き返すフィジカルAI", font=font(52), fill=(229, 231, 235))
    d.text((96, 790), "step8p6 — 耳から演奏まで、すべてニューラルネットワークで", font=font(36), fill=(190, 196, 206))
    im.save(tmp / "title.png"); s["title"] = tmp / "title.png"

    im, d = canvas("体のつくり", "Hardware")
    shots = [("装置全景.jpg", "全体"), ("ファン、タンギングサーボ、笛吹き込み部.jpg", "ファン（息）・サーボ弁（舌）"),
             ("リニアアクチュエータ.jpg", "リニアアクチュエータ（ピストン）"), ("Arduinoと自作基板.jpg", "Arduino UNO Q と自作基板")]
    for k, (fn, lab) in enumerate(shots):
        x, y = 70 + (k % 2) * 900, 170 + (k // 2) * 375
        im.paste(photo(STEP1 / fn, (860, 350)), (x, y)); label(d, (x + 16, y + 16), lab, 30)
    im.save(tmp / "hw.png"); s["hw"] = tmp / "hw.png"

    im, d = canvas("全部を NN に", "step8p6")
    chain = [("耳", "CNN"), ("記憶", "行列 W"), ("演奏", "GRU"), ("弁", "GRU")]
    for k, (a, b) in enumerate(chain):
        x = 120 + k * 430
        box(d, (x, 300, x + 330, 470), a, sub=b, size=48, sub_size=30)
        if k < 3:
            v1.arrow(d, (x + 340, 385), (x + 420, 385))
    box(d, (340, 560, 800, 700), "指揮役", sub="ボタン → 待機・聞く・演奏", size=42, sub_size=28, edge=ORANGE)
    box(d, (1000, 560, 1580, 700), "終わり判定", sub="曲が終わったか", size=42, sub_size=28, edge=ORANGE)
    d.text((120, 200), "入力はいつも同じ：マイク 320 サンプルとボタン。10 ms ごとに 1 回", font=font(40, True), fill=FG)
    d.text((120, 770), "NN の外に残すもの：非常停止・出力の上限・時間切れ", font=font(34), fill=MUTE)
    im.save(tmp / "chain.png"); s["chain"] = tmp / "chain.png"

    for mode, head, items in [
        ("listen", "聞く", ["マイク：人の口笛", "耳 NN → 特徴 128", "記憶 W に書き込む", "（演奏 NN・弁 NN は休み）"]),
        ("play", "演奏", ["マイク：自分の笛の音", "記憶 W から楽譜を読む", "演奏 NN・弁 NN が動かす", "終わり判定 → 待機へ"])]:
        im, d = canvas("モードで変わる配線", head)
        d.rounded_rectangle((1210, 220, 1860, 860), 20, fill=CARD, outline=BLUE if mode == "listen" else ORANGE, width=4)
        d.text((1250, 250), f"{head}モード", font=font(52, True), fill=BLUE if mode == "listen" else ORANGE)
        y = 360
        for it in items:
            d.text((1250, y), it, font=font(36), fill=FG if not it.startswith("（") else MUTE); y += 90
        im.save(tmp / f"mode_{mode}.png"); s[f"mode_{mode}"] = tmp / f"mode_{mode}.png"

    im, d = canvas("記憶は 4 か所", "音符のファイルはない")
    rows = [("記憶 W（お手本）", "時刻の札 k と音の特徴 v の積を 1 枚の行列に重ねる", "次の曲を聞くまで", (14, 110, 86)),
            ("演奏の記録", "前回のずれ・PWM。次の演奏で先回りして直す", "「もう一度」の 1 回だけ", (153, 60, 29)),
            ("GRU の状態", "演奏 NN 64 個・弁 NN 32 個。10 ms ごとに上書き", "1 回の演奏の中だけ", (83, 74, 183)),
            ("NN の重み", "学習で身につけた吹き方・聞き方", "学習し直すまで", (95, 94, 90))]
    for k, (a, b, c, col) in enumerate(rows):
        y = 190 + k * 170
        d.rounded_rectangle((90, y, 1830, y + 140), 16, fill=CARD, outline=col, width=4)
        d.text((130, y + 22), a, font=font(44, True), fill=col)
        d.text((130, y + 84), b, font=font(32), fill=FG)
        d.text((1450, y + 50), c, font=font(32, True), fill=MUTE)
    im.save(tmp / "memory.png"); s["memory"] = tmp / "memory.png"

    im, d = canvas("シミュレーターでの成績", "音程が ±25 cent に入る割合")
    cols = ["", "短い曲 4〜12 秒", "20〜29 秒", "長い曲 40〜58 秒"]
    data = [("step8p4（前の版）", "0.57", "0.65", "0.29"), ("step8p6（今の版）", "0.59", "0.68", "0.68"),
            ("規則で作った楽譜", "0.69", "0.80", "0.72")]
    xs = [120, 760, 1150, 1500]
    for x, c in zip(xs, cols):
        d.text((x, 230), c, font=font(36, True), fill=MUTE)
    for k, row in enumerate(data):
        y = 320 + k * 130
        d.rounded_rectangle((90, y - 20, 1830, y + 90), 14, fill=CARD if k != 1 else (255, 241, 234))
        for j, (x, c) in enumerate(zip(xs, row)):
            d.text((x, y), c, font=font(50 if j else 40, j == 0 or k == 1), fill=ORANGE if (k == 1 and j) else FG)
    d.text((120, 760), "記憶を学び直し（60 秒までの曲・調の求め方）、長い曲が吹けるようになった", font=font(34), fill=FG)
    d.text((120, 820), "実機での確かめは、モーターの交換のあと", font=font(34), fill=MUTE)
    im.save(tmp / "results.png"); s["results"] = tmp / "results.png"

    im = Image.new("RGB", (W, H), (12, 15, 22)); d = ImageDraw.Draw(im)
    d.text((W / 2 - d.textlength("アートとしての文脈", font=font(96, True)) / 2, 400), "アートとしての文脈", font=font(96, True), fill=(255, 255, 255))
    t2 = "身体を得た AI は、どのような個体になるのか"
    d.text((W / 2 - d.textlength(t2, font=font(44)) / 2, 560), t2, font=font(44), fill=(190, 196, 206))
    im.save(tmp / "art.png"); s["art"] = tmp / "art.png"

    def quote(name, photo_name, big, small):
        im = dark_photo(STEP1 / photo_name, 175); d = ImageDraw.Draw(im)
        y = 300
        for ln in big:
            d.text((110, y), ln, font=font(64, True), fill=(255, 255, 255)); y += 92
        y += 30
        for ln in small:
            d.text((114, y), ln, font=font(38), fill=(209, 213, 219)); y += 60
        im.save(tmp / f"{name}.png"); s[name] = tmp / f"{name}.png"
    quote("q_ask", "笛部1.jpg", ["身体を持つ存在の音を、", "異なる身体で実現することに", "どんな価値があるか"],
          ["同じ音は合成してスピーカーから鳴らせる。", "それでも実物の笛を、E2E のフィジカル AI で吹くのはなぜか。"])
    quote("q_self", "笛部2.jpg", ["毎回違いながら、", "この個体の演奏だと感じられる"],
          ["身体の偏りが経験を偏らせ、経験の差が学習の差になる。", "準備の間、ためらい、吹き直し — 機械の息遣いに、人は気配を読み取る。"])
    quote("q_next", "笛吹き込み部、マイク.jpg", ["野鳥のさえずりと、", "人の口笛言語へ"],
          ["夜明けの鳥のコーラスに、合成音ではなく本物の笛で加わり、返す。", "体の違いが、吹き方の「方言」を生む。"])

    im = dark_photo(STEP1 / "装置全景.jpg", 165); d = ImageDraw.Draw(im)
    for k, ln in enumerate(["ファンが回り、ピストンが動き、", "少し遅れて口笛が返ってくる。"]):
        d.text((110, 380 + k * 100), ln, font=font(66, True), fill=(255, 255, 255))
    d.text((114, 640), "やまびこ1号", font=font(44, True), fill=(209, 213, 219))
    im.save(tmp / "end.png"); s["end"] = tmp / "end.png"
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "media/step8/step8p6_overview.mp4"))
    ap.add_argument("--keep", default=None)
    args = ap.parse_args()
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="step8video_"))
    s = slides(tmp)
    segs = []
    add = lambda *a, **k: segs.append(segment(tmp, f"s{len(segs):02d}", *a, **k))  # noqa: E731
    SCH = ((70, 170), (900, 742))

    # ----- the technical context
    add(["やまびこ1号は、人の口笛を聴いて、スライドホイッスルで吹き返すロボットです"], still(s["title"]))
    add(["ファンが息を送り、サーボ弁が舌のように空気を切り、リニアアクチュエータがピストンを動かします",
         "頭脳は Arduino UNO Q。マイクで自分の音を聴きながら吹きます|頭脳はアルドゥイーノ ウノキュー。マイクで自分の音を聴きながら吹きます"],
        still(s["hw"]))
    add(["お手本の口笛をまねて吹く、実機の演奏です（Step1）|-|12.4"], clip(STEP1 / "デモ2うぐいす.mp4", loop=False),
        title="実機の演奏　Step1（2026-11-22）", base_audio=(0, 1.0), fixed=12.4)
    add(["最新の step8p6 では、耳・記憶・演奏・弁、そして指揮役と終わり判定、6 つの NN が直列につながります",
         "入力は、10 ミリ秒ごとのマイクの音とボタンだけ。安全のための停止と上限だけは、NN の外に残しています"],
        still(s["chain"]))
    add(["聞くモードでは、耳の NN が口笛から作った特徴を、記憶の行列 W に 10 ミリ秒ごとに書き込みます"],
        on_slide(s["mode_listen"], ASSETS / "sch_listen.mp4", *SCH))
    add(["演奏モードでは、記憶から楽譜を読み出し、自分の笛の音を聴きながら、演奏と弁の NN が動かします",
         "曲が終わったことも NN が判断して、待機に戻ります"],
        on_slide(s["mode_play"], ASSETS / "sch_play.mp4", *SCH))
    add(["Netron で描いた、直列の NN の全体です。聞くときは、青く光る耳と書き込みの部分だけが働きます"],
        netron_pan(tmp, "listen", ["ear", "write"]), title="Netron：聞くモード", min_dur=11)
    add(["演奏では、オレンジの部分。記憶の読み出しから、演奏の NN、弁の NN へと信号が流れます"],
        netron_pan(tmp, "play", ["read", "act", "valve"]), title="Netron：演奏モード", min_dur=13)
    add(["記憶は音符のファイルではありません。時刻の札と音の特徴を 1 枚の行列に重ね、時刻で問い合わせて思い出します",
         "同じ曲をもう一度吹くと、前回の演奏の記録を読んで、ずれた所を先回りして直します"],
        still(s["memory"]))
    add(["演奏の NN は、実機の特性を写したデジタルツインの上で学びました",
         "少しずつ特性の違う 128 台が、同時にそれぞれ違う曲を吹いて学習します"],
        clip(ASSETS / "fleet128.mp4", loop=False), title="ツイン学習ビューア　128 台", base_audio=(0, .8), fixed=18.2)
    add(["シミュレーターでは、長い曲で音程に入る割合が 0.29 から 0.68 に上がり、規則で作った楽譜に近づきました",
         "実機での確かめは、モーターの交換のあとに行います"], still(s["results"]))

    # ----- the art context
    add(["ここからは、この作品が問いかけることです"], still(s["art"]))
    add(["身体を持つ存在が生む音を、異なる身体で実現することに、どんな価値があるのか",
         "同じ音は合成して鳴らせます。それでも実物の笛を、E2E のフィジカル AI で吹くのはなぜか"], still(s["q_ask"]))
    add(["ファンの送風は呼吸、弁の開閉は舌、ピストンの移動は音程を作る身体の動き",
         "聞こえている動作音が、実際に次の音を生んでいる。その因果を、目の前で見聞きできます"],
        clip(STEP1 / "デモ1カエルの合唱.mp4", loop=False), title="ロボット固有の息遣い", base_audio=(0, .45))
    add(["身体の偏りは経験を偏らせ、経験の差は学習の差になります",
         "デジタルツインは、その身体的な個性を写し取ったものです"],
        clip(ASSETS / "twin_detail.mp4", start=8), title="デジタルツイン：身体の写し", base_audio=(0, .35))
    add(["目指すのは、毎回少しずつ違いながら、この個体の演奏だと感じられる個性",
         "準備の間、ためらい、吹き直し。機械の息遣いに、人は相手の気配を読み取るかもしれません"], still(s["q_self"]))
    add(["口笛の真似の先には、野鳥のさえずりや、人の口笛言語との対話があります",
         "夜明けの鳥のコーラスに、合成音ではなく本物の笛で加わり、返す。体の違いは、吹き方の方言を生むはずです"],
        still(s["q_next"]))
    add(["ファンが回り、ピストンが動き、少し遅れて口笛が返ってくる",
         "やまびこ1号は、身体と経験から固有の相手が生まれる条件を、演奏を通して探る作品です"], still(s["end"]))

    (tmp / "list.txt").write_text("".join(f"file '{p.as_posix()}'\n" for p in segs), encoding="utf-8")
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    run(["-f", "concat", "-safe", "0", "-i", tmp / "list.txt", "-c", "copy", "-movflags", "+faststart", out])
    print(f"saved {out}: {duration(out):.1f} s")
    if args.keep:
        shutil.copytree(tmp, args.keep, dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
