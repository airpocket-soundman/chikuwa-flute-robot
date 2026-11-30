"""PC: make the step8p6 video (about 5 minutes): the technical context first, then what the work asks.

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


def display_chunks(text):
    """Parts of a subtitle that each fit the two-line band, cut at the comma nearest the middle."""
    from PIL import Image, ImageDraw
    d = ImageDraw.Draw(Image.new("RGB", (8, 8))); f = font(42, True)

    def fits(t):
        if d.textlength(t, font=f) <= W - 140:
            return True
        cuts = [i + 1 for i, ch in enumerate(t[:-1]) if ch in "、，"]
        cut = min(cuts, key=lambda i: abs(i - len(t) / 2)) if cuts else len(t) // 2
        return max(d.textlength(t[:cut], font=f), d.textlength(t[cut:], font=f)) <= W - 140

    if fits(text):
        return [text]
    cuts = [i + 1 for i, ch in enumerate(text[:-1]) if ch in "、。，"]
    cut = min(cuts, key=lambda i: abs(i - len(text) / 2)) if cuts else len(text) // 2
    return display_chunks(text[:cut]) + display_chunks(text[cut:])


READ = [("身体", "しんたい"), ("間の取り方", "まの取り方"), ("動作の間", "動作のま"), ("E2E", "エンドツーエンド"),
        (" %", "パーセント")]


def reading(text):
    """How the voice should read a few words (身体 as しんたい, 間 as ま, E2E, %)."""
    for a, b in READ:
        text = text.replace(a, b)
    return text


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
        say(reading(spoken or shown), mp3)
        d = duration(mp3)
        items.append((shown, mp3, t, t + d))
        t += d + .2
    T = fixed or max(min_dur, t + .45)
    inputs, vf = visual(T)
    n_vis = sum(1 for a in inputs if a == "-i")
    args, filt, audios = list(inputs), [vf], []
    idx = n_vis
    # the subtitles (and the title) as one stream of pictures, overlaid once: one looped input per line made
    # ffmpeg buffer frames without end on segments with many lines
    blank = tmp / f"{name}_blank.png"
    overlay_png(blank, None, title)
    pieces, at = [], 0.0
    for k, (shown, mp3, a, b) in enumerate(items):
        end = min(b + .25, items[k + 1][2]) if k + 1 < len(items) else T
        if a > at:
            pieces.append((blank, a - at))
        chunks = display_chunks(shown)  # a sentence too long for two lines is shown in parts, timed by length
        n = sum(len(c) for c in chunks)
        for j, c in enumerate(chunks):
            png = tmp / f"{name}_sub{k}_{j}.png"
            overlay_png(png, c, title)
            dur = (b - a) * len(c) / n if j + 1 < len(chunks) else end - at
            pieces.append((png, max(dur, .04))); at += max(dur, .04)
        at = max(at, end)
    if at < T:
        pieces.append((blank, T - at))
    lst = tmp / f"{name}_subs.txt"
    lst.write_text("".join(f"file '{q.as_posix()}'\nduration {d:.3f}\n" for q, d in pieces)
                   + f"file '{pieces[-1][0].as_posix()}'\n", encoding="utf-8")
    args += ["-f", "concat", "-safe", "0", "-i", lst]
    filt.append(f"[{idx}:v]fps=30,format=rgba[subs];[vb][subs]overlay=0:0:eof_action=repeat[vt]")
    vout = "vt"; idx += 1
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
        return ([*(["-stream_loop", "-1"] if loop else []), "-ss", f"{start}", "-i", path], f"[0:v]{FIT}{'' if loop else f',tpad=stop_mode=clone:stop_duration={T:.2f},trim=duration={T:.2f}'},format=yuv420p[vb]")  # a clip shorter than the voice holds its last frame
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
    d.text((96, 790), "耳から音階演奏まで、すべてニューラルネットワークで", font=font(36), fill=(190, 196, 206))
    im.save(tmp / "title.png"); s["title"] = tmp / "title.png"

    im, d = canvas("体のつくり", "Hardware")
    shots = [("装置全景.jpg", "全体"), ("ファン、タンギングサーボ、笛吹き込み部.jpg", "ファン（息）・タンギングサーボ（舌）"),
             ("リニアアクチュエータ.jpg", "リニアアクチュエータ（ピストン）"), ("Arduinoと自作基板.jpg", "Arduino UNO Q と自作基板")]
    for k, (fn, lab) in enumerate(shots):
        x, y = 70 + (k % 2) * 900, 170 + (k // 2) * 375
        im.paste(photo(STEP1 / fn, (860, 350)), (x, y)); label(d, (x + 16, y + 16), lab, 30)
    im.save(tmp / "hw.png"); s["hw"] = tmp / "hw.png"

    im, d = canvas("全部を NN に", "最新のモデル")
    chain = [("耳", "CNN"), ("記憶", "行列 W"), ("音階演奏", "GRU"), ("タンギング", "GRU")]
    for k, (a, b) in enumerate(chain):
        x = 120 + k * 430
        box(d, (x, 300, x + 330, 470), a, sub=b, size=48, sub_size=30)
        if k < 3:
            v1.arrow(d, (x + 340, 385), (x + 420, 385))
    box(d, (340, 560, 800, 700), "指揮役", sub="演奏モード指示 → 待機・聞き取り・音階演奏", size=42, sub_size=28, edge=ORANGE)
    box(d, (1000, 560, 1580, 700), "終わり判定", sub="曲が終わったか", size=42, sub_size=28, edge=ORANGE)
    d.text((120, 200), "入力はいつも同じ：マイク 320 サンプルと演奏モード指示。10 ms ごとに 1 回", font=font(40, True), fill=FG)
    im.save(tmp / "chain.png"); s["chain"] = tmp / "chain.png"

    for mode, head, items in [
        ("listen", "お手本聞き取り", ["マイク：人の口笛", "耳 NN → 特徴 128", "記憶 W に書き込む", "（音階演奏 NN などは休み）"]),
        ("play", "音階演奏", ["マイク：自分の笛の音", "記憶 W から楽譜を読む", "音階演奏とタンギング NN が", "ロボットを動かす",
                              "終わり判定 → 待機へ"])]:
        im, d = canvas("モードで変わる配線", head)
        d.rounded_rectangle((1210, 220, 1860, 860), 20, fill=CARD, outline=BLUE if mode == "listen" else ORANGE, width=4)
        d.text((1250, 250), f"{head}モード", font=font(52, True), fill=BLUE if mode == "listen" else ORANGE)
        y = 360
        for it in items:
            d.text((1250, y), it, font=font(36), fill=FG if not it.startswith("（") else MUTE); y += 90 if it != "音階演奏とタンギング NN が" else 52
        im.save(tmp / f"mode_{mode}.png"); s[f"mode_{mode}"] = tmp / f"mode_{mode}.png"

    im, d = canvas("お手本の記憶 W", "129 行 × 8192 列の行列。音符のファイルの代わり")
    GREEN = (14, 110, 86)
    d.text((110, 180), "お手本聞き取りのとき（10 ms ごと）", font=font(38, True), fill=BLUE)
    box(d, (110, 250, 500, 430), "時刻 t の符号 k", sub="速さの違う 4096 個の波の\ncos と sin の値\n（8192 個の数）", size=36, sub_size=26, edge=BLUE)
    d.text((515, 305), "×", font=font(64, True), fill=FG)
    box(d, (570, 250, 930, 430), "音の特徴 v", sub="耳 NN が作る 128 個\n＋ 定数 1\n（129 個の数）", size=36, sub_size=26, edge=BLUE)
    v1.arrow(d, (520, 440), (520, 500), color=BLUE)
    box(d, (110, 510, 930, 660), "W に v と k の積を足し込む", sub="129 行 × 8192 列。曲の全部の時刻が 1 つの行列に重なる", size=38, sub_size=26, edge=GREEN)
    d.text((1010, 180), "音階演奏のとき", font=font(38, True), fill=ORANGE)
    box(d, (1010, 250, 1810, 370), "W × 時刻 t の符号 k", size=38, edge=ORANGE)
    v1.arrow(d, (1410, 380), (1410, 440), color=ORANGE)
    box(d, (1010, 450, 1810, 590), "時刻 t に聞いた特徴 v が残る", sub="時刻が違うと符号はほとんど似ていないので、\nほかの時刻の音は打ち消し合う", size=36, sub_size=26, edge=ORANGE)
    v1.arrow(d, (1410, 600), (1410, 660), color=ORANGE)
    box(d, (1010, 670, 1810, 770), "音程と声の有無（楽譜）を読み出す", size=36, edge=ORANGE)
    d.text((110, 710), "曲を音符に書き起こさず、聞いた特徴のまま覚える。", font=font(34, True), fill=FG)
    d.text((110, 770), "次のお手本を聞くときは、0 に戻してから書く。", font=font(30), fill=MUTE)
    im.save(tmp / "memory_w.png"); s["memory_w"] = tmp / "memory_w.png"

    im, d = canvas("記憶は 4 か所", "残る長さが違う")
    rows = [("お手本の記憶 W", "たとえ：お手本の楽譜", "聞いた特徴を時刻の符号と掛けて、129 行 8192 列の行列に足し込んだもの", "次のお手本まで", GREEN),
            ("前回の音階演奏の記録", "たとえ：反省メモ", "各時刻の音程のずれと、モーターに出した力", "「もう一度」の次の 1 回", (153, 60, 29)),
            ("音階演奏中の NN の状態", "たとえ：いまの手の感覚", "直前までの流れを覚えておく数（GRU の 64 個と 32 個）", "1 回の音階演奏の中", (83, 74, 183)),
            ("NN の重み", "たとえ：身についた技能", "学習で身につけた、聞き方と吹き方", "学び直すまで", (95, 94, 90))]
    for k, (a, t, b, c, col) in enumerate(rows):
        y = 180 + k * 180
        d.rounded_rectangle((90, y, 1830, y + 150), 16, fill=CARD, outline=col, width=4)
        d.text((130, y + 22), a, font=font(44, True), fill=col)
        d.text((150 + d.textlength(a, font=font(44, True)), y + 34), t, font=font(30, True), fill=MUTE)
        d.text((130, y + 90), b, font=font(32), fill=FG)
        d.text((1420, y + 55), c, font=font(34, True), fill=col)
    im.save(tmp / "memory.png"); s["memory"] = tmp / "memory.png"

    im, d = canvas("シミュレーターでの一致率", "お手本との音程のずれが ±25 cent（半音の 4 分の 1）以内の時間の割合")
    cols = ["", "短い曲 4〜12 秒", "20〜29 秒", "長い曲 40〜58 秒"]
    data = [("NN（最新のモデル）", "耳から音階演奏まで NN", "59 %", "68 %", "68 %"),
            ("古典的手法", "音声分析で楽譜を書き起こし、|PID 制御で音程制御", "55 %", "61 %", "71 %")]
    xs = [120, 760, 1150, 1500]
    for x, c in zip(xs, cols):
        d.text((x, 240), c, font=font(36, True), fill=MUTE)
    for k, (name, how, *vals) in enumerate(data):
        y = 330 + k * 170
        d.rounded_rectangle((90, y - 20, 1830, y + 130), 14, fill=(255, 241, 234) if k == 0 else CARD)
        d.text((120, y), name, font=font(42, True), fill=ORANGE if k == 0 else FG)
        for j, ln in enumerate(how.split("|")):  # two lines, clear of the numbers
            d.text((120, y + 58 + j * 34), ln, font=font(26), fill=MUTE)
        for x, c in zip(xs[1:], vals):
            d.text((x, y + 20), c, font=font(56, True), fill=ORANGE if k == 0 else FG)
    d.text((120, 700), "同じ口笛（学習に使っていない録音と、合成の口笛）、同じシミュレーター、1 回目の音階演奏", font=font(32), fill=FG)
    d.text((120, 760), "短い曲では NN 制御の方が再現度が高い", font=font(34, True), fill=FG)
    d.text((120, 815), "40 秒以上の長い曲では、記憶の精度の問題もあり、古典的手法の方が高い", font=font(34, True), fill=FG)
    im.save(tmp / "results.png"); s["results"] = tmp / "results.png"

    im = Image.new("RGB", (W, H), (12, 15, 22)); d = ImageDraw.Draw(im)
    t1 = "この作品で問いかけること"
    d.text((W / 2 - d.textlength(t1, font=font(96, True)) / 2, 360), t1, font=font(96, True), fill=(255, 255, 255))
    for k, t2 in enumerate(["人の口笛を、ロボットの身体を持つ AI が", "再現することに、どんな価値があるのか"]):
        d.text((W / 2 - d.textlength(t2, font=font(52)) / 2, 540 + k * 80), t2, font=font(52), fill=(190, 196, 206))
    im.save(tmp / "art.png"); s["art"] = tmp / "art.png"

    def quote(name, photo_name, big, small, num=None):
        im = dark_photo(STEP1 / photo_name, 175); d = ImageDraw.Draw(im)
        y = 250
        if num:
            d.text((114, 170), num, font=font(36, True), fill=(250, 199, 117)); y = 250
        for ln in big:
            d.text((110, y), ln, font=font(64, True), fill=(255, 255, 255)); y += 92
        y += 30
        for ln in small:
            d.text((114, y), ln, font=font(38), fill=(209, 213, 219)); y += 60
        im.save(tmp / f"{name}.png"); s[name] = tmp / f"{name}.png"
    quote("q_ask", "笛部1.jpg", ["口笛の音は、合成音でも再現できる"],
          ["制御も、古典制御や手書きの規則で実現できる。",
           "それでも実物の笛を使い、エンドツーエンドのフィジカル AI として作るのはなぜか。"], "問い 1　なぜ実物の笛と AI なのか")
    quote("q_body", "装置全景.jpg", ["身体を得た AI は、", "どのような個体になるのか"],
          ["仮説：身体の制約と経験から生まれる個体らしさ、つまり個性に価値があるのではないか。"], "問い 2　身体を得ると何が変わるか")
    quote("q_e2e", "Arduinoと自作基板.jpg", ["何を聞き、何を覚え、どう動くかを、", "可能な限りニューラルネットワークに委ねる"],
          ["決定論的ロジックでは、残される表現は恣意的になり、",
           "その表現に残らない特徴は、演奏に反映されない。",
           "設計者が個別には指定しなかった動き方を、この身体で獲得する余地を広げる。"], "問い 3　エンドツーエンドにする意味")
    quote("q_self", "笛部2.jpg", ["毎回違うが、", "この個体の演奏だと感じられる"],
          ["無秩序な揺らぎでも、固定された動作列でもない。",
           "繰り返し認識できる特徴と、その都度の条件に応じた変化が共存する。"], "問い 4　個性とは何か")
    quote("q_ui", "リニアアクチュエータ.jpg", ["間の取り方や息遣いから、", "状態や意図を読み取る"],
          ["ファンの始動は演奏の準備を、動作の間はためらいを、吹き直しは努力を想像させる。",
           "その解釈は主観でしかない。実際の状態と一致することも、見る人の投影であることもある。",
           "演奏者であるロボットと観客の間に生まれる、コミュニケーションの幻想。"], "問い 5　言語外のコミュニケーション")

    im = dark_photo(STEP1 / "装置全景.jpg", 165); d = ImageDraw.Draw(im)
    for k, ln in enumerate(["AI がフィジカルを持つことで、", "人間との関係性は", "どのように変化しうるのか"]):
        d.text((110, 340 + k * 100), ln, font=font(66, True), fill=(255, 255, 255))
    d.text((114, 680), "やまびこ1号", font=font(44, True), fill=(209, 213, 219))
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
    add(["やまびこ1号は、人の口笛を聴き、そのメロディーをスライドホイッスルで再現して応えるロボットです",
         "人の口笛を、ファンと弁とピストンからなる機械の身体で奏でます"], still(s["title"]))
    add(["ファンが息を送り、タンギングサーボが舌のように息を区切り、リニアアクチュエータがピストンを動かして音程を変えます",
         "頭脳はArduino UNO Q。マイクで自分の音を聴きながら、次の動きを調整します|頭脳はアルドゥイーノ ウノキュー。マイクで自分の音を聴きながら、次の動きを調整します"],
        still(s["hw"]))
    add(["お手本の口笛をまねて吹く、実機の演奏です|-|6.2", "これは、開発の最初の段階、Step1の映像です|-|6.2"],
        clip(STEP1 / "デモ2うぐいす.mp4", loop=False), title="実機の演奏 Step1（2026-11-22）", base_audio=(0, 1.0), fixed=12.4)
    add(["最新のモデルでは、耳・記憶・音階演奏・タンギング、そして指揮役と終わり判定、6つの役割を担うニューラルネットワークがつながっています",
         "ここからは、ニューラルネットワークをNNと呼びます",
         "入力は、10ミリ秒ごとのマイクの音と、演奏モードの指示です",
         "聴いて覚えるところから、身体を動かして吹き終えるところまでを、一続きの処理にしています"],
        still(s["chain"]))
    add(["お手本を聴くモードでは、耳の役割を担うNNが口笛を音の特徴に変えます",
         "その特徴を、10ミリ秒ごとに、記憶を担う行列Wへ書き込みます"],
        on_slide(s["mode_listen"], ASSETS / "sch_listen.mp4", *SCH))
    add(["演奏するモードでは、記憶から音程と発音のタイミングを読み出します",
         "それをもとに、自分の笛の音を聴きながら、音階演奏とタンギングの役割を担うNNが身体を動かします",
         "曲が終わったこともNNが判断し、待機に戻ります"],
        on_slide(s["mode_play"], ASSETS / "sch_play.mp4", *SCH))
    add(["これは、Netronで描いたNN全体の構造です",
         "それぞれのモードで働く部分を色で示しています",
         "お手本を聴くときに働くのは、青い部分",
         "耳の役割を担い、音を特徴に変えるNNと、その特徴を記憶に書き込む部分です"],
        netron_pan(tmp, "listen", ["ear", "write"]), title="Netron：お手本聞き取りモード", min_dur=11)
    add(["演奏するときに働くのは、オレンジの部分です",
         "記憶の読み出しから、音階演奏、タンギングへと信号が流れます",
         "自分が出した音も、耳の役割を担うNNへ戻り、次の動きに反映されます"],
        netron_pan(tmp, "play", ["read", "act", "valve"]), title="Netron：音階演奏モード", min_dur=13)
    add(["お手本は、音符のファイルではなく、行列Wに記憶します",
         "聴いている間、音の特徴と、その時刻を表す数の並びを掛け合わせ、行列に重ねて書き込みます",
         "この数の並びを、時刻の符号と呼びます",
         "吹くときには、同じ時刻の符号を手掛かりに、そのときの音の特徴を取り出します",
         "異なる時刻の符号は互いにほとんど似ていないため、ほかの時刻の情報は打ち消し合い、取り出したい音の特徴が残ります",
         "そこから音程と、音を出すタイミングを読み出して、笛を吹きます"],
        still(s["memory_w"]))
    add(["記憶は、ほかにも3か所あります",
         "前回の演奏の記録、演奏中のNNの内部状態、そして学習で身につけた重みです",
         "同じ曲をもう一度吹くときには、前回のずれの記録を読み、ずれた場所を先回りして直します",
         "お手本が変わると、この演奏の記録はリセットされます"],
        still(s["memory"]))
    add(["音階演奏の役割を担うNNは、実機の特性を写したデジタルツインの上で学びました",
         "摩擦や動く速さなどが少しずつ違う128台が、同時に、それぞれ違う曲を吹いて学習します",
         "自分が出した音を聴き、目標へ近づくために、この身体をどう動かせばよいかを学びます"],
        clip(ASSETS / "fleet128.mp4", loop=False), title="ツイン学習ビューア 128台", base_audio=(0, .8))
    add(["音声分析で楽譜を書き起こし、PID制御で吹く、古典的な方式とも比較しました",
         "今回のシミュレーションでは、1回目の演奏は短い曲でNNが上回り、40秒以上の長い曲では古典的な方式が上回りました",
         "さらに比べたいのは、音程の正確さに加えて、動き出しや音のつなぎ方、繰り返したときの変化です",
         "同じ身体と同じお手本でも、演奏の仕方にどんな違いが現れるのでしょうか"], still(s["results"]))

    # ----- what the work asks
    add(["ここまで、口笛を聴き、覚え、演奏して応える仕組みを紹介しました",
         "では、この演奏を見て、私たちは何を感じるのでしょうか",
         "メロディーの正確さでしょうか。それとも、笛を吹いている、この装置の気配でしょうか"], still(s["art"]))
    add(["同じメロディーは、音声合成でも鳴らせます",
         "この笛を動かすことも、古典制御や手書きの規則で実現できます",
         "それでも、実物の笛を使い、その吹き方をAIに学ばせる",
         "この作品では、その選択にどんな意味があるのかを探っています"], still(s["q_ask"]))
    add(["中心にあるのは、AIが身体を得たとき、何が変わるのか、という問いです",
         "身体には、動きやすさや苦手な動きがあります",
         "その違いが経験を変え、学び方を変え、やがて、その個体らしい振る舞いになるのではないか",
         "やまびこ1号は、この仮説を、笛の演奏を通して考える作品です"],
        still(s["q_body"]))
    add(["ファンが回り、空気が流れ、弁が開く",
         "ピストンが動き、その結果として、笛が鳴ります",
         "演奏の前や途中に聞こえる機械の音も、この身体が働いている音です",
         "私たちはメロディーと一緒に、音が生まれるまでの動きを見聞きしています",
         "そこに、ファンと弁とモーターからなる、ロボット固有の息遣いが現れます"],
        clip(STEP1 / "デモ1カエルの合唱.mp4", loop=False), title="ロボット固有の息遣い", base_audio=(0, .45))
    add(["この身体では、どの音階へも一定の操作で移れるわけではありません",
         "摩擦で動き出しにくいこともあれば、大きな音程の跳躍に時間がかかることもあります",
         "うまく吹くには、その身体に合った準備や動き方が必要です",
         "デジタルツインには、実測した摩擦や速さなどを写しています",
         "その条件の中で学ぶことで、身体の癖に応じた吹き方を獲得させています"],
        clip(ASSETS / "twin_detail.mp4", start=8), title="デジタルツイン：身体的な個性の写し", base_audio=(0, .35))
    add(["E2Eにするのは、何を聴き取り、何を覚え、どう動くかを、より広い範囲で学習に委ねるためです",
         "お手本演奏を一定のアルゴリズムで楽譜化し、どう制御するかまで恣意的に決定すると、設計者が定めた処理の範囲で演奏が作られます",
         "そこでは、身体と経験から演奏の個性が育ち、変化していく遊びの余地が限られます",
         "その多くの決定をNNの学習に委ねることで、先回りの仕方や音のつなぎ方など、設計者が一つずつ指定していない動きを、この身体で獲得する余地が生まれます"], still(s["q_e2e"]))
    add(["目指すのは、NNが身体性の影響を受けた演奏の特徴を獲得することです",
         "間違いやばらつきが増えるだけでは、個性とは呼べません",
         "身体の癖が学習を通して演奏の特徴となり、経験や、そのときの条件に応じて変化する",
         "そのようにして、この身体で学んだからこそ生まれる演奏を目指しています"],
        still(s["q_self"]))
    add(["ファンが回り始めると、これから吹こうとしているように見える",
         "音が返るまでの間に、ためらいを感じる",
         "吹き直す姿に、努力を感じることもあるかもしれません",
         "そうした受け取り方には、装置の実際の状態と重なる部分も、見る人が想像を重ねる部分もあります",
         "自分の口笛に返ってきた音を聴いて、もう一度吹いてみる",
         "その往復の中で、人はこの装置との関わり方を見つけていきます"],
        still(s["q_ui"]))
    add(["返ってくる音には、お手本の特徴と、この身体の制約と、ここまでの経験が重なっています",
         "私たちはそこに、どんな個性を感じるのでしょうか",
         "そして、どんな相手として向き合うのでしょうか",
         "やまびこ1号は、人と、異なる身体を持つAIとの関係を、笛の演奏を通して探る作品です"],
        still(s["end"]))

    (tmp / "list.txt").write_text("".join(f"file '{p.as_posix()}'\n" for p in segs), encoding="utf-8")
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    run(["-f", "concat", "-safe", "0", "-i", tmp / "list.txt", "-c", "copy", "-movflags", "+faststart", out])
    print(f"saved {out}: {duration(out):.1f} s")
    if args.keep:
        shutil.copytree(tmp, args.keep, dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
