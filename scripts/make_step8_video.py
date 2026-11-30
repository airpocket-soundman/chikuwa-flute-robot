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
        return ([*(["-stream_loop", "-1"] if loop else []), "-ss", f"{start}", "-i", path], f"[0:v]{FIT}{'' if loop else ',tpad=stop_mode=clone:stop=-1'},format=yuv420p[vb]")  # a clip shorter than the voice holds its last frame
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
    shots = [("装置全景.jpg", "全体"), ("ファン、タンギングサーボ、笛吹き込み部.jpg", "ファン（息）・タンギングサーボ（舌）"),
             ("リニアアクチュエータ.jpg", "リニアアクチュエータ（ピストン）"), ("Arduinoと自作基板.jpg", "Arduino UNO Q と自作基板")]
    for k, (fn, lab) in enumerate(shots):
        x, y = 70 + (k % 2) * 900, 170 + (k // 2) * 375
        im.paste(photo(STEP1 / fn, (860, 350)), (x, y)); label(d, (x + 16, y + 16), lab, 30)
    im.save(tmp / "hw.png"); s["hw"] = tmp / "hw.png"

    im, d = canvas("全部を NN に", "step8p6")
    chain = [("耳", "CNN"), ("記憶", "行列 W"), ("演奏", "GRU"), ("タンギング", "GRU")]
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
        ("listen", "聞く", ["マイク：人の口笛", "耳 NN → 特徴 128", "記憶 W に書き込む", "（演奏・タンギング NN は休み）"]),
        ("play", "演奏", ["マイク：自分の笛の音", "記憶 W から楽譜を読む", "演奏・タンギング NN が動かす", "終わり判定 → 待機へ"])]:
        im, d = canvas("モードで変わる配線", head)
        d.rounded_rectangle((1210, 220, 1860, 860), 20, fill=CARD, outline=BLUE if mode == "listen" else ORANGE, width=4)
        d.text((1250, 250), f"{head}モード", font=font(52, True), fill=BLUE if mode == "listen" else ORANGE)
        y = 360
        for it in items:
            d.text((1250, y), it, font=font(36), fill=FG if not it.startswith("（") else MUTE); y += 90
        im.save(tmp / f"mode_{mode}.png"); s[f"mode_{mode}"] = tmp / f"mode_{mode}.png"

    im, d = canvas("お手本の記憶 W", "音符のファイルの代わり")
    GREEN = (14, 110, 86)
    d.text((110, 185), "聞くとき（10 ms ごと）", font=font(40, True), fill=BLUE)
    box(d, (110, 260, 470, 420), "時刻の札 k", sub="時刻ごとに違う模様\n（8192 個の数）", size=40, sub_size=28, edge=BLUE)
    d.text((500, 305), "×", font=font(64, True), fill=FG)
    box(d, (570, 260, 930, 420), "音の特徴 v", sub="耳 NN が作る\n（128 個の数）", size=40, sub_size=28, edge=BLUE)
    v1.arrow(d, (520, 430), (520, 500), color=BLUE)
    box(d, (110, 510, 930, 650), "1 枚の行列 W に足し込む", sub="曲の全部の時刻が、同じ 1 枚に重なる", size=40, sub_size=28, edge=GREEN)
    d.text((1010, 185), "演奏のとき", font=font(40, True), fill=ORANGE)
    box(d, (1010, 260, 1810, 380), "同じ時刻の札 k をかざす", size=40, edge=ORANGE)
    v1.arrow(d, (1410, 390), (1410, 450), color=ORANGE)
    box(d, (1010, 460, 1810, 580), "その時刻に聞いた音だけが浮かぶ", sub="ほかの時刻の音は打ち消し合う", size=40, sub_size=28, edge=ORANGE)
    v1.arrow(d, (1410, 590), (1410, 650), color=ORANGE)
    box(d, (1010, 660, 1810, 760), "音程と声の有無 → 演奏の楽譜", size=36, edge=ORANGE)
    d.text((110, 700), "たとえ：時刻ごとに違う型紙で、", font=font(36, True), fill=FG)
    d.text((110, 755), "1 枚の紙に音を重ね書きする。", font=font(36, True), fill=FG)
    d.text((110, 810), "同じ型紙を当てると、その時刻の音が読める。", font=font(36, True), fill=FG)
    d.text((110, 870), "次の曲を聞くと、まっさらにしてから書く", font=font(30), fill=MUTE)
    im.save(tmp / "memory_w.png"); s["memory_w"] = tmp / "memory_w.png"

    im, d = canvas("記憶は 4 か所", "残る長さが違う")
    rows = [("お手本の記憶 W", "たとえ：お手本の楽譜", "聞いた曲を、時刻の札で 1 枚の行列に重ね書きしたもの", "次の曲を聞くまで", GREEN),
            ("前回の演奏の記録", "たとえ：反省メモ", "各時刻の音程のずれと、モーターに出した力", "「もう一度」の次の 1 回", (153, 60, 29)),
            ("演奏中の NN の状態", "たとえ：いまの手の感覚", "直前までの流れを覚えておく数（GRU の 64 個と 32 個）", "1 回の演奏の中だけ", (83, 74, 183)),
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
    data = [("step8p4（前の版）", "57 %", "65 %", "29 %"), ("step8p6（今の版）", "59 %", "68 %", "68 %"),
            ("規則で作った楽譜", "69 %", "80 %", "72 %")]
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
    quote("q_body", "装置全景.jpg", ["身体がなくても、知能は成り立つかもしれない。", "では、身体を得ると何が変わるのか"],
          ["この作品の仮説：身体の制約と経験から、その個体らしさが生まれる。"], "問い 2　身体を得た AI")
    quote("q_e2e", "Arduinoと自作基板.jpg", ["何を聞き、何を覚え、どう動くかを、", "学習に委ねる"],
          ["お手本を楽譜に直せば、楽譜に残らない揺らぎは消える。",
           "設計者が決めなかった動き方を、この身体で身につける余地を広げる。",
           "（非常停止や出力の上限は、NN の外に残す）"], "問い 3　エンドツーエンドにする意味")
    quote("q_self", "笛部2.jpg", ["毎回違いながら、", "この個体の演奏だと感じられる"],
          ["無秩序なばらつきでも、固定された動作でもない。",
           "この跳躍が苦手だ、と分かる一貫性と、経験で変わる余地。"], "問い 4　個性とは何か")
    quote("q_ui", "リニアアクチュエータ.jpg", ["人型ではない身体にも、", "気配は生まれるか"],
          ["ファンの始動は準備に、動作の間はためらいに、吹き直しは努力に見える。",
           "その解釈は、実際の状態と一致することも、見る人の投影であることもある。"], "問い 5　相手として受け取られるか")
    quote("q_next", "笛吹き込み部、マイク.jpg", ["人の口笛言語と、", "野鳥のさえずりへ"],
          ["口笛言語は、話し言葉を口という狭い体に押し込めたもの。",
           "この笛も狭い体を持つ。意味を担う音の形を、別の身体へどこまで渡せるか。",
           "体の違いは、吹き方の「方言」を生むはず。"], "問い 6　メロディーの先へ")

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
    add(["ファンが息を送り、タンギングサーボが舌のように息を区切り、リニアアクチュエータがピストンを動かします",
         "頭脳は Arduino UNO Q。マイクで自分の音を聴きながら吹きます|頭脳はアルドゥイーノ ウノキュー。マイクで自分の音を聴きながら吹きます"],
        still(s["hw"]))
    add(["お手本の口笛をまねて吹く、実機の演奏です（Step1）|-|12.4"], clip(STEP1 / "デモ2うぐいす.mp4", loop=False),
        title="実機の演奏　Step1（2026-11-22）", base_audio=(0, 1.0), fixed=12.4)
    add(["最新の step8p6 では、耳・記憶・演奏・タンギング、そして指揮役と終わり判定、6 つの NN が直列につながります",
         "入力は、10 ミリ秒ごとのマイクの音とボタンだけ。安全のための停止と上限だけは、NN の外に残しています"],
        still(s["chain"]))
    add(["聞くモードでは、耳の NN が口笛から作った特徴を、記憶の行列 W に 10 ミリ秒ごとに書き込みます"],
        on_slide(s["mode_listen"], ASSETS / "sch_listen.mp4", *SCH))
    add(["演奏モードでは、記憶から楽譜を読み出し、自分の笛の音を聴きながら、演奏とタンギングの NN が動かします",
         "曲が終わったことも NN が判断して、待機に戻ります"],
        on_slide(s["mode_play"], ASSETS / "sch_play.mp4", *SCH))
    add(["Netron で描いた、直列の NN の全体です。そのモードで働く部分を色で示し、働かない部分は薄くしています",
         "聞くモードで働くのは青の部分。音を特徴に変える耳の NN と、その特徴を記憶に書き込む部分です"],
        netron_pan(tmp, "listen", ["ear", "write"]), title="Netron：聞くモード（青＝働く部分）", min_dur=11)
    add(["演奏モードで働くのはオレンジの部分。記憶の読み出しから、演奏の NN、タンギングの NN へと信号が流れます"],
        netron_pan(tmp, "play", ["read", "act", "valve"]), title="Netron：演奏モード（オレンジ＝働く部分）", min_dur=13)
    add(["お手本の記憶は、音符のファイルではありません。数を並べた 1 枚の行列です",
         "聞いている間、10 ミリ秒ごとに、その時刻を表す札と、耳が作った音の特徴を掛け合わせ、行列に足し込みます",
         "演奏では、同じ時刻の札を行列にかざします。すると、その時刻に聞いた音だけが浮かび上がり、楽譜として読み出せます"],
        still(s["memory_w"]))
    add(["記憶はほかにも 3 か所あります。前回の演奏の記録、演奏中の NN の状態、そして学習で身につけた重みです",
         "同じ曲をもう一度吹くと、前回のずれの記録を読んで、ずれた所を先回りして直します。お手本が変わると、この記録は消えます"],
        still(s["memory"]))
    add(["演奏の NN は、実機の特性を写したデジタルツインの上で学びました",
         "少しずつ特性の違う 128 台が、同時にそれぞれ違う曲を吹いて学習します"],
        clip(ASSETS / "fleet128.mp4", loop=False), title="ツイン学習ビューア　128 台", base_audio=(0, .8), fixed=18.2)
    add(["シミュレーターでは、長い曲の一致率が 29 % から 68 % に上がり、規則で作った楽譜の 72 % に近づきました|シミュレーターでは、長い曲の一致率が 29 パーセントから 68 パーセントに上がり、規則で作った楽譜の 72 パーセントに近づきました",
         "実機での確かめは、モーターの交換のあとに行います"], still(s["results"]))

    # ----- what the work asks
    add(["ここからは、この作品で問いかけることです",
         "人の口笛を、ロボットの身体を持つ AI が再現することに、どんな価値があるのか"], still(s["art"]))
    add(["口笛の音は合成音でも再現できます。制御も、古典制御や手書きの規則で実現できます",
         "それでも実物の笛を使い、E2E のフィジカル AI として作るのはなぜか|それでも実物の笛を使い、エンドツーエンドのフィジカル AI として作るのはなぜか",
         "この作品は、その選択の意味を、演奏と動作、学習と応答を通して探ります"], still(s["q_ask"]))
    add(["この作品は、身体がなければ知能は成り立たない、という立場には立ちません",
         "問うのは、高い能力を持つ AI が身体を得たとき、何が変わるのか",
         "その答えの一つが、身体の制約と経験から生まれる、その個体らしさではないか。これが作品の仮説です"],
        still(s["q_body"]))
    add(["人の口笛を、この機械は別の仕組みで吹き直します。ファンの送風は呼吸、タンギングは舌、ピストンは音程を作る動き",
         "動作音は雑音でもありますが、聞こえている動きが、実際に次の音を生んでいます",
         "音の原因が、目の前で働いている。その因果を見聞きできることが、実物の笛を使う意味です"],
        clip(STEP1 / "デモ1カエルの合唱.mp4", loop=False), title="ロボット固有の息遣い", base_audio=(0, .45))
    add(["この笛には、動きやすい向きと動きにくい向きがあり、動き出しには強い力がいります",
         "身体の偏りは、成功と失敗を偏らせます。経験の差は、学習の差になります",
         "デジタルツインは、その身体の個性を写し取ったもの。身体の特性を変えて学ばせ、身につく吹き方の違いを比べられます"],
        clip(ASSETS / "twin_detail.mp4", start=8), title="デジタルツイン：身体の写し", base_audio=(0, .35))
    add(["E2E にする意味は、何を聞き取り、何を覚え、どう動くかを、学習に委ねる範囲を広げることにあります|エンドツーエンドにする意味は、何を聞き取り、何を覚え、どう動くかを、学習に委ねる範囲を広げることにあります",
         "お手本を楽譜に直せば、楽譜に残らない揺らぎは消えます。この作品は、聞いた音をそのまま記憶して吹き返します",
         "設計者が決めなかった動き方を、この身体で身につける余地が生まれます"], still(s["q_e2e"]))
    add(["目指すのは、毎回少しずつ違いながら、この個体の演奏だと感じられる個性です",
         "それは無秩序なばらつきでも、決まった動作の繰り返しでもありません",
         "この跳躍が苦手だ、と分かる一貫性と、経験で変わる余地。その組み合わせが、付き合い続けられる相手の個性になるのではないか"],
        still(s["q_self"]))
    add(["人は、相手の間の取り方や息遣いから、状態や意図を読み取ります",
         "ファンの始動は準備に、動作の間はためらいに、吹き直しは努力に見えるかもしれません",
         "その解釈は、実際の状態と一致することも、見る人の投影であることもあります。その一致とずれも、この作品の対象です"],
        still(s["q_ui"]))
    add(["メロディーのほかに、人の口笛言語や、野鳥の鳴き声を笛で吹く使い方も考えています",
         "口笛言語は、話し言葉を口という狭い体に押し込めたもの。この笛もまた、狭い体を持っています",
         "意味を担う音の形を、別の身体へどこまで渡せるか。体の違いは、吹き方の方言を生むはずです"],
        still(s["q_next"]))
    add(["ファンが回り、ピストンが動き、少し遅れて口笛が返ってくる",
         "その音には、お手本の特徴と、この身体の制約と、ここまでの経験が重なっています",
         "装置は音を出す道具のままか、固有の身体と履歴を持つ相手になるのか。やまびこ1号は、その関係が生まれる条件を探る作品です"],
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
