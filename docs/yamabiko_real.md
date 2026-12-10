# やまびこ1号 実機で動かす・実機で学習する

シミュレーターで学習した GRU を実機で動かすための、ファームウェアと 3 本のプログラム。
実機ではエンコーダーがないので、実機の記録から**シミュレーターの機体の値を当てはめ**、その機体を中心に学習し直し、
それを実機で動かす、という順で回す。

```
UNO Q (Linux)                         PC
yamabiko_collect.py  ── 記録 .npz ──▶ yamabiko_fit.py   ── rig_fit.json
                                      yamabiko_train.py （YAMABIKO_RIG=rig_fit.json）── 方策 .npz
yamabiko_play.py     ◀── 方策 .npz, rig_fit.json ──
   └ 記録 .npz（演奏も学習データになる）──▶ yamabiko_fit.py
```

| 置き場所 | 動く場所 | 役目 |
|---|---|---|
| `mcu/yamabiko_fw/` | UNO Q の MCU | マイクの音声を Linux へ（`yamabiko_link` と同じ）＋ A 基板の IO。指令が 100 ms 来ないとアクチュエーターを止めて弁を閉じる |
| `flute_rl/yamabiko/hw.py` | UNO Q の Linux | 実機を、シミュレーターの `Rig` と同じ `step(pwm, valve)` で動かす包み。10 ms ごとに指令を送り、直近 20 ms の音から音程を出す |
| `scripts/yamabiko_collect.py` | UNO Q の Linux | **学習データ収集**。学習と同じ曲の生成器で曲を吹かせ、制御器（既定は手書きの観測器）の指令にゆっくり変わる雑音を足して、動き方を広げる |
| `scripts/yamabiko_fit.py` | PC | **学習（その 1）**。記録の指令をシミュレーターで再生し、聞こえた音程が最も合う機体の値を探す。合わなかった分を聞き取りの雑音にする |
| `scripts/yamabiko_train.py` | PC（GPU） | **学習（その 2）**。既存の学習をそのまま、当てはめた機体を中心に回す |
| `scripts/yamabiko_play.py` | UNO Q の Linux | **推論実行**。EXEC ボタンで口笛を録り、GRU で吹く。記憶は曲をまたいで持ち越し、起動時だけ消す |

## 準備（UNO Q、1 回だけ）

```
sudo apt install python3-numpy                                  # UNO Q の Linux で
sudo systemctl disable --now arduino-router arduino-router-serial   # 済みなら不要
```

PC から（Git Bash）:

```
scripts/uno_q_push.sh                     # flute_rl/、スクリプト、ファームウェア、runs/yamabiko_gru.npz を /home/arduino/yamabiko へ
```

ファームウェアの書き込み（UNO Q の `adb shell` で。再起動するとスケッチが消えるので、そのたびに書き直す）:

```
cd /home/arduino/yamabiko
TMPDIR=/tmp HOME=/home/arduino arduino-cli compile -b arduino:zephyr:unoq --output-dir build_fw yamabiko_fw
TMPDIR=/tmp HOME=/home/arduino ~/.arduino15/packages/arduino/tools/remoteocd/0.0.4-rc.4/remoteocd upload \
  -f ~/.arduino15/packages/arduino/hardware/zephyr/0.53.1/variants/arduino_uno_q_stm32u585xx/flash_sketch.cfg \
  /home/arduino/yamabiko/build_fw/yamabiko_fw.ino.elf-zsk.bin
python3 scripts/yamabiko_link.py info     # INFO fw yamabiko_fw ... と IO ... が出れば書けている
```

`TMPDIR=/tmp` を付けないと、remoteocd は adb の既定の `/data/local/tmp` を探して止まる。

## 実機を組んだら最初に合わせること

| 項目 | 合わせ方 |
|---|---|
| アクチュエーターの向き | pwm > 0 で**管が短くなる（音が上がる）**向き。逆なら全部のプログラムに `--flip` |
| 弁のサーボ位置 | `--valve-open` / `--valve-closed`（SCS0009 の 0〜1023、既定 590 / 512 は仮の値）、`--valve-ms`（動く時間） |
| ファンの強さ | `--fan`（0〜1、既定 0.7）。笛が裏返らず鳴る強さ |
| アクチュエーターの上限 | `--max-pwm`（ファームウェアでも切る） |
| 室温 | `yamabiko_fit.py --temp`。音程からは管長と温度を分けられないので、温度は測った値で固定する |
| 管の中の可動範囲 | `yamabiko_fit.py --stroke`（既定 0.105 m） |

## 回し方

```
# UNO Q: 学習データ（20 曲で 2 分ほど）
python3 scripts/yamabiko_collect.py --songs 20 --out runs/real/collect_01.npz
# PC: 取ってくる
adb pull /home/arduino/yamabiko/runs/real/collect_01.npz runs/real/
# PC: 機体を当てはめる（数分）
python scripts/yamabiko_fit.py runs/real/collect_01.npz --temp 24 --validation-fraction 0.2 --out runs/real/rig_fit.json
# PC: 当てはめた機体を中心に学習し直す
YAMABIKO_RIG=runs/real/rig_fit.json python scripts/yamabiko_train.py --device cuda --gens 300 --pop 256 --rigs 64 --songs 5 --out runs/yamabiko_gru_real.npz
# UNO Q へ送って演奏
scripts/uno_q_push.sh runs/yamabiko_gru_real.npz runs/real/rig_fit.json
python3 scripts/yamabiko_play.py --rig runs/real/rig_fit.json --policy runs/yamabiko_gru_real.npz
```

- `yamabiko_play.py --demo 5` はボタンも口笛も使わず、ランダムな曲を 5 曲吹く（実機の試運転）。`--key` はボタンの代わりに Enter
- 方策は、学習したときと**同じ `--rig` で動かす**。制御器の中の推測航法が、名目の機体の値を使っているため
- 記録（`runs/real/*.npz`）には、各ステップの指令・聞こえた音程・YIN の確からしさ・音量・電流・ファンの回転数・サーボ位置と、全区間の音声（16 kHz）が入る。
  `yamabiko_fit.py` は、収集の記録と演奏の記録のどちらも読める

## 当てはめで決まるもの・決まらないもの

`yamabiko_fit.py --selftest` は、シミュレーターのランダムな機体で同じ形の記録を作り、それを当てはめて真の値と比べる。
10 曲（約 40 秒）での結果:

| よく決まる | ずれが残る |
|---|---|
| 速さ（`v_in`, `v_out`、1% 以内）、不感帯（0.003 以内）、管長（1〜2 mm） | `press_cents`（管長とほぼ同じ効き方をする。合わせて音程の絶対値は合う） |
| 聞き取りの欠け（`dropout`）、オクターブの取り違え | 開いた直後の過渡（`onset_cents`, `surge_cents`）、ガタ（`backlash`） |
| 遅れの**和**（指令→聞こえるまで、弁→鳴るまで） | 遅れの**内訳**が 1 ステップ入れ替わることがある |

- 指令の遅れと聞こえる遅れは、音だけでは和しか分からない。実機の記録ではモーター電流から指令の遅れを別に出して固定する
  （PWM の大きさと電流の相関が 0.3 を超えたとき。`--fix cmd_delay=1` で手で与えてもよい）
- 聞こえる遅れと弁の遅れも、鳴り始めの時刻では入れ替えがきく（弁 1 ステップ ＋ 聞こえ 3 ステップ ≒ 2 ＋ 2）。
  学習は既定のばらつき（遅れ ±2 ステップ）で回すので、1 ステップのずれは覆える
- 当てはめで合わなかった分（`pitch_noise`）は、実機の音程のばらつきより大きめに出る。学習では雑音が多めになる側に倒れる
- 既定では時系列の末尾20%を当てはめに使わず、`held-out loss` として報告する。学習損失だけが小さくホールドアウトが悪い場合は、物理式や乱数化範囲が実機を表せていないので、そのfitを学習の基準にしない

## 試験の状況（2026-09-19）

- ファームウェアは書き込んで動作を確認: アクチュエーター 20 kHz（TIM4、ARR 8000）、ファン 25 kHz（TIM1、ARR 6400）、
  状態パケット 10 ms ごと。音声の遅れは状態パケットを足しても**中央値 2.76 ms**（p99 3.35、10 秒で遅れ 5 ms 超 0）
- A 基板がまだないので、アクチュエーター・ファン・サーボ・ボタン・電流・タコは未確認（サーボは無応答と出る）
- `hw.py` の制御ループ・記録・保存・`yamabiko_fit.py` での読み込みは、PC 上の偽の MCU で確認（1 ステップ 9.6 ms）
- UNO Q に numpy を入れて、`yamabiko_play.py --demo` と `yamabiko_collect.py` が最後まで動くことを確認（A 基板なし）

## マイクだけで確かめたこと（2026-09-19）

A 基板の部品がそろう前に、マイク（SAI1 の ICS-43434）と UNO Q だけで測れるものを測った。

**聞き取りの性能**（`scripts/yamabiko_mic_check.py`）。PC のスピーカーから笛の音域の音を 16 個（正弦波と、閉管の音に似せた
奇数倍音つきの音。659〜1319 Hz、各 0.8 秒）鳴らし、UNO Q で実行時と同じ制御ループ（アクチュエーターは止めたまま）が
各ステップで受け取った音程を記録して比べた。マイクはスピーカーの正面、音量は -40〜-53 dBFS。

| 項目 | 実測 | シミュレーターの名目値 |
|---|---|---|
| 音程のばらつき（1 つの音の中） | 0.1〜0.6 セント | `pitch_noise` 3 セント |
| 音ごとの偏り | 正弦波 ±1.5、奇数倍音つき ±4 セント（1245 / 1319 Hz で最大） | なし |
| 全体（偏り込み、ロバスト） | 0.8 セント、標準偏差 1.6 セント | |
| 取りこぼし | 0 / 1106 ステップ | `dropout` 2 % |
| オクターブ・12 度の取り違え | 0 | `octave_err` 0.5 % |
| 音が MCU に届いてから音程が出るまで | 6〜17 ms（中央値 12 ms）。リンクの約 3 ms を足して**約 15 ms ＝ 1.5 ステップ** | `obs_delay` 3 ステップ |

- 20 ms 窓の YIN でも、純音に近い音なら聞き取りの誤差はシミュレーターの想定より 1 桁小さい。
  奇数倍音があると音ごとに数セントの偏りが出る（窓が短く、3 倍音が差分関数の谷の形を曲げるため）。ランダムではないので、
  学習では `pitch_noise` よりも「管長の誤差」として吸収される
- 聞こえるまでの遅れは、実機の聞き取りの部分だけなら 1〜2 ステップ。笛自体の鳴り方の遅れは笛ができてから測る
- 外れが 2 回あった: 1 回は Linux 側でステップが 37 ms 遅れた回、1 回は立ち上がりの検出の誤り

**制御ループの時間**: ステップの間隔は中央値 10.00 ms、p99 12.4 ms。数十秒に 1 回、30〜40 ms 遅れるステップがある
（Linux のスケジューリング）。曲と曲の間に記録を保存するときに約 0.1 秒止まるが、演奏中ではない。

**口笛から曲へ**（`yamabiko_play.py --listen`）。アクチュエーターを動かさず、口笛を録って曲に直すところまでを行う。
PC から合成の口笛（1760〜2217 Hz の 5 音、ビブラートつき）を鳴らすと、1755〜2228 Hz と読み、1 オクターブ下げて
877〜1115 Hz の曲にした。最初の音（1760 Hz）はスピーカーとマイクの組み合わせで -60 dBFS より小さく、録音の開始に
間に合わなかった。

本物の口笛（マイクから 20〜30 cm）で 3 回: 840〜1300 Hz（中央値 910〜960 Hz）と読み、笛の音域にそのまま収まるので
オクターブは動かさなかった。曲は 1.3〜3.0 秒、4 フレーズずつで、区切りはどれも音量が -80 dBFS 台まで落ちた本当の息継ぎ
（90〜240 ms）だった。ここで直したこと:

- 最初の試しで、雑音の底が -15.9 dBFS と出て口笛を拾えなかった。待ちの 3 秒の間に、息がマイクに当たる音（14〜67 Hz）が
  入っていた。音量は口笛の帯域（400〜5000 Hz）だけで測り、底は静かなほう 20 % の値（上限 -45 dBFS）にした
- 離れて吹いた口笛は -60 dBFS 前後まで下がり、音程推定の足切り（-60 dBFS 固定）で 1 フレームだけ抜けることがあった。
  足切りを底 +10 dB にし、30 ms 以下の抜けは前後の音程でつなぐ

試すには:

```
python3 scripts/yamabiko_play.py --listen --auto --songs 3 --wait 20     # UNO Q。20 秒以内に吹き始める
```

## A・B 基板を載せた最初の確認（2026-11-20）

A 基板を UNO Q に、B 基板を Breakout Carrier に載せ、MIC1 だけを実装した状態で確かめた。

| 項目 | 確かめ方 | 結果 |
|---|---|---|
| A 基板だけに 12V | UNO Q から外し、ヘッダーの全ピンと 6V を測る | ヘッダーに漏れなし、6V 系 6.07 V |
| USB 給電で UNO Q に載せる | `yamabiko_link.py info` | ファームウェア応答、PWM の設定どおり |
| MIC1（SAI1）→ Linux | `scripts/yamabiko_bench_watch.py` | 途切れ・化け 0。静かな部屋 -57〜-71 dBFS、指で叩くと peak -6〜0 dBFS |
| 口笛の音程 | 同上 | 未確認（小さな音しか出せず、2.1〜2.9 kHz の山は見えたが RMS が -60 dBFS の足切りより下） |
| EXEC ボタン | 同上 | 押した回数が増え、押さない間は増えない |
| サーボ線（J4） | 待機 3.29 V（R13）。MCU の送信が U3 → J4 → R12 → U3 → D0 で折り返す | 経路は正常 |
| SCS0009 | 1 Mbps〜38.4 kbps の全速度 × 全 ID に ping、常時駆動で一斉送信の位置指令、M5Stack CoreS3 から直結 1 Mbps | **応答も動作もなし**。電源 5〜6 V、配線は仕様書どおり（1 GND、2 Vcc、3 信号）。サーボの不良と判断 |
| モーター・ファン | | 未確認 |

- SCS0009 を挿すと、待機の線が 3.3 V から 1.8 V に下がった（サーボの入力が約 12 kΩ で GND 側へ引く）。常時駆動でも 2.9 V
- 弁は開閉の 2 位置だけなので、PWM サーボ（SG90）に替える予定。J4 と 6V はそのまま使い、D7 を常に LOW にして U3 を
  通しっぱなしにし、D1（PB6）から 50 Hz を出す（TIM4 はアクチュエーターの 20 kHz に使っているので別のタイマー）
- `remoteocd` で書き込むたびに arduino-router が起動し直し、/dev/ttyHS1 を取る。書き込みの後に止め直す
- /dev/ttyHS1 は同時に 1 つのプログラムしか開けない（2 つで開くと音声が片方に流れて止まる）
- MCU と Linux の間の UART（921600 bps）は、ときどきバイトの最上位ビットが反転する。2026-12-10 までは 8 ビットの和で検査していたので、
  反転が 2 か所あると打ち消して通り、ボタン回数の化けで録音が止まった。いまはパケットを `A5 5B ... CRC-16`、コマンドを `A6 ... CRC-16`
  にした（`hw.py` は古い `A5 5A` も読み、新しい形のパケットを見てからコマンドを CRC で送る）。INFO に `link crc16` と出れば新しいファームウェア。
  書き込む前の版は `build_fw_before_crc/`

## PC から命令で動かす（2026-11-20）

UNO Q で常駐プログラムを 1 つ動かし、MCU とのシリアル（/dev/ttyHS1）はそれだけが持つ。PC は USB の adb 経由で命令を送る。

```
python3 scripts/yamabiko_server.py            # UNO Q（--max-pwm 0.6、--lease 2 が既定）
python scripts/yamabiko_remote.py status      # PC。初回に adb forward tcp:8765 tcp:8765 を自動で張る
```

| PC のコマンド | 中身 |
|---|---|
| `status` / `watch --seconds 10` | 電流、ファンの回転数、ボタン、バルブ、サーボ、マイクの音量と音程 |
| `info` | ファームウェアの情報 |
| `actuator 0.3 --hold 2` | アクチュエーターの PWM（上限 `--max-pwm` を超える値は断る。`limit 0.8` で上限を変える） |
| `fan on --duty 0.5 --hold 5` / `valve open --hold 3` | ファン、バルブ |
| `mic --watch 10` / `record 3 --out a.wav` | マイクの音量・音程、録音（16 kHz、PC に WAV） |
| `calibrate --max-pwm 0.6 --sweep 0.5 --pull runs/real/` | 較正（手順書の 1）を UNO Q で実行して取ってくる |
| `play runtime.npz target.npz --repeats 3 --pull runs/real/` | 演奏（手順書の 3）。ファイルは先に UNO Q へ送る |
| `stop` | 全部を安全側へ |

Python からは `flute_rl.yamabiko.remote.Remote`（`with Remote() as rig: rig.actuator(.3)`）。

- 出力（アクチュエーター、バルブ、ファン）は、それを出した接続のもの。接続が切れるか、`--lease` 秒の間なにも来なければ、
  アクチュエーター 0、バルブ閉、ファン停止に戻す（`Remote` は 0.5 秒ごとに ping を送る）。別の接続は、その間は出力を変えられない
- 常駐中はアクチュエーターとバルブの指令を 10 ms ごとに送り続けるので、ファームウェアの 100 ms の見張りが働くのは常駐プログラムが止まったときだけ
- 起動時にファームウェアが応答しなければ、`build_fw` を書き込み直す（再起動で消えた場合）
- 常駐中は、ほかのスクリプト（`yamabiko_link.py` など）はシリアルを開けない。使うときは常駐プログラムを止める
- UNO Ping（App Lab の既定のアプリと、crontab の音声処理）は 2026-11-20 に外した。起動のたびに MCU が書き換わり、arduino-router が /dev/ttyHS1 を取っていた原因
- arduino-router は自動起動を切っても arduino-app-cli（App Lab の本体）が起動のたびに立ち上げ、/dev/ttyHS1 を開いて MCU の
  返事を横取りする。2026-11-20 に `sudo systemctl disable --now arduino-app-cli` で止めた（App Lab は使えなくなる。
  戻すときは `enable --now`）。常駐プログラムは /dev/ttyHS1 を TIOCEXCL で開くので、開いた後はほかのプログラムは開けない
- 自動起動は arduino ユーザーの crontab（`@reboot sleep 15 && cd /home/arduino/yamabiko && python3 scripts/yamabiko_server.py
  --wait 120 >> /home/arduino/yamabiko_server.log 2>&1`）。UNO Ping を外した後は、再起動してもファームウェアは消えなかった
- arduino-router のユニットは起動時に `gpioset -c /dev/gpiochip1 -t0 37=0`（MCU を動ける状態に）と `70=1`（起動アニメーションの
  終わり）を出している。これがないと、起動後に MCU のスケッチが動かず、シリアルに 1 バイトも出てこない。arduino-router を
  止めたので、常駐プログラムが起動時に同じ 2 本を出す（arduino ユーザーは gpiod グループなので sudo は要らない）
