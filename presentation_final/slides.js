/* Slides of the yamabiko-1 talk: content, speaker notes and target times. Each slide renders into a fixed
   1920 x 1080 stage (deck.js).  render(ctx): ctx.preview is true in the presenter's thumbnails, where videos and
   the camera are replaced by a placeholder.  steps: what the right arrow goes through on that slide (the slide
   host gets data-step, and data-focus elements are lit one at a time with focus: n). */
(function () {
  const A = 'assets/';
  const M = '../media/';
  const esc = text => String(text).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const head = (kicker, title) =>
    `<header class="s-head"><span class="kicker">${kicker}</span><h2>${title}</h2></header>`;
  const video = (ctx, src, cls = '', sound = false) => ctx.preview
    ? `<div class="ph ${cls}">動画</div>`
    : `<video class="${cls}" src="${src}" ${sound ? 'data-sound' : 'muted'} loop playsinline data-autoplay></video>`
      + (sound ? '<label class="vol-ctl demo-ui" title="音量"><span class="vol-icon">🔊</span><input class="vol-range" type="range" min="0" max="3" step="0.05"><b class="vol-val"></b></label>' : '');

  /* Holographic memory (step8p7: one write every 20 ms into a fixed 129 x 4096 W; the time code is fixed).
     step 0 (write, top timeline): a playhead runs along the whistle on a 20 ms grid; at t1..t4 (four of its writes)
       the mark lights and the whole W takes on a faint tint of that colour, mixing with what was there (8 s).
     step 1 (read, bottom timeline): a playhead runs again; at each time W's tint of that time comes into focus and
       the melody is drawn back behind the playhead, blurred.
     step 2: 10 s and 60 s on the same grid (right): more writes in the same W, more crosstalk. */
  function holoSvg() {
    const wave = (x, y, w, h, f, ph, cls) => {
      let d = '';
      for (let i = 0; i <= 80; i++) {
        const t = i / 80;
        d += `${i ? 'L' : 'M'}${(x + t * w).toFixed(1)} ${(y + h / 2 - Math.sin(2 * Math.PI * f * t + ph) * h / 2).toFixed(1)}`;
      }
      return `<path d="${d}" class="${cls}"/>`;
    };
    const COL = ['#2b7fd0', '#e39a17', '#14a596', '#d24a35'];
    let seed = 11;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const X0 = 60, X1 = 1660;
    const melody = [0, 0, .25, .5, .5, .25, .75, 1, 1, .6, .35, .35, .1, .4, .7, .55];
    const melodyPath = (y0, amp, wobble) => {
      let d = '';
      melody.forEach((m, i) => {
        const xa = X0 + 20 + i * 100, xb = xa + 82;
        const e = wobble ? (rnd() - .5) * wobble : 0;
        const y = y0 - (m + e) * amp;
        d += `${i ? 'L' : 'M'}${xa} ${y.toFixed(1)} L${xb} ${y.toFixed(1)} `;
      });
      return d;
    };
    const timeline = (y, h, cls) => {
      const parts = [`<rect x="${X0}" y="${y}" width="${X1 - X0}" height="${h}" rx="10" class="h-strip"/>`];
      for (let x = X0; x <= X1; x += 10) parts.push(`<line x1="${x}" y1="${y + h - 12}" x2="${x}" y2="${y + h}" class="h-tick"/>`);
      const marks = [1, 3, 5, 7].map(k => X0 + k / 8 * (X1 - X0));
      marks.forEach((x, i) => parts.push(`<g class="${cls} k${i}"><line x1="${x}" y1="${y - 6}" x2="${x}" y2="${y + h + 6}" stroke="${COL[i]}" class="h-markline"/>`
        + `<rect x="${x - 34}" y="${y + h + 8}" width="68" height="38" rx="9" fill="${COL[i]}"/><text x="${x}" y="${y + h + 36}" class="h-l sm">t${i + 1}</text></g>`));
      return parts.join('');
    };
    const out = ['<svg viewBox="0 0 1720 760" class="holo" role="img" aria-label="ホログラフィックメモリの書き込みと読み出し">'];

    // ---- 1 write: the whistle on a 20 ms grid ----
    const TY = 66, TH = 104;
    out.push('<text x="40" y="38" class="h-t">① 書く:20 ms ごとに、そのときの音の特徴を W に足し込む</text>');
    out.push(`<text x="${X1}" y="38" class="h-s right">1 目盛り = 20 ms(曲が長くても短くても同じ)</text>`);
    out.push(timeline(TY, TH, 'hmark'));
    out.push(`<path d="${melodyPath(TY + 76, 54, 0)}" class="h-melody"/>`);
    out.push(`<g class="h-head"><line x1="${X0}" y1="${TY - 10}" x2="${X0}" y2="${TY + TH + 4}" class="h-headline"/></g>`);

    // ---- v_t x k_t -> W ----
    const MY = 290;
    out.push(`<rect x="60" y="${MY}" width="200" height="90" rx="14" class="h-v"/><text x="160" y="${MY + 40}" class="h-l lt">音の特徴</text><text x="160" y="${MY + 72}" class="h-s">耳NN → v<tspan baseline-shift="sub" font-size="20">t</tspan></text>`);
    out.push(`<text x="295" y="${MY + 58}" class="h-op">×</text>`);
    out.push(wave(330, MY + 10, 240, 70, 3.2, .7, 'h-wave'));
    out.push(`<text x="450" y="${MY + 116}" class="h-s">時刻の符号 k<tspan baseline-shift="sub" font-size="20">t</tspan>(固定)</text>`);
    out.push(`<path d="M585 ${MY + 45} L630 ${MY + 45}" class="h-arrow"/>`);
    const N = 12, cell = 21, wx = 650, wy = 240;
    out.push(`<rect x="${wx - 14}" y="${wy - 14}" width="${N * cell + 24}" height="${N * cell + 24}" rx="18" class="h-w"/>`);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      out.push(`<rect x="${wx + c * cell}" y="${wy + r * cell}" width="18" height="18" rx="3" fill="#6f8394" opacity="${(.12 + rnd() * .18).toFixed(2)}"/>`);
    }
    COL.forEach((c, i) => {   // every write touches every cell, a little: a faint tint over the whole of W
      const cells = [];
      for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
        cells.push(`<rect x="${wx + q * cell}" y="${wy + r * cell}" width="18" height="18" rx="3" fill="${c}" opacity="${(.08 + rnd() * .32).toFixed(2)}"/>`);
      }
      out.push(`<g class="htint k${i}">${cells.join('')}</g>`);
    });
    out.push(`<text x="${wx + N * cell + 34}" y="${wy + 40}" class="h-l big left">行列 W</text>`);
    out.push(`<text x="${wx + N * cell + 34}" y="${wy + 80}" class="h-s left">大きさは固定</text>`);
    out.push(`<text x="${wx + N * cell + 34}" y="${wy + 114}" class="h-s left">1回の書き込みで</text>`);
    out.push(`<text x="${wx + N * cell + 34}" y="${wy + 148}" class="h-s left">全体が少しずつ変わる</text>`);

    // ---- 2 read: the bottom timeline, the melody drawn back, blurred ----
    const RY = 580, RH = 104;
    out.push('<g class="h-part h2">');
    out.push(`<text x="40" y="${RY - 22}" class="h-t">② 読む:同じ時刻の符号を W に掛けて、20 ms ごとに取り出す</text>`);
    out.push(`<path d="M${wx + N * cell / 2} ${wy + N * cell + 14} L${wx + N * cell / 2} ${RY - 64}" class="h-arrow"/>`);
    out.push(timeline(RY, RH, 'hread'));
    out.push(`<path d="${melodyPath(RY + 76, 54, 0)}" class="h-melody ghost"/>`);
    out.push(`<path d="${melodyPath(RY + 76, 54, .16)}" pathLength="1" class="h-recall"/>`);
    out.push(`<g class="h-head2"><line x1="${X0}" y1="${RY - 10}" x2="${X0}" y2="${RY + RH + 4}" class="h-headline"/></g>`);
    out.push(`<text x="${X1}" y="${RY - 22}" class="h-s right">白の点線:お手本 / 黄:取り出した音(ぼやける)</text>`);
    out.push('</g>');

    // ---- 3 the same grid, longer songs: more writes in the same W (right of W's notes) ----
    out.push('<g class="h-part h3">');
    out.push('<rect x="1210" y="222" width="490" height="290" rx="18" class="h-vague"/>');
    out.push('<text x="1232" y="264" class="h-t amb sm">③ 長い曲ほど多く重なる</text>');
    const strip = (y, len, label) => {
      const parts = [`<text x="1232" y="${y + 24}" class="h-s left">${label}</text>`,
        `<rect x="1232" y="${y + 36}" width="${len}" height="26" rx="6" class="h-strip"/>`];
      for (let x = 1232; x <= 1232 + len; x += 4) parts.push(`<line x1="${x}" y1="${y + 50}" x2="${x}" y2="${y + 62}" class="h-tick"/>`);
      return parts.join('');
    };
    out.push(strip(280, 74, '10 秒 = 500 回'));
    out.push(strip(366, 444, '60 秒 = 3000 回(同じ目盛り)'));
    out.push('<text x="1232" y="478" class="h-s left">混線が増え、ぼやける = うろ覚え</text>');
    out.push('</g>');
    out.push('</svg>');
    return out.join('');
  }

  /* presence slide: one time axis, the sound starting at the same x on both sides.  body = false: nothing before the
     sound (a speaker).  body = true: the piston, the fan and the valve move first, bracketed as 気配. */
  function kehaiSvg(body) {
    const W = 780, H = 250, ON = 480, Y = 150;
    const col = body ? '#e39a17' : '#2b7fd0';
    let wave = '';
    for (let i = 0; i <= 120; i++) {
      const t = i / 120, x = ON + t * (W - 20 - ON);
      const a = 62 * Math.min(1, t * 6) * (0.75 + 0.25 * Math.sin(t * 9));
      wave += `${i ? 'L' : 'M'}${x.toFixed(1)} ${(Y - Math.sin(t * 2 * Math.PI * 14) * a).toFixed(1)}`;
    }
    const icon = {
      piston: (x) => `<g transform="translate(${x} ${Y - 46})"><rect x="-34" y="-16" width="44" height="32" rx="6" fill="none" stroke="${col}" stroke-width="5"/><path d="M14 0h22m-10-10l10 10-10 10" fill="none" stroke="${col}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></g>`,
      fan: (x) => `<g transform="translate(${x} ${Y - 46})"><circle r="26" fill="none" stroke="${col}" stroke-width="5"/>${[0, 120, 240].map(r => `<path transform="rotate(${r})" d="M0 0C6-8 6-18 0-22C-8-16-8-6 0 0" fill="${col}"/>`).join('')}<circle r="4" fill="#fff"/></g>`,
      valve: (x) => `<g transform="translate(${x} ${Y - 46})"><path d="M-30-20v40M30-20v40" stroke="${col}" stroke-width="5" stroke-linecap="round"/><path d="M-22 0h44M10-10l12 10-12 10M-10-10l-12 10 12 10" fill="none" stroke="${col}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></g>`,
    };
    const steps = body ? [['piston', 110, 'ピストン'], ['fan', 255, 'ファン'], ['valve', 400, '弁']] : [];
    return `<svg class="kh-svg" viewBox="0 0 ${W} ${H}">
      <line x1="20" y1="${Y}" x2="${ON}" y2="${Y}" stroke="#b8c6d3" stroke-width="4"/>
      <line x1="${ON}" y1="22" x2="${ON}" y2="${H - 10}" stroke="#8a9bab" stroke-width="3" stroke-dasharray="8 8"/>
      <text x="${ON + 12}" y="40" font-size="26" fill="#5b6f80" font-weight="700">音が出る</text>
      <path d="${wave}" fill="none" stroke="${col}" stroke-width="5" stroke-linejoin="round"/>
      ${body
        ? `<path d="M40 34v-12h410v12" fill="none" stroke="${col}" stroke-width="4"/><text x="245" y="58" text-anchor="middle" font-size="30" font-weight="800" fill="#a86800">気配</text>`
          + steps.map(([k, x, label]) => `<circle cx="${x}" cy="${Y}" r="9" fill="${col}"/>${icon[k](x)}<text x="${x}" y="${Y + 48}" text-anchor="middle" font-size="26" font-weight="700" fill="#33475a">${label}</text>`).join('')
        : `<text x="245" y="${Y - 30}" text-anchor="middle" font-size="28" fill="#8a9bab">(何も起きない)</text>`}
    </svg>`;
  }

  const SLIDES = [
    {
      id: 'title', title: 'やまびこ1号', seconds: 20,
      notes: [
        'やまびこ1号は、人の口笛を聴き、そのメロディーをスライドホイッスルで再現して応えるロボットです。',
        '人の口笛を、ファンと弁とピストンからなる演奏ロボのボディで奏でます。',
      ],
      render: () => `
        <div class="s-title">
          <div class="s-title-text">
            <span class="chip">Physical AI × スライドホイッスル</span>
            <h1>やまびこ1号</h1>
            <p class="lead">口笛を<strong>聴いて</strong>、<strong>覚えて</strong>、<br>演奏ロボのボディで<strong>吹いて</strong><br>応えるロボット</p>
          </div>
          <figure class="s-title-fig"><img src="${A}rig.jpg" alt="やまびこ1号の全景"></figure>
        </div>`,
    },
    {
      id: 'body', title: '演奏ロボのボディ', seconds: 50,
      notes: ['(右矢印で部位を順に照らす)'],
      steps: [
        {title: '全体', sec: 8, action: '右矢印: 肺へ',
         say: 'ボディは、肺、耳、演奏、頭脳の4つの部分でできています。'},
        {title: '肺:ファンとタンギング用サーボ', sec: 12, focus: 0, action: '右矢印: 耳へ',
         say: 'ファンが息を送り、タンギング用サーボが舌のように息を区切ります。'},
        {title: '耳:マイク', sec: 8, focus: 1, action: '右矢印: 演奏へ',
         say: 'マイクで、自分が出した音を聴きます。'},
        {title: '演奏:リニアアクチュエータ', sec: 10, focus: 2, action: '右矢印: 頭脳へ',
         say: 'リニアアクチュエータがスライドを動かして、音程を変えます。'},
        {title: '頭脳:Arduino UNO Q', sec: 12, focus: 3, action: '右矢印: 次のスライド(ライブ演奏)',
         say: '頭脳はArduino UNO Q。聴いた自分の音をもとに、次の動きを調整します。'},
      ],
      render: () => `
        ${head('BODY', '演奏ロボのボディ')}
        <div class="body-grid">
          <figure class="ph-card" data-focus="0"><img src="${A}fan_servo.jpg" alt="" style="object-position:50% 0"><figcaption><b>肺</b>ファンとタンギング用サーボ</figcaption></figure>
          <figure class="ph-card" data-focus="1"><img src="${A}mouth_mic.jpg" alt=""><figcaption><b>耳</b>マイク</figcaption></figure>
          <figure class="ph-card" data-focus="2"><img src="${A}actuator.jpg" alt=""><figcaption><b>演奏</b>リニアアクチュエータ</figcaption></figure>
          <figure class="ph-card" data-focus="3"><img src="${A}board.jpg" alt=""><figcaption><b>頭脳</b>Arduino UNO Q</figcaption></figure>
        </div>`,
    },
    {
      id: 'live', title: 'ライブ演奏', seconds: 150, demo: true,
      notes: [
        '(事前に、発表者画面の「実機」でキャリブレーションを済ませておく。カメラは発表者画面で選ぶ)',
        '(画面のボタンはクリックで押せる。発表者画面のボタンも同じ動作)',
      ],
      steps: [
        {title: 'お手本を聴かせる', sec: 40, action: '「お手本記憶」を押してから口笛を吹く。吹き終えて静かになると自動で終わる',
         say: 'では、実際に吹かせてみます。まず「お手本記憶」を押して、口笛を聴かせます。吹き終わって静かになると、覚えたところで止まります。'},
        {title: '1回目の演奏', sec: 40, action: '「演奏」が光ったら押す',
         say: '演奏の準備ができると、演奏ボタンが光ります。押すと、覚えたメロディーを吹きます。グラフの灰色がお手本、色の線が実際に出た音程です。'},
        {title: '2回目・3回目', sec: 60, action: '「演奏」をもう一度押す(何回でも)',
         say: '同じ曲をもう一度吹かせると、前回のずれを覚えていて、ずれた場所を先回りして直します。右下の誤差が、回を重ねるごとに下がっていきます。グラフの上のチェックで、何回目を重ねて見せるかを選べます。'},
      ],
      render: ctx => `
        <div class="s-live">
          <div class="live-cam">${ctx.preview ? '<div class="ph">カメラ映像</div>'
            : '<video id="liveCam" muted playsinline autoplay></video><video id="liveFallback" src="../media/step1/step1_overview.mp4" muted loop playsinline hidden></video><div class="cam-msg" id="camMsg"></div>'
              + '<label class="cam-bright demo-ui" title="カメラの明るさ">☀<input id="camBright" type="range" min="0.4" max="3" step="0.05"><b id="camBrightVal"></b></label>'}
            <div class="live-tag">LIVE</div></div>
          <aside class="live-side">
            <div class="live-head"><span class="kicker">LIVE</span><h2>ライブ演奏</h2></div>
            <div class="live-phase"><i class="dot" id="livePhaseDot"></i><span id="livePhase">接続中</span><label class="live-step demo-ui" title="演奏するモデル">モデル<select id="liveStep"></select></label></div>
            <p class="live-msg" id="liveMsg">&nbsp;</p>
            <div class="live-buttons demo-ui">
              <button class="big-btn listen" id="btnMemorize"><b>お手本記憶</b><span>押してから口笛を吹く</span></button>
              <button class="big-btn play" id="btnPlay" disabled><b>演奏</b><span id="playSub">お手本を覚えると押せます</span></button>
            </div>
            <div class="live-graph"><div class="g-label">音程(セント)<span class="g-key"><i class="k-t"></i>お手本</span></div><div class="play-picks demo-ui" id="playPicks"></div><svg id="pitchGraph" viewBox="0 0 640 300" preserveAspectRatio="none"></svg></div>
            <div class="live-graph small"><div class="g-label">練習ごとの音程のずれ(平均・セント)</div><svg id="errGraph" viewBox="0 0 640 160"></svg></div>
          </aside>
        </div>`,
    },
    {
      id: 'features', title: 'この装置の特徴', seconds: 50,
      notes: ['(右矢印で4つを順に照らす。それぞれ、後のスライドで詳しく話すと予告するだけ)'],
      steps: [
        {title: '4つの特徴', sec: 6, action: '右矢印: ①へ', say: 'この装置の特徴は4つです。'},
        {title: '①単一のNN', sec: 12, focus: 0, action: '右矢印: ②へ',
         say: '一つ目。聞き取り、記憶、楽譜化、演奏、フィードバック、反省までを、一つのニューラルネットワークで実装しています。'},
        {title: '②身体性とツイン', sec: 10, focus: 1, action: '右矢印: ③へ',
         say: '二つ目。口笛を再現する身体を持ったロボットと、その身体を写したデジタルツインで学習しています。'},
        {title: '③ホログラフィックメモリ', sec: 10, focus: 2, action: '右矢印: ④へ',
         say: '三つ目。お手本を、うろ覚えのまま再現できるホログラフィックメモリに覚えます。'},
        {title: '④反省する短期記憶', sec: 12, focus: 3, action: '右矢印: 次のスライド',
         say: '四つ目。先ほどのデモのように、演奏を反省して上達する短期記憶を持っています。'},
      ],
      render: () => `
        ${head('FEATURES', 'この装置の特徴')}
        <ol class="feat">
          <li data-focus="0"><span class="n">1</span><div><b>単一のNNで、聞き取りから反省まで</b><span>聞き取り・記憶・楽譜化・演奏・フィードバック・反省を、1つのニューラルネットワークで実装</span></div></li>
          <li data-focus="1"><span class="n">2</span><div><b>身体性を持つロボットとデジタルツイン</b><span>口笛を再現する演奏ロボのボディと、その癖を写したツインで学習</span></div></li>
          <li data-focus="2"><span class="n">3</span><div><b>うろ覚えを再現できるホログラフィックメモリ</b><span>お手本を音符ではなく、1枚の行列に重ねて覚える</span></div></li>
          <li data-focus="3"><span class="n">4</span><div><b>反省し上達する短期記憶</b><span>前回の演奏のずれを覚えていて、同じ曲を吹くたびにうまくなる</span></div></li>
        </ol>`,
    },
    {
      id: 'roles', title: '6つの役割を持つNN', seconds: 45,
      notes: [
        '最新のモデルでは、耳・記憶・音階演奏・タンギング、そして指揮役と終わり判定、6つの役割を担うNNがつながっています。',
        '入力は、10ミリ秒ごとのマイクの音と、演奏モードの指示だけ。聴いて覚えるところから、身体を動かして吹き終えるところまでを、一続きの処理にしています。',
      ],
      render: () => `
        ${head('FEATURE 1', '1つのNNの中の、6つの役割')}
        <div class="roles">
          <div class="io in"><small>入力</small><b>マイクの音</b><span>10 ms ごと</span><b>モード指示</b><span>記憶 / 演奏</span></div>
          <div class="role-grid">
            <div class="role blue"><b>耳</b><span>音 → 音程・声の有無・特徴</span></div>
            <div class="role blue"><b>記憶</b><span>特徴を行列 W に書く・読む</span></div>
            <div class="role amber"><b>音階演奏</b><span>ピストンを動かす</span></div>
            <div class="role amber"><b>タンギング</b><span>息を区切る</span></div>
            <div class="role gray"><b>指揮役</b><span>モードとファン</span></div>
            <div class="role gray"><b>終わり判定</b><span>曲が終わったか</span></div>
          </div>
          <div class="io out"><small>出力</small><b>モーター PWM</b><b>弁(サーボ)</b><b>ファン</b></div>
        </div>
        <p class="foot-note">楽譜ファイルも、手書きの制御規則も、間に挟まない。</p>`,
    },
    {
      id: 'netron', title: 'NN の全体図(Netron)', seconds: 40,
      notes: [
        '(図はマウスホイール、またはドラッグで上下に動かせる。クリックではスライドは進まない。進めるのは右矢印キー)',
        'これが、聞き取りから演奏、終わり判定までを1つにまとめたNNの全体図です。Netronというツールで描いています。',
        '四角の1つ1つが行列の掛け算や足し算などの演算で、線がデータの流れです。上から下へ、マイクの音とボタンが入り、モーターやファンへの指令が出ていきます。',
      ],
      render: () => `
        <header class="s-head netron-head"><span class="kicker">THE WHOLE NN</span><h2>NN の全体図<small>Netron で描いた計算グラフ(ホイール・ドラッグで上下に動く)</small></h2></header>
        <div class="netron-scroll demo-ui" data-drag-scroll><img src="${A}netron_step8.svg" alt="Netronで描いたNNの全体図" draggable="false"></div>`,
    },
    {
      id: 'listen', title: 'お手本聞き取りモード', seconds: 35,
      notes: [
        'お手本を聴くモードで働くのは、青い部分です。',
        '耳の役割を担うNNが口笛を音の特徴に変え、その特徴を10ミリ秒ごとに、記憶を担う行列Wへ書き込みます。',
      ],
      render: ctx => `
        ${head('MODE 1', 'お手本聞き取りモード')}
        <div class="mode-layout">
          <div class="sch">${video(ctx, `${M}step8/assets/sch_listen.mp4`, 'sch-v')}</div>
          <div class="mode-side">
            <ul class="points"><li><b>耳 NN</b>:口笛 → 音の特徴</li><li><b>記憶</b>:特徴を、10 ms ごとに行列 W へ書き込む</li><li><b>指揮役</b>:モード指示を受けて、聞き取りと演奏を切り替える</li></ul>
            <figure class="netron"><img src="${A}nn_listen.jpg" alt="Netronで描いたNN全体(聞き取りで働く部分)"><figcaption>Netron:NN全体のうち、このモードで働く部分</figcaption></figure>
          </div>
        </div>`,
    },
    {
      id: 'play', title: '音階演奏モード', seconds: 40,
      notes: [
        '演奏するときに働くのは、オレンジの部分です。',
        '記憶から音程と発音のタイミングを読み出し、音階演奏とタンギングのNNが身体を動かします。',
        '自分が出した音も耳のNNへ戻り、次の動きに反映されます。曲が終わったことも、終わり判定のNNが判断します。',
      ],
      render: ctx => `
        ${head('MODE 2', '音階演奏モード')}
        <div class="mode-layout">
          <div class="sch">${video(ctx, `${M}step8/assets/sch_play.mp4`, 'sch-v')}</div>
          <div class="mode-side">
            <ul class="points"><li><b>記憶 W</b> から音程とタイミングを読み出す</li><li><b>音階演奏・タンギング</b> NN が身体を動かす</li><li>自分の笛の音を <b>耳</b> で聴いて、次の動きへ</li><li><b>終わり判定</b>で、自分で吹き終える</li></ul>
            <figure class="netron"><img src="${A}nn_play.jpg" alt="Netronで描いたNN全体(演奏で働く部分)"><figcaption>Netron:NN全体のうち、このモードで働く部分</figcaption></figure>
          </div>
        </div>`,
    },
    {
      id: 'twin', title: 'デジタルツインで学ぶ', seconds: 45,
      notes: [
        '音階演奏の役割を担うNNは、実機の特性を写したデジタルツインの上で学びました。',
        '摩擦や動く速さなどが少しずつ違う128台が、同時に、それぞれ違う曲を吹いて学習します。',
        'この身体は、どの音へも同じ操作で移れるわけではありません。動き出しにくさや大きな跳躍の遅れ、その癖に合った吹き方を学びます。',
      ],
      render: ctx => `
        ${head('FEATURE 2', '身体を写したデジタルツインで学ぶ')}
        <div class="twin-layout">
          <div class="twin-v">${video(ctx, `${M}step8/assets/fleet128.mp4`, '', true)}</div>
          <div>
            <div class="stat"><b>128</b><span>台が同時に、<br>それぞれ違う曲を吹く</span></div>
            <ul class="points"><li>実測した<b>摩擦・速さ</b>などを写したツイン</li><li>1台ずつ少しずつ違う身体</li><li>自分の音を聴いて、目標へ近づく<b>動かし方</b>を学ぶ</li><li>身体の癖に合った<b>準備や先回り</b>を獲得</li></ul>
          </div>
        </div>`,
    },
    {
      id: 'holo', title: 'ホログラフィックメモリ', seconds: 70,
      notes: ['(右矢印で ①書く → ②読む → ③長い曲 と重ねて出す)'],
      steps: [
        {title: '①書く', sec: 25, action: '右矢印: ②読むを出す',
         say: 'お手本は、音符のファイルではなく、行列Wに記憶します。聴いている間、20ミリ秒ごとに、そのときの音の特徴と、その時刻を表す数の並び、時刻の符号を掛け合わせて、Wに足し込みます。時刻の符号は決まった物差しで、曲によって変わりません。書き換わるのはWだけで、1回書くたびに、W全体が少しずつ変わっていきます。'},
        {title: '②読む', sec: 20, action: '右矢印: ③長い曲を出す',
         say: '吹くときには、下のタイムラインのように、20ミリ秒ごとに同じ時刻の符号をWに掛けて取り出します。異なる時刻の符号は互いにほとんど似ていないので、ほかの時刻の情報は打ち消し合い、その時刻の特徴が浮かび上がります。ただ完全には消えないので、取り出したメロディーは少しぼやけます。'},
        {title: '③長い曲', sec: 25, action: '右矢印: 次のスライド',
         say: '時間の細かさは曲の長さによらず20ミリ秒のままです。10秒なら500回、60秒なら3000回、同じ大きさのWに重ねます。重なるほど、ほかの時刻の名残が打ち消し切れずに混ざり、取り出した音がぼやけます。長い曲ほどうろ覚えになる、人に似た記憶です。'},
      ],
      render: () => `
        ${head('FEATURE 3', 'うろ覚えを再現できるホログラフィックメモリ')}
        ${holoSvg()}`,
    },
    {
      id: 'practice', title: '様々なレイヤーの記憶を使い分ける', seconds: 70,
      notes: ['(右矢印で1行ずつ照らす。上から、短い記憶 → 長い記憶の順。脳の部位は「主に関わるとされる」の言い方で)'],
      steps: [
        {title: '4つの記憶', sec: 8, action: '右矢印: 1行目を照らす',
         say: 'やまびこ1号は、性質の違う4つの記憶を使い分けています。上から、覚えている時間の短い順に並べ、装置の中での実装と、人の記憶、主に関わるとされる脳の部位に対応づけてみます。'},
        {title: '演奏中の内部状態', sec: 14, focus: 0, action: '右矢印: 「前回の演奏の記録」を照らす',
         say: 'いちばん短いのは、演奏中の内部状態です。音階演奏のNNは64個、タンギングのNNは32個の数値を持っていて、20ミリ秒ごとに書き換えています。人でいえば作業記憶、体の状態の見積もりと演奏の流れにあたり、前頭前野、頭頂葉、小脳が関わるとされます。'},
        {title: '前回の演奏の記録', sec: 14, focus: 1, action: '右矢印: 「お手本の楽譜」を照らす',
         say: '次が、前回の演奏の記録です。音程のずれ、聞こえたかどうか、モーターへの指令を時刻ごとに書き留めておき、次の演奏では少し先の分を読んで、先回りして直します。人でいえば試行ごとに運動を直す短期の反省で、小脳の働きにあたります。先ほどのデモで回を重ねるごとに上達したのは、この記憶です。'},
        {title: 'お手本の楽譜', sec: 14, focus: 2, action: '右矢印: 「演奏技術」を照らす',
         say: 'お手本の楽譜は、先ほどのホログラフィックメモリです。行列Wに、時刻の符号と音の特徴の積を重ね書きします。一度聴いたものを覚える記憶で、海馬や聴覚野にあたります。'},
        {title: '演奏技術', sec: 14, focus: 3, action: '右矢印: 次のスライド',
         say: 'いちばん長く残るのが演奏技術、学習した重みです。ツインで繰り返し吹いて身につけた、ネットワークの結合の強さです。人でいえば技、手続き記憶で、大脳基底核や小脳、運動野が関わるとされます。'},
      ],
      render: () => `
        ${head('FEATURE 4', '様々なレイヤーの記憶を使い分ける')}
        <div class="mem-table">
          <div class="mem-row mem-h"><span class="mr-y">やまびこ1号の記憶</span><span class="mr-i">装置内での実装</span><span class="mr-h">人の記憶に当てはめると</span><span class="mr-b">主に関わるとされる脳の部位</span></div>
          <div class="mem-row"><span class="mr-y" data-focus="0">演奏中の内部状態</span><span class="mr-i" data-focus="0"><b>GRU の内部状態</b><small>音階演奏 NN が 64 個、タンギング NN が 32 個の数値で、20 ms ごとに書き換わる</small></span><span class="mr-h" data-focus="0">作業記憶<small>体の状態の見積もりと演奏の流れ</small></span><span class="mr-b" data-focus="0">前頭前野、頭頂葉、小脳</span></div>
          <div class="mem-row"><span class="mr-y" data-focus="1">前回の演奏の記録<small>練習による上達</small></span><span class="mr-i" data-focus="1"><b>演奏の記録表</b><small>音程のずれ・聞こえたかどうか・モーターへの指令を時刻ごとに書き留め、次の演奏で少し先の分を読む</small></span><span class="mr-h" data-focus="1">短期の反省<small>試行ごとの運動の修正</small></span><span class="mr-b" data-focus="1">小脳</span></div>
          <div class="mem-row"><span class="mr-y" data-focus="2">お手本の楽譜</span><span class="mr-i" data-focus="2"><b>ホログラフィックメモリ</b><small>行列 W に、時刻の符号と音の特徴の積を重ね書き</small></span><span class="mr-h" data-focus="2">一度聴いたものを覚える記憶</span><span class="mr-b" data-focus="2">海馬、聴覚野</span></div>
          <div class="mem-row"><span class="mr-y" data-focus="3">演奏技術</span><span class="mr-i" data-focus="3"><b>学習した重み</b><small>ツインで繰り返し吹いて身につけた、ネットワークの結合の強さ</small></span><span class="mr-h" data-focus="3">手続き記憶<small>技</small></span><span class="mr-b" data-focus="3">大脳基底核、小脳、運動野</span></div>
        </div>`,
    },
    {
      id: 'compare', title: '古典方式との比較', seconds: 65,
      notes: ['(右矢印で1行ずつ照らす。点数ではなく、吹き方の違いを話す。正確さの数値は聞かれたら:シミュレーションで±25セント以内が、短い曲でNN 64%・古典 55%、40秒以上でNN 70%・古典 71%)'],
      steps: [
        {title: '比べるもの', sec: 8, action: '右矢印: 1行目を照らす',
         say: '音声分析で楽譜を書き起こし、PID制御で吹く古典的な方式と比べました。音程の正確さはシミュレーションでほぼ同じくらいです。違いが出るのは、演奏の仕方です。'},
        {title: 'お手本の扱い', sec: 9, focus: 0, action: '右矢印: 「動き出し」を照らす',
         say: '古典方式は、お手本を音声分析で音符の列に書き起こします。やまびこ1号は楽譜にせず、音の特徴のまま行列Wに覚えます。どこを音の区切りとして聴くかも、NNに任せています。'},
        {title: '動き出し', sec: 9, focus: 1, action: '右矢印: 「音程の取り方」を照らす',
         say: '動き出しは、古典方式ではツインの速さから移動時間を計算して、その分だけ機械的に先回りします。NNは記憶を先読みして、動き出しにくさや跳躍の遅れに合わせた準備を、学習で身につけています。'},
        {title: '音程の取り方', sec: 9, focus: 2, action: '右矢印: 「タンギング」を照らす',
         say: '古典方式は、音と音の間で一気に動いて止まり、着いたら保持して出力をゼロにします。NNは出力を細かく出し続けて、自分の音を聴きながら寄せていきます。音のつなぎ方が違って聞こえるところです。'},
        {title: 'タンギング', sec: 9, focus: 3, action: '右矢印: 「練習」を照らす',
         say: 'タンギングは、古典方式では「音の少し前に開けて、休符で閉める」という規則です。やまびこ1号では、タンギングのNNが息の区切りを決めます。'},
        {title: '練習', sec: 9, focus: 4, action: '右矢印: 「吹き終わり」を照らす',
         say: '練習は、どちらも前回のずれを覚えています。古典方式は、ずれを決まった割合で次の目標に足すだけです。NNは記録を読んで、どう直すかもNNが決めます。'},
        {title: '吹き終わり', sec: 9, focus: 5, action: '右矢印: 次のスライド',
         say: '吹き終わりも、古典方式は楽譜の終わりで止まりますが、NNは終わり判定のNNが、曲が終わったことを判断します。'},
      ],
      render: () => `
        ${head('COMPARISON', '古典方式と、吹き方がどう違うか')}
        <div class="cmp-table">
          <div class="cmp-row cmp-h"><span></span><span class="cmp-c">古典方式<small>楽譜化 + PID 制御</small></span><span class="cmp-n">やまびこ1号<small>1つの NN(E2E)</small></span></div>
          <div class="cmp-row"><span class="cmp-k" data-focus="0">お手本の扱い</span><span class="cmp-c" data-focus="0">音声分析で<b>楽譜</b>(音符の列)に書き起こす</span><span class="cmp-n" data-focus="0">楽譜にせず、音の特徴のまま<b>行列 W</b> に覚える</span></div>
          <div class="cmp-row"><span class="cmp-k" data-focus="1">動き出し</span><span class="cmp-c" data-focus="1">移動にかかる時間を<b>計算して</b>先回り</span><span class="cmp-n" data-focus="1">記憶を先読みし、身体の癖に合わせた<b>準備を学習</b></span></div>
          <div class="cmp-row"><span class="cmp-k" data-focus="2">音程の取り方</span><span class="cmp-c" data-focus="2">音の間で<b>一気に動いて止まる</b>(PID と保持)</span><span class="cmp-n" data-focus="2">PWM を<b>細かく出し続け</b>、音を聴きながら寄せる</span></div>
          <div class="cmp-row"><span class="cmp-k" data-focus="3">タンギング</span><span class="cmp-c" data-focus="3">音の頭の<b>少し前に開け</b>、休符で閉める規則</span><span class="cmp-n" data-focus="3">タンギングNNが<b>息の区切り</b>を決める</span></div>
          <div class="cmp-row"><span class="cmp-k" data-focus="4">練習</span><span class="cmp-c" data-focus="4">ずれを記録し、<b>決まった割合</b>で目標に足す</span><span class="cmp-n" data-focus="4">前回の記録を NN が読み、<b>直し方も</b> NN が決める</span></div>
          <div class="cmp-row"><span class="cmp-k" data-focus="5">吹き終わり</span><span class="cmp-c" data-focus="5">楽譜の終わりで止める</span><span class="cmp-n" data-focus="5">終わり判定 NN が<b>曲の終わりを判断</b></span></div>
        </div>`,
    },
    {
      id: 'end', title: 'まとめ', seconds: 30,
      notes: [
        '同じメロディーは音声合成でも鳴らせますし、笛を動かすことも古典制御で実現できます。',
        'それでも実物の笛を使い、その吹き方をAIに学ばせる。身体の癖が学習を通して演奏の特徴になり、経験とともに変わっていく。',
        'やまびこ1号は、人と、異なる身体を持つAIとの関係を、笛の演奏を通して探る作品です。では、AIが身体を得ると何が変わるのか、もう少しお話しします。',
      ],
      render: () => `
        <div class="s-end">
          <h2>AIが身体を得たとき、<br>何が変わるのか</h2>
          <p>身体の癖が、学習を通して演奏の特徴になり、経験とともに変わっていく。</p>
          <p class="sig">やまびこ1号</p>
        </div>`,
    },
    {
      id: 'views', title: 'フィジカルAIの2つの視点', seconds: 45,
      notes: [
        'フィジカルAIを実現するにあたっては、2つの視点があると考えています。',
        '1つは、フィジカルをAIで制御するという視点です。身体は道具で、それをうまく、速く、正確に動かすことが目的です。ロボットの制御や自動運転は、主にこちらの文脈です。',
        'もう1つは、AIがフィジカルを持つという視点です。フィジカルは、ゲートウェイです。AIの表現力や影響力を高めるツールです。',
        'やまびこ1号は、この両方の視点を持っています。',
      ],
      render: () => `
        ${head('PHYSICAL AI', 'フィジカルAIの、2つの視点')}
        <div class="views">
          <div class="view">
            <span class="v-n">視点 1</span>
            <b>フィジカルを<br>AI で制御する</b>
            <div class="v-flow"><i class="ai">AI</i><em>→</em><i class="bd">身体</i></div>
            <p>身体は道具。うまく・速く・正確に動かすことが目的</p>
            <small>ロボットの制御、自動運転、工場の自動化 …</small>
          </div>
          <div class="view v2">
            <span class="v-n">視点 2</span>
            <b>AI が<br>フィジカルを持つ</b>
            <div class="v-flow"><i class="bd">身体</i><em>→</em><i class="ai">AI</i></div>
            <p>ゲートウェイとしてのフィジカル</p>
            <small class="v-sub">AI の表現力・影響力を高めるツール</small>
          </div>
        </div>
        <p class="views-foot">やまびこ1号は、この<b>両方の視点</b>を持っている</p>`,
    },
    {
      id: 'need-body', title: 'AIに、身体は要るのか', seconds: 50,
      notes: [
        'AIに、身体は要るのでしょうか。',
        '神経は、単純な入力に単純に応えるところから、身体と共進化してきました。ニューラルネットワークは、その成果を受け継いでいます。ですからAIの知能にとって、身体の役目はもう終わっている。私はそう考えています。',
        '行動すると何が起きるかは、動画からも、テキストからも、シミュレーションからも学べます。身体から得られるのは、現実への適応です。',
        'では、身体は何の役に立つのか。AIが向き合う人間は、身体を持って、現実の世界にいます。その人間に適応するために、身体はAIにとって有用です。',
        '身体がないと何が欠けるのか。それは、人と人の間でも分かります。',
      ],
      render: () => `
        ${head('PHYSICAL AI', 'AIに、身体は要るのか')}
        <p class="need-body">身体を持つ人間に適応するために、<br>身体はAIにとって有用である</p>`,
    },
    {
      id: 'kehai-call', title: '話し始めがぶつかる', seconds: 65,
      notes: [
        'ここからは、機能ではなく、人にとって何が変わるのかの話です。テレビ会議で、相手と話し始めがぶつかって、「あ、どうぞ」「いえ、どうぞ」となったこと、ありますよね。',
        'データを取ると、こんな違いがあります。同じ二人の会話で、話し手が替わるまでの間は、対面では0.14秒。Zoomでは0.49秒と、3倍以上かかりました。数十ミリ秒の遅れでも、会話のリズムは崩れるといわれています。',
        '人は、話し始める前に体で予告しています。答える前に息を吸う。長く話すつもりのときほど吸います。話し始める人は目をそらし、話し終えるときに相手を見ます。言葉より先に手が動き始めます。',
        'カメラ越しでは、視線は合わず、体の向きも手の動き出しも見えず、息の音は雑音として消されます。気配が届かないから、話し始めがぶつかります。',
        '画面の両側にいるのは、どちらも人間です。知能は足りています。足りないのは、身体から伝わる、次の動きの気配です。',
      ],
      render: () => `
        ${head('PRESENCE', 'テレビ会議で、話し始めがぶつかる')}
        <p class="kh-ask">「あ、どうぞ」「いえ、どうぞ」― こんな経験、ありますよね</p>
        <div class="kh-call">
          <div class="kh-card kh-lag">
            <b><span>データで見ると</span>、話し手が替わるまでの時間</b>
            <div class="kh-bars">
              <div><span>対面</span><i style="width:${135 / 487 * 100}%"></i><em>0.14 秒</em></div>
              <div><span>Zoom</span><i class="z" style="width:100%"></i><em>0.49 秒</em></div>
            </div>
            <p>同じ二人の会話で比べると、Zoom では<b>3 倍以上</b>。数十 ms の遅れでも、会話のリズムが崩れる</p>
          </div>
          <div class="kh-card kh-cues">
            <b>人は、話す前に<span>体で予告</span>している</b>
            <ul>
              <li><i>息</i><span>答える前に<b>息を吸う</b>。長く話すときほど吸う</span></li>
              <li><i>目</i><span>話し始める人は<b>目をそらし</b>、終わるときに相手を見る</span></li>
              <li><i>手</i><span>言葉より先に、<b>手が動き始める</b></span></li>
              <li><i>体</i><span>相手に<b>向き直る</b>、身を乗り出す</span></li>
            </ul>
          </div>
        </div>
        <p class="kh-foot">カメラ越しでは、この<b>気配</b>が届かない ― だから、ぶつかる</p>
        <p class="kh-src">Boland ら 2021 (J. Exp. Psychol.) / Seuren ら 2021 / Torreira, Bögels, Levinson 2015 / Kendon 1967 / Streeck, Hartge 1992</p>`,
    },
    {
      id: 'kehai-yamabiko', title: 'やまびこ1号の気配', seconds: 80,
      notes: [
        'AIがロボットの身体を持つことは、この気配を手に入れることでもあります。やまびこ1号が音を出すまでを見てください。',
        '電源が入ると、笛をスイープして音程を確かめます。',
        '聞き取りモードに入ると、ファンが止まり、しんと静かになって、こちらの口笛を待ちます。',
        '吹く前には、ピストンが最初の音の位置へ動き、ファンが回り始めます。音はまだ出ていませんが、これから吹くことが伝わります。',
        'そして弁が開き、最初の音が出ます。音が鳴る前から、体の準備が見えて、聞こえています。',
        '制作中のことです。ファンが回り、弁が閉じ、ピストンが演奏の開始位置へ動く。まだ音は出ていません。そのとき私は、オーケストラの演奏が始まる前と同じ種類の緊張感を覚えました。',
        '演出のために作った動きではありません。音を出すために必要な準備です。',
      ],
      render: () => `
        ${head('PRESENCE', 'やまびこ1号が、音を出すまで')}
        <div class="kh-line">
          <div class="kh-step"><span class="kh-n">1</span><b>目覚め</b><p>電源が入ると、笛を<b>スイープ</b>して音程を確かめる</p></div>
          <em>→</em>
          <div class="kh-step"><span class="kh-n">2</span><b>耳を澄ます</b><p>ファンが止まり、<b>しんと静かに</b>なって口笛を待つ</p></div>
          <em>→</em>
          <div class="kh-step"><span class="kh-n">3</span><b>構え</b><p>ピストンが最初の音の位置へ。<b>ファンが回り始める</b></p></div>
          <em>→</em>
          <div class="kh-step kh-last"><span class="kh-n">4</span><b>第一音</b><p><b>弁が開き</b>、最初の音が鳴る</p></div>
        </div>
        <div class="kh-axis"><span>音が出るまでに、体の準備が見えて、聞こえる</span></div>
        <p class="kh-orch">音が出る前から、<b>これから吹く</b>ことが伝わる</p>`,
    },
    {
      id: 'kehai-art', title: 'AIが身体で得た、動作前の気配', seconds: 70,
      notes: [
        '音声を合成してスピーカーから鳴らすのと、何が違うのでしょうか。',
        'スピーカーの音は、無音から突然現れます。始まる前がありません。',
        '身体を持つと、音を出すまでに物理的な準備の時間がかかり、その準備が外から見えます。身体の制約が、次に何をするかを周りに伝える気配になります。ロボットの予備動作があると、人が合わせやすくなるという研究もあります。',
        'この気配こそが、AIが身体によって得たものだと考えています。やまびこ1号は、装置だけではなく、空間を満たす気配を感じていただける、インタラクティブなインスタレーションです。',
        '身体があるから、動く前に準備が要ります。その準備が見えるから、人は次を待つ。気配は、そこに生まれるのだと思います。',
        'かつて、神経と身体は共に進化しました。次は、人とAIが、互いの気配に合わせて変わっていくのかもしれません。来場者の視線や表情が、この気配に合わせて変わるのかを、カメラで確かめていきます。',
      ],
      render: () => `
        ${head('PRESENCE', 'AI が身体で得たもの ― 動作前の気配')}
        <div class="kh-vs">
          <div class="kh-card kh-spk">
            <span class="kh-tag">音声合成 + スピーカー</span>
            ${kehaiSvg(false)}
            <p>音は、無音から<b>突然</b>現れる</p>
            <small>始まる前が、ない</small>
          </div>
          <div class="kh-card kh-body">
            <span class="kh-tag">やまびこ1号</span>
            ${kehaiSvg(true)}
            <p>音を出すまでの<b>体の準備</b>が、外から見える</p>
            <small>身体の制約が、<b>次の行動を予告する気配</b>になる</small>
          </div>
        </div>
        <div class="kh-art">
          <b>空間を満たす気配を感じられる、インタラクティブなインスタレーション</b>
          <span>装置と人が向き合い、ファンや弁の小さな音が聞こえる静けさの中で、息をのみ、目を向ける。その場が作品。人がこの気配に応えるかは、来場者の反応をカメラで確かめていく</span>
        </div>`,
    },
    {
      id: 'simple', title: 'シンプルな演奏ロボット', seconds: 40,
      notes: [
        'ここからは、もう一つの面、身体の制約と学びの話です。このロボットは、とてもシンプルな演奏ロボットです。動かすのはピストンと息と舌の3つだけで、古典的なアルゴリズムでも制御できます。',
        '実際、楽譜に書き起こしてPIDで吹く古典方式でも、音程の正確さはシミュレーションでほぼ同じでした。',
        'それでも、あえて1つのNNで、聴いて、覚えて、吹くように作りました。なぜそうしたのかを、最後にお話しします。',
      ],
      render: () => `
        ${head('DISCUSSION', 'シンプルな演奏ロボット')}
        <div class="simple">
          <div class="simple-l">
            <p class="big-q">実は、<strong>古典的なアルゴリズム</strong>でも<br>制御できる</p>
            <ul class="points">
              <li>動かすのは <b>ピストン・息・舌</b> の3つだけ</li>
              <li>お手本を楽譜に書き起こし、PID で音程に寄せれば吹ける</li>
              <li>音程の正確さも、シミュレーションでは <b>ほぼ同じ</b></li>
            </ul>
          </div>
          <div class="simple-r"><span>それでも</span><b>あえて 1つの NN で<br>聴いて・覚えて・吹く</b><small>なぜ?</small></div>
        </div>`,
    },
    {
      id: 'individuality', title: '身体の制約が個性になる', seconds: 60,
      notes: ['(右矢印で上段、下段の左、右と照らす)'],
      steps: [
        {title: '全体', sec: 6, action: '右矢印: 上段を照らす',
         say: 'では、身体の制約は、AIの学びに何をもたらすのか。'},
        {title: '身体性と個性', sec: 20, focus: 0, action: '右矢印: E2E を照らす',
         say: 'AIの進化には身体性が必要だ、という説は、最近はあまり言われなくなりました。それでも、身体の制約、たとえば動き出しの遅れや、息の癖、1台ごとの違いは、個性のような形でAIの学習に影響を与えることが考えられます。'},
        {title: 'E2E の制御体系', sec: 17, focus: 1, action: '右矢印: 多段階の記憶を照らす',
         say: 'AIが個性を獲得しやすい環境として、E2Eの制御体系を実装しました。聴くところから吹くところまで、間に人の決めた規則を挟まず、1つのNNで動かします。身体の癖が、そのまま吹き方に染み込みます。'},
        {title: '多段階の記憶', sec: 17, focus: 2, action: '右矢印: 次のスライド',
         say: '多段階の記憶の構造をNNの中に実装したのも、そのためです。演奏中の状態、前回の反省、お手本、技。経験が、どの層の記憶にも残ります。'},
      ],
      render: () => `
        ${head('EMBODIMENT', '身体の制約が、個性になる')}
        <div class="indiv">
          <div class="indiv-top">
            <div class="indiv-old" data-focus="0">「AIの進化には身体性が必要」<small>という説は、最近はあまり言われなくなった</small></div>
            <div class="indiv-new" data-focus="0">
              <span>それでも、身体の制約は<b>個性のような形で</b>学習に影響しうる</span>
              <div class="chain"><i>身体の制約<small>動き出しの遅れ・息の癖・個体差</small></i><em>→</em><i>学習</i><em>→</em><i class="amb">演奏の個性</i></div>
            </div>
          </div>
          <p class="indiv-mid">AI が個性を獲得しやすい環境として</p>
          <div class="indiv-bottom">
            <div class="indiv-card" data-focus="1"><b>E2E の制御体系</b><span>聴くから吹くまで、規則を挟まず <b>1つの NN</b> で。身体の癖が、そのまま吹き方に染み込む</span></div>
            <div class="indiv-card" data-focus="2"><b>多段階の記憶を NN の中に</b><span>演奏中の状態・前回の反省・お手本・技。経験が <b>どの層の記憶にも</b> 残る</span></div>
          </div>
        </div>`,
    },
    {
      id: 'themes', title: 'やまびこ1号で確かめたいこと', seconds: 70,
      notes: ['(右矢印でテーマを1つずつ照らす)'],
      steps: [
        {title: '研究テーマ', sec: 8, action: '右矢印: ①を照らす',
         say: 'シンプルなやまびこ1号だからこそ、確かめられることがあります。'},
        {title: '① E2E 学習', sec: 14, focus: 0, action: '右矢印: ②を照らす',
         say: '1つ目は、E2E学習が成立するか。全体を一緒に学習することは、シミュレーターの中ではできました。残る問いは、演奏の出来だけから学習できるかです。'},
        {title: '② 機能はどこに宿るか', sec: 14, focus: 1, action: '右矢印: ③を照らす',
         say: '2つ目は、そのとき、耳、記憶、演奏といったリジッドな目的別のネットワークに、それぞれの機能が宿るのか。'},
        {title: '③ リセットと復活', sec: 14, focus: 2, action: '右矢印: ④を照らす',
         say: '3つ目は、ネットワークの一部だけをリセットして学習し直したとき、その機能は復活するのか。'},
        {title: '④ 均質なネットワークの成長', sec: 14, focus: 3, action: '右矢印: まとめ',
         say: '4つ目は、一部の機能を均質で可塑的なネットワークに置き換えたとき、ネットワークを成長させることができるのか。'},
        {title: 'まとめ', sec: 6, action: '右矢印: 次のスライド',
         say: '興味深いテーマは多く、いま、これらの研究を進めています。では、そもそもなぜ、こうしたことを確かめたいのか。'},
      ],
      render: () => `
        ${head('RESEARCH', 'やまびこ1号で確かめたいこと')}
        <div class="themes">
          <div class="theme" data-focus="0"><span class="n">1</span><b>E2E 学習は成立するか</b><p>全体を一緒に学習することは、シミュレーターの中でできた。<b>演奏の出来だけ</b>から学習できるか</p></div>
          <div class="theme" data-focus="1"><span class="n">2</span><b>機能は、目的別のネットワークに宿るか</b><p>耳・記憶・演奏のような<b>リジッドな目的別ネットワーク</b>に、それぞれの機能が宿るのか</p></div>
          <div class="theme" data-focus="2"><span class="n">3</span><b>一部をリセットしたら、機能は戻るか</b><p>ネットワークの<b>一部だけを初期化</b>して学び直したとき、その機能は復活するのか</p></div>
          <div class="theme" data-focus="3"><span class="n">4</span><b>均質なネットワークは育つか</b><p>一部の機能を<b>均質で可塑的なネットワーク</b>に置き換えたとき、ネットワークを成長させられるか</p></div>
        </div>
        <p class="themes-foot">興味深いテーマは多く、これらの研究を進めています</p>`,
    },
    {
      id: 'origin', title: 'どうしてNNが生まれたのか', seconds: 90,
      notes: ['(右矢印で、同時成長 → 脳を手本に → 結論 の順に照らす)'],
      steps: [
        {title: '問い', sec: 8, action: '右矢印: 器官・機能同時成長説を照らす',
         say: 'なぜフィジカルAIを使うのか。それを考えるために、そもそも脳の神経ネットワークがどうして生まれたのかを考えてみます。'},
        {title: '器官・機能同時成長説', sec: 22, focus: 0, action: '右矢印: 脳を手本に を照らす',
         say: '器官・機能同時成長説という、私たちの作業仮説です。生き物には、いきなり耳や目のような複雑な器官と、複雑な脳神経の構造が生まれたわけではありません。器官の進化と、脳神経とそのネットワークの機能が、互いに影響しながら少しずつ発達してきたという考え方です。目が、光を感じる細胞の小さな集まりから少しずつ複雑になったという研究とも合っています。'},
        {title: '脳を手本に近道', sec: 33, focus: 1, action: '右矢印: 結論を照らす',
         say: 'いまのAIのNNは、脳を手本にして生まれました。ただ、脳のコピーではなく、どんな形のネットワークにするかは、人が恣意的に設計しています。そして、身体を持つ人間が書いた文章や撮った画像で学んでいます。身体と一緒に育つという過程は、脳を手本にし、人間が身体で得た経験をデータとして借りることで、パスできた可能性があります。いまのニューラルネットワークは、すでに複雑な入出力を扱えます。生き物のような可塑性や柔軟さはまだ足りず、脳神経の仕組みは近道になるかもしれません。それでも、そのために身体が要るわけではありません。'},
        {title: '身体は何のために必要だったか', sec: 20, focus: 2, action: '右矢印: 次のスライド',
         say: 'そう考えると、フィジカルAIは、AIが超知能に至るための必要条件というより、NNが発生するために必要だった過程なのではないか。そして、可塑的なネットワークが、身体とともに様々な機能を獲得していく仕組みには、それ自体に価値があると考えています。NNが今さら身体を持つことに、本質的な意味はありません。それでも、生体の未解明な仕組みに学び、その仕組みが生まれた過程を解き明かしたいと考えています。'},
      ],
      render: () => `
        ${head('WHY PHYSICAL AI', 'どうして NN が生まれたのか')}
        <div class="origin">
          <div class="og-card og-grow" data-focus="0">
            <b>器官・機能同時成長説<small>(仮説)</small></b>
            <div class="og-stages">
              <div><i class="org" style="height:40px"></i><i class="nrv" style="height:30px"></i><span>単純な感覚器<br>わずかな神経</span></div>
              <em>→</em>
              <div><i class="org" style="height:100px"></i><i class="nrv" style="height:90px"></i><span>器官が育つ<br>神経網も育つ</span></div>
              <em>→</em>
              <div><i class="org" style="height:170px"></i><i class="nrv" style="height:170px"></i><span>耳・目<br>脳</span></div>
            </div>
            <div class="og-key"><i class="org"></i>器官 <i class="nrv"></i>脳神経のネットワーク</div>
            <p>いきなり複雑な器官と脳が生まれたのではなく、<b>器官の進化と互いに影響しながら</b>、神経とそのネットワークの機能が<b>少しずつ</b>発達した</p>
          </div>
          <div class="og-right">
            <div class="og-card og-copy" data-focus="1">
              <b>AI の NN は、脳を手本に</b>
              <div class="og-paths">
                <div><span>生き物</span><i>身体と神経が一緒に育つ</i><em>→</em><i class="brain">脳</i></div>
                <div><span>AI</span><i class="skip">脳を手本に + 人間のデータ</i><em>→</em><i class="brain">NN</i></div>
              </div>
              <p>身体とともに育つ過程を、<b>脳の手本と、人間が身体で得た経験(データ)</b>で近道できた可能性。NN の形は人が設計</p>
            </div>
            <div class="og-card og-claim" data-focus="2">
              <p>フィジカル AI は、AI が<s>超知能に至る必要条件</s>というより、<b>NN が生まれるために必要だった過程</b>ではないか</p>
              <p class="og-value">可塑的なネットワークが、身体とともに様々な機能を獲得する仕組みには、<b>それ自体に価値がある</b></p>
              <p class="og-core">NN が今さら身体を持つことに、<b>本質的な意味はない</b>。それでも、生体の未解明な仕組みに学び、その仕組みが生まれた過程を解き明かしたい</p>
            </div>
          </div>
        </div>`,
    },
    {
      id: 'next', title: '現在地と、これから', seconds: 50,
      notes: [
        '現在、E2Eの制御系は実装できました。聴くところから吹くところまで、1つの計算グラフで動いています。',
        '学習も、シミュレーターの中では、記憶と演奏を乱数から一緒に育てて、部品ごとに学習したときと同じ高さまで届きました。',
        'ただし、これは途中の楽譜への採点をつけた場合です。本来は、演奏の出来だけから全体を学習させたい。採点を外すと、まだ5〜6割で止まります。これから、この採点を少しずつ外す学習を進めます。ありがとうございました。',
        '(聞かれたら:耳は先に学習したものを固定している。音程が25セント以内に入った割合で、採点つきは合成0.81・口笛0.85、採点なしは0.54・0.59。どれもシミュレーターの中で、実機ではこれから)',
      ],
      render: () => `
        ${head('NEXT', '現在地と、これから')}
        <div class="track">
          <div class="stage-c done"><span class="tag">できた</span><b>E2E の制御系</b><p>聴くから吹くまで、<br>1つの計算グラフで動く</p></div>
          <em>→</em>
          <div class="stage-c done"><span class="tag">できた(シミュレーター)</span><b>全体を一緒に学習</b><p>途中の採点つきなら、<br>部品ごとの学習と同じ高さ</p></div>
          <em>→</em>
          <div class="stage-c now"><span class="tag">いま</span><b>演奏の出来だけで</b><p>全体を学習。<br>途中の採点なしでは、まだ 5〜6 割</p></div>
        </div>
        <div class="next-why">
          <b>途中の採点を外すのが、むずかしい</b>
          <ul class="points">
            <li>途中の目標(楽譜・音程)への採点をつけると、記憶と演奏を乱数から一緒に育てても、音程が合う割合は <b>8 割</b>(部品ごとの学習と同じ)</li>
            <li>採点を外して「演奏の出来」だけにすると <b>5〜6 割</b>で止まる。採点を少しずつ弱める学習と、実機での確認が次</li>
          </ul>
        </div>`,
    },
  ];

  window.DECK = {
    SLIDES, esc, storageKey: 'yamabiko-deck-final-state-v1', channel: 'yamabiko-deck-final',
    totalSeconds: SLIDES.reduce((sum, slide) => sum + slide.seconds, 0),
  };
  window.DECK.defaultTotal = window.DECK.totalSeconds;
})();
