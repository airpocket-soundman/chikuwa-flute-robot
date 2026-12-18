/* The live demo: the USB camera, the two buttons (お手本記憶 / 演奏) and the pitch graphs, against the rig's whistle
   page (scripts/yamabiko_web.py on the UNO Q) through scripts/serve_presentation.py's /api/ relay.

   お手本記憶 -> POST /api/whistle/memorize: the rig listens and stops by itself on silence, nothing played (phase
   "ready": the play button lights).  演奏 -> POST /api/whistle/replay: it plays the song it holds with the record of
   its last play, so it gets better with every press.  The status is polled (the rig also goes safe when no page
   has asked for it for 3 s); the plays' graphs are fetched when plays_id changes.

   Loaded by both windows: the main window shows the slide; the presenter window uses window.Rig (the same calls)
   for its own panel. */
(function () {
  const $ = id => document.getElementById(id);
  const PHASE = {idle: '待機中', prepare: '準備中', tune: 'キャリブレーション中', record: '聞いています', analyse: '聞き取り中',
                 play: '演奏中', ready: '演奏できます', done: '演奏しました', error: 'エラー', saved: '保存しました'};
  const COLORS = ['#2b7fd0', '#8a5cd6', '#d24a35', '#e39a17', '#14a596', '#4a5a6a', '#e0559e', '#4fa82e'];

  const listeners = [];
  const Rig = {
    status: null, plays: null, error: '', polledAt: 0,
    on(fn) { listeners.push(fn); },
    async call(path, body) {
      const r = await fetch('/api/whistle/' + path, {method: 'POST', headers: {'Content-Type': 'application/json'},
                                                    body: JSON.stringify(body || {})});
      const j = await r.json().catch(() => ({}));
      if (!r.ok || j.error) throw new Error(j.error || `HTTP ${r.status}`);
      poll(true);
      return j;
    },
    deck: null,               // the window's DeckSync (set by main.js / presenter.js)
    /* The play lights only for a song step8 listened to after an お手本記憶 pressed in this talk: not a song the
       rig still holds from a rehearsal, nor the last recording loaded after a restart. */
    canPlay(s = Rig.status) {
      const d = Rig.deck && Rig.deck.state;
      return Boolean(s && !s.busy && s.tuning && s.step8_song && s.step8_song === s.step
                     && d && d.armed && s.song_stamp && s.song_stamp !== d.armedAfter);
    },
    memorize() {
      const s = Rig.status;
      if (s && s.phase === 'record') return Rig.call('finish');      // a press while it listens ends it by hand
      if (Rig.deck) Rig.deck.set({armed: true, armedAfter: (s && s.song_stamp) || null});
      return Rig.call('memorize');
    },
  };
  window.Rig = Rig;

  let timer = null, fastPoll = false, playsKey = '';
  async function poll(once) {
    clearTimeout(timer);
    try {
      const r = await fetch('/api/whistle/status');
      const s = await r.json();
      if (!r.ok || s.error) throw new Error(s.error || `HTTP ${r.status}`);
      Rig.status = s; Rig.error = ''; Rig.polledAt = Date.now();
      const key = `${s.plays_id || ''}`;
      if (key !== playsKey) {
        playsKey = key;
        try { Rig.plays = await (await fetch('/api/whistle/plays')).json(); } catch (_) { /* next time */ }
      }
    } catch (e) {
      Rig.error = String(e.message || e);
    }
    listeners.forEach(fn => fn(Rig));
    if (!once) timer = setTimeout(poll, fastPoll || (Rig.status && Rig.status.busy) ? 300 : 1000);
    else timer = setTimeout(poll, 300);
  }
  Rig.fast = on => { fastPoll = on; };
  Rig.start = () => poll();

  /* ---- graphs (SVG, drawn from the plays) ---- */
  /* The pitch graph lays the plays over each other (1st, 2nd, 3rd ... in their own colours); the check boxes above
     it choose which are drawn.  A play's box starts ticked; what was unticked is kept until a new song. */
  const hidden = new Set();
  let hiddenSong = null;

  function pitchGraph(svg, plays) {
    if (!svg) return;
    const W = 640, H = 300;
    const pl = ((plays && plays.plays) || []).filter(p => !hidden.has(p.n));
    const target = plays && plays.target, voice = plays && plays.voice;
    if (!target || !target.length) {
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" class="g-empty">演奏すると、ここに音程が出ます</text>`;
      return;
    }
    const tv = target.map((v, i) => (voice && !voice[i] ? null : v));
    const all = tv.filter(v => v != null);
    pl.forEach(p => p.heard.forEach((v, i) => { if (v != null && (!voice || voice[i])) all.push(v); }));
    let lo = Math.min(...all), hi = Math.max(...all);
    if (hi - lo < 300) { const m = (hi + lo) / 2; lo = m - 150; hi = m + 150; }
    lo -= 40; hi += 40;
    const n = target.length;
    const X = i => (i / Math.max(1, n - 1)) * W, Y = v => H - (v - lo) / (hi - lo) * H;
    const line = vals => {     // a path broken where there is no value
      let d = '', pen = false;
      vals.forEach((v, i) => {
        if (v == null) { pen = false; return; }
        d += `${pen ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`;
        pen = true;
      });
      return d;
    };
    const out = [];
    for (let c = Math.ceil(lo / 100) * 100; c <= hi; c += 100) {
      out.push(`<line x1="0" x2="${W}" y1="${Y(c).toFixed(1)}" y2="${Y(c).toFixed(1)}" class="g-semi"/>`);
    }
    out.push(`<path d="${line(tv)}" class="g-target"/>`);
    pl.forEach((p, k) => {
      const last = k === pl.length - 1;
      const c = COLORS[(p.n - 1) % COLORS.length];
      const vals = p.heard.map((v, i) => (v == null || (voice && !voice[i]) ? null : v));
      out.push(`<path d="${line(vals)}" class="g-play" stroke="${c}" stroke-width="${last ? 3.2 : 2.2}" opacity="${last ? 1 : .8}"/>`);
    });
    svg.innerHTML = out.join('');
  }

  /* the check boxes: rebuilt only when the plays change (a box being clicked is not replaced under the pointer) */
  let picksKey = '';
  function playPicks(box, plays, song, redraw) {
    if (!box) return;
    if (song !== hiddenSong) { hidden.clear(); hiddenSong = song; picksKey = ''; }
    const pl = (plays && plays.plays) || [];
    const key = pl.map(p => p.n).join(',');
    if (key === picksKey && box.childElementCount === pl.length) return;
    picksKey = key;
    box.innerHTML = pl.map(p => {
      const c = COLORS[(p.n - 1) % COLORS.length];
      return `<label style="--c:${c}"><input type="checkbox" data-n="${p.n}" ${hidden.has(p.n) ? '' : 'checked'}>` +
             `<i></i>${p.n}回目</label>`;
    }).join('');
    box.querySelectorAll('input').forEach(input => {
      input.onchange = () => {
        const k = Number(input.dataset.n);
        if (input.checked) hidden.delete(k); else hidden.add(k);
        redraw();
      };
    });
  }

  function errGraph(svg, plays, tall) {
    if (!svg) return;
    const W = 640, H = tall ? 360 : 160;
    const pl = ((plays && plays.plays) || []).filter(p => p.error != null);
    if (!pl.length) {
      svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" class="g-empty">練習するたびに、ここに棒が増えます</text>`;
      return;
    }
    const max = Math.max(60, ...pl.map(p => p.error)) * 1.15;
    const top = tall ? 50 : 28, bottom = H - (tall ? 46 : 30);
    const bw = Math.min(90, (W - 40) / pl.length - 16);
    const out = [`<line x1="0" x2="${W}" y1="${bottom}" y2="${bottom}" class="g-axis"/>`];
    pl.forEach((p, i) => {
      const x = 20 + i * (bw + 16), h = (bottom - top) * p.error / max;
      const c = COLORS[(p.n - 1) % COLORS.length];
      out.push(`<rect x="${x}" y="${bottom - h}" width="${bw}" height="${h}" rx="6" fill="${c}"/>`);
      out.push(`<text x="${x + bw / 2}" y="${bottom - h - 8}" class="g-val">${Math.round(p.error)}</text>`);
      out.push(`<text x="${x + bw / 2}" y="${bottom + (tall ? 34 : 24)}" class="g-n">${p.n}回目</text>`);
    });
    svg.innerHTML = out.join('');
  }
  Rig.pitchGraph = pitchGraph;
  Rig.errGraph = errGraph;

  /* ---- the slide (main window only) ---- */
  let host = null, camStream = null, camId = null, demoMode = 'live', stepsKey = '';

  async function startCamera(deviceId) {
    const v = host && host.querySelector('#liveCam');
    if (!v) return;
    const msg = host.querySelector('#camMsg');
    if (camStream && camId === (deviceId || '')) { v.srcObject = camStream; return; }
    if (camStream) camStream.getTracks().forEach(t => t.stop());
    camStream = null;
    try {
      camStream = await navigator.mediaDevices.getUserMedia({
        video: deviceId ? {deviceId: {exact: deviceId}, width: {ideal: 1920}, height: {ideal: 1080}}
                        : {width: {ideal: 1920}, height: {ideal: 1080}},
        audio: false});
      camId = deviceId || '';
      if (host && host.querySelector('#liveCam') === v) v.srcObject = camStream;
      if (msg) msg.textContent = '';
    } catch (e) {
      if (msg) msg.textContent = `カメラを開けません: ${e.message || e}`;
    }
  }

  // A slider or a list on the slide keeps the focus after a click: the clicker's keys must still move the
  // slides, not the model or the brightness.  Those keys leave the control and go on to the deck.
  const DECK_KEYS = ['ArrowRight', 'ArrowLeft', 'PageDown', 'PageUp', 'ArrowUp', 'ArrowDown', ' ', 'Enter'];
  function passKeys(el) {
    if (!el) return;
    el.onkeydown = e => {
      if (!DECK_KEYS.includes(e.key) || (el.tagName === 'SELECT' && e.altKey)) return;
      e.preventDefault();
      el.blur();
      if (!['ArrowUp', 'ArrowDown'].includes(e.key)) document.dispatchEvent(new KeyboardEvent('keydown', {key: e.key, bubbles: true}));
    };
  }

  function applyBright(x) {    // the camera picture's brightness: a CSS filter, so any camera takes it
    if (!host) return;
    const v = host.querySelector('#liveCam'), r = host.querySelector('#camBright'), t = host.querySelector('#camBrightVal');
    const b = Number(x) || 1;
    if (v) v.style.filter = b === 1 ? '' : `brightness(${b})`;
    if (r && document.activeElement !== r) r.value = b;
    if (t) t.textContent = `${Math.round(b * 100)}%`;
  }

  function applyMode() {
    if (!host) return;
    const cam = host.querySelector('#liveCam'), fb = host.querySelector('#liveFallback');
    if (!cam || !fb) return;
    const video = demoMode === 'video';
    cam.hidden = video; fb.hidden = !video;
    if (video) fb.play().catch(() => {}); else fb.pause();
  }

  function renderSlide(rig) {
    if (host) {
      const s = rig.status;
      const ph = $('livePhase');
      if (ph) {
        // before an お手本記憶 in this talk, a song the rig still holds (a rehearsal) is not shown: it waits
        const armed = Boolean(Rig.deck && Rig.deck.state.armed);
        const stale = !armed && s && ['ready', 'done'].includes(s.phase);
        const phase = rig.error ? 'offline' : stale ? 'idle' : (s && s.phase) || 'idle';
        ph.textContent = rig.error ? '実機に接続できません' : (PHASE[phase] || phase);
        $('livePhaseDot').className = `dot ${phase}`;
        const sel = $('liveStep');      // the version that plays: the step8 kind only (お手本記憶 needs one)
        const key = JSON.stringify(s && s.steps) + (s && s.step) + (s && s.busy);
        if (sel && (key !== stepsKey || !sel.options.length) && document.activeElement !== sel) {
          stepsKey = key;
          const heads = ((s && s.steps) || []).filter(p => p.memory);
          sel.replaceChildren(...heads.map(p => new Option(p.name, p.name)));
          sel.value = (s && s.step) || '';
          sel.disabled = !s || s.busy || rig.error;
        }
        const last = s && s.practice && s.practice.length ? s.practice[s.practice.length - 1] : null;
        $('liveMsg').textContent = rig.error ? rig.error
          : s && !s.tuning ? '先にキャリブレーションが必要です(発表者画面)'
          : stale ? '「お手本記憶」を押して、口笛を聞かせてください'
          : s && s.phase === 'done' ? `${s.practice.length} 回目を吹きました${last == null ? '' : `(音程のずれ 平均 ${Math.round(last)} セント)`}。「演奏」でもう一度練習します`
          : (s && s.message) || '';
        const mem = $('btnMemorize'), play = $('btnPlay');
        const recording = s && s.phase === 'record';
        mem.disabled = false;                     // always pressable: a refusal (not calibrated, busy) shows as the message
        mem.classList.toggle('active', Boolean(recording));
        mem.querySelector('span').textContent = recording ? '口笛をどうぞ(静かになると終わります。押しても終わります)' : '押してから口笛を吹く';
        const can = Rig.canPlay(s);
        play.disabled = !can;
        play.classList.toggle('ready', can);
        play.classList.toggle('active', Boolean(s && s.phase === 'play'));
        const n = (s && s.practice ? s.practice.length : 0);
        $('playSub').textContent = s && s.phase === 'play' ? `${n + 1} 回目を演奏中`
          : can ? (n ? `${n + 1} 回目(押すたびに練習)` : '押すと吹きます') : 'お手本を覚えると押せます';
        const plays = armed ? rig.plays : null;
        playPicks($('playPicks'), plays, s && s.song_stamp, () => pitchGraph($('pitchGraph'), plays));
        pitchGraph($('pitchGraph'), plays);
        errGraph($('errGraph'), armed ? rig.plays : null, false);
      }
    }
    errGraph(document.getElementById('errGraph2'), Rig.deck && Rig.deck.state.armed ? rig.plays : null, true);
  }

  window.LiveDemo = {
    mounted(slideHost, state) {
      const live = slideHost.querySelector('.s-live');
      host = live ? slideHost : null;
      Rig.fast(Boolean(live));
      if (live) {
        // while it listens, a press ends the listening by hand (a noisy room that never goes quiet)
        $('btnMemorize').onclick = () => Rig.memorize().catch(e => { $('liveMsg').textContent = e.message; });
        $('btnPlay').onclick = () => Rig.call('replay').catch(e => { $('liveMsg').textContent = e.message; });
        demoMode = state.demoMode;
        stepsKey = '';
        $('liveStep').onchange = e => Rig.call('step', {step: e.target.value})
          .catch(err => { $('liveMsg').textContent = err.message; })
          .finally(() => { stepsKey = ''; e.target.blur(); });
        passKeys($('liveStep'));
        passKeys($('camBright'));
        startCamera(state.camera);
        applyMode();
        applyBright(state.camBright);
        const r = $('camBright');
        if (r) {
          r.oninput = () => { applyBright(r.value); if (Rig.deck) Rig.deck.set({camBright: Number(r.value)}); };
          r.ondblclick = () => { applyBright(1); if (Rig.deck) Rig.deck.set({camBright: 1}); };
          r.onchange = () => r.blur();   // the arrow keys go back to the slides, not the slider
        }
      }
      renderSlide(Rig);
    },
    state(state) {
      if (!host) return;
      if (state.demoMode !== demoMode) { demoMode = state.demoMode; applyMode(); }
      applyBright(state.camBright);
      if ((state.camera || '') !== camId && camStream) startCamera(state.camera);
    },
  };
  Rig.on(renderSlide);
  // The presenter's buttons reach the rig themselves; the main window polls only when it shows the slides.
  if (document.getElementById('slideHost')) Rig.start();
})();
