/* Presenter window: current / next slide, speaker notes, timer and slide list. Drives the main window. */
(function () {
  const {SLIDES} = window.DECK;
  const $ = id => document.getElementById(id);
  const sync = window.DeckSync(render);
  let shown = -1;

  // Planned start time (seconds) of every slide, from the per-slide targets.
  const plannedStart = [];
  SLIDES.reduce((sum, slide, i) => { plannedStart[i] = sum; return sum + slide.seconds; }, 0);
  const plannedTotal = window.DECK.totalSeconds;

  function mountThumb(el, slide) {
    window.Deck.mount(el, slide, {preview: true});
  }

  function renderList(index) {
    const list = $('list');
    if (!list.children.length) {
      SLIDES.forEach((slide, i) => {
        const li = document.createElement('li');
        li.innerHTML = `<span>${i + 1}</span><span>${window.DECK.esc(slide.title)}</span><span>${window.Deck.format(slide.seconds)}</span>`;
        li.onclick = () => sync.goTo(i);
        list.append(li);
      });
    }
    [...list.children].forEach((li, i) => {
      li.classList.toggle('cur', i === index);
      li.classList.toggle('done', i < index);
    });
    list.children[index]?.scrollIntoView({block: 'nearest'});
  }

  function renderScript(slide, state) {
    const esc = window.DECK.esc;
    const lead = slide.notes
      .map(text => `<p class="${text.startsWith('(') ? 'direction' : 'lead'}">${esc(text)}</p>`).join('');
    if (!slide.steps) {
      $('notes').innerHTML = slide.notes
        .map(text => `<p class="${text.startsWith('(') ? 'direction' : ''}">${esc(text)}</p>`).join('');
      return;
    }
    $('notes').innerHTML = lead + '<div class="steps-list">' + slide.steps.map((step, i) =>
      `<div class="step" data-step="${i}"><div class="step-h"><span>${i + 1}. ${esc(step.title)}</span><em>${window.Deck.format(step.sec)}</em></div>` +
      `<div class="act">${esc(step.action)}</div><div class="say">${esc(step.say)}</div></div>`).join('') + '</div>';
    $('notes').querySelectorAll('.step').forEach(el => { el.onclick = () => sync.step(Number(el.dataset.step)); });
  }

  function markStep(slide, state) {
    const steps = slide.steps;
    $('stepControls').hidden = !steps;
    $('stepClock').hidden = !steps;
    if (!steps) return;
    const current = Math.max(0, Math.min(steps.length - 1, state.stepIndex));
    document.querySelectorAll('#notes .step').forEach(el => {
      const i = Number(el.dataset.step);
      el.classList.toggle('cur', i === current);
      el.classList.toggle('done', i < current);
    });
    document.querySelector('#notes .step.cur')?.scrollIntoView({block: 'nearest'});
    $('stepName').textContent = steps[current].title;
  }


  function render(state) {
    const index = Math.max(0, Math.min(SLIDES.length - 1, state.index));
    const slide = SLIDES[index];
    if (index !== shown) {
      shown = index;
      mountThumb($('current'), slide);
      const next = SLIDES[index + 1];
      if (next) mountThumb($('next-thumb'), next);
      else $('next-thumb').innerHTML = '<div class="demo-ph" style="color:#9bb0c0;font-size:20px">最後のスライドです</div>';
      $('curTitle').textContent = `${index + 1} / ${SLIDES.length}  ${slide.title}`;
      $('nextTitle').textContent = next ? `${index + 2}  ${next.title}` : '—';
      $('slideTime').textContent = `目安 ${window.Deck.format(slide.seconds)}(開始 ${window.Deck.format(plannedStart[index])})`;
      renderScript(slide, state);
      renderList(index);
    }
    markStep(slide, state);
    $('black').classList.toggle('on', state.blackout);
    document.querySelectorAll('#demoMode button').forEach(b => b.classList.toggle('on', b.dataset.mode === state.demoMode));
    if (document.activeElement !== $('camera')) $('camera').value = state.camera || '';
    if (document.activeElement !== $('pCamBright')) $('pCamBright').value = state.camBright || 1;
    if (document.activeElement !== $('pVol')) $('pVol').value = state.videoVolume ?? 2;
    $('pVolVal').textContent = `${Math.round((state.videoVolume ?? 2) * 100)}%`;
    $('pCamBrightVal').textContent = `${Math.round((state.camBright || 1) * 100)}%`;
    if (document.activeElement !== $('total')) $('total').value = state.totalSeconds;
    tick();
  }

  function tick() {
    const state = sync.state;
    const elapsed = sync.elapsed();
    const total = state.totalSeconds;
    const remaining = total - elapsed;
    $('clock').textContent = window.Deck.format(elapsed);
    $('remainLabel').textContent = remaining >= 0 ? '残り' : '超過';
    $('remain').textContent = window.Deck.format(Math.abs(remaining));
    $('remainBox').classList.toggle('over', remaining < 0);
    // Compare with where the plan says we should be when this slide starts (scaled to the chosen total time).
    const scale = total / plannedTotal;
    const target = plannedStart[Math.min(state.index, SLIDES.length - 1)] * scale;
    const diff = elapsed - target;
    const pace = $('pace');
    if (elapsed < 1 && !state.timer.running) { pace.textContent = ''; pace.className = 'pace'; }
    else if (Math.abs(diff) <= 10) { pace.textContent = 'ペース: 予定どおり'; pace.className = 'pace ok'; }
    else if (diff > 0) { pace.textContent = `ペース: ${Math.round(diff)} 秒 遅れ`; pace.className = 'pace late'; }
    else { pace.textContent = `ペース: ${Math.round(-diff)} 秒 早め`; pace.className = 'pace early'; }
    const total_scale = scale;
    const slide = SLIDES[Math.min(state.index, SLIDES.length - 1)];
    const slideTarget = slide.seconds * total_scale;
    const slideLeft = slideTarget - (elapsed - state.slideStart);
    const sr = $('slideRemain');
    sr.textContent = window.Deck.format(slideLeft);
    sr.classList.toggle('over', slideLeft < 0);
    $('slideTarget').textContent = `目安 ${window.Deck.format(slideTarget)}`;
    const fill = $('slideFill');
    fill.style.width = `${Math.max(0, Math.min(100, (elapsed - state.slideStart) / slideTarget * 100))}%`;
    fill.classList.toggle('over', slideLeft < 0);
    if (slide.steps) {
      const step = slide.steps[Math.max(0, Math.min(slide.steps.length - 1, state.stepIndex))];
      const stepLeft = step.sec * total_scale - (elapsed - state.stepStart);
      $('stepRemain').textContent = window.Deck.format(stepLeft);
      $('stepRemain').classList.toggle('over', stepLeft < 0);
      const cur = document.querySelector('#notes .step.cur .step-h em');
      if (cur) cur.textContent = window.Deck.format(stepLeft);
    }
    $('timeFill').style.width = `${Math.min(100, elapsed / total * 100)}%`;
    $('timeMark').style.left = `${Math.min(100, target / total * 100)}%`;
  }

  function go(delta) {
    const slide = SLIDES[sync.state.index];
    if (slide.steps) {
      const step = sync.state.stepIndex;
      if (delta > 0 && step < slide.steps.length - 1) { sync.step(step + 1); return; }
      if (delta < 0 && step > 0) { sync.step(step - 1); return; }
    }
    const next = Math.max(0, Math.min(SLIDES.length - 1, sync.state.index + delta));
    if (next === sync.state.index) return;
    if (delta > 0 && sync.state.index === 0 && !sync.state.timer.running && sync.elapsed() === 0) sync.startTimer();
    sync.goTo(next);
  }

  $('prev').onclick = () => go(-1);
  $('next').onclick = () => go(1);
  $('black').onclick = () => sync.set({blackout: !sync.state.blackout});
  $('reset').onclick = () => sync.resetAll();
  // Opens the slide window (index.html next to this page), on the other screen when the browser can tell where it is.
  async function openMain() {
    let features = 'width=1280,height=720';
    try {
      if ('getScreenDetails' in window) {
        const details = await window.getScreenDetails();
        const other = details.screens.find(screen => screen !== details.currentScreen);
        if (other) features = `left=${other.availLeft},top=${other.availTop},width=${other.availWidth},height=${other.availHeight}`;
      }
    } catch (_) { /* permission denied: place the window by hand */ }
    window.open('index.html', 'yamabiko-main', features);
  }
  if ($('openMain')) $('openMain').onclick = openMain;
  function stepBy(delta) {
    const slide = SLIDES[sync.state.index];
    if (!slide.steps) return;
    const next = Math.max(0, Math.min(slide.steps.length - 1, sync.state.stepIndex + delta));
    if (next !== sync.state.stepIndex) sync.step(next);
  }
  $('stepPrev').onclick = () => stepBy(-1);
  $('stepNext').onclick = () => stepBy(1);
  $('tStart').onclick = () => sync.startTimer();
  $('tPause').onclick = () => sync.pauseTimer();
  $('tReset').onclick = () => sync.resetTimer();
  document.querySelectorAll('#demoMode button').forEach(b => b.onclick = () => sync.set({demoMode: b.dataset.mode}));
  $('total').onchange = () => sync.set({totalSeconds: Math.max(60, Number($('total').value) || 300)});

  document.addEventListener('keydown', event => {
    if (event.target.closest && event.target.closest('input,textarea,select')) return;
    switch (event.key) {
      case 'ArrowRight': case 'PageDown': case ' ': case 'Enter': go(1); break;
      case 'ArrowLeft': case 'PageUp': case 'Backspace': go(-1); break;
      case 'n': case 'N': stepBy(1); break;
      case 'b': case 'B': case '.': sync.set({blackout: !sync.state.blackout}); break;
      case 't': case 'T': sync.state.timer.running ? sync.pauseTimer() : sync.startTimer(); break;
      case 'f': case 'F': (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {}); break;
      default: return;
    }
    event.preventDefault();
  });

  // Thumbnails are sized by CSS, so refit whenever their box changes (including the first layout).
  if ('ResizeObserver' in window) {
    const observer = new ResizeObserver(entries => entries.forEach(entry => window.Deck.fit(entry.target)));
    observer.observe($('current'));
    observer.observe($('next-thumb'));
  } else {
    window.addEventListener('resize', () => { window.Deck.fit($('current')); window.Deck.fit($('next-thumb')); });
  }

  /* ---- the rig (the live demo's buttons, the same calls as the slide's) ---- */
  const PHASE = {idle: '待機中', prepare: '準備中', tune: 'キャリブレーション中', record: '聞いています', analyse: '聞き取り中',
                 play: '演奏中', ready: '演奏できます', done: '演奏しました', error: 'エラー'};
  let stepsKey = '';
  const act = (path, body) => window.Rig.call(path, body).catch(e => { $('rigMsg').textContent = e.message; $('rigMsg').className = 'remote-status err'; });
  window.Rig.on(rig => {
    const s = rig.status;
    if (rig.error || !s) {
      $('rigState').textContent = '未接続';
      $('rigMsg').textContent = rig.error || '';
      $('rigMsg').className = 'remote-status err';
      ['rCal', 'rMem', 'rPlay', 'rStop', 'rReset'].forEach(id => { $(id).disabled = id !== 'rReset'; });
      return;
    }
    const practice = s.practice || [];
    $('rigState').textContent = `${PHASE[s.phase] || s.phase}${s.tuning ? '' : '・未キャリブレーション'}${practice.length ? `・練習 ${practice.length} 回` : ''}`;
    $('rigMsg').textContent = s.message || '';
    $('rigMsg').className = `remote-status ${s.phase === 'error' ? 'err' : s.phase === 'ready' ? 'ok' : ''}`;
    $('rCal').disabled = s.busy;
    $('rMem').disabled = false;
    $('rPlay').disabled = !window.Rig.canPlay(s);
    $('rPlay').classList.toggle('primary', window.Rig.canPlay(s));
    $('rStop').disabled = !s.busy;
    const key = JSON.stringify(s.steps) + s.step + s.busy;
    if (key !== stepsKey) {
      stepsKey = key;
      const heads = (s.steps || []).filter(p => p.memory);
      $('rStep').replaceChildren(...heads.map(p => new Option(p.name, p.name)));
      $('rStep').value = s.step;
      $('rStep').disabled = s.busy;
    }
  });
  $('rCal').onclick = () => act('calibrate');
  $('rMem').onclick = () => window.Rig.memorize().catch(e => { $('rigMsg').textContent = e.message; $('rigMsg').className = 'remote-status err'; });
  $('rPlay').onclick = () => act('replay');
  $('rStop').onclick = () => act('stop');
  $('rReset').onclick = () => act('reset');
  $('rStep').onchange = () => act('step', {step: $('rStep').value});
  $('camera').onchange = () => sync.set({camera: $('camera').value});
  $('pCamBright').oninput = () => sync.set({camBright: Number($('pCamBright').value)});
  $('pCamBright').onchange = () => $('pCamBright').blur();
  $('pVol').oninput = () => sync.set({videoVolume: Number($('pVol').value)});
  $('pVol').onchange = () => $('pVol').blur();
  $('pCamBrightReset').onclick = () => sync.set({camBright: 1});
  $('camList').onclick = async () => {
    try {   // labels are given only once the camera was allowed on this page
      const s = await navigator.mediaDevices.getUserMedia({video: true});
      s.getTracks().forEach(t => t.stop());
    } catch (_) { /* listed without names */ }
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
    $('camera').replaceChildren(new Option('既定のカメラ', ''), ...cams.map((d, i) => new Option(d.label || `カメラ ${i + 1}`, d.deviceId)));
    $('camera').value = sync.state.camera || '';
  };
  window.Rig.deck = sync;
  window.Rig.start();
  setInterval(tick, 250);
  render(sync.state);
})();
