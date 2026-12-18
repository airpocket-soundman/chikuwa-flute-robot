/* Main window: the current slide, full screen. State is shared with the presenter window (sync.js). */
(function () {
  const {SLIDES} = window.DECK;
  const $ = id => document.getElementById(id);
  const viewport = $('viewport'), slideHost = $('slideHost'), toolbar = $('toolbar'), hint = $('hint');
  let shownIndex = -1;
  const sync = window.DeckSync(render);
  if (window.Rig) window.Rig.deck = sync;

  const scenes = slide => (slide.steps ? slide.steps.length : 1);

  // The volume of a video with sound, from the shared state: the slider on the video and the presenter's agree.
  // The element's own volume stops at 100 %, too quiet in a hall: the sound goes through a Web Audio gain (up to
  // 300 %) and a limiter, so the loud parts flatten instead of crackling.
  let audioCtx = null;
  function gainOf(v) {
    if (v._gain) return v._gain;
    try {
      audioCtx = audioCtx || new AudioContext();
      const src = audioCtx.createMediaElementSource(v), gain = audioCtx.createGain(), lim = audioCtx.createDynamicsCompressor();
      lim.threshold.value = -3; lim.knee.value = 0; lim.ratio.value = 20; lim.attack.value = 0.003; lim.release.value = 0.15;
      src.connect(gain).connect(lim).connect(audioCtx.destination);
      v._gain = gain;
    } catch (_) { v._gain = null; }
    return v._gain;
  }
  // the audio context starts only after a key press or click on this page (the browser's rule)
  ['keydown', 'pointerdown'].forEach(t => window.addEventListener(t, () => {
    if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume();
  }, true));

  function applyVolume(state) {
    const v = slideHost.querySelector('video[data-sound]');
    if (!v) return;
    const vol = Math.max(0, Math.min(3, state.videoVolume ?? 2));
    const gain = gainOf(v);
    if (gain) { v.volume = 1; gain.gain.value = vol; if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {}); }
    else v.volume = Math.min(1, vol);
    const r = slideHost.querySelector('.vol-range'), t = slideHost.querySelector('.vol-val'), i = slideHost.querySelector('.vol-icon');
    if (r && document.activeElement !== r) r.value = vol;
    if (t) t.textContent = `${Math.round(vol * 100)}%`;
    if (i) i.textContent = vol === 0 ? '🔇' : vol < 1 ? '🔉' : '🔊';
  }

  function wireVolume() {
    const r = slideHost.querySelector('.vol-range');
    if (!r) return;
    r.oninput = () => sync.set({videoVolume: Number(r.value)});
    r.onchange = () => r.blur();       // the arrow keys go back to the slides
    r.onkeydown = e => {               // the clicker's keys move the slides, not the volume
      if (!['ArrowRight', 'ArrowLeft', 'PageDown', 'PageUp', 'ArrowUp', 'ArrowDown', ' ', 'Enter'].includes(e.key)) return;
      e.preventDefault();
      r.blur();
      if (!['ArrowUp', 'ArrowDown'].includes(e.key)) document.dispatchEvent(new KeyboardEvent('keydown', {key: e.key, bubbles: true}));
    };
    const icon = slideHost.querySelector('.vol-icon');   // a click on the speaker: mute / back to 80 %
    if (icon) icon.onclick = e => { e.preventDefault(); sync.set({videoVolume: (sync.state.videoVolume ?? 2) > 0 ? 0 : 2}); };
  }

  function applyStep(state, slide) {
    const step = Math.max(0, Math.min(scenes(slide) - 1, state.stepIndex));
    slideHost.dataset.step = String(step);
    const focus = slide.steps ? slide.steps[step].focus : undefined;
    slideHost.classList.toggle('focusing', focus !== undefined);
    slideHost.querySelectorAll('[data-focus]').forEach(el => el.classList.toggle('focus-on', Number(el.dataset.focus) === focus));
  }

  function render(state) {
    const index = Math.max(0, Math.min(SLIDES.length - 1, state.index));
    const slide = SLIDES[index];
    if (index !== shownIndex) {
      delete slideHost.dataset.step;
      slideHost.classList.remove('focusing');
      window.Deck.mount(slideHost, slide, {preview: false});
      shownIndex = index;
      document.title = `${index + 1}/${SLIDES.length} ${slide.title} - やまびこ1号`;
      $('counter').textContent = `${index + 1} / ${SLIDES.length}`;
      window.LiveDemo && window.LiveDemo.mounted(slideHost, state);
      wireVolume();
    }
    applyVolume(state);
    applyStep(state, slide);
    window.LiveDemo && window.LiveDemo.state(state);
    let black = viewport.querySelector('.blackout');
    if (state.blackout && !black) {
      black = document.createElement('div');
      black.className = 'blackout';
      viewport.append(black);
    } else if (!state.blackout && black) {
      black.remove();
    }
  }

  function go(delta) {
    const slide = SLIDES[sync.state.index];
    const step = sync.state.stepIndex;
    if (delta > 0 && step < scenes(slide) - 1) { sync.step(step + 1); return; }
    if (delta < 0 && step > 0) { sync.step(step - 1); return; }
    const next = Math.max(0, Math.min(SLIDES.length - 1, sync.state.index + delta));
    if (next === sync.state.index) return;
    if (delta > 0 && sync.state.index === 0 && !sync.state.timer.running && sync.elapsed() === 0) sync.startTimer();
    sync.goTo(next);
  }

  async function openPresenter() {
    let features = 'width=1280,height=800';
    try {
      if ('getScreenDetails' in window) {
        const details = await window.getScreenDetails();
        const other = details.screens.find(screen => screen !== details.currentScreen);
        if (other) features = `left=${other.availLeft},top=${other.availTop},width=${other.availWidth},height=${other.availHeight}`;
      }
    } catch (_) { /* permission denied: place the window by hand */ }
    window.open('presenter.html', 'yamabiko-presenter', features);
  }

  function toggleFullscreen() {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen().catch(() => {});
  }

  document.addEventListener('keydown', event => {
    if (event.target.closest && event.target.closest('input,textarea,select')) return;
    switch (event.key) {
      case 'ArrowRight': case 'PageDown': case ' ': case 'Enter': go(1); break;
      case 'ArrowLeft': case 'PageUp': case 'Backspace': go(-1); break;
      case 'Home': sync.goTo(0); break;
      case 'End': sync.goTo(SLIDES.length - 1); break;
      case 'f': case 'F': toggleFullscreen(); break;
      case 'b': case 'B': case '.': sync.set({blackout: !sync.state.blackout}); break;
      case 'p': case 'P': openPresenter(); break;
      case 'r': case 'R': sync.resetAll(); break;
      default: return;
    }
    event.preventDefault();
  });

  $('prev').onclick = () => go(-1);
  $('next').onclick = () => go(1);
  $('presenter').onclick = openPresenter;
  $('full').onclick = toggleFullscreen;

  let idle = null;
  function showControls() {
    toolbar.classList.add('show');
    hint.classList.add('show');
    clearTimeout(idle);
    idle = setTimeout(() => { toolbar.classList.remove('show'); hint.classList.remove('show'); }, 2500);
  }
  document.addEventListener('mousemove', showControls);
  showControls();

  // A click on the slide advances, a right click goes back; the live demo's buttons are not the slide.
  viewport.addEventListener('click', event => {
    if (event.target.closest('.demo-ui, button')) return;
    go(1);
  });
  viewport.addEventListener('contextmenu', event => { event.preventDefault(); go(-1); });

  // A tall figure (the Netron graph) scrolls with the wheel or by dragging it up and down.
  let drag = null;
  slideHost.addEventListener('pointerdown', event => {
    const box = event.target.closest('[data-drag-scroll]');
    if (!box || event.button !== 0) return;
    drag = {box, y: event.clientY, top: box.scrollTop};
    box.classList.add('dragging');
    box.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  slideHost.addEventListener('pointermove', event => {
    if (!drag) return;
    const scale = drag.box.getBoundingClientRect().height / drag.box.offsetHeight || 1;   // the stage is scaled
    drag.box.scrollTop = drag.top - (event.clientY - drag.y) / scale;
  });
  const endDrag = () => { if (drag) { drag.box.classList.remove('dragging'); drag = null; } };
  slideHost.addEventListener('pointerup', endDrag);
  slideHost.addEventListener('pointercancel', endDrag);

  const fit = () => window.Deck.fit(slideHost);
  if ('ResizeObserver' in window) new ResizeObserver(fit).observe(viewport);
  window.addEventListener('resize', fit);
  document.addEventListener('fullscreenchange', () => { fit(); setTimeout(fit, 150); });
  render(sync.state);
})();
