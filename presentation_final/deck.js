/* Shared helpers: mounting a slide into a scaled 1920 x 1080 stage. */
(function () {
  function fit(container) {
    const scale = Math.min(container.clientWidth / 1920, container.clientHeight / 1080);
    if (scale > 0) container.style.setProperty('--s', String(scale));
    else if (!container.style.getPropertyValue('--s')) container.style.setProperty('--s', '0.1');
  }

  function mount(container, slide, ctx) {
    const demoClass = slide.demo ? ' demo' : '';
    // a video taken off the page would go on playing (and sounding) until collected: stop it first
    container.querySelectorAll('video').forEach(v => { v.pause(); v.removeAttribute('src'); v.load(); });
    container.innerHTML =
      `<div class="stage-box"><div class="stage${demoClass}">${slide.render(ctx || {})}</div></div>`;
    fit(container);
    const media = container.querySelector('video[data-autoplay]');
    if (media && media.hasAttribute('data-sound')) {
      // with sound: the browser allows it once the page has had a key press or click; if not yet, play muted and
      // turn the sound on at the next one
      media.play().catch(() => {
        media.muted = true;
        media.play().catch(() => {});
        const unmute = () => { media.muted = false; };
        ['keydown', 'pointerdown'].forEach(type => window.addEventListener(type, unmute, {once: true}));
      });
    } else if (media) media.play().catch(() => { /* needs a user gesture; controls stay available */ });
  }

  function format(seconds) {
    const sign = seconds < 0 ? '-' : '';
    const total = Math.abs(Math.round(seconds));
    return `${sign}${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
  }

  window.Deck = {fit, mount, format};
})();
