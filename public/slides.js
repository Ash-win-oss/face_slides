(() => {
  const $ = s => document.querySelector(s);
  const slides = [...document.querySelectorAll('.slide')];
  let cur = 0, labWanted = true;

  function countUp(el) {
    const to = parseFloat(el.dataset.to), dec = +(el.dataset.dec || 0), t0 = performance.now();
    const tick = t => {
      const k = Math.min(1, (t - t0) / 1400), v = to * (1 - Math.pow(1 - k, 3));
      el.textContent = v.toFixed(dec);
      if (k < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  function go(n) {
    n = Math.max(0, Math.min(slides.length - 1, n));
    cur = n;
    slides.forEach((s, i) => {
      s.classList.toggle('active', i === n);
      s.classList.toggle('before', i < n);
      s.classList.toggle('after', i > n);
    });
    const s = slides[n];
    $('#bar').style.width = ((n + 1) / slides.length * 100) + '%';
    $('#count').textContent = (n + 1) + ' / ' + slides.length;
    const mode = s.dataset.lab;
    document.body.classList.toggle('lab-on', !!mode && labWanted);
    if (mode && window.Lab) window.Lab.setMode(mode);
    s.querySelectorAll('[data-count]').forEach(el => { el.textContent = '0'; setTimeout(() => countUp(el), 700); });
    history.replaceState(null, '', '#' + (n + 1));
  }

  const next = () => go(cur + 1), prev = () => go(cur - 1);
  $('#next').onclick = next; $('#prev').onclick = prev;
  const root = document.documentElement, inFs = () => document.fullscreenElement || document.webkitFullscreenElement;
  async function toggleFs() {
    try {
      if (inFs()) return (document.exitFullscreen || document.webkitExitFullscreen).call(document);
      const req = root.requestFullscreen || root.webkitRequestFullscreen;
      if (!req) { $('#full').textContent = 'Fullscreen not supported'; return setTimeout(() => $('#full').textContent = 'Fullscreen', 2500); }
      await req.call(root);
    } catch (e) { console.error(e); $('#full').textContent = 'Fullscreen blocked'; setTimeout(() => $('#full').textContent = inFs() ? 'Exit fullscreen' : 'Fullscreen', 2500); }
  }
  ['fullscreenchange', 'webkitfullscreenchange'].forEach(ev => document.addEventListener(ev, () => { $('#full').textContent = inFs() ? 'Exit fullscreen' : 'Fullscreen'; }));
  $('#full').onclick = toggleFs;
  // buttons must not keep focus, or the space bar would "click" them again instead of changing slides
  document.querySelectorAll('.hud button').forEach(b => b.addEventListener('click', () => b.blur()));
  $('#labtab').onclick = () => { labWanted = !document.body.classList.contains('lab-on'); document.body.classList.toggle('lab-on', labWanted); if (labWanted && window.Lab) window.Lab.setMode(window.Lab.mode); };

  const bgm = $('#bgm'); bgm.volume = .35;
  $('#music').onclick = () => {
    if (bgm.paused) { bgm.play(); $('#music').textContent = 'Music: on'; } else { bgm.pause(); $('#music').textContent = 'Music: off'; }
  };

  document.addEventListener('keydown', e => {
    if (e.target.matches('input,textarea')) return;
    if (['ArrowRight', 'ArrowDown', 'PageDown', ' '].includes(e.key)) { e.preventDefault(); next(); }
    else if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(e.key)) { e.preventDefault(); prev(); }
    else if (e.key === 'Home') go(0); else if (e.key === 'End') go(slides.length - 1);
    else if (e.key === 'f') $('#full').click(); else if (e.key === 'l') $('#labtab').click(); else if (e.key === 'm') $('#music').click();
  });
  $('#stage').addEventListener('click', e => { if (!e.target.closest('button,input,a,.step,ol.haar,.sim')) { e.clientX > innerWidth * .3 ? next() : prev(); } });
  let x0 = null;
  addEventListener('touchstart', e => x0 = e.touches[0].clientX, { passive: true });
  addEventListener('touchend', e => { if (x0 === null) return; const dx = e.changedTouches[0].clientX - x0; if (Math.abs(dx) > 50) dx < 0 ? next() : prev(); x0 = null; });

  // Threshold simulator (slide 17): two bell curves, same person vs different people
  const erf = x => { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + .3275911 * x); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x)); };
  const cdf = (x, m, s) => .5 * (1 + erf((x - m) / (s * Math.SQRT2)));
  const pdf = (x, m, s) => Math.exp(-.5 * ((x - m) / s) ** 2) / (s * 2.5066);
  const SAME = [.78, .1], DIFF = [.4, .12];
  const svg = $('#curves');
  if (svg) {
    const path = (m, s, c) => { let d = 'M0 105'; for (let i = 0; i <= 100; i++) d += ` L${i * 4} ${105 - pdf(i / 100, m, s) * 24}`; return `<path d="${d} L400 105Z" fill="${c}" fill-opacity=".45" stroke="${c}"/>`; };
    svg.innerHTML = path(...DIFF, '#ff4a4a') + path(...SAME, '#26d0ce') + '<line id="tl" y1="0" y2="110" stroke="#ffd400" stroke-width="3"/><text x="6" y="14" fill="#ff9a9a" font-size="10">different people</text><text x="394" y="14" fill="#7fe3d0" font-size="10" text-anchor="end">same person</text>';
    const upd = () => {
      const t = $('#thr').value / 100;
      $('#tl').setAttribute('x1', t * 400); $('#tl').setAttribute('x2', t * 400);
      $('#fp').textContent = ((1 - cdf(t, ...DIFF)) * 100).toFixed(1) + '% mixed up';
      $('#fn').textContent = (cdf(t, ...SAME) * 100).toFixed(1) + '% locked out';
    };
    $('#thr').oninput = upd; upd();
  }

  go((parseInt(location.hash.slice(1)) || 1) - 1);
})();
