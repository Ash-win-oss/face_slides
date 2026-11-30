(() => {
  const $ = s => document.querySelector(s);
  const PHOTOS = [['portrait', 'portrait.jpg'], ['pixelated', 'pixel.jpg'], ['side', 'toronto.jpg'], ['aged', 'aged.jpg'], ['lettuce', 'lettuce.png'], ['lemon', 'lemon.jpg']];
  const BOTH = ['1 Detection', '2 Alignment', '3 Embedding', '4 Matching'];
  const HAAR = ['1 Camera', '2 Greyscale', '3 Equalize', '4 Integral', '5 Features', '6 Window', '7 Cascade'];
  const S = { mode: 'both', step: 1, A: null, B: null, thr: 75, imgs: {} };
  const cL = $('#cL'), cR = $('#cR');
  const msg = t => $('#labmsg').textContent = t;
  const load = src => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });

  // ---------- canvas helpers ----------
  function work(img) {
    const k = 240 / Math.max(img.naturalWidth, img.naturalHeight), c = document.createElement('canvas');
    c.width = Math.round(img.naturalWidth * k); c.height = Math.round(img.naturalHeight * k);
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height); return c;
  }
  const size = (cv, w, h) => { if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; } const x = cv.getContext('2d'); x.setTransform(1, 0, 0, 1, 0, 0); return x; };
  const put = (cv, src) => { const x = size(cv, src.width, src.height); x.drawImage(src, 0, 0); return x; };
  function note(cv, lines, big) {
    const x = size(cv, 240, 240);
    x.fillStyle = '#012a39'; x.fillRect(0, 0, 240, 240); x.fillStyle = '#7fe3d0'; x.textAlign = 'center';
    lines.forEach((t, i) => { x.font = (big && i === 0 ? '700 40px' : '600 13px') + ' Poppins,sans-serif'; x.fillStyle = big && i === 0 ? '#ffd400' : '#cfeff0'; x.fillText(t, 120, 110 + i * (big && i === 0 ? 44 : 20) - (big ? 20 : 0)); });
  }
  const cap = (el, t) => $(el).textContent = t;
  const box = (x, b, col) => { x.strokeStyle = col; x.lineWidth = 3; x.strokeRect(b.x, b.y, b.w, b.h); };
  const grey = w => { const x = w.getContext('2d'), d = x.getImageData(0, 0, w.width, w.height), g = new Uint8ClampedArray(w.width * w.height); for (let i = 0; i < g.length; i++) g[i] = .299 * d.data[i * 4] + .587 * d.data[i * 4 + 1] + .114 * d.data[i * 4 + 2]; return g; };
  const fromGrey = (g, w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d'), d = x.createImageData(w, h); for (let i = 0; i < g.length; i++) { d.data[i * 4] = d.data[i * 4 + 1] = d.data[i * 4 + 2] = g[i]; d.data[i * 4 + 3] = 255; } x.putImageData(d, 0, 0); return c; };
  function equalize(g) { const h = new Array(256).fill(0); g.forEach(v => h[v]++); let c = 0, min = 0; const cd = h.map(v => c += v); min = cd.find(v => v > 0); return g.map(v => Math.round((cd[v] - min) / (g.length - min) * 255)); }

  // ---------- model loaders (lazy, from CDN) ----------
  let mpP, cvP, cascade;
  let CV;
  const withTimeout = (p, ms, what) => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error(what + ' timed out')), ms))]);
  const loadMP = () => mpP || (mpP = withTimeout((async () => {
    msg('Loading MediaPipe…');
    const { FaceLandmarker, FilesetResolver } = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm');
    const fs = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
    return FaceLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' }, runningMode: 'IMAGE', numFaces: 1 });
  })(), 60000, 'MediaPipe').catch(e => { mpP = null; throw e; }));
  const loadCV = () => cvP || (cvP = withTimeout(new Promise((res, rej) => {
    msg('Loading OpenCV.js (about 8 MB, first time only)…');
    const s = document.createElement('script'); s.async = true; s.src = 'https://docs.opencv.org/4.x/opencv.js'; s.onerror = () => rej(new Error('opencv.js failed to load'));
    s.onload = () => {
      const c = window.cv;
      if (c && c.Mat) { CV = c; return res(true); }
      if (c && typeof c.then === 'function') return c.then(m => { CV = m; res(true); });
      if (c) c.onRuntimeInitialized = () => { CV = window.cv; res(true); }; else rej(new Error('opencv missing'));
    };
    document.head.appendChild(s);
  }), 60000, 'OpenCV').catch(e => { cvP = null; throw e; }));
  async function haarBoxes(w) {
    await loadCV(); const cv = CV;
    if (!cascade) {
      const buf = await (await fetch('https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml')).arrayBuffer();
      cv.FS_createDataFile('/', 'haar_face.xml', new Uint8Array(buf), true, false, false);
      cascade = new cv.CascadeClassifier(); cascade.load('haar_face.xml');
    }
    const src = cv.imread(w), g = new cv.Mat(), r = new cv.RectVector();
    cv.cvtColor(src, g, cv.COLOR_RGBA2GRAY); cv.equalizeHist(g, g); cascade.detectMultiScale(g, r, 1.1, 4, 0);
    const out = []; for (let i = 0; i < r.size(); i++) { const q = r.get(i); out.push({ x: q.x, y: q.y, w: q.width, h: q.height }); }
    src.delete(); g.delete(); r.delete(); return out;
  }
  const hb = w => (S.live && !S.haarLive) ? Promise.resolve([]) : haarBoxes(w).catch(() => null);
  async function mpFace(img) {
    const m = await loadMP(), r = m.detect(img);
    return r.faceLandmarks && r.faceLandmarks[0] ? r.faceLandmarks[0] : null;
  }

  // ---------- geometry: embedding from landmark distances ----------
  const KEY = [1, 10, 152, 33, 133, 159, 145, 263, 362, 386, 374, 61, 291, 0, 17, 13, 14, 234, 454, 168];
  function embed(lm, w, h) {
    const P = lm.map(p => [p.x * w, p.y * h]), iod = Math.hypot(P[263][0] - P[33][0], P[263][1] - P[33][1]), v = [];
    for (let i = 0; i < KEY.length; i++) for (let j = i + 1; j < KEY.length; j++) v.push(Math.hypot(P[KEY[i]][0] - P[KEY[j]][0], P[KEY[i]][1] - P[KEY[j]][1]) / iod);
    return v;
  }
  const similarity = (a, b) => { let s = 0; a.forEach((v, i) => s += (v - b[i]) ** 2); return Math.max(0, 100 * (1 - Math.sqrt(s / a.length) / .15)); };

  // ---------- rendering ----------
  let tok = 0;
  const bVec = () => S.bvP || (S.bvP = mpFace(S.B).then(lm => { S.bv = lm ? embed(lm, S.B.naturalWidth, S.B.naturalHeight) : null; }).catch(() => { S.bv = null; }));

  function drawLeft(w, boxes, st) {
    if (st === 3) { note(cL, ['Haar has no embedding', 'It only answers', '“is there a face?”']); return cap('#capL', 'Detection and recognition are separate jobs. Haar only does the first.'); }
    if (st === 4) { note(cL, ['Needs another model', 'Haar finds faces; a separate', 'recognizer (e.g. LBPH) matches']); return cap('#capL', 'Haar cascades are step 1 only.'); }
    if (st === 1) { const x = put(cL, w); (boxes || []).forEach(b => box(x, b, '#26d0ce')); cap('#capL', boxes === null ? 'Haar could not load (it needs OpenCV.js from the internet).' : `Haar cascade: ${boxes.length} box(es). Just a rectangle, no identity.`); }
    else { const c = document.createElement('canvas'); c.width = c.height = 240; const b = boxes && boxes[0]; if (b) c.getContext('2d').drawImage(w, b.x, b.y, b.w, b.h, 0, 0, 240, 240); else c.getContext('2d').fillRect(0, 0, 240, 240); put(cL, c); cap('#capL', 'Haar stops at a crop. It cannot see eyes or tilt, so a tilted head is easily missed.'); }
  }

  function drawRight(w, lm, st) {
    const W = w.width, H = w.height;
    if (st === 1) {
      const x = put(cR, w);
      if (lm) { const xs = lm.map(p => p.x * W), ys = lm.map(p => p.y * H), x0 = Math.min(...xs), y0 = Math.min(...ys); box(x, { x: x0, y: y0, w: Math.max(...xs) - x0, h: Math.max(...ys) - y0 }, '#ffd400'); }
      return cap('#capR', lm ? 'MediaPipe: face found and 478 landmarks ready.' : 'MediaPipe found no face.');
    }
    if (!lm) { note(cR, ['No face found']); return cap('#capR', 'MediaPipe found no face in photo A.'); }
    if (st === 2) {
      let a = lm[33], b2 = lm[263]; if (a.x > b2.x) [a, b2] = [b2, a]; const ang = Math.atan2((b2.y - a.y) * H, (b2.x - a.x) * W), cx = (a.x + b2.x) / 2 * W, cy = (a.y + b2.y) / 2 * H;
      const x = size(cR, W, H); x.translate(cx, cy); x.rotate(-ang); x.translate(-cx, -cy); x.drawImage(w, 0, 0);
      x.fillStyle = '#ffd400'; lm.forEach(p => x.fillRect(p.x * W - 1, p.y * H - 1, 2.4, 2.4));
      return cap('#capR', `Landmarks mapped. Tilt of ${(ang * 180 / Math.PI).toFixed(1)}° straightened by levelling the eyes.`);
    }
    if (st === 3) {
      const v = embed(lm, W, H), lo = Math.min(...v), hi = Math.max(...v); const x = size(cR, 240, 240);
      x.fillStyle = '#012a39'; x.fillRect(0, 0, 240, 240); const n = 96, bw = 240 / n;
      for (let i = 0; i < n; i++) { const t = (v[Math.floor(i * v.length / n)] - lo) / (hi - lo); x.fillStyle = `hsl(${170 + t * 40} 70% ${35 + t * 30}%)`; x.fillRect(i * bw, 230 - t * 215, bw - .6, t * 215); }
      return cap('#capR', `Face becomes ${v.length} numbers (distances between 20 landmarks, scaled by eye spacing). Same person = similar bars.`);
    }
    if (S.bv === undefined) { note(cR, ['Loading photo B…']); return cap('#capR', 'Finding the face in photo B…'); }
    if (!S.bv) { note(cR, ['No face in photo B']); return cap('#capR', 'MediaPipe could not find a face in photo B.'); }
    const sc = similarity(embed(lm, W, H), S.bv), ok = sc >= S.thr;
    note(cR, [sc.toFixed(0) + '%', '', `threshold ${S.thr}%`], true);
    const x = cR.getContext('2d'); x.fillStyle = ok ? '#26d0ce' : '#ff4a4a'; x.font = '700 22px Poppins'; x.textAlign = 'center'; x.fillText(ok ? 'MATCH' : 'NO MATCH', 120, 138);
    cap('#capR', `A vs B: ${sc.toFixed(0)}% similar. Move the threshold slider to see the verdict flip.`);
  }

  async function renderBoth(w, my) {
    const st = S.step;
    const lmP = mpFace(S.A).catch(e => { console.error(e); return undefined; });
    const boxP = st <= 2 ? haarBoxes(w).catch(e => { console.error(e); return null; }) : null;
    const left = async () => { const boxes = boxP ? await boxP : null; if (my === tok) drawLeft(w, boxes, st); };
    const right = async () => {
      const lm = await lmP; if (my !== tok) return;
      if (lm === undefined) { note(cR, ['MediaPipe failed to load']); return cap('#capR', 'It needs the internet to download the model. Check your connection and try again.'); }
      if (st === 4) await bVec(); if (my !== tok) return;
      drawRight(w, lm, st);
    };
    await Promise.all([left(), right()]);
  }

  async function renderHaar(w) {
    const W = w.width, H = w.height, g = grey(w), e = equalize(g), s = S.step;
    put(cL, w); cap('#capL', 'Input: the colour frame.');
    if (s === 1) { put(cR, w); cap('#capR', 'Frame copied to a hidden canvas for processing.'); }
    else if (s === 2) { put(cR, fromGrey(g, W, H)); cap('#capR', 'Brightness only: one number per pixel instead of three, a third of the data.'); }
    else if (s === 3) { put(cR, fromGrey(e, W, H)); cap('#capR', 'Histogram stretched to the full 0–255 range so lighting matters less.'); }
    else if (s === 4) {
      const I = new Float64Array(W * H); for (let y = 0; y < H; y++) { let row = 0; for (let x = 0; x < W; x++) { row += e[y * W + x]; I[y * W + x] = row + (y ? I[(y - 1) * W + x] : 0); } }
      const mx = I[W * H - 1]; put(cR, fromGrey(Array.from(I, v => v / mx * 255), W, H)); cap('#capR', 'Each pixel stores the sum of everything above and to its left. Any rectangle sum = 4 lookups.');
    } else if (s === 5) {
      const boxes = (await hb(w)) || [], b = boxes[0] || { x: W * .2, y: H * .15, w: W * .6, h: W * .6 };
      const x = put(cR, fromGrey(e, W, H)), r = (fx, fy, fw, fh, c) => { x.fillStyle = c; x.fillRect(b.x + fx * b.w, b.y + fy * b.h, fw * b.w, fh * b.h); };
      r(.1, .28, .8, .13, 'rgba(0,0,0,.8)'); r(.1, .41, .8, .13, 'rgba(255,255,255,.8)');
      r(.28, .5, .12, .25, 'rgba(0,0,0,.8)'); r(.4, .5, .2, .25, 'rgba(255,255,255,.8)'); r(.6, .5, .12, .25, 'rgba(0,0,0,.8)');
      cap('#capR', 'Light/dark rectangle patterns: the eye band is darker than the cheeks, the nose bridge is brighter than its sides.');
    } else if (s === 6) {
      const x = put(cR, fromGrey(e, W, H)); x.lineWidth = 1;
      [[48, 'rgba(38,208,206,.5)'], [84, 'rgba(255,212,0,.5)'], [140, 'rgba(255,74,74,.5)']].forEach(([z, c]) => { x.strokeStyle = c; for (let yy = 0; yy + z <= H; yy += z / 2) for (let xx = 0; xx + z <= W; xx += z / 2) x.strokeRect(xx, yy, z, z); });
      cap('#capR', 'A small window slides over every position. Then the image shrinks and it scans again.');
    } else {
      const boxes = await hb(w), x = put(cR, w); (boxes || []).forEach(b => box(x, b, '#26d0ce'));
      cap('#capR', boxes === null ? 'Needs OpenCV.js from the internet.' : (S.live && !S.haarLive) ? 'Haar paused during live camera. Press “Haar live” to run it.' : `Early stages throw out non-faces fast. ${boxes.length} window(s) survived every stage.`);
    }
  }

  async function render() {
    if (!S.A || S.live) return; const my = ++tok, w = work(S.A);
    put(cL, w); put(cR, w); cap('#capL', 'Working…'); cap('#capR', 'Working…'); msg('Working…');
    try { S.mode === 'haar' ? await renderHaar(w) : await renderBoth(w, my); if (my === tok) msg('Pick a photo, then step through.'); }
    catch (err) { console.error(err); if (my === tok) msg('Something failed to load. Models come from the internet; check your connection.'); }
  }

  // ---------- UI ----------
  function drawSteps() {
    const names = S.mode === 'haar' ? HAAR : BOTH;
    $('#steps').innerHTML = names.map((n, i) => `<button data-s="${i + 1}" class="${i + 1 === S.step ? 'on' : ''}">${n}</button>`).join('');
    document.querySelectorAll('.step[data-step]').forEach(c => c.classList.toggle('on', S.mode === 'both' && +c.dataset.step === S.step));
    document.querySelectorAll('ol.haar li').forEach(c => c.classList.toggle('on', S.mode === 'haar' && +c.dataset.h === S.step));
    $('#thv').textContent = S.thr;
  }
  const api = window.Lab = {
    get mode() { return S.mode; },
    setMode(m) { if (m !== S.mode) { S.mode = m; S.step = 1; S.leftKey = null; } document.querySelectorAll('[data-mode]').forEach(b => b.classList.toggle('on', b.dataset.mode === S.mode)); drawSteps(); render(); },
    setStep(n) { S.step = n; S.leftKey = null; drawSteps(); render(); }
  };
  document.querySelectorAll('[data-mode]').forEach(b => b.onclick = () => api.setMode(b.dataset.mode));
  $('#steps').onclick = e => { const b = e.target.closest('button'); if (b) api.setStep(+b.dataset.s); };
  document.querySelectorAll('.step[data-step]').forEach(c => c.onclick = () => { api.setMode('both'); api.setStep(+c.dataset.step); });
  document.querySelectorAll('ol.haar li').forEach(c => c.onclick = () => { api.setMode('haar'); api.setStep(+c.dataset.h); });
  $('#lthr').oninput = e => { S.thr = +e.target.value; $('#thv').textContent = S.thr; if (S.mode === 'both' && S.step === 4) render(); };

  function setImg(which, img, el) {
    if (which === 'A') stopCam(); else { S.bvP = null; S.bv = undefined; }
    S[which] = img; document.querySelectorAll(`#strip${which} img`).forEach(i => i.classList.toggle('on', i === el));
    which === 'A' ? render() : (S.mode === 'both' && S.step === 4 && render());
  }
  function strip(which) {
    const box = $('#strip' + which);
    PHOTOS.forEach(([n, f]) => { const im = document.createElement('img'); im.src = '/img/' + f; im.alt = n; im.title = n; im.onclick = () => setImg(which, S.imgs[n], im); box.appendChild(im); });
    const lab = document.createElement('label'); lab.className = 'up'; lab.textContent = 'Upload';
    const inp = document.createElement('input'); inp.type = 'file'; inp.accept = 'image/*';
    inp.onchange = async () => { if (!inp.files[0]) return; const img = await load(URL.createObjectURL(inp.files[0])); setImg(which, img, null); };
    lab.appendChild(inp); box.appendChild(lab);
  }
  // ---------- live camera for photo A (MediaPipe VIDEO mode) ----------
  let stream, mpvP, leftT = 0, leftBusy = false, rightT = 0, lastVT = -1, starting = false, liveCv = null;
  const loadMPV = () => mpvP || (mpvP = withTimeout((async () => {
    const { FaceLandmarker, FilesetResolver } = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm');
    const fs = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
    const opts = d => ({ baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', delegate: d }, runningMode: 'VIDEO', numFaces: 1 });
    try { return await FaceLandmarker.createFromOptions(fs, opts('GPU')); } catch (e) { console.warn('GPU delegate unavailable, using CPU', e); return FaceLandmarker.createFromOptions(fs, opts('CPU')); }
  })(), 60000, 'MediaPipe').catch(e => { mpvP = null; throw e; }));

  function stopCam() {
    S.live = false; S.leftKey = null;
    if (stream) stream.getTracks().forEach(t => t.stop()); stream = null;
    $('#cam').textContent = 'Use camera for A'; $('#cam').classList.remove('on'); $('#snap').style.display = 'none'; $('#hlive').style.display = 'none';
  }
  async function startCam() {
    if (starting) return; starting = true;
    try {
      msg('Starting camera…');
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } });
      const v = $('#vid'); v.srcObject = stream; await v.play();
      msg('Loading MediaPipe…'); S.mpv = await loadMPV();
      S.live = true; S.leftKey = null; S.haarLive = false; tok++;
      $('#cam').textContent = 'Stop camera'; $('#cam').classList.add('on'); $('#snap').style.display = 'inline-block';
      $('#hlive').style.display = 'inline-block'; $('#hlive').textContent = 'Haar live: off'; $('#hlive').classList.remove('on');
      msg('Live: MediaPipe is tracking you as photo A.'); requestAnimationFrame(liveLoop);
    } catch (e) { console.error(e); stopCam(); msg('Camera or MediaPipe failed. Allow camera access for localhost and check your connection.'); }
    starting = false;
  }
  function liveLoop(t) {
    if (!S.live) return;
    const v = $('#vid');
    // only work on a new video frame, at most ~20 times a second, and only while the lab is open
    if (document.body.classList.contains('lab-on') && v.readyState >= 2 && v.videoWidth && v.currentTime !== lastVT && t - rightT > 50) {
      lastVT = v.currentTime; rightT = t;
      const k = 240 / Math.max(v.videoWidth, v.videoHeight), W = Math.round(v.videoWidth * k), H = Math.round(v.videoHeight * k);
      liveCv = liveCv || document.createElement('canvas'); if (liveCv.width !== W || liveCv.height !== H) { liveCv.width = W; liveCv.height = H; }
      const w = liveCv, x = w.getContext('2d'); x.setTransform(-1, 0, 0, 1, W, 0); x.drawImage(v, 0, 0, W, H); // mirrored selfie view
      S.liveFrame = w;
      if (S.mode === 'both') {
        let lm = null;
        try { const r = S.mpv.detectForVideo(v, performance.now()).faceLandmarks[0]; if (r) lm = r.map(p => ({ x: 1 - p.x, y: p.y, z: p.z })); } catch (e) { console.error(e); }
        if (S.step === 4 && S.bv === undefined) bVec();
        drawRight(w, lm, S.step);
        const key = S.step + (S.haarLive ? 'h' : 'p');
        if (!S.haarLive) {
          if (S.step <= 2) { if (S.leftKey !== key) { S.leftKey = key; cap('#capL', 'Haar paused to keep the camera smooth. Press “Haar live” to run it.'); } put(cL, w); }
          else if (S.leftKey !== key) { S.leftKey = key; drawLeft(w, null, S.step); }
        } else if (t - leftT > 700 && !leftBusy) {
          leftBusy = true; leftT = t; const st = S.step; S.leftKey = key;
          (async () => { try { const boxes = st <= 2 ? await haarBoxes(w).catch(() => null) : null; if (S.live) drawLeft(w, boxes, st); } finally { leftBusy = false; } })();
        }
      } else if (t - leftT > 400 && !leftBusy) {
        leftBusy = true; leftT = t; renderHaar(w).catch(console.error).finally(() => { leftBusy = false; });
      }
    }
    requestAnimationFrame(liveLoop);
  }
  $('#hlive').onclick = () => { S.haarLive = !S.haarLive; S.leftKey = null; $('#hlive').textContent = 'Haar live: ' + (S.haarLive ? 'on' : 'off'); $('#hlive').classList.toggle('on', S.haarLive); if (S.haarLive) msg('Loading OpenCV.js may pause the page for a few seconds the first time.'); };
  $('#cam').onclick = () => S.live ? stopCam() : startCam();
  $('#snap').onclick = async () => { const w = S.liveFrame; if (!w) return; const img = await load(w.toDataURL('image/jpeg')); setImg('A', img, null); };

  (async () => {
    for (const [n, f] of PHOTOS) S.imgs[n] = await load('/img/' + f);
    strip('A'); strip('B');
    S.A = S.imgs.portrait; S.B = S.imgs.pixelated;
    document.querySelector('#stripA img').classList.add('on'); document.querySelector('#stripB img:nth-child(2)').classList.add('on');
    drawSteps();
    if (document.body.classList.contains('lab-on')) render();
  })();
})();
