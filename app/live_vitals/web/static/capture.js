/* Capture client for the CRVSE live_vitals demo.
   Records one clip, uploads it once, and renders the returned reading. */
const $ = id => document.getElementById(id);
const SETTINGS = { width: 640, height: 480, fps: 30, mbps: 6, seconds: 60 };
/* FrankenUI ships only primary, secondary and destructive labels, and secondary
   is the same neutral grey the chips use for "idle" -- a degraded capture would
   have looked identical to a page that had measured nothing. WARN is therefore
   coloured by inline style: Tailwind's runtime CDN does not reliably generate a
   class that only ever appears inside a JavaScript string, so a utility class
   here renders transparent. */
const CHIP = { ACCEPT: 'uk-label-primary', WARN: 'uk-label-secondary',
               REJECT: 'uk-label-destructive', NO_FACE: 'uk-label-secondary' };
const WARN_STYLE = 'background-color:#f59e0b;color:#ffffff;border-color:#f59e0b';
/* Respiratory rate sits behind the server's --rr switch: the page carries its tile only
   when the switch is on, and everything for breathing below waits on that. The prompts
   ask for silence then, and deliberately say nothing about breathing: people breathe
   differently when told their breathing is being watched. */
const RR_ON = !!$('model-rr');
const READY_TEXT = 'get ready — sit still and face the camera'
  + (RR_ON ? ', and don’t talk' : '');
const STILL_TEXT = 'sit still, face the camera' + (RR_ON ? ', don’t talk' : '');

let stream = null, framingTimer = null, lastVerdict = null, capturing = false;

function setChip(el, text, verdict) {
  el.textContent = text;
  el.className = 'uk-label ' + (CHIP[verdict] || 'uk-label-secondary');
  // Cleared explicitly: chips are reused across captures, so a stale warning
  // colour would otherwise persist into a clean reading.
  el.style.cssText = verdict === 'WARN' ? WARN_STYLE : '';
}

function setConfidence(prefix, value) {
  const bar = $(`${prefix}-conf`);
  if (bar) bar.value = Math.round((value || 0) * 100);
  $(`${prefix}-conf-text`).textContent = (value || 0).toFixed(2);
}

function pickMime() {
  return ['video/mp4;codecs=avc1', 'video/webm;codecs=vp9', 'video/webm']
    .find(t => MediaRecorder.isTypeSupported(t)) || '';
}

/* ---------- charts, drawn by FrankenUI's uk-chart (ApexCharts) ----------
   The element is rebuilt rather than mutated: uk-chart reads its options from a
   JSON script child on upgrade, so replacing the element re-initialises it.

   ApexCharts does not inherit MonsterUI colour tokens. Resolve an accessible
   palette from the rendered page background instead of using the light-mode
   colours in every browser. */
function chartPalette() {
  const rgb = (getComputedStyle(document.body).backgroundColor.match(/\d+/g) || [])
    .slice(0, 3).map(Number);
  const dark = rgb.length === 3 && (rgb[0] * 299 + rgb[1] * 587 + rgb[2] * 114) < 128000;
  return dark
    ? { primary: '#60a5fa', pulse: '#2dd4bf', muted: '#64748b', grid: '#243244',
        surface: '#020617', text: '#dbeafe', trend: '#4ade80' }
    : { primary: '#1d4ed8', pulse: '#0f766e', muted: '#94a3b8', grid: '#dbe4ee',
        surface: '#ffffff', text: '#334155', trend: '#15803d' };
}

function drawChart(containerId, opts, emptyMessage) {
  const host = $(containerId);
  if (!opts) {
    host.innerHTML = `<p class="uk-text-muted uk-text-small">${emptyMessage}</p>`;
    return;
  }
  const json = JSON.stringify(opts).replace(/<\/script/gi, '<\\/script');
  host.innerHTML = `<uk-chart><script type="application/json">${json}<\/script></uk-chart>`;
}

function trendOptions(hr, kept, median, secondsPerWindow, starts, fps) {
  if (!hr.length) return null;
  const p = chartPalette();
  // Windows with no cardiac peak are absent from `hr`, so a reading's list position is
  // not its place in the capture: after one drop, index x stride draws every later point
  // a stride early. The server's start frames place each reading where it was measured;
  // index x stride remains only for a payload that predates them.
  const placed = Array.isArray(starts) && starts.length === hr.length && fps > 0;
  const points = hr.map((v, i) => ({
    x: +((placed ? starts[i] / fps : i * secondsPerWindow)).toFixed(1),
    y: +v.toFixed(1)
  }));
  const discrete = hr.map((_, i) => ({
    seriesIndex: 0, dataPointIndex: i, size: 5,
    fillColor: kept[i] ? p.trend : p.surface,
    strokeColor: kept[i] ? p.trend : p.muted
  }));
  const annotations = Number.isFinite(median) ? {
    yaxis: [{
      y: median, borderColor: p.trend, strokeDashArray: 6,
      label: { text: `median ${median.toFixed(1)} bpm`, position: 'left',
               textAnchor: 'start', style: { background: p.trend, color: '#fff' } }
    }]
  } : {};
  return {
    chart: { type: 'line', height: 260, fontFamily: 'inherit',
             toolbar: { show: false }, zoom: { enabled: false },
             animations: { enabled: false }, foreColor: p.text },
    series: [{ name: 'heart rate', data: points }],
    colors: [p.trend],
    stroke: { curve: 'straight', width: 2.5 },
    markers: { size: 0, discrete },
    dataLabels: { enabled: false },
    grid: { borderColor: p.grid, strokeDashArray: 4,
            padding: { left: 10, right: 10 } },
    xaxis: { type: 'numeric', tickAmount: 6, title: { text: 'seconds' },
             labels: { formatter: v => Math.round(v) } },
    yaxis: { title: { text: 'bpm' }, decimalsInFloat: 0, forceNiceScale: true },
    annotations,
    tooltip: { x: { formatter: v => `${Math.round(v)} s` },
               y: { formatter: v => `${v.toFixed(1)} bpm` } }
  };
}

// The diagnostic strip is drawn on the capture's own timeline. The server returns
// every window that found a cardiac peak, clipLen samples each and in the order of
// `starts`, and consecutive windows overlap by half. Each window is drawn from its
// own start until the next one takes over, so every moment appears once, at the
// time it was recorded. A model infers each window separately, so its windows need
// not line up at a join: vertical dividers mark the joins, pale red marks the output
// of windows rejected by the quality gates, and a break in the line is a stretch no
// window with a cardiac peak covered.
const PX_PER_SECOND = 100;

function waveLayout(wave, starts, clipLen) {
  const n = Math.floor(wave.length / clipLen);
  // A payload that predates the start frames is laid end to end, as it used to be.
  const placed = Array.isArray(starts) && starts.length === n && n * clipLen === wave.length;
  const at = placed ? starts : Array.from({ length: n }, (_, i) => i * clipLen);
  return at.map((start, i) => ({
    start, offset: i * clipLen,
    length: i + 1 < n ? Math.max(0, Math.min(clipLen, at[i + 1] - start)) : clipLen
  }));
}

function waveOptions(wave, starts, clipLen, fps, kept) {
  if (!wave.length || !(fps > 0) || !(clipLen > 0)) return null;
  const segments = waveLayout(wave, starts, clipLen);
  if (!segments.length) return null;
  const p = chartPalette();
  const points = [], regions = [];
  segments.forEach((s, i) => {
    for (let k = 0; k < s.length; k++) {
      points.push({ x: +((s.start + k) / fps).toFixed(3), y: +wave[s.offset + k].toFixed(4) });
    }
    const end = s.start + s.length;
    const next = segments[i + 1];
    // A null point breaks the line, so a stretch with no reading is not bridged.
    if (next && next.start > end) points.push({ x: +(end / fps).toFixed(3), y: null });
    if (kept && kept.length === segments.length && !kept[i]) {
      regions.push({
        x: +(s.start / fps).toFixed(2), x2: +(end / fps).toFixed(2),
        fillColor: '#ef4444', opacity: 0.08, borderColor: 'transparent', label: { text: '' }
      });
    }
    if (i > 0) {
      regions.push({ x: +(s.start / fps).toFixed(2), borderColor: p.grid,
                     strokeDashArray: 0, opacity: 1 });
    }
  });
  const last = segments[segments.length - 1];
  // The axis runs to the next whole 5 s with a tick every 5 s. drawChart's JSON
  // round trip drops the label formatter, so round labels need round tick positions.
  const seconds = Math.max(5, Math.ceil((last.start + last.length) / fps / 5) * 5);
  return {
    chart: { type: 'line', height: 220,
             width: Math.max(900, Math.round(seconds * PX_PER_SECOND)),
             fontFamily: 'inherit', toolbar: { show: false },
             zoom: { enabled: false }, animations: { enabled: false }, foreColor: p.text },
    series: [{ name: 'reconstructed BVP', data: points }],
    colors: [p.pulse],
    stroke: { curve: 'straight', width: 1.5, lineCap: 'round' },
    dataLabels: { enabled: false },
    markers: { size: 0 },
    grid: { borderColor: p.grid, strokeDashArray: 0,
            xaxis: { lines: { show: false } }, yaxis: { lines: { show: false } },
            padding: { left: 12, right: 12, top: 0, bottom: 0 } },
    xaxis: { type: 'numeric', tickAmount: seconds / 5, title: { text: 'seconds' },
             min: 0, max: seconds, decimalsInFloat: 0,
             axisTicks: { show: false }, axisBorder: { show: false },
             labels: { formatter: v => Math.round(v) } },
    yaxis: { show: false },
    annotations: { xaxis: regions },
    tooltip: { enabled: false }
  };
}
/* ---------- what the pipeline actually looks at ----------
   The overlay draws the measured regions, not a face mesh. Nothing here tracks
   landmarks per frame, and drawing a mesh would depict a pipeline we do not have:
   the crop is one square box, frozen for the whole capture. */
function drawRoi(box) {
  const video = $('preview'), canvas = $('roi');
  if (!canvas || !video.videoWidth) return;
  if (canvas.width !== video.videoWidth) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!box) return;

  ctx.lineWidth = Math.max(2, canvas.width / 320);
  ctx.strokeStyle = 'rgba(59,130,246,0.95)';
  ctx.strokeRect(box[0] * canvas.width, box[1] * canvas.height,
                 (box[2] - box[0]) * canvas.width,
                 (box[3] - box[1]) * canvas.height);
  if (RR_ON) {
    // The band read for breathing: every row below the box, across the whole frame.
    const top = Math.min(Math.max(box[3], 0), 1) * canvas.height;
    ctx.fillStyle = 'rgba(16,185,129,0.18)';
    ctx.fillRect(0, top, canvas.width, canvas.height - top);
  }
}

/* ---------- live framing guidance ---------- */
async function checkFraming() {
  if (!stream) return;
  const video = $('preview');
  if (!video.videoWidth) return;
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  const blob = await new Promise(r => canvas.toBlob(r, 'image/jpeg', 0.7));
  const body = new FormData();
  body.append('frame', blob, 'frame.jpg');
  try {
    const d = await (await fetch('/api/framing', { method: 'POST', body })).json();
    if (!d.ok) return;
    // A poll already in flight when a capture starts resolves during the
    // countdown, and would re-enable the record button below -- letting a second
    // MediaRecorder start on the same stream. clearInterval stops the next poll,
    // never the one already waiting on the network.
    if (capturing) return;
    lastVerdict = d.verdict;
    const text = d.verdict === 'NO_FACE' ? 'no face'
      : d.verdict + (d.notes && d.notes.length ? ' — ' + d.notes[0] : '');
    setChip($('framing-chip'), text, d.verdict);
    drawRoi(d.box);
    if (RR_ON) {
      const chest = d.verdict === 'NO_FACE' ? null : d.chest_in_view;
      setChip($('chest-chip'), chest == null ? 'chest not checked'
        : chest ? 'chest in view' : 'too little chest in view',
        chest == null ? 'NO_FACE' : chest ? 'ACCEPT' : 'WARN');
    }
    $('record').disabled = (d.verdict === 'REJECT' || d.verdict === 'NO_FACE');
  } catch (_) { /* transient failures are not worth surfacing */ }
}

/* ---------- camera ---------- */
$('start').onclick = async () => {
  const start = $('start');
  start.disabled = true;
  try {
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { width: { ideal: SETTINGS.width }, height: { ideal: SETTINGS.height },
               frameRate: { ideal: SETTINGS.fps }, facingMode: 'user' }
    });
    $('preview').srcObject = stream;
    const s = stream.getVideoTracks()[0].getSettings();
    $('fps-chip').textContent = `${s.width}x${s.height} @ ${s.frameRate || '?'}`;
    $('state').textContent = 'camera live - check framing, then capture';
    clearInterval(framingTimer);
    framingTimer = setInterval(checkFraming, 1000);
    checkFraming();
  } catch (err) {
    stream = null;
    drawRoi(null);
    setChip($('framing-chip'), 'camera unavailable', 'REJECT');
    $('state').textContent = `Could not start the camera: ${err.message || err}`;
  } finally {
    start.disabled = false;
  }
};

/* ---------- capture stage feedback ----------
   A phone shows only the video; the state line and the results sit below the
   fold. Each stage of a capture is therefore announced over the camera view. */
// Named defensively: the page already carries a global `sleep` from the
// MonsterUI headers, and a bare top-level `const sleep` throws on load,
// which silently kills every handler in this file.
const captureDelay = ms => new Promise(resolve => setTimeout(resolve, ms));
const SPINNER = '<div class="h-12 w-12 animate-spin rounded-full '
              + 'border-4 border-white/30 border-t-white"></div>';

/* Visibility is set inline, not through the `hidden` attribute. `hidden` maps to
   a user-agent `display:none`, which any class-set display overrides -- and this
   element carries Tailwind's `flex`. Setting `hidden` therefore left the last
   countdown digit on screen through the whole recording, and the spinner on
   screen after the results had rendered. The HUD below has no display utility so
   `hidden` did work there, which is why only this one misbehaved. */
function stage(big, message) {
  const el = $('stage');
  if (big === null) { el.style.display = 'none'; return; }
  $('stage-big').innerHTML = big;
  $('stage-msg').textContent = message || '';
  el.style.display = 'flex';
}

function recordingHud(on, left, total) {
  $('rec-hud').style.display = on ? 'block' : 'none';
  if (!on) return;
  $('rec-pill').textContent = `\u25CF ${left}s`;
  $('rec-fill').style.width = `${(100 * (total - left)) / total}%`;
}

/* Android vibrates, iOS ignores this silently. Wrapped because some browsers
   throw rather than no-op when the page has never been interacted with. */
function buzz(pattern) {
  if (navigator.vibrate) { try { navigator.vibrate(pattern); } catch (_) {} }
}

/* ---------- capture and analyse ---------- */
/* The screen has to stay on through the countdown, the minute of recording and the
   analysis: a phone that dims and locks part-way stops the camera and cuts the capture
   short. Resolves to the lock, or to null where the browser lacks the API or refuses. */
function holdScreenOn() {
  if (!('wakeLock' in navigator)) return Promise.resolve(null);
  return navigator.wakeLock.request('screen').catch(() => null);
}

$('record').onclick = async () => {
  if (!stream || capturing) return;
  capturing = true;
  $('record').disabled = true;
  // Restarting the camera mid-capture would end the recording and upload a fragment.
  $('start').disabled = true;
  const screenLock = holdScreenOn();

  // Framing guidance stops for the whole capture, countdown included. Polling it
  // competes with the encoder for CPU, and dropped frames would violate the rate
  // contract the reading depends on. The box is frozen by now in any case.
  clearInterval(framingTimer);
  // The last reading leaves the screen now, so it never sits beside a capture it did
  // not come from.
  clearResults('Waiting for this capture.', 'capturing');
  $('state').textContent = READY_TEXT;

  let rec = null, tick = null, left = SETTINGS.seconds;
  let finished = false, aborted = false, stopping = false;

  // Returns the page to a usable state exactly once, however the capture ended: the
  // countdown timer stopped, the framing poll restarted once, buttons and screen released.
  const finish = () => {
    if (finished) return;
    finished = true;
    clearInterval(tick);
    stage(null);
    recordingHud(false);
    screenLock.then(lock => lock && lock.release().catch(() => {}));
    capturing = false;
    $('record').disabled = false;
    $('start').disabled = false;
    clearInterval(framingTimer);
    framingTimer = setInterval(checkFraming, 1000);
  };

  // Ends a capture that cannot produce a reading, and says why. Without it a browser
  // that cannot build a MediaRecorder left the button disabled and the framing poll
  // stopped, with nothing on screen saying why -- dead until reload. Whatever was
  // recorded is discarded, never analysed as if it were the whole capture.
  const abort = message => {
    aborted = true;
    if (rec && rec.state !== 'inactive') {
      try { rec.stop(); } catch (_) { /* already stopping */ }
    }
    finish();
    clearResults('No reading for this capture.', 'no reading', 'REJECT');
    $('state').textContent = message;
  };

  const mime = pickMime();
  if (!mime) {
    abort('This browser cannot record video in a format the server can read.');
    return;
  }

  // The countdown is not only politeness: it gives the subject time to settle and
  // look at the lens, and lets exposure and white balance stabilise before the
  // seconds that actually get measured.
  for (let n = 3; n > 0; n--) {
    stage(n, READY_TEXT);
    buzz(60);
    await captureDelay(1000);
  }
  stage(null);

  const chunks = [];
  try {
    rec = new MediaRecorder(stream,
      { mimeType: mime, videoBitsPerSecond: SETTINGS.mbps * 1e6 });
  } catch (err) {
    abort(`Could not start the recorder: ${err.message || err}`);
    return;
  }

  // A recorder that fails still fires stop, with whatever it had recorded.
  rec.onerror = event => abort('Recording failed: '
    + ((event.error && event.error.message) || 'unknown recorder error'));
  rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  rec.onstop = async () => {
    if (aborted) return;
    // Only the countdown stops the recorder. A stop it did not ask for means the camera
    // ended: unplugged, taken by another application, or the page hidden on a phone.
    if (!stopping) {
      abort(`Recording stopped after ${SETTINGS.seconds - left} s because the camera `
        + 'stopped delivering. Nothing was analysed; capture again.');
      return;
    }
    recordingHud(false);
    buzz([80, 60, 80]);
    stage(SPINNER, 'Recording complete \u2014 analysing, this takes a moment');
    clearResults('Analysing this capture.', 'analysing');
    $('state').textContent = 'analysing…';
    const ext = mime.startsWith('video/mp4') ? 'mp4' : 'webm';
    const body = new FormData();
    body.append('video', new Blob(chunks, { type: mime }), `capture.${ext}`);
    body.append('model', $('model').value);
    // What the browser negotiated, which the server cannot otherwise observe:
    // the container MediaRecorder settled on, and the camera settings actually
    // granted against those requested. Only read by the terminal report.
    const track = stream && stream.getVideoTracks()[0];
    const got = track ? track.getSettings() : {};
    body.append('client', JSON.stringify({
      ua: navigator.userAgent, mime: mime,
      width: got.width, height: got.height, frameRate: got.frameRate,
      requested: SETTINGS
    }));
    try {
      render(await (await fetch('/api/analyze', { method: 'POST', body })).json());
    } catch (err) {
      clearResults('No reading for this capture.', 'error', 'REJECT');
      $('state').textContent = 'analysis failed: ' + err;
    }
    finish();
    // The reading is below the fold on a phone, so bring it into view rather
    // than leaving the user looking at their own face wondering if it finished.
    $('model-hr').scrollIntoView({ behavior: 'smooth', block: 'center' });
  };

  try {
    rec.start();
  } catch (err) {
    abort(`Could not start the recorder: ${err.message || err}`);
    return;
  }
  buzz(120);
  recordingHud(true, left, SETTINGS.seconds);
  $('state').textContent = `capturing ${left}s — ${STILL_TEXT}`;
  tick = setInterval(() => {
    left -= 1;
    recordingHud(true, left, SETTINGS.seconds);
    $('state').textContent = `capturing ${left}s — ${STILL_TEXT}`;
    if (left <= 0) {
      clearInterval(tick);
      // A recorder that already stopped on its own is left for onstop to report.
      if (rec.state !== 'inactive') {
        stopping = true;
        rec.stop();
      }
    }
  }, 1000);
};

/* ---------- rendering ---------- */
let lastResult = null;

/* Puts every result panel back to an empty state. A capture clears them when it starts,
   so a reading never sits on screen beside a capture it did not come from, and a capture
   that ends without a reading leaves them saying so. */
function clearResults(message, chipText, verdict) {
  lastResult = null;
  const hero = $('model-hr');
  hero.textContent = '—';
  hero.classList.add('text-muted-foreground');
  $('model-hr-note').textContent = message;
  ['model-status', 'quality-chip', 'trend-chip', 'diag-chip', 'spec-status']
    .forEach(id => setChip($(id), chipText, verdict));
  const bar = $('model-conf');
  if (bar) bar.value = 0;
  $('model-conf-text').textContent = '—';
  ['stat-windows', 'stat-spread', 'stat-rate', 'spec-hr']
    .forEach(id => { $(id).textContent = '—'; });
  $('spec-hr').classList.add('text-muted-foreground');
  ['trend', 'diag-quality', 'diag-gates', 'diag-windows', 'diag-spectral', 'diag-wave']
    .forEach(id => drawChart(id, null, message));
  if (RR_ON) {
    const rr = $('model-rr');
    rr.textContent = '—';
    rr.classList.add('text-muted-foreground');
    $('model-rr-note').textContent = message;
    setChip($('rr-status'), chipText, verdict);
    $('stat-rr-b').textContent = '—';
    ['diag-rr', 'diag-rr-wave'].forEach(id => drawChart(id, null, message));
  }
}

/* The words the chips and the tile give for a reading's status; the codes themselves stay
   in Diagnostics. */
const STATUS_WORDS = {
  ok: 'ok', degraded_capture: 'degraded', unstable: 'unstable',
  insufficient_quality: 'too few clean windows', no_estimate: 'no pulse found',
  insufficient_frames: 'too short', capture_rejected: 'capture refused',
  no_face: 'no face found'
};
const statusWords = status => STATUS_WORDS[status] || status || 'no reading';
/* The tile's note for a refusal that did not come from the window gates. */
const REFUSAL_NOTE = {
  capture_rejected: 'the capture was refused before analysis',
  insufficient_frames: 'the capture was too short',
  no_face: 'no face was found in the capture'
};

/* Why a capture produced no value, in the terms of the gate that refused it. */
function refusalReason(d) {
  const q = d.quality || {};
  switch (d.status) {
    case 'capture_rejected':
      return (q.reasons && q.reasons.length) ? q.reasons.join('; ')
        : 'the capture gates refused it';
    case 'insufficient_frames':
      return `the capture was too short (${d.message})`;
    case 'no_face':
      return 'no face was found in the capture';
    case 'no_estimate':
      return 'no analysis window found a cardiac peak';
    case 'insufficient_quality': {
      // Too few windows survived, or too small a share of them. When every window
      // survived there were simply too few: the capture was too short.
      const kept = d.n_windows ?? 0, total = d.n_total ?? 0;
      return kept === total
        ? `the capture was too short (only ${total} analysis `
          + `window${total === 1 ? '' : 's'})`
        : `only ${kept} of ${total} analysis windows passed the quality gates; `
          + 'more light on the face usually helps';
    }
    default:
      return d.status || d.message || 'unknown';
  }
}

/* A chart drawn inside a collapsed accordion measures zero width and comes out
   blank, so the waveform is drawn on demand and redrawn whenever the panel is
   opened. */
function drawWaveform() {
  const d = lastResult;
  if (!d) return;
  const fps = (d.quality && d.quality.effective_fps) || 30;
  $('diag-wave-note').textContent =
    "Drawn on the capture's own timeline at about 100 px per second, so individual beats are legible " +
    '— scroll sideways to read the whole strip. Analysis windows overlap by half; each is drawn from ' +
    'its start until the next one takes over, and the vertical lines mark those joins. Pale red ' +
    'stretches were rejected by the quality gates; a break in the line is where no window found a ' +
    'cardiac peak.';
  drawChart('diag-wave',
            waveOptions(d.waveform || [], d.window_start || [], d.clip_len || 160, fps,
                        d.window_kept || []),
            'No waveform: the model produced no output for this capture.');
  if (RR_ON) {
    drawChart('diag-rr-wave', d.breathing ? breathingOptions(d.breathing) : null,
              'No trace: there was no breathing reading.');
  }
}

document.addEventListener('click', event => {
  if (event.target.closest('.uk-accordion-title')) setTimeout(drawWaveform, 400);
});


/* Agreement between the neural and classical estimates. ANSI/AAMI EC13 allows a
   heart-rate meter an error of 10% or 5 bpm, whichever is greater. The fixed 5 bpm
   here is that floor, so it stays within the standard's tolerance at any rate. */
const AGREEMENT_BPM = 5;

function renderCrossCheck(d) {
  const spec = d.spectral;
  const hr = $('spec-hr');
  if (!spec) {
    // A refused capture never reaches the estimators, so there is nothing to compare.
    hr.textContent = '—';
    hr.classList.add('text-muted-foreground');
    setChip($('spec-status'), 'not run');
    return;
  }
  hr.textContent = spec.value == null ? '—' : spec.value.toFixed(1);
  hr.classList.toggle('text-muted-foreground', spec.value == null);

  const gap = (spec.value != null && d.value != null)
    ? Math.abs(spec.value - d.value) : null;
  const label = spec.value == null ? statusWords(spec.status)
    : gap == null ? spec.method
    : `${spec.method} · ${gap.toFixed(1)} bpm apart`;
  setChip($('spec-status'), label,
          spec.value == null ? 'REJECT'
          : gap == null ? 'WARN'
          : gap <= AGREEMENT_BPM ? 'ACCEPT' : 'WARN');
}

function renderSpectralDiagnostics(d) {
  const host = $('diag-spectral'), spec = d.spectral;
  if (!spec || !spec.method_hr || !Object.keys(spec.method_hr).length) {
    host.innerHTML = '<p class="uk-text-muted uk-text-small">'
      + 'No classical cross-check ran for this capture.</p>';
    return;
  }
  const rows = Object.entries(spec.method_hr).map(([name, m]) => {
    const gap = (m.hr != null && d.value != null) ? m.hr - d.value : null;
    const reported = name === spec.method;
    return `<tr class="${m.hr == null ? 'text-gray-400' : ''}">
      <td class="pr-6">${name}${reported ? ' &middot; reported' : ''}</td>
      <td class="pr-6">${m.hr == null ? (m.status || 'no reading') : m.hr.toFixed(1)}</td>
      <td class="pr-6">${m.n_total ? `${m.n_windows} / ${m.n_total}` : '\u2014'}</td>
      <td>${gap == null ? '\u2014' : (gap >= 0 ? '+' : '') + gap.toFixed(1)}</td></tr>`;
  }).join('');

  /* POS and CHROM are two projections of one colour trace, so they normally track
     each other closely. Their separation is the honest measure of whether the
     classical path worked at all on this capture. */
  const pos = spec.method_hr.pos, chrom = spec.method_hr.chrom;
  const spread = (pos && chrom && pos.hr != null && chrom.hr != null)
    ? Math.abs(pos.hr - chrom.hr) : null;
  const verdict = spread == null
    ? 'POS and CHROM did not both produce a reading, so the classical path is '
      + 'unverified on this capture.'
    : spread <= AGREEMENT_BPM
      ? `POS and CHROM agree to ${spread.toFixed(1)} bpm. Two colour methods agreeing `
        + 'does not show that a pulse is present.'
      : `POS and CHROM differ by ${spread.toFixed(1)} bpm — the classical path is `
        + 'unreliable here and its agreement with the model would be coincidence.';

  host.innerHTML =
    `<table class="uk-table uk-table-small uk-table-divider text-sm"><thead><tr class="text-left">
       <th class="pr-6">method</th><th class="pr-6">HR</th>
       <th class="pr-6">windows</th><th>vs model</th></tr></thead><tbody>${rows}</tbody></table>`
    + `<p class="uk-text-muted uk-text-small pt-2">${verdict}</p>`;
}

/* A list of figures for Diagnostics. A refused capture carries no window figures; they
   read as a dash, not "undefined". */
function formatStats(entries) {
  return `<dl class="grid grid-cols-[auto_1fr] gap-x-5 gap-y-1 text-xs">` +
    entries.map(([key, value]) => `<dt class="text-muted-foreground">${key}</dt>` +
      `<dd class="font-medium tabular-nums">${value == null ? '—'
        : Array.isArray(value) ? value.join('; ') : value}</dd>`)
      .join('') + '</dl>';
}

/* ---------- breathing, behind --rr ----------
   The value is shown in whole breaths/min, and no colour ever depends on it: the chip says
   whether a reading was given, qualified or refused, as heart rate's chip does. */
const RR_STATUS = { ok: ['ok', 'ACCEPT'], indicative: ['indicative', 'WARN'],
                    no_reading: ['no reading', 'REJECT'] };

/* `given` holds the reasons the state line has already given for heart rate. */
function breathingSentence(b, given = []) {
  const reasons = (b.reasons || []).join('; ');
  if (b.value == null) {
    const own = (b.reasons || []).filter(reason => !given.includes(reason));
    if (b.reasons && b.reasons.length && !own.length) return 'No breathing reading either.';
    return `No breathing reading: ${own.join('; ') || 'it was not read'}.`;
  }
  return `Breathing ${b.value} br/min`
    + (b.status === 'indicative' ? ` (indicative: ${reasons})` : '') + '.';
}

function breathingOptions(b) {
  if (!b.trace || !b.trace.length || !(b.fs > 0)) return null;
  const p = chartPalette();
  return {
    chart: { type: 'line', height: 200, fontFamily: 'inherit', toolbar: { show: false },
             zoom: { enabled: false }, animations: { enabled: false }, foreColor: p.text },
    series: [{ name: 'chosen component',
               data: b.trace.map((v, i) => ({ x: +(i / b.fs).toFixed(2), y: v })) }],
    colors: [p.primary],
    stroke: { curve: 'straight', width: 1.5 },
    dataLabels: { enabled: false },
    markers: { size: 0 },
    grid: { borderColor: p.grid, strokeDashArray: 4 },
    xaxis: { type: 'numeric', tickAmount: 6, title: { text: 'seconds' } },
    yaxis: { show: false },
    tooltip: { enabled: false }
  };
}

function renderBreathing(b) {
  const hero = $('model-rr');
  if (!b) {
    // No breathing reading came back at all, as when no face was found.
    hero.textContent = '—';
    hero.classList.add('text-muted-foreground');
    setChip($('rr-status'), ...RR_STATUS.no_reading);
    $('model-rr-note').textContent = 'no breathing reading';
    $('stat-rr-b').textContent = '—';
    return;
  }
  const [text, level] = RR_STATUS[b.status] || RR_STATUS.no_reading;
  setChip($('rr-status'), text, level);
  hero.textContent = b.value == null ? '—' : String(b.value);
  hero.classList.toggle('text-muted-foreground', b.value == null);
  $('model-rr-note').textContent = b.value == null ? 'no breathing reading'
    : b.status === 'ok' ? 'experimental · torso motion · seated and still'
    : 'experimental — treat as indicative';
  $('stat-rr-b').textContent = b.b_rate_bpm == null ? '—'
    : `B ${b.b_rate_bpm.toFixed(1)} br/min · ${b.agree ? 'agrees with A' : 'differs from A'}`;
  $('diag-rr').innerHTML = formatStats([
    ['status', b.status],
    ['reasons', b.reasons && b.reasons.length ? b.reasons : null],
    ['readout A', b.rate_bpm == null ? null : `${b.rate_bpm.toFixed(2)} br/min`],
    ['concentration', b.share == null ? null : b.share.toFixed(3)],
    ['component', b.component],
    ['torso rows', `${b.rows} (${Math.round((b.rows_share || 0) * 100)}% of the height)`],
    ['averaged rate', b.fs == null ? null : `${b.fs} fps, blocks of ${b.block}`],
    ['seconds', b.seconds],
    ['readout B', b.b_rate_bpm == null ? null : `${b.b_rate_bpm.toFixed(2)} br/min`],
    ['A and B', b.agree == null ? null
      : b.agree ? 'within 2 br/min' : 'more than 2 br/min apart']
  ]);
}

function render(d) {
  if (!d.ok) {
    clearResults('No reading for this capture.', 'error', 'REJECT');
    $('state').textContent = 'error: ' + d.message;
    return;
  }
  lastResult = d;

  const hero = $('model-hr'), q = d.quality || {};
  // A flagged capture qualifies a reading; a refused one has no reading to qualify.
  const captureFlagged = q.verdict === 'WARN';
  let level = d.value == null ? 'REJECT'
    : (d.status === 'ok' ? 'ACCEPT'
       : (d.status === 'insufficient_quality' ? 'REJECT' : 'WARN'));
  if (level === 'ACCEPT' && captureFlagged) level = 'WARN';
  const statusText = statusWords(d.status) + (captureFlagged ? ' · capture flagged' : '');

  setChip($('model-status'), statusText, level);
  setChip($('quality-chip'), statusText, level);
  setChip($('trend-chip'), `${d.n_windows ?? 0}/${d.n_total ?? 0} windows`, level);
  setChip($('diag-chip'), statusText, level);
  // A capture refused before analysis carries no confidence; the bar stays cleared.
  if (d.confidence != null) setConfidence('model', d.confidence);

  // The state line gives the reason behind the verdict: the gate that refused the
  // capture, or the one that qualified the reading. Informational notes, such as a
  // container's rate, stay in Diagnostics.
  if (d.value == null) {
    hero.textContent = '—';
    hero.classList.add('text-muted-foreground');
    $('model-hr-note').textContent = REFUSAL_NOTE[d.status] || 'refused by the quality gates';
    $('state').textContent = `No reading: ${refusalReason(d)}. Open Diagnostics for the details.`;
  } else {
    hero.textContent = d.value.toFixed(1);
    hero.classList.remove('text-muted-foreground');
    $('model-hr-note').textContent =
      d.status === 'ok' ? 'model estimate' : 'model estimate — treat as indicative';
    $('state').textContent = `Reading complete — ${d.value.toFixed(1)} ${d.unit}.`
      + ((q.reasons && q.reasons.length) ? ` ${q.reasons.join('; ')}.` : '');
  }
  if (RR_ON) {
    renderBreathing(d.breathing);
    // Breathing shares the face checks and the motion gate with heart rate, so a capture
    // they refuse would otherwise give the same reason twice.
    const given = d.value != null ? []
      : (d.status === 'capture_rejected' && q.reasons && q.reasons.length) ? q.reasons
      : [refusalReason(d)];
    if (d.breathing) $('state').textContent += ` ${breathingSentence(d.breathing, given)}`;
  }

  $('stat-windows').textContent = `${d.n_windows ?? 0} / ${d.n_total ?? 0}`;
  $('stat-spread').textContent =
    d.spread_bpm == null ? '—' : `${d.spread_bpm.toFixed(1)} bpm`;
  $('stat-rate').textContent =
    q.effective_fps ? `${q.effective_fps.toFixed(1)} fps` : '—';

  const fps = (d.quality && d.quality.effective_fps) || 30;
  // Seconds between window starts, from the server's own WINDOW_STRIDE. Inferring
  // it from the frame count put the trend axis about 8% long.
  const stride = (d.window_stride || 80) / fps;
  drawChart('trend',
            trendOptions(d.window_hr || [], d.window_kept || [], d.value, stride,
                         d.window_start || [], fps),
            'No windows to plot.');
  drawWaveform();

  $('diag-quality').innerHTML = formatStats(Object.entries(q));
  $('diag-gates').innerHTML = formatStats([
    ['usable fraction', d.usable_fraction],
    ['windows kept', `${d.n_windows ?? '—'} / ${d.n_total ?? '—'}`],
    ['no cardiac peak', `${d.n_no_peak ?? 0} windows`],
    ['IQR spread', d.spread_bpm == null ? '—' : `${d.spread_bpm} bpm`],
    ['status', d.status]
  ]);
  renderCrossCheck(d);
  renderSpectralDiagnostics(d);
  const rows = (d.window_hr || []).map((hr, i) =>
    `<tr class="${d.window_kept[i] ? '' : 'text-gray-400'}">
       <td class="pr-6">${i}</td><td class="pr-6">${hr.toFixed(2)}</td>
       <td class="pr-6">${(d.window_confidence[i] ?? 0).toFixed(3)}</td>
       <td>${d.window_kept[i] ? 'kept' : 'dropped'}</td></tr>`).join('');
  $('diag-windows').innerHTML = rows
    ? `<table class="uk-table uk-table-small uk-table-divider text-sm"><thead><tr class="text-left">
       <th class="pr-6">#</th><th class="pr-6">HR</th>
       <th class="pr-6">conf</th><th>gate</th></tr></thead><tbody>${rows}</tbody></table>`
    : '<p class="uk-text-muted uk-text-small">No analysis windows for this capture.</p>';
}