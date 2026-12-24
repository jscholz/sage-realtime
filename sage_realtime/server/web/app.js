// The page: microphone (and optionally camera) in, speech out, and a running
// transcript of both sides plus whatever the model asked the backend.
'use strict';
const $ = id => document.getElementById(id);
const token = new URLSearchParams(location.hash.slice(1)).get('token')
  || new URLSearchParams(location.search).get('token');
if (token) {
  const url = new URL(location.href);
  url.searchParams.delete('token');
  url.hash = '';
  history.replaceState(null, '', url);
}
function openSocket(url) {
  if (!token) return new WebSocket(url);
  const encoded = btoa(String.fromCharCode(...new TextEncoder().encode(token)))
    .replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/, '');
  return new WebSocket(url, ['sage.v1', 'sage.auth.' + encoded]);
}

let ws = null, ctx = null, mic = null, cam = null, node = null, health = null;
let epoch = 0, nextPlay = 0, lastPiece = 0, players = [], seq = 0, sent = 0, done = 0;
let startedAt = 0, bubble = null, worst = 0, live = false, note = null, noteAt = 0, tick = null;
const asks = new Map(), yours = new Map();
let youNow = null, held = null, stats = {}, quiet = false;

// ---- small helpers ----------------------------------------------------------
const clock = () => { const s = startedAt ? (performance.now() - startedAt) / 1000 : 0; return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`; };
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
function add(node) { const log = $('log'); const w = $('welcome'); if (w) w.remove(); const stick = log.scrollHeight - log.scrollTop - log.clientHeight < 80; log.appendChild(node); if (stick) log.scrollTop = log.scrollHeight; return node; }
function row(who, text, cls) { const r = el('div', `row ${who}`); const b = el('div', `bubble ${cls || ''}`, text); r.append(el('div', 'meta', `${who === 'you' ? 'You' : 'Model'} · ${clock()}`), b); add(r); return { r, b }; }
function pill(text, kind) { const p = $('pill'); p.textContent = text; p.className = `pill ${kind}`; }
function state(text) { $('state').textContent = text; }
function orb(text, cls) { $('orbText').textContent = text; $('orb').className = `orb ${cls || ''}`; }
function facts(rows) { const dl = $('facts'); dl.replaceChildren(); for (const [k, v] of rows) { if (v === undefined || v === null || v === '') continue; dl.append(el('dt', '', k), el('dd', '', String(v))); } }
const b64 = bytes => { let s = ''; for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000)); return btoa(s); };
const unb64 = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));

// ---- settings (remembered in this browser) --------------------------------------
const SETTINGS = ['tail', 'frameEvery', 'micSelect', 'camSelect', 'voice'], CHECKS = ['raw', 'aec', 'ns', 'agc', 'camera', 'nudge', 'echo', 'barge', 'supervisor', 'record'];
function stored() {
  try {
    const current = localStorage.getItem('sage-settings');
    if (current !== null) return JSON.parse(current);
    const legacy = localStorage.getItem('duplex-settings');
    if (legacy === null) return {};
    const settings = JSON.parse(legacy);
    localStorage.setItem('sage-settings', legacy);
    localStorage.removeItem('duplex-settings');
    return settings;
  } catch { return {}; }
}
function saveSettings() { const s = {}; for (const id of SETTINGS) s[id] = $(id).value; for (const id of CHECKS) s[id] = $(id).checked; if (checksChosen) s.answerChecks = $('answerChecks').checked; try { localStorage.setItem('sage-settings', JSON.stringify(s)); } catch (e) {} }
function loadSettings() {
  const s = stored();
  for (const id of SETTINGS) if (s[id] !== undefined && [...$(id).options].some(o => o.value === s[id])) $(id).value = s[id];
  for (const id of CHECKS) if (s[id] !== undefined) $(id).checked = s[id];
  if (typeof s.answerChecks === 'boolean') $('answerChecks').checked = s.answerChecks;
}
// Sent only once chosen here. Otherwise the server setting and speech mode decide. The key is new, so a value
// saved under the old name (careful checks, on by default) does not turn checks on.
let checksChosen = typeof stored().answerChecks === 'boolean';
$('answerChecks').addEventListener('change', () => { checksChosen = true; saveSettings(); });
for (const id of [...SETTINGS, ...CHECKS]) $(id).addEventListener('change', saveSettings);
$('record').addEventListener('change', () => { if (health) $('notice').textContent = $('record').checked ? `Logging is on: audio of both sides${health.limits.keep_frames ? ', camera frames' : ''} and the transcript are kept on the server for ${health.limits.keep_recordings_days} days.` : 'Nothing from this conversation is kept on the server.'; showFacts(); });

async function listDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  const saved = stored();
  const devices = await navigator.mediaDevices.enumerateDevices();
  for (const [kind, id, label] of [['audioinput', 'micSelect', 'Default microphone'], ['videoinput', 'camSelect', 'Default camera']]) {
    const select = $(id), current = select.value || saved[id] || '';
    select.replaceChildren(new Option(label, ''));
    devices.filter(d => d.kind === kind && d.deviceId && d.deviceId !== 'default').forEach((d, i) => select.add(new Option(d.label || `${kind === 'audioinput' ? 'Microphone' : 'Camera'} ${i + 1}`, d.deviceId)));
    if ([...select.options].some(o => o.value === current)) select.value = current;
  }
}
if (navigator.mediaDevices) navigator.mediaDevices.addEventListener('devicechange', listDevices);

// ---- service status ---------------------------------------------------------
function showFacts() {
  const r = health && health.runtime;
  facts([
    ['Service', health ? health.name : ''],
    ['Runs on', r && r.gpu],
    ['Language model', r && `${r.language_model_bits}-bit`],
    ['Our own code', r && r.ours.join(', ')],
    ['Not ours yet', r && r.original.join(', ')],
    ['Backend LLM', health && (health.backend?.model || 'off')],
    ['Supervisor', health && (health.supervisor ? 'on: the backend LLM reads the transcript and can step in' : 'off')],
    ['Your words on screen', health && (health.transcribes_listener ? 'transcribed on the server; the voice model itself never sees this text' : 'not transcribed')],
    ['Logging', health && ($('record').checked ? `on: kept ${health.limits.keep_recordings_days} days` : 'off: nothing is kept')],
    ['Session', stats.session],
    ['Compute per second of audio', stats.last !== undefined ? `${stats.last.toFixed(2)} s (worst ${worst.toFixed(2)} s)` : ''],
    ['Remembered', stats.context !== undefined ? `${stats.context} tokens${stats.forgotten ? `, ${stats.forgotten} forgotten` : ''}` : ''],
    ['Camera frames seen', stats.frames || ''],
    ['Playback gaps', stats.gaps ? `${stats.gaps}` : ''],
  ]);
}
// ---- precision (16 / 8 bits): reloads the model on the server -------------------
let precisionBusy = false;
function showPrecision() {
  const row = $('precisionRow'), sel = $('precision');
  row.hidden = !(health && health.precision_switch);
  if (row.hidden || precisionBusy) return;
  const bits = health.runtime && health.runtime.language_model_bits;
  if (bits) sel.value = String(bits);
  sel.disabled = live || !health.ready || (health.conversations || 0) > 0;
  sel.title = sel.disabled && (health.conversations || 0) > 0 ? 'Someone is talking to it right now.' : '';
}
$('precision').addEventListener('change', async () => {
  const sel = $('precision'), note = $('precisionNote'), bits = Number(sel.value);
  precisionBusy = true; sel.disabled = true;
  note.textContent = `Reloading the model at ${bits} bits…`;
  try {
    const r = await (await fetch('api/precision', { method: 'POST', headers: { 'Content-Type': 'application/json', ...(token && { Authorization: 'Bearer ' + token }) }, body: JSON.stringify({ bits }) })).json();
    note.textContent = r.ok ? (r.changed ? `Now running at ${bits} bits.` : `Already at ${bits} bits.`) : (r.error || 'Could not switch.');
  } catch (e) { note.textContent = 'Could not switch: the service did not answer.'; }
  precisionBusy = false; poll();
});
async function poll() {
  try {
    health = await (await fetch('api/health', { cache: 'no-store' })).json();
    if (!checksChosen) $('answerChecks').checked = health.checks ?? !!health.wake_names;
    if (health && health.max_conversations) $('load').textContent = `${health.conversations || 0} of ${health.max_conversations} in use` + (health.load && health.load.busy !== undefined ? ` · GPU ${Math.round(health.load.busy * 100)}% busy` : '');
    $('name').textContent = health.name; document.title = health.name;
    showPrecision();
    $('cameraSwitch').hidden = !health.camera; $('camRow').hidden = !health.camera;
    if (!live) {
      if (!health.ready || health.reloading) { pill('Starting', 'wait'); state(health.reloading ? 'Switching the model’s precision…' : 'The service is loading its models…'); $('talk').disabled = true; orb('…', 'idle'); }
      else if (health.busy && Date.now() - noteAt < 6000) { pill('Ready', 'ok'); state(note); $('talk').disabled = true; orb('Ready', 'idle'); }
      else if (health.busy) { pill('In use', 'wait'); state(health.busy_reason === 'memory' ? 'Its GPU’s memory is taken by other work right now. Try again in a while.' : health.busy_reason === 'loaded' ? `It is at capacity (${health.conversations || 1} conversations are using all of its GPU). Try again in a moment.` : `It is in use (${health.conversations || 1} of ${health.max_conversations || 1} conversations). Try again in a moment.`); $('talk').disabled = true; orb('In use', 'idle'); }
      else { pill('Ready', 'ok'); state(note || 'Ready when you are.'); $('talk').disabled = false; orb('Ready', 'idle'); }
      $('notice').textContent = $('record').checked
        ? `Logging is on: audio of both sides${health.limits.keep_frames ? ', camera frames' : ''} and the transcript are kept on the server for ${health.limits.keep_recordings_days} days.`
        : 'Nothing from this conversation is kept on the server.';
    }
  } catch (e) { health = null; if (!live) { pill('Offline', 'bad'); state('The service is not answering.'); $('talk').disabled = true; orb('Offline', 'idle'); } }
  if (health && health.voices && $('voice').options.length <= 1) {
    for (const v of health.voices) { const o = document.createElement('option'); o.value = v; o.textContent = v[0].toUpperCase() + v.slice(1); $('voice').append(o); }
    $('voice').options[0].textContent = `Default (${health.voice})`;
    loadSettings();
  }
  showFacts();
}
if (window.matchMedia('(max-width: 820px)').matches) document.querySelectorAll('aside details[open]').forEach(d => d.open = false);   // phones: the welcome text first
loadSettings(); listDevices().then(loadSettings);
setInterval(poll, 3000); poll();

// ---- playing what the model says -----------------------------------------------
// Pieces of a reply arrive about a second apart, give or take the time the
// model needed for each. Starting a reply this much after its first piece
// arrives absorbs that variation, so pieces join without gaps.
const LEAD = 0.2;
let captured = 0;
const schedules = new Map();
function reportPlayback(flush = false) {
  if (!ctx || ws?.readyState !== 1 || !$('raw').checked) return;
  for (const [reply_id, pieces] of schedules) {
    const played = pieces.reduce((sum, p) => sum + Math.min(p.duration, Math.max(0, ctx.currentTime - p.start)), 0);
    const total = pieces.reduce((sum, p) => sum + p.duration, 0);
    const queued_ms = flush ? 0 : Math.round((total - played) * 24000) / 24;
    const played_ms = Math.round(played * 24000) / 24;
    ws.send(JSON.stringify({ type: 'sage.playback', reply_id, played_ms, at_sample: captured, queued_ms }));
    if (flush || (queued_ms === 0 && played >= total)) schedules.delete(reply_id);
  }
}
function play(samples, replyId) {
  const buffer = ctx.createBuffer(1, samples.length, 24000);
  buffer.copyToChannel(samples, 0);
  const source = ctx.createBufferSource();
  source.buffer = buffer; source.connect(ctx.destination);
  const now = ctx.currentTime;
  if (nextPlay <= now) {
    // Nothing is queued. Mid-reply that means the previous piece already ran out (a gap: report it for the
    // test records and carry on at once); otherwise this is a new reply and gets the lead.
    const midReply = nextPlay > 0 && performance.now() - lastPiece < 1600;
    if (midReply) { stats.gaps = (stats.gaps || 0) + 1; if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'client', event: 'gap', seconds: Number((now - nextPlay).toFixed(3)), epoch })); }
    nextPlay = now + (midReply ? 0.02 : LEAD);
  }
  lastPiece = performance.now();
  if ($('raw').checked && replyId) {
    if (!schedules.has(replyId)) schedules.set(replyId, []);
    schedules.get(replyId).push({ start: nextPlay, duration: buffer.duration });
  }
  source.start(nextPlay); nextPlay += buffer.duration;
  players.push(source); source.onended = () => { players = players.filter(p => p !== source); };
}
function hush() { reportPlayback(true); schedules.clear(); for (const p of players) { try { p.stop(); } catch (e) {} } players = []; nextPlay = 0; }
const queued = () => ctx ? Math.max(0, nextPlay - ctx.currentTime) : 0;

// ---- messages from the service ----------------------------------------------------
function onUnit(m) {
  done++;
  stats.last = m.compute.total; worst = Math.max(worst, m.compute.total); stats.context = m.context_tokens; stats.forgotten = m.forgotten_tokens;
  stats.frames = (stats.frames || 0) + (m.frames || 0);
  // Your side: a bubble opens when you start speaking; the words arrive from the server a moment after you stop.
  if (m.user_speaking && !youNow) { youNow = row('you', 'speaking…', 'pending'); yours.set(m.n, youNow); }
  if (!m.user_speaking && youNow) { if (youNow.b.classList.contains('pending')) youNow.b.textContent = '…'; youNow = null; }
  if (m.action === 'speak' && m.text) {
    if (!bubble) bubble = row('model', '');
    bubble.b.append(document.createTextNode(m.text));
    const log = $('log'); if (log.scrollHeight - log.scrollTop - log.clientHeight < 120) log.scrollTop = log.scrollHeight;
  }
  if (m.end_of_turn) bubble = null;
  for (const id of m.shown || []) { const a = asks.get(id); if (a) a.meta.textContent += ' · passed to the voice model'; }
  const waiting = [...asks.values()].some(a => a.open);
  if (m.action === 'speak' || queued() > 0.1) { orb('Speaking', 'speaking'); state('Speaking — you can interrupt.'); }
  else if (m.user_speaking) { orb('Listening', ''); state('Listening to you…'); }
  else if (waiting) { orb('Waiting', ''); state('Listening. Waiting for the backend LLM…'); }
  else if (m.quiet) { orb('Quiet', 'idle'); state('Quiet mode: listening, but staying silent until you speak to it.'); }
  else { orb('Listening', ''); state('Listening.'); }
  if (m.quiet !== quiet) { quiet = m.quiet; pill(quiet ? 'Quiet' : 'Live', quiet ? 'quiet' : 'ok'); }
  showFacts();
}
function onHeard(m) {
  let target = yours.get(m.n);
  if (!target) { for (const [n, y] of yours) if (n >= m.n - 1 && n <= m.to) target = target || y; }
  if (!target) target = row('you', '');
  target.b.textContent = m.text; target.b.classList.remove('pending');
}
function onMessage(event) {
  const m = JSON.parse(event.data);
  if (m.type === 'ready') { stats.session = m.session; startedAt = performance.now(); pill('Live', 'ok'); $('dot').classList.add('live'); state('Listening.'); orb('Listening', ''); $('typed').hidden = false; $('copy').disabled = false; tick = setInterval(() => { $('timer').textContent = clock(); }, 500); showFacts(); }
  else if (m.type === 'unit') onUnit(m);
  else if (m.type === 'heard') onHeard(m);
  else if (m.type === 'assist.off') add(el('div', 'chip', 'Assistant features are off.'));
  else if (m.type === 'held') {
    held?.remove();
    const button = add(el('button', 'chip', 'Reply held · Let it speak'));
    held = button;
    button.onclick = () => {
      if (held !== button || button.disabled) return;
      button.disabled = true;
      ws.send(JSON.stringify({ type: 'response.create', event_id: crypto.randomUUID(), sage: { held_id: m.id } }));
    };
  }
  else if (m.type === 'held_dropped') { held?.remove(); held = null; }
  else if (m.type === 'supervisor') {
    quiet = m.quiet ?? quiet;
    add(el('div', 'chip', [m.decision, m.reason].filter(Boolean).join(' · ')));
    if (m.decision === 'quiet') add(el('div', 'chip', 'Quiet mode — it will stay silent until you speak to it again'));
    else if (m.decision === 'resume') add(el('div', 'chip', 'Quiet mode off'));
    pill(quiet ? 'Quiet' : 'Live', quiet ? 'quiet' : 'ok');
  }
  else if (m.type === 'audio') { if (m.epoch >= epoch) { epoch = m.epoch; const pcm = new Int16Array(unb64(m.data).buffer); const f = new Float32Array(pcm.length); for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768; play(f, m.reply_id); } }
  else if (m.type === 'interrupt') { epoch = m.epoch; hush(); if (bubble) { bubble.r.classList.add('cut'); bubble = null; } }
  else if (m.type === 'request' && !health?.backend) {
    add(el('div', 'chip', 'No agent configured for this request.'));
  }
  else if (m.type === 'request') {
    const d = el('details', 'ask'); d.open = true;
    const s = el('summary', ''); s.append(el('b', '', m.check ? 'Supervisor asked the backend LLM to check the answer' : m.by === 'supervisor' ? 'Supervisor asked the backend LLM' : 'Asked the backend LLM'), document.createTextNode(` · ${clock()} · ${m.query}`));
    const answer = el('p', '', 'The backend LLM is working on it…'), meta = el('p', 'fine', '');
    d.append(s, answer, meta); add(d);
    const t0 = Date.now(), tick = setInterval(() => { const a = asks.get(m.task_id); if (!a || !a.open) return clearInterval(tick); a.meta.textContent = `thinking · ${Math.round((Date.now() - t0) / 1000)} s`; }, 1000);
    asks.set(m.task_id, { d, answer, meta, open: true, query: m.query });
  }
  else if (m.type === 'answer') {
    const a = asks.get(m.task_id); if (!a) return;
    a.open = false; a.answer.textContent = m.confirmed ? 'The voice model’s answer is right.' : m.content;
    a.meta.textContent = `Answered after ${m.seconds.toFixed(1)} s` + (m.check ? (m.careful ? ' (careful check)' : ' (fast check)') : '') + (m.confirmed ? ' · nothing more said' : m.check ? ' · a correction' : '');
    if (m.status !== 'ok') a.d.classList.add('error');
  }
  else if (m.type === 'busy') { stop(m.reason === 'memory' ? 'Its GPU’s memory is taken by other work right now — try again in a while.' : m.reason === 'loaded' ? 'It is at capacity right now (its GPU is fully used) — try again in a moment.' : 'All conversation slots are taken right now — try again in a moment.'); }
  else if (m.type === 'error') { stop(m.message); }
  else if (m.type === 'bye') { stop({ 'time limit': 'That conversation reached the time limit.', idle: 'Ended after a long silence.' }[m.reason] || 'Conversation ended.'); }
}

// ---- microphone, camera, sending ---------------------------------------------------
function frame() {
  const v = $('preview');
  if (!cam || !v.videoWidth) return null;
  // Larger than the model's ~448x448 working size, so the server scales DOWN a sharp frame (as the model's own
  // example does with video files) instead of stretching a small soft one up.
  const scale = Math.min(1, 768 / Math.max(v.videoWidth, v.videoHeight));
  const c = frame.canvas || (frame.canvas = document.createElement('canvas'));
  c.width = Math.round(v.videoWidth * scale); c.height = Math.round(v.videoHeight * scale);
  c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.9).split(',')[1];
}
function onSecond(samples) {
  let peak = 0; for (let i = 0; i < samples.length; i += 16) peak = Math.max(peak, Math.abs(samples[i]));
  $('ring').style.transform = `scale(${1 + Math.min(0.35, peak * 0.6)})`;
  if (!ws || ws.readyState !== 1 || !startedAt) return;
  const message = { type: 'audio', seq: ++seq, data: b64(new Uint8Array(samples.buffer)), queued: Number(queued().toFixed(3)) };
  if (cam && (seq - 1) % Number($('frameEvery').value || 1) === 0) { const f = frame(); if (f) message.frame = f; }
  ws.send(JSON.stringify(message)); sent++;
  if (sent - done > 4) state('The service is falling behind…');
}
const LOCKED = ['camera', 'micSelect', 'camSelect', 'voice', 'tail', 'raw', 'aec', 'ns', 'agc', 'nudge', 'echo', 'barge', 'supervisor', 'answerChecks', 'record'];
async function start() {
  $('talk').disabled = true; note = null; state('Asking for the microphone…');
  try {
    if (!window.isSecureContext || !navigator.mediaDevices) throw new Error('This page can only use the microphone over HTTPS or on localhost.');
    const micId = $('micSelect').value, camId = $('camSelect').value;
    mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: !$('raw').checked && $('aec').checked, noiseSuppression: $('ns').checked, autoGainControl: $('agc').checked, channelCount: 1, ...(micId ? { deviceId: { exact: micId } } : {}) } });
    if ($('camera').checked && health && health.camera) {
      cam = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, ...(camId ? { deviceId: { exact: camId } } : {}) } });
      $('preview').srcObject = cam; $('preview').hidden = false; $('orb').hidden = true;
    }
    listDevices();
    ctx = new AudioContext(); await ctx.resume();
    await ctx.audioWorklet.addModule('static/capture.js?v=14');
    node = new AudioWorkletNode(ctx, 'capture');
    node.port.onmessage = e => {
      if (typeof e.data !== 'number') return onSecond(e.data);
      if (startedAt) {
        captured = sent * 16000 + e.data;
        reportPlayback();
      }
    };
    const silent = ctx.createGain(); silent.gain.value = 0;
    ctx.createMediaStreamSource(mic).connect(node).connect(silent).connect(ctx.destination);
    ws = openSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${location.pathname.replace(/[^/]*$/, '')}ws`);
    ws.onopen = () => ws.send(JSON.stringify({ type: 'hello', sage: { input: { echo: $('raw').checked ? 'raw' : 'cancelled' } }, speak: health?.wake_names ? 'when_addressed' : undefined, camera: !!cam, tail: $('tail').value || undefined, assist: $('nudge').checked ? undefined : 0, echo: $('echo').checked, barge: $('barge').checked, supervisor: $('supervisor').checked, checks: checksChosen ? $('answerChecks').checked : undefined, record: $('record').checked, voice: $('voice').value || undefined,
      page: { agent: navigator.userAgent, rate: ctx.sampleRate, mic: (mic.getAudioTracks()[0] || {}).label, cam: cam ? (cam.getVideoTracks()[0] || {}).label : null,
              processing: { echoCancellation: !$('raw').checked && $('aec').checked, noiseSuppression: $('ns').checked, autoGainControl: $('agc').checked }, frame_every: Number($('frameEvery').value || 1) } }));
    ws.onmessage = onMessage;
    ws.onclose = () => { if (live) stop('The connection closed.'); };
    captured = 0; live = true; seq = sent = done = 0; epoch = 0; worst = 0; stats = {}; startedAt = 0; bubble = null; youNow = null; asks.clear(); yours.clear();
    $('log').replaceChildren();
    $('talk').textContent = 'End'; $('talk').classList.add('on'); $('talk').disabled = false;
    for (const id of LOCKED) $(id).disabled = true;
    state('Connecting…'); orb('…', '');
  } catch (e) { stop(e.name === 'NotAllowedError' ? 'The browser did not allow the microphone or camera.' : e.name === 'OverconstrainedError' ? 'That microphone or camera is not available. Pick another under Devices.' : e.message); }
}
function stop(why) {
  const was = live; live = false; hush();
  try { if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'stop' })); } catch (e) {}
  try { if (ws) ws.close(); } catch (e) {}
  held?.remove(); held = null;
  ws = null; clearInterval(tick);
  for (const s of [mic, cam]) if (s) s.getTracks().forEach(t => t.stop());
  mic = cam = null; $('preview').hidden = true; $('preview').srcObject = null; $('orb').hidden = false;
  if (ctx) { ctx.close().catch(() => {}); ctx = null; }
  $('talk').textContent = 'Start'; $('talk').classList.remove('on'); $('typed').hidden = true; $('dot').classList.remove('live'); $('ring').style.transform = 'scale(1)';
  for (const id of LOCKED) $(id).disabled = false;
  if (why) { note = why; noteAt = Date.now(); state(why); } orb('Ready', 'idle'); if (was || why) poll();
}
$('talk').onclick = () => live ? stop('Conversation ended.') : start();
$('typed').onsubmit = e => { e.preventDefault(); const t = $('text').value.trim(); if (t && ws && ws.readyState === 1) { hush(); ws.send(JSON.stringify({ type: 'text', text: t })); row('you', t); $('text').value = ''; } };
$('copy').onclick = async () => {
  const lines = [...$('log').children].map(n => n.classList.contains('row') ? `${n.querySelector('.meta').textContent}\n${n.querySelector('.bubble').textContent}` : n.classList.contains('ask') ? `[${n.querySelector('summary').textContent}]\n  ${[...n.querySelectorAll('p')].map(p => p.textContent).join(' — ')}` : '').filter(Boolean);
  try { await navigator.clipboard.writeText(lines.join('\n\n')); $('copy').textContent = 'Copied'; setTimeout(() => { $('copy').textContent = 'Copy transcript'; }, 1500); } catch (e) {}
};
window.addEventListener('beforeunload', () => { if (live) stop(); });
