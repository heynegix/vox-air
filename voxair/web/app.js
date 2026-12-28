const $ = id => document.getElementById(id);
const saved = (k, d) => localStorage.getItem('vox.' + k) ?? d;
const save = (k, v) => localStorage.setItem('vox.' + k, v);
const MB = n => `${(n / 1024).toFixed(1)}GB`;
let state = { voices: [], job: null }, making = false, busy = false;

function notice(text) { $('notice').textContent = text || ''; $('notice').hidden = !text; }

function explain(e) {
  return { NotAllowedError: 'マイクの使用が許可されていません。アドレス欄の左のマークから、マイクを許可してください。',
    NotFoundError: 'マイクが見つかりません。', NotReadableError: 'マイクがほかのアプリで使われています。' }[e.name] || e.message;
}

async function api(path, method = 'GET', body) {
  const raw = body instanceof Blob;
  let r;
  try { r = await fetch('/api/' + path, { method, body: raw ? body : body && JSON.stringify(body), headers: body && !raw ? { 'Content-Type': 'application/json' } : {} }); }
  catch { throw new Error('VOX Air本体につながりません。黒い画面が開いているか確かめてください。'); }
  const q = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof q.detail === 'string' ? q.detail : 'エラーが起きました。');
  return q;
}
const act = f => async e => { e?.preventDefault?.(); notice(); try { await f(e); } catch (x) { notice(explain(x)); } };

// ---------------------------------------------------------------- what is shown
async function refresh() {
  const before = state.job?.id;
  state = await api('state');
  $('version').textContent = state.version;
  $('gpu').textContent = state.gpu ? `${state.gpu.name}　空きVRAM ${MB(state.gpu.free)}` : 'NVIDIA GPUが見つかりません';
  if (before && !state.job) { const v = state.voices.find(v => v.id === before); if (v) { save('voice', v.id); finished = v.name; } }
  draw();
}
let finished = '';

function draw() {
  const { voices, job } = state;
  if (!voices.length && !job) making = true;
  if (job) making = false;
  $('job').hidden = !job;
  $('talk').hidden = !voices.length || making;
  $('maker').hidden = !making;
  $('maker-close').hidden = !voices.length;
  $('add').hidden = making || !!job || !voices.length;
  const chosen = saved('voice', ''), list = $('voice');
  const key = JSON.stringify(voices.map(v => [v.id, v.name]));
  if (list.dataset.key !== key) {
    list.dataset.key = key;
    list.replaceChildren(...voices.map(v => new Option(v.name, v.id)));
    list.value = voices.some(v => v.id === chosen) ? chosen : voices[0]?.id ?? '';
    if (list.value) save('voice', list.value);
    showKey();
  }
  if (finished) { $('status').textContent = `「${finished}」ができました。「見本」で聞けます。`; finished = ''; }
  if (job) {
    $('job-name').textContent = `「${job.name}」`;
    $('job-title').textContent = { paused: '話している間は、お休みしています。', stopped: '止まっています。「再開」で続きから始めます。', failed: '止まりました。' }[job.status] || job.title;
    $('job-bar').value = job.steps ? Math.max(0, (job.step - 1 + job.fraction) / job.steps) : 0;
    $('job-step').textContent = job.step ? `${job.steps}段階のうち${job.step}番目` : '';
    $('job-text').textContent = job.status === 'running' ? job.text : '';
    $('job-error').hidden = !job.error; $('job-error').textContent = job.error || '';
    const on = job.status === 'running' || job.status === 'paused';
    $('job-resume').hidden = on; $('job-stop').hidden = !on;
  }
}

$('job-resume').onclick = act(async () => { await api('job/resume', 'POST'); await refresh(); });
$('job-stop').onclick = act(async () => { await api('job/cancel', 'POST'); await refresh(); });
$('job-discard').onclick = act(async () => {
  if (!confirm('つくりかけの声を消します。よろしいですか？')) return;
  await api('job/discard', 'POST'); await refresh();
});

// ---------------------------------------------------------------- devices
async function devices() {
  const all = await navigator.mediaDevices.enumerateDevices();
  const fill = (el, kind, key, first) => {
    const want = saved(key, 'default');
    el.replaceChildren(new Option(first, 'default'), ...all.filter(d => d.kind === kind && d.deviceId && !['default', 'communications'].includes(d.deviceId)).map((d, i) => new Option(d.label || `${first} ${i + 1}`, d.deviceId)));
    el.value = want; if (!el.value) el.value = 'default';
  };
  fill($('mic'), 'audioinput', 'mic', '既定のマイク');
  fill($('maker-mic'), 'audioinput', 'mic', '既定のマイク');
  fill($('speaker'), 'audiooutput', 'speaker', '既定のスピーカー');
}
navigator.mediaDevices?.addEventListener('devicechange', devices);
$('mic').onchange = $('maker-mic').onchange = act(async e => {
  save('mic', e.target.value); await devices();
  if (live.running) { await stop(); await start(); }
});
$('speaker').onchange = act(async () => { save('speaker', $('speaker').value); await live.route($('speaker').value, $('monitor').checked); });
$('monitor').onchange = act(() => live.route($('speaker').value, $('monitor').checked));

// ---------------------------------------------------------------- talking
const gateDb = () => +$('gate').value * .6 - 60;
const voice = () => state.voices.find(v => v.id === $('voice').value);
const usualKey = () => 'usual.' + $('mic').value;
const settings = () => ({ sound: $('sound').value, lively: +$('lively').value, loudness: +$('loudness').value, gate: +$('gate').value ? gateDb() : null,
  taps: $('taps').value === '' ? null : +$('taps').value, usual: saved(usualKey()) == null ? null : +saved(usualKey()) });

let loudest = -60, listening = null;
const live = new Live({
  level(x) {
    const now = dB(x); loudest = Math.max(now, loudest - 2);
    $('level').style.transform = `scaleX(${Math.min(1, Math.max(0, (loudest + 60) / 60))})`;
    listening?.push(now);
  },
  stats(q) { if (q.usual != null) save(usualKey(), q.usual); },
  fail(e) { shown(false); notice(explain(e)); },
});

function shown(on) {
  $('start').textContent = on ? '止める' : '変換をはじめる';
  $('start').disabled = false;
  $('status').textContent = on ? '変換しています' : '止まっています';
  if (!on) $('level').style.transform = 'scaleX(0)';
}
async function start() {
  $('start').disabled = true; $('status').textContent = '準備しています…（初回は少し時間がかかります）';
  try {
    await live.start({ mic: $('mic').value, speaker: $('speaker').value, monitor: $('monitor').checked, voice: $('voice').value, timing: $('timing').value, settings: settings() });
    shown(true); devices();
  } catch (e) { shown(false); throw e; }
}
async function stop() { live.stop(); shown(false); }
$('start').onclick = act(() => live.running ? stop() : start());
$('mute').onchange = () => { live.muted = $('mute').checked; };
const swap = act(async () => {
  if (!live.running) return;
  $('status').textContent = '切り替えています…';
  await live.choose($('voice').value, $('timing').value, settings()); $('status').textContent = '変換しています';
});
$('voice').onchange = () => { save('voice', $('voice').value); $('editor').hidden = true; showKey(); swap(); };

function showKey() { const v = voice(); if (v) { $('key').value = v.pitch; $('key-text').textContent = signed(v.pitch); $('key-auto').hidden = v.auto == null || v.auto === v.pitch; } }
const signed = n => n > 0 ? `+${n}` : `${n}`;
$('key').oninput = () => { $('key-text').textContent = signed(+$('key').value); live.tell({ type: 'set', key: +$('key').value }); };
const keepKey = async pitch => { const v = await api(`voices/${$('voice').value}`, 'PATCH', { pitch }); Object.assign(voice(), v); showKey(); live.tell({ type: 'set', key: pitch }); };
$('key').onchange = act(() => keepKey(+$('key').value));
$('key-auto').onclick = act(() => keepKey(voice().auto));

for (const k of ['timing', 'sound', 'loudness', 'lively', 'taps', 'breath', 'gate']) {
  const el = $(k), v = saved(k); if (v != null) { el.value = v; if (el.selectedIndex === -1) el.selectedIndex = 0; }
  el.addEventListener('change', () => {
    save(k, el.value);
    if (k === 'timing') swap();
    else if (k === 'breath') live.breath = el.value === '1';
    else live.tell({ type: 'set', [k]: settings()[k] });
  });
}
live.breath = $('breath').value === '1';
function showGate() {
  const n = +$('gate').value; $('gate-text').textContent = n ? `マイク音量が${n}%以下なら無音` : '切';
  $('gate-line').hidden = !n; $('gate-line').style.left = n + '%';
}
$('gate').addEventListener('input', () => { showGate(); live.tell({ type: 'set', gate: settings().gate }); });
showGate();
$('gate-auto').onclick = act(async () => {
  if (!live.running) { $('gate-note').textContent = '先に「変換をはじめる」を押してください。'; return; }
  $('gate-auto').disabled = true; $('gate-note').textContent = '3秒間、しゃべらずに待ってください…'; listening = [];
  await new Promise(r => setTimeout(r, 3000));
  const x = listening.sort((a, b) => a - b); listening = null; $('gate-auto').disabled = false;
  const quiet = x[Math.floor(x.length * .5)] ?? -90, loud = x[x.length - 1] ?? -90;
  if (loud > quiet + 15 || loud > -25) { $('gate-note').textContent = '声や大きな音が入ったようです。静かにしてもう一度押してください。'; return; }
  $('gate').value = Math.min(80, Math.max(1, Math.ceil((loud + 6 + 60) / .6)));
  $('gate').dispatchEvent(new Event('input')); $('gate').dispatchEvent(new Event('change'));
  $('gate-note').textContent = `${$('gate').value}%に合わせました。`;
});
$('usual').onclick = () => { localStorage.removeItem('vox.' + usualKey()); live.tell({ type: 'set', usual: null }); $('usual').textContent = 'ふつうの声で少し話してください'; setTimeout(() => { $('usual').textContent = 'ふだんの声を覚え直す'; }, 6000); };

setInterval(() => {
  if (!live.running) return $('numbers').replaceChildren();
  const d = live.delay(), rows = [['声の遅れ', d ? `約${Math.round(d)}ミリ秒（マイクと出力機器の分は別）` : '—'], ['1回の計算', live.stats.ms ? `${live.stats.ms}ミリ秒（最大${live.stats.worst}）` : '—'], ['音切れ', `${live.queue.underruns ?? 0}回`]];
  $('numbers').replaceChildren(...rows.flatMap(([a, b]) => { const t = document.createElement('dt'), v = document.createElement('dd'); t.textContent = a; v.textContent = b; return [t, v]; }));
}, 1000);

// ---------------------------------------------------------------- voice list
$('voice-play').onclick = act(async () => { const p = $('player'); if (!p.paused) return p.pause(); p.src = `/api/voices/${$('voice').value}/sample.wav`; await p.play(); });
$('player').onplay = () => { $('voice-play').textContent = '■ 止める'; };
$('player').onpause = $('player').onended = () => { $('voice-play').textContent = '▶ 見本'; };
$('voice-edit').onclick = () => { $('editor').hidden = !$('editor').hidden; $('edit-name').value = voice()?.name || ''; };
$('edit-cancel').onclick = () => { $('editor').hidden = true; };
$('editor').onsubmit = act(async () => { await api(`voices/${$('voice').value}`, 'PATCH', { name: $('edit-name').value }); $('editor').hidden = true; await refresh(); });
$('edit-delete').onclick = act(async () => {
  if (!confirm(`「${voice().name}」を消します。元には戻せません。よろしいですか？`)) return;
  if (live.running) await stop();
  await api(`voices/${$('voice').value}`, 'DELETE'); $('editor').hidden = true; await refresh();
});

// ---------------------------------------------------------------- making a voice
function wav(x) {
  const b = new DataView(new ArrayBuffer(44 + x.length * 2)), s = (o, t) => [...t].forEach((c, i) => b.setUint8(o + i, c.charCodeAt(0)));
  s(0, 'RIFF'); b.setUint32(4, 36 + x.length * 2, true); s(8, 'WAVEfmt '); b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, 1, true);
  b.setUint32(24, RATE, true); b.setUint32(28, RATE * 2, true); b.setUint16(32, 2, true); b.setUint16(34, 16, true); s(36, 'data'); b.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) b.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 32767, true);
  return new Blob([b], { type: 'audio/wav' });
}
const good = { voice: false, me: false };
function ready() { $('to-me').disabled = busy || !good.voice || !$('consent').checked; $('to-make').disabled = busy || !good.me; }
$('consent').onchange = ready;

async function examine(kind, x) {
  good[kind] = false; busy = true; ready();
  const file = wav(x), a = $(kind + '-audio'), text = $(kind + '-record-text');
  if (a.src) URL.revokeObjectURL(a.src);
  a.src = URL.createObjectURL(file); a.hidden = false; $(kind + '-result').replaceChildren();
  text.textContent = '音声を調べています…';
  try {
    const q = await api('recording/' + kind, 'POST', file);
    text.textContent = q.speech ? `声の長さ ${Math.round(q.speech)}秒` : '';
    $(kind + '-result').replaceChildren(...q.messages.map(m => { const li = document.createElement('li'); li.className = m.level; li.textContent = m.text; return li; }));
    good[kind] = q.ok;
  } catch (e) { text.textContent = ''; throw e; }
  finally { busy = false; ready(); }
}

$('voice-file').onchange = act(async () => {
  const f = $('voice-file').files[0]; $('voice-file').value = ''; if (!f) return;
  $('voice-record-text').textContent = 'ファイルを読んでいます…';
  const c = new OfflineAudioContext(1, 1, RATE);
  let b; try { b = await c.decodeAudioData(await f.arrayBuffer()); } catch { $('voice-record-text').textContent = ''; throw new Error('このファイルは読めませんでした。mp3、wav、m4aなどを選んでください。'); }
  const n = Math.min(b.length, RATE * 900), x = new Float32Array(n);
  for (let k = 0; k < b.numberOfChannels; k++) { const y = b.getChannelData(k); for (let i = 0; i < n; i++) x[i] += y[i] / b.numberOfChannels; }
  await examine('voice', x);
});

function recorder(kind, limit) {
  const button = $(kind + '-record'), label = button.textContent; let rec = null, ending = false;
  const end = async () => { if (!rec || ending) return; ending = true; const r = rec; const x = await r.stop(); rec = null; ending = false; button.textContent = label; await examine(kind, x); };
  button.onclick = act(async () => {
    if (rec) return end();
    if (live.running) await stop();
    const r = new Recorder();
    await r.start($('maker-mic').value, (level, s) => {
      $(kind + '-record-text').textContent = `録音中 ${s.toFixed(0)}秒 ${level > -50 ? '●' : '○（声が小さいようです）'}`;
      if (s >= limit) act(end)();
    });
    rec = r; button.textContent = '録音を終える'; devices();
  });
}
recorder('voice', 60); recorder('me', 20);

function page(n) {
  ['page-voice', 'page-me', 'page-make'].forEach((id, i) => { $(id).hidden = i !== n; });
  document.querySelectorAll('.steps li').forEach((li, i) => li.classList.toggle('now', i === n));
}
$('to-me').onclick = () => page(1); // Free video memory each way needs, in MB (measured, with a little room).
const NEED = { fast: 4600, small: 3300 };
for (const k in NEED) $('need-' + k).textContent = MB(NEED[k]);
$('to-make').onclick = () => {
  page(2); $('name').focus();
  const free = state.gpu?.free ?? 0;
  document.querySelector(`[name=mode][value=${free >= NEED.fast ? 'fast' : 'small'}]`).checked = true;
  $('need-note').textContent = free < NEED.small ? '今の空きVRAMでは足りないかもしれません。ゲームなど、ほかのアプリを閉じてから始めてください。' : '';
};
$('back-voice').onclick = () => page(0); $('back-me').onclick = () => page(1);
$('add').onclick = act(async () => { if (live.running) await stop(); making = true; page(0); draw(); });
$('maker-close').onclick = () => { making = false; draw(); };
$('page-make').onsubmit = act(async () => {
  await api('voices', 'POST', { name: $('name').value, consent: $('consent').checked, mode: new FormData($('page-make')).get('mode') });
  good.voice = good.me = false; $('consent').checked = false; $('name').value = '';
  for (const k of ['voice', 'me']) { $(k + '-audio').hidden = true; $(k + '-result').replaceChildren(); $(k + '-record-text').textContent = ''; }
  making = false; page(0); ready(); await refresh();
});

// ---------------------------------------------------------------- begin
if (!('AudioWorkletNode' in window) || !navigator.mediaDevices) notice('このブラウザーでは使えません。ChromeかEdgeの新しい版で開いてください。');
devices().catch(() => {});
refresh().catch(e => notice(e.message));
setInterval(() => refresh().then(() => { if ($('notice').textContent.includes('本体につながりません')) notice(); }).catch(e => notice(e.message)), 2000);
