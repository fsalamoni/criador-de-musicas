// The studio: a finished song split into stems, mixed in the browser, then downloaded or saved.
// Each stem runs through EQ (low shelf, bell, high shelf), volume, pan and a reverb send.
// The same graph plays live and renders offline, so the download sounds like the preview.

const $ = (id) => document.getElementById(id);
const STEMS = ["vocals", "drums", "bass", "guitar", "piano", "other"];
const RATE = 48000;
const db = (value) => 10 ** (value / 20);

let t = (key) => key, serverText = (text) => text, uploaded = () => {};
let song = null;            // the song the studio is showing
let buffers = null;         // stem name -> AudioBuffer
let tracks = {};            // stem name -> settings
let live = null;            // the playing graph
let context = null;
let startedAt = 0, offset = 0, timer = 0;

const fresh = () => ({volume: 0, pan: 0, low: 0, mid: 0, high: 0, reverb: 0, mute: false, solo: false});

function status(text) { $("studio-status").textContent = text; }
function number(id, fallback) {
  const value = Number.parseFloat($(id).value);
  return Number.isFinite(value) ? value : fallback;
}
function length() { return buffers ? Math.max(...Object.values(buffers).map((buffer) => buffer.duration)) : 0; }
function region() {
  const end = Math.min(number("studio-end", length()), length());
  const start = Math.min(Math.max(0, number("studio-start", 0)), end);
  return {start, end, fadeIn: Math.max(0, number("studio-fade-in", 0)), fadeOut: Math.max(0, number("studio-fade-out", 0))};
}
function audible(name) {
  const soloed = Object.values(tracks).some((track) => track.solo);
  const track = tracks[name];
  return !track.mute && (!soloed || track.solo);
}

// A stereo room: decaying noise, the same in the live and offline contexts.
function room(audio) {
  const seconds = 2.2, impulse = audio.createBuffer(2, Math.round(seconds * audio.sampleRate), audio.sampleRate);
  let seed = 1;
  for (let channel = 0; channel < 2; channel++) {
    const data = impulse.getChannelData(channel);
    for (let i = 0; i < data.length; i++) {
      seed = (seed * 16807) % 2147483647;
      data[i] = (seed / 2147483647 * 2 - 1) * Math.exp(-4.5 * i / data.length);
    }
  }
  return impulse;
}

// Build the mix in an audio context; `from` is the time in the song where playback starts.
function graph(audio, from, at = audio.currentTime) {
  const {start, end, fadeIn, fadeOut} = region();
  const out = audio.createGain();
  const bus = audio.createGain();
  const reverb = audio.createConvolver();
  reverb.buffer = room(audio);
  reverb.connect(bus);
  let tail = bus;
  if ($("studio-compress").checked) {
    const compressor = audio.createDynamicsCompressor();
    compressor.threshold.value = -18; compressor.ratio.value = 3; compressor.attack.value = 0.01; compressor.release.value = 0.25;
    bus.connect(compressor);
    tail = compressor;
  }
  tail.connect(out);
  // Fades on the region's edges, scheduled from wherever playback starts.
  const level = out.gain, here = from - start;
  level.setValueAtTime(fadeIn > here ? here / fadeIn : 1, at);
  if (fadeIn > here) level.linearRampToValueAtTime(1, at + fadeIn - here);
  const fadeStart = end - start - fadeOut;
  if (fadeOut > 0) {
    if (here < fadeStart) level.setValueAtTime(1, at + fadeStart - here);
    else level.setValueAtTime((end - from) / fadeOut, at);
    level.linearRampToValueAtTime(0, at + end - from);
  }
  const nodes = {}, sources = [];
  for (const name of STEMS) {
    if (!buffers[name]) continue;
    const track = tracks[name];
    const source = audio.createBufferSource();
    source.buffer = buffers[name];
    const low = audio.createBiquadFilter(); low.type = "lowshelf"; low.frequency.value = 200;
    const mid = audio.createBiquadFilter(); mid.type = "peaking"; mid.frequency.value = 1000; mid.Q.value = 0.8;
    const high = audio.createBiquadFilter(); high.type = "highshelf"; high.frequency.value = 5000;
    const gain = audio.createGain();
    const pan = audio.createStereoPanner();
    const send = audio.createGain();
    source.connect(low).connect(mid).connect(high).connect(gain).connect(pan).connect(bus);
    pan.connect(send).connect(reverb);
    nodes[name] = {low, mid, high, gain, pan, send};
    apply(name, nodes[name]);
    source.start(at, from, Math.max(0, end - from));
    sources.push(source);
  }
  return {out, nodes, sources};
}

function apply(name, node) {
  const track = tracks[name];
  node.low.gain.value = track.low;
  node.mid.gain.value = track.mid;
  node.high.gain.value = track.high;
  node.gain.gain.value = audible(name) ? db(track.volume) : 0;
  node.pan.pan.value = track.pan;
  node.send.gain.value = track.reverb;
}

function position() { return live ? offset + (context.currentTime - startedAt) : offset; }
function showTime() {
  const {start, end} = region();
  const now = Math.min(position(), end);
  $("studio-seek").max = String(end - start);
  $("studio-seek").value = String(now - start);
  $("studio-time").textContent = `${(now - start).toFixed(1)} / ${(end - start).toFixed(1)} s`;
  if (live && now >= end) stop();
}

function stop() {
  if (live) {
    offset = position();
    for (const source of live.sources) source.stop();
    live.out.disconnect();
    live = null;
  }
  clearInterval(timer);
  $("studio-play").textContent = t("studio.play");
}

function play() {
  if (live) { stop(); return; }
  context ||= new AudioContext({sampleRate: RATE});
  context.resume();
  const {start, end} = region();
  if (offset < start || offset >= end) offset = start;
  startedAt = context.currentTime;
  live = graph(context, offset);
  live.out.connect(context.destination);
  timer = setInterval(showTime, 100);
  $("studio-play").textContent = t("studio.pause");
}

// Settings that rebuild the graph (region, fades, compressor) restart a playing mix in place.
function restart() {
  if (!live) { showTime(); return; }
  stop();
  play();
}

const CONTROLS = [
  ["volume", -30, 6, 0.5, "studio.volume"],
  ["pan", -1, 1, 0.05, "studio.pan"],
  ["low", -12, 12, 0.5, "studio.low"],
  ["mid", -12, 12, 0.5, "studio.mid"],
  ["high", -12, 12, 0.5, "studio.high"],
  ["reverb", 0, 1, 0.02, "studio.reverb"],
];

// One row per stem: its name with mute and solo, then labelled sliders that wrap in a narrow column.
function rows() {
  const list = [];
  for (const name of STEMS) {
    if (!buffers[name]) continue;
    const row = document.createElement("div");
    row.className = "studio-row";
    const head = document.createElement("div");
    head.className = "studio-row-head";
    const controls = document.createElement("div");
    controls.className = "studio-controls";
    const label = document.createElement("strong");
    label.textContent = t(`studio.stem.${name}`);
    head.append(label);
    row.append(head, controls);
    for (const flag of ["mute", "solo"]) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "quiet";
      button.textContent = t(`studio.${flag}`);
      button.setAttribute("aria-pressed", "false");
      button.onclick = () => {
        tracks[name][flag] = !tracks[name][flag];
        button.setAttribute("aria-pressed", String(tracks[name][flag]));
        if (live) for (const stem of Object.keys(live.nodes)) apply(stem, live.nodes[stem]);
      };
      head.append(button);
    }
    for (const [key, min, max, step, labelKey] of CONTROLS) {
      const input = document.createElement("input");
      Object.assign(input, {type: "range", min, max, step, value: tracks[name][key]});
      input.setAttribute("aria-label", `${t(`studio.stem.${name}`)} ${t(labelKey)}`);
      input.title = String(tracks[name][key]);
      input.oninput = () => {
        tracks[name][key] = Number(input.value);
        input.title = input.value;
        if (live) apply(name, live.nodes[name]);
      };
      input.ondblclick = () => { input.value = fresh()[key]; input.oninput(); };
      const field = document.createElement("label");
      const caption = document.createElement("span");
      caption.textContent = t(labelKey);
      field.append(caption, input);
      controls.append(field);
    }
    list.push(row);
  }
  $("studio-tracks").replaceChildren(...list);
}

async function load() {
  status(t("studio.loading"));
  context ||= new AudioContext({sampleRate: RATE});
  const id = song.id;
  const loaded = {};
  for (const name of STEMS) {
    const response = await fetch(`/api/sessions/${id}/stems/${name}`);
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || String(response.status));
    loaded[name] = await context.decodeAudioData(await response.arrayBuffer());
  }
  if (song?.id !== id) return;
  buffers = loaded;
  tracks = Object.fromEntries(STEMS.map((name) => [name, fresh()]));
  offset = 0;
  $("studio-end").value = length().toFixed(2);
  rows();
  ready(true);
  status("");
  showTime();
}

function ready(on) {
  for (const id of ["studio-play", "studio-seek", "studio-download", "studio-save"]) $(id).disabled = !on;
  $("studio-zip").hidden = !on;
  $("studio-separate").hidden = on;
}

async function separate() {
  $("studio-separate").disabled = true;
  status(t("studio.separating"));
  try {
    const response = await fetch(`/api/sessions/${song.id}/stems`, {method: "POST"});
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || String(response.status));
    await load();
  } catch (error) {
    status(serverText(error.message));
  } finally {
    $("studio-separate").disabled = false;
  }
}

// 24-bit PCM WAV, the format the library upload and every DAW accept.
function wav(rendered) {
  const frames = rendered.length, channels = rendered.numberOfChannels;
  const bytes = new DataView(new ArrayBuffer(44 + frames * channels * 3));
  const text = (at, value) => [...value].forEach((char, i) => bytes.setUint8(at + i, char.charCodeAt(0)));
  text(0, "RIFF"); bytes.setUint32(4, 36 + frames * channels * 3, true); text(8, "WAVE");
  text(12, "fmt "); bytes.setUint32(16, 16, true); bytes.setUint16(20, 1, true); bytes.setUint16(22, channels, true);
  bytes.setUint32(24, rendered.sampleRate, true); bytes.setUint32(28, rendered.sampleRate * channels * 3, true);
  bytes.setUint16(32, channels * 3, true); bytes.setUint16(34, 24, true);
  text(36, "data"); bytes.setUint32(40, frames * channels * 3, true);
  const data = [...Array(channels).keys()].map((channel) => rendered.getChannelData(channel));
  let at = 44;
  for (let i = 0; i < frames; i++) {
    for (const samples of data) {
      const value = Math.round(Math.max(-1, Math.min(1, samples[i])) * 8388607);
      bytes.setUint8(at, value & 255); bytes.setUint8(at + 1, (value >> 8) & 255); bytes.setUint8(at + 2, (value >> 16) & 255);
      at += 3;
    }
  }
  return new Blob([bytes], {type: "audio/wav"});
}

async function render() {
  const {start, end} = region();
  const offline = new OfflineAudioContext(2, Math.max(1, Math.round((end - start) * RATE)), RATE);
  graph(offline, start, 0).out.connect(offline.destination);
  return wav(await offline.startRendering());
}

function mixName() {
  const title = (song.song?.title || song.id.slice(0, 8)).replace(/[\\/:*?"<>|]/g, "_");
  return `${title} (${t("studio.mix")}).wav`;
}

async function download() {
  $("studio-download").disabled = true;
  status(t("studio.rendering"));
  try {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(await render());
    link.download = mixName();
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    status("");
  } catch (error) {
    status(error.message);
  } finally {
    $("studio-download").disabled = false;
  }
}

async function failed(response) {
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || String(response.status));
  return response;
}

async function upload(body, type, name, done) {
  const response = await failed(await fetch("/api/library/upload", {method: "POST", body, headers: {
    "Content-Type": type, "X-Filename": encodeURIComponent(name),
    "X-Workspace": encodeURIComponent(song.song?.workspace || "default")}}));
  status(t(done));
  uploaded(await response.json());
}

// Runs the given step with its button disabled, reporting errors in the studio status line.
async function busy(id, text, step) {
  $(id).disabled = true;
  status(t(text));
  try {
    await step();
  } catch (error) {
    status(serverText(error.message));
  } finally {
    $(id).disabled = false;
  }
}

const save = () => busy("studio-save", "studio.rendering",
  async () => upload(await render(), "audio/wav", mixName(), "studio.saved"));

// ACE-Step 1.5 writes Start–End again; the new version joins the library beside the original.
const repaint = () => busy("studio-repaint", "studio.repainting", async () => {
  const start = number("studio-start", 0), end = number("studio-end", null);
  const response = await failed(await fetch(`/api/sessions/${song.id}/repaint`, {method: "POST",
    headers: {"Content-Type": "application/json"}, body: JSON.stringify({start, end, seed: Math.floor(Math.random() * 2 ** 32)})}));
  const title = (song.song?.title || song.id.slice(0, 8)).replace(/[\\/:*?"<>|]/g, "_");
  await upload(await response.blob(), "audio/flac", `${title} (${start}-${end} s).flac`, "studio.repainted");
});

// Called whenever the page shows a song or its status changes.
export function showStudio(version, music) {
  const finished = music && ["complete", "stopped"].includes(version?.status);
  $("studio-panel").hidden = !finished;
  if (song?.id === version?.id && finished) return;
  stop();
  song = finished ? version : null;
  buffers = null;
  offset = 0;
  $("studio-tracks").replaceChildren();
  ready(false);
  status("");
  $("studio-time").textContent = "";
  delete $("studio-separate").dataset.ready;
  $("studio-separate").textContent = t("studio.separate");
  if (!song) return;
  $("studio-zip").href = `/api/sessions/${song.id}/stems/all.zip`;
  const id = song.id;
  // Stems made before are loaded when the studio is opened.
  fetch(`/api/sessions/${id}/stems`).then((response) => response.json()).then((found) => {
    if (song?.id !== id) return;
    const made = found.stems?.length === STEMS.length;
    if (made) $("studio-separate").dataset.ready = "1";
    else delete $("studio-separate").dataset.ready;
    $("studio-separate").textContent = t(made ? "studio.open" : "studio.separate");
  }).catch(() => {});
}

export function setupStudio(options) {
  ({t, serverText, uploaded} = options);
  $("studio-separate").onclick = () => ($("studio-separate").dataset.ready ? load().catch((error) => status(error.message)) : separate());
  $("studio-play").onclick = play;
  $("studio-seek").oninput = () => {
    offset = region().start + Number($("studio-seek").value);
    restart();
  };
  for (const id of ["studio-start", "studio-end", "studio-fade-in", "studio-fade-out", "studio-compress"]) $(id).onchange = restart;
  $("studio-download").onclick = download;
  $("studio-save").onclick = save;
  $("studio-repaint").onclick = repaint;
}
