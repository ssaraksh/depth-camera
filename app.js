// Depth Camera: capture or import a photo, read its embedded depth map if it
// has one, otherwise estimate depth with an on-device AI model.
import { depthHEIC } from './heic.js';
import { depthJPEG, jpegExtras } from './jpeg.js';
import { Bokeh, CHARACTERS } from './bokeh.js';

const $ = id => document.getElementById(id);
const video = $('video'), view = $('view'), ctx = view.getContext('2d');

// ---------- State ----------
const photo = document.createElement('canvas');     // full-res RGB of the current shot
const pctx = photo.getContext('2d', { willReadFrequently: true });
let stream = null, facing = 'environment';
let hasPhoto = false, busy = false;
let depth = null, dw = 0, dh = 0;                    // normalized 0..1, 1 = near
let source = '';                                     // 'embedded' | 'ai' | 'combined'
// Every depth map this photo has, normalized 0..1 and already oriented, so the
// user can switch between them: { d: Float32Array, w, h } or null.
let depthMaps = { embedded: null, ai: null };
let focusUV = [0.5, 0.5];                            // image point the focus was taken from
// Three modes in the UI (section): photo, bokeh, depth. The Depth mode has
// three views (depthView). `mode` is what the renderer draws:
// 'rgb' | 'bokeh' | 'depth' | 'blend' | 'cloud'.
let section = 'photo', depthView = 'depth', mode = 'rgb', cmap = 'turbo';
let grade = 'none';                                  // colour grade: 'none' | 'warm'
let depthImg = null;                                 // cached colourised depth canvas
let model = null;
let photoData = null;                                // cached RGBA of the photo, for the 3D view
let peaking = false;                                 // focus peaking overlay in Bokeh mode (preview only)
let yaw = 0.35, pitch = -0.15;                       // 3D view orientation (radians)
let bokeh = null, bokehDirty = true;                 // WebGL lens blur, re-upload when photo/depth change
let focus = 0.5;                                     // focus depth (0..1)
let lensChar = 'modern';                             // bokeh rendering style, see CHARACTERS

// ---------- Small UI helpers ----------
let toastTimer;
function toast(msg, ms = 3500) {
  const t = $('toast');
  t.onclick = null; t.classList.remove('action');
  t.textContent = msg; t.classList.add('show');
  clearTimeout(toastTimer);
  if (ms) toastTimer = setTimeout(() => t.classList.remove('show'), ms);
}

function setBadge() {
  const b = $('badge');
  b.hidden = !depth;
  b.textContent = { embedded: 'iPhone depth', ai: 'AI depth', combined: 'iPhone + AI depth' }[source] || 'Depth';
  b.classList.toggle('ai', source !== 'embedded');
}

function refreshUI() {
  const result = hasPhoto;
  $('captureRow').hidden = result;
  $('resultRow').hidden = !result;
  $('close').hidden = !result;
  $('modes').hidden = !result;
  $('photoBar').hidden = !result || section !== 'photo';
  $('bokehBar').hidden = !result || !depth || section !== 'bokeh';
  $('depthBar').hidden = !result || !depth || section !== 'depth';
  $('needDepth').hidden = !result || !!depth || section === 'photo';
  $('peak').hidden = !result || !depth || section !== 'bokeh';
  document.querySelectorAll('[data-section]').forEach(b => b.classList.toggle('on', b.dataset.section === section));
  $('close').disabled = busy;
  $('file').disabled = busy;
  $('shutter').disabled = busy || !stream;
  $('flip').disabled = busy || !stream;
  $('estimate').disabled = busy;
  $('estimate').classList.toggle('busy', busy);
  $('rerun').disabled = busy;
  document.querySelectorAll('[data-needs-depth]').forEach(el => el.disabled = !depth);
  $('empty').hidden = !!stream || result;
  setBadge();
}

// Bottom sheets: only one open at a time.
function openSheet(id) {
  closeSheets();
  $(id).hidden = false; $('scrim').hidden = false;
}
function closeSheets() {
  document.querySelectorAll('.sheet').forEach(s => s.hidden = true);
  $('scrim').hidden = true;
}
$('scrim').onclick = closeSheets;
// Toolbars: each tab opens its panel; tapping the open tab folds it away.
// Works the same in every mode's toolbar.
document.querySelectorAll('.toolbar').forEach(bar => {
  const tabs = bar.querySelectorAll('.tabs [data-pane]'), panes = bar.querySelectorAll('.panel .pane');
  tabs.forEach(b => b.onclick = () => {
    const open = !b.classList.contains('on');
    tabs.forEach(x => x.classList.toggle('on', open && x === b));
    panes.forEach(p => p.hidden = !open || p.dataset.pane !== b.dataset.pane);
  });
});
$('exportBtn').onclick = () => openSheet('export');
$('infoBtn').onclick = () => openSheet('info');

// ---------- Camera ----------
function stopCamera() {
  stream?.getTracks().forEach(t => t.stop());
  stream = null; video.srcObject = null; video.hidden = true;
}

async function startCamera() {
  stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facing }, width: { ideal: 4032 }, height: { ideal: 3024 } },
      audio: false,
    });
    // Then ask for the largest frame this camera supports (Safari reports it via getCapabilities).
    const track = stream.getVideoTracks()[0], cap = track.getCapabilities?.();
    if (cap?.width?.max) {
      try { await track.applyConstraints({ width: { ideal: cap.width.max }, height: { ideal: cap.height.max } }); }
      catch (e) { console.warn('max resolution not applied', e); }
    }
    video.srcObject = stream;
    await video.play();
    video.hidden = false; view.hidden = true;
  } catch (e) {
    stream = null;
    toast('Camera unavailable: ' + e.message);
  }
  refreshUI();
}

$('startCam').onclick = startCamera;
$('flip').onclick = () => { facing = facing === 'environment' ? 'user' : 'environment'; startCamera(); };

// Back from a result to the live camera.
$('close').onclick = () => {
  if (busy) return;
  closeSheets();
  hasPhoto = false; depth = null; depthImg = null; source = ''; section = 'photo'; mode = 'rgb';
  resetZoom(); view.hidden = true;
  refreshUI();
  startCamera();
};

// iOS Safari refuses canvases above ~16.7 million pixels, so 24/48 MP photos are
// scaled to just under that. 12 MP iPhone photos stay at full resolution.
const MAX_AREA = 16_000_000;
function loadPhoto(src, w, h) {
  const k = Math.min(1, Math.sqrt(MAX_AREA / (w * h)));
  w = Math.round(w * k); h = Math.round(h * k);
  photo.width = w; photo.height = h;
  pctx.drawImage(src, 0, 0, w, h);
  resetZoom();
  photoData = null;
  hasPhoto = true; depth = null; depthImg = null; bokehDirty = true;
  depthMaps = { embedded: null, ai: null }; focusUV = [0.5, 0.5];
  stopCamera();
  view.hidden = false;
  setSection('photo');
}

$('shutter').onclick = async () => {
  if (!video.videoWidth) return;
  loadPhoto(video, video.videoWidth, video.videoHeight);
  await estimate();          // no sensor depth in Safari, so go straight to AI
};

// ---------- Import ----------
async function decode(blob) {
  const url = URL.createObjectURL(blob);
  try { const im = new Image(); im.src = url; await im.decode(); return im; }
  finally { URL.revokeObjectURL(url); }
}

// Turn a decoded grayscale depth image into the normalized Float32 map.
function depthFromImage(im) {
  dw = im.naturalWidth; dh = im.naturalHeight;
  const c = document.createElement('canvas'); c.width = dw; c.height = dh;
  const k = c.getContext('2d'); k.drawImage(im, 0, 0);
  const px = k.getImageData(0, 0, dw, dh).data;
  const d = new Float32Array(dw * dh);
  for (let i = 0; i < d.length; i++) d[i] = px[i * 4];
  setDepth(d);
  // Safari may orient the primary image but leave the auxiliary image in sensor order.
  const ratio = photo.width / photo.height;
  const normal = Math.abs(Math.log((dw / dh) / ratio));
  const turned = Math.abs(Math.log((dh / dw) / ratio));
  if (turned + 0.15 < normal) rotateDepth(1, false);
  depthMaps.embedded = { d: depth.slice(), w: dw, h: dh };
}

function rotateDepth(turn, redraw = true) {
  if (!depth) return;
  const w = dw, h = dh, out = new Float32Array(depth.length);
  for (let y=0;y<h;y++) for(let x=0;x<w;x++) {
    const nx = turn > 0 ? h-1-y : y;
    const ny = turn > 0 ? x : w-1-x;
    out[ny*h+nx] = depth[y*w+x];
  }
  dw=h; dh=w; depth=out;
  depthImg=null; bokehDirty=true;
  if (redraw) { render(); toast(`Depth map rotated • ${dw}×${dh}`); }
}
function mirrorDepth() {
  if (!depth) return;
  const out=new Float32Array(depth.length);
  for(let y=0;y<dh;y++) for(let x=0;x<dw;x++) out[y*dw+x]=depth[y*dw+dw-1-x];
  depth=out; depthImg=null; bokehDirty=true; render();
}
// Swap near and far in the depth data itself (used by Bokeh too, unlike the
// display-only Invert switch). For maps stored as distance instead of disparity.
function flipDepth() {
  if (!depth) return;
  for (let i = 0; i < depth.length; i++) depth[i] = 1 - depth[i];
  setFocus(1 - focus);
  depthImg = null; bokehDirty = true; render();
  toast('Near and far swapped');
}
$('flipDepth').onclick = flipDepth;
$('rotateLeft').onclick=()=>rotateDepth(-1);
$('rotateRight').onclick=()=>rotateDepth(1);
$('mirrorDepth').onclick=mirrorDepth;

$('file').onchange = async e => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f || busy) return;
  busy = true; refreshUI();
  try {
    toast('Reading photo…', 0);
    const im = await decode(f);
    loadPhoto(im, im.naturalWidth, im.naturalHeight);

    // Look for embedded depth: HEIC auxiliary item first, then JPEG MPF.
    const buf = await f.arrayBuffer();
    const kind = fileKind(buf);
    let item = null, parseError = '';
    try {
      if (kind === 'HEIC') item = depthHEIC(buf);
      else if (kind === 'JPEG') item = depthJPEG(buf);
    } catch (err) { console.warn('depth parse', err); parseError = err.message; }

    if (item) {
      try {
        const dimg = await decode(item.blob);
        if (!looksLikeDepth(dimg, item)) throw Error('decoded image is not the depth map');
        depthFromImage(dimg);
        source = 'embedded';
        refreshSourceButtons();
        afterDepth();
        toast(`Embedded depth found • ${dw}×${dh}`);
        return;
      } catch (err) {
        console.warn('embedded depth', err);
        toast(`Depth map found in this ${kind} but Safari could not read it (${err.message}). Open Bokeh or Depth to use AI depth.`, 8000);
        return;
      }
    }
    toast(`No embedded depth • ${describeFile(kind, buf, parseError)}. Open Bokeh or Depth to estimate it with AI.`, 8000);
  } catch (err) {
    toast('Cannot open this image: ' + err.message);
  } finally {
    busy = false; refreshUI();
  }
};

// What kind of file the picker handed us. iOS may convert a HEIC to JPEG on
// the way in (picking from the Photo Library does), which drops the depth map.
function fileKind(buf) {
  const b = new Uint8Array(buf, 0, Math.min(12, buf.byteLength));
  if (b[0] === 0xFF && b[1] === 0xD8) return 'JPEG';
  if (b[0] === 0x89 && b[1] === 0x50) return 'PNG';
  const brand = String.fromCharCode(...b.subarray(4, 12));
  if (brand.startsWith('ftyphei') || brand.startsWith('ftypmif') || brand.startsWith('ftyphev')) return 'HEIC';
  return 'unknown type';
}

// Short description for the "no depth" message, e.g.
// "JPEG, 2.1 MB, extras: HDR gain map" or "HEIC, 1.1 MB".
function describeFile(kind, buf, parseError) {
  let d = `${kind}, ${(buf.byteLength / 1048576).toFixed(1)} MB`;
  if (kind === 'JPEG') {
    const extras = jpegExtras(buf).map(x => x.kind);
    d += extras.length ? `, extras: ${extras.join(', ')}` : ', no extra images';
    if (!extras.includes('depth')) d += ' (iOS may have converted it; pick the original with Choose File)';
  }
  if (parseError) d += `, read error: ${parseError}`;
  return d;
}

// Safety check on what the browser decoded as the depth map. Safari has been
// seen returning the photo itself instead, which turns brightness into fake
// depth. A HEIC tells us the depth size (allow a few pixels of crop and a 90°
// turn); for a JPEG, a "depth map" as large as the photo is not one.
function looksLikeDepth(im, item) {
  const w = im.naturalWidth, h = im.naturalHeight;
  const near = (a, b) => Math.abs(a - b) <= Math.max(4, b * 0.02);
  if (item.width && item.height)
    return (near(w, item.width) && near(h, item.height)) || (near(w, item.height) && near(h, item.width));
  return !(w === photo.width && h === photo.height);
}

// ---------- AI estimation (Depth Anything V2 small, runs locally) ----------
async function loadModel() {
  if (model) return model;
  toast('Loading AI model…', 0);
  const { pipeline, env } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1');
  env.allowLocalModels = false;
  env.useBrowserCache = true;
  env.backends.onnx.wasm.numThreads = 1;
  // Request durable storage where Safari supports it. Keep model assets
  // separate from the versioned app-shell cache so updates do not erase them.
  try { await navigator.storage?.persist?.(); } catch {}
  const opts = {
    dtype: 'q8',
    progress_callback: p => { if (p.status === 'progress') toast(`Loading model ${Math.round(p.progress || 0)}%`, 0); },
  };
  const id = 'onnx-community/depth-anything-v2-small';
  const devices = navigator.gpu ? ['webgpu', 'wasm'] : ['wasm'];
  // Prefer existing cached weights, without a network request. Only fall
  // back to downloads if a required model file is missing.
  for (const device of devices) {
    try {
      model = await pipeline('depth-estimation', id, { ...opts, device, local_files_only: true });
      toast('AI model loaded from local cache');
      return model;
    } catch (e) { console.info('Cached model unavailable', device, e); }
  }
  toast('Downloading missing AI model files…', 0);
  for (const device of devices) {
    try {
      model = await pipeline('depth-estimation', id, { ...opts, device });
      return model;
    } catch (e) { if (device === devices.at(-1)) throw e; }
  }
}

// Run the AI model, keep its map, then show either the AI map alone or the
// iPhone map refined by it ('combined').
async function estimate(target = 'ai') {
  if (busy || !hasPhoto) return;
  busy = true; refreshUI();
  try {
    const m = await loadModel();
    toast('Estimating depth…', 0);
    // Downscale first: the model works at ~518 px and this saves a lot of memory on iPhone.
    const s = Math.min(1, 1024 / Math.max(photo.width, photo.height));
    const small = document.createElement('canvas');
    small.width = Math.round(photo.width * s); small.height = Math.round(photo.height * s);
    small.getContext('2d').drawImage(photo, 0, 0, small.width, small.height);
    const out = await m(small.toDataURL('image/jpeg', 0.92));
    const t = out.predicted_depth;
    const w = t.dims.at(-1), h = t.dims.at(-2);
    depthMaps.ai = { d: normalize(Float32Array.from(t.data)), w, h };
    useDepth(target === 'combined' && depthMaps.embedded ? 'combined' : 'ai');
    afterDepth();
    toast(source === 'combined' ? `iPhone + AI depth ready • ${dw}×${dh}` : `AI depth ready • ${dw}×${dh}`);
  } catch (e) {
    toast('Depth estimation failed: ' + e.message, 6000);
  } finally {
    busy = false; refreshUI();
  }
}
$('estimate').onclick = () => estimate('ai');
$('rerun').onclick = () => estimate(source === 'combined' ? 'combined' : 'ai');

// ---------- Depth sources: iPhone, AI, or both combined ----------
// Show one of the stored maps. 'combined' fuses them (see fuseDepth).
function useDepth(kind) {
  let m = depthMaps[kind];
  if (kind === 'combined') m = fuseDepth(depthMaps.embedded, depthMaps.ai);
  if (!m) return;
  depth = m.d.slice(); dw = m.w; dh = m.h; source = kind;
  depthImg = null; bokehDirty = true;
  // Keep focus on the same spot of the picture, not the same number.
  setFocus(sampleDepth(focusUV[0], focusUV[1]));
  refreshSourceButtons();
}

// Average depth in a small window around an image point (u, v in 0..1).
function sampleDepth(u, v) {
  let sum = 0, n = 0;
  const cx = (u * (dw - 1)) | 0, cy = (v * (dh - 1)) | 0;
  for (let y = Math.max(0, cy - 2); y <= Math.min(dh - 1, cy + 2); y++)
    for (let x = Math.max(0, cx - 2); x <= Math.min(dw - 1, cx + 2); x++) { sum += depth[y * dw + x]; n++; }
  return sum / n;
}

// Fusion: the AI map is re-scaled so its values match the iPhone's distances.
// In every neighbourhood the AI values are fitted to the iPhone values with a
// straight line (iphone ≈ a * ai + b). The fitted a and b are then blurred a
// lot, so they change only slowly across the picture, and applied to the AI
// map: out = a * ai + b. Every edge in the result is an AI edge (hair, gull
// wings, gaps in the railing), while the distances come from the iPhone.
// A plain guided filter blurs a and b only a little, which leaves a soft ring
// around the subject; the heavy blur avoids that.
// Pixels where the two maps disagree a lot (the iPhone edge sits a few pixels
// off the AI edge) are down-weighted in a second fitting pass.
function fuseDepth(phone, ai) {
  if (!phone || !ai) return null;
  const W = ai.w, H = ai.h, N = W * H, I = ai.d;
  // iPhone map resampled (bilinear) onto the AI grid.
  const p = new Float32Array(N);
  for (let y = 0; y < H; y++) {
    const fy = Math.min(phone.h - 1.001, Math.max(0, (y + 0.5) * phone.h / H - 0.5)), y0 = fy | 0, ty = fy - y0;
    for (let x = 0; x < W; x++) {
      const fx = Math.min(phone.w - 1.001, Math.max(0, (x + 0.5) * phone.w / W - 0.5)), x0 = fx | 0, tx = fx - x0;
      const i = y0 * phone.w + x0, d = phone.d;
      p[y * W + x] = (d[i] * (1 - tx) + d[i + 1] * tx) * (1 - ty) + (d[i + phone.w] * (1 - tx) + d[i + phone.w + 1] * tx) * ty;
    }
  }
  const r = Math.max(8, Math.round(Math.max(W, H) / 40));  // fitting window radius
  const lambda = 2e-3;   // pulls the slope towards the whole-picture slope where the AI map is flat

  // One weighted straight-line fit per pixel neighbourhood. w = per-pixel weight.
  function fit(w) {
    const wI = new Float32Array(N), wP = new Float32Array(N), wII = new Float32Array(N), wIP = new Float32Array(N);
    let sw = 0, sI = 0, sP = 0, sII = 0, sIP = 0;
    for (let i = 0; i < N; i++) {
      const wi = w[i], x = I[i], y = p[i];
      wI[i] = wi * x; wP[i] = wi * y; wII[i] = wi * x * x; wIP[i] = wi * x * y;
      sw += wi; sI += wI[i]; sP += wP[i]; sII += wII[i]; sIP += wIP[i];
    }
    // Whole-picture slope, used as the fallback.
    const gI = sI / sw, gP = sP / sw;
    const gA = Math.max(0, (sIP / sw - gI * gP) / (sII / sw - gI * gI + 1e-6));
    const mW = boxMean(w, W, H, r), mI = boxMean(wI, W, H, r), mP = boxMean(wP, W, H, r);
    const mII = boxMean(wII, W, H, r), mIP = boxMean(wIP, W, H, r);
    const a = new Float32Array(N), b = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const n = mW[i] + 1e-6, xi = mI[i] / n, yi = mP[i] / n;
      const cov = mIP[i] / n - xi * yi, vr = mII[i] / n - xi * xi;
      // Slope stays between 0 and 4: a negative slope would mean the maps
      // disagree about what is in front, and then the iPhone wins via b.
      a[i] = Math.min(4, Math.max(0, (cov + lambda * gA) / (vr + lambda)));
      b[i] = yi - a[i] * xi;
    }
    // Heavy blur of a and b (two box passes, about a Gaussian), so the
    // re-scaling changes slowly and adds no edges of its own.
    const sa = boxMean(boxMean(a, W, H, r), W, H, r), sb = boxMean(boxMean(b, W, H, r), W, H, r);
    const q = new Float32Array(N);
    for (let i = 0; i < N; i++) q[i] = sa[i] * I[i] + sb[i];
    return q;
  }

  // Pass 1: every pixel counts the same.
  let q = fit(new Float32Array(N).fill(1));
  // Pass 2: pixels far off the first fit (misaligned edges) count much less.
  const w = new Float32Array(N);
  for (let i = 0; i < N; i++) { const e = (p[i] - q[i]) / 0.06; w[i] = 1 / (1 + e * e); }
  q = fit(w);
  for (let i = 0; i < N; i++) q[i] = Math.min(1, Math.max(0, q[i]));
  return { d: q, w: W, h: H };
}

// Mean over a (2r+1)² window, using a summed-area table (edges use the part
// of the window inside the image).
function boxMean(src, W, H, r) {
  const S = new Float64Array((W + 1) * (H + 1));
  for (let y = 0; y < H; y++) {
    let row = 0;
    for (let x = 0; x < W; x++) { row += src[y * W + x]; S[(y + 1) * (W + 1) + x + 1] = S[y * (W + 1) + x + 1] + row; }
  }
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const y0 = Math.max(0, y - r), y1 = Math.min(H, y + r + 1);
    for (let x = 0; x < W; x++) {
      const x0 = Math.max(0, x - r), x1 = Math.min(W, x + r + 1);
      const sum = S[y1 * (W + 1) + x1] - S[y0 * (W + 1) + x1] - S[y1 * (W + 1) + x0] + S[y0 * (W + 1) + x0];
      out[y * W + x] = sum / ((y1 - y0) * (x1 - x0));
    }
  }
  return out;
}

// The iPhone / AI / Both buttons in Depth > Fix.
function refreshSourceButtons() {
  document.querySelectorAll('[data-src]').forEach(btn => {
    const k = btn.dataset.src;
    btn.classList.toggle('on', k === source);
    btn.disabled = (k === 'embedded' || k === 'combined') && !depthMaps.embedded;
  });
}
document.querySelectorAll('[data-src]').forEach(btn => btn.onclick = () => {
  const k = btn.dataset.src;
  if (busy || k === source) return;
  if (k === 'embedded') { useDepth('embedded'); render(); toast('Using the iPhone depth map'); }
  else if (!depthMaps.ai) estimate(k);                      // runs the AI first
  else { useDepth(k); render(); toast(k === 'combined' ? 'Using iPhone + AI depth' : 'Using AI depth'); }
  refreshUI();
});

// New depth map: stay in Bokeh or Depth if one of those is open, otherwise
// show the map so its alignment can be checked first.
function afterDepth() { setSection(section === 'photo' ? 'depth' : section); }

// Normalize any raw map to 0..1 (both AI output and Apple disparity: larger = nearer).
function normalize(raw) {
  let lo = Infinity, hi = -Infinity;
  for (const v of raw) if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const span = hi - lo || 1, out = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = Number.isFinite(raw[i]) ? (raw[i] - lo) / span : 0;
  return out;
}
function setDepth(raw) {
  depth = normalize(raw);
  depthImg = null; bokehDirty = true;
  setFocus(sampleDepth(focusUV[0], focusUV[1]));
}

// ---------- Depth value with user adjustments ----------
const num = id => Number($(id).value);
function adjusted(i) {
  let v = (depth[i] - 0.5) * num('contrast') + 0.5;
  v = v < 0 ? 0 : v > 1 ? 1 : v;
  return $('invert').checked ? 1 - v : v;
}

// Colour maps. Turbo uses Google's polynomial approximation.
const maps = {
  gray: v => [v * 255, v * 255, v * 255],
  turbo: x => [
    34.61 + x * (1172.33 - x * (10793.56 - x * (33300.12 - x * (38394.49 - x * 14825.05)))),
    23.31 + x * (557.33 + x * (1225.33 - x * (3574.96 - x * (1073.77 + x * 707.56)))),
    27.2 + x * (3211.1 - x * (15327.97 - x * (27814 - x * (22569.18 - x * 6838.66)))),
  ],
  magma: x => [  // small hand-tuned magma-like ramp
    255 * Math.min(1, 0.05 + 1.6 * x - 0.4 * x * x),
    255 * Math.max(0, Math.min(1, -0.1 + 1.1 * x * x)),
    255 * Math.max(0, Math.min(1, 0.3 + 1.2 * x - 1.6 * x * x + 0.9 * x * x * x)),
  ],
};

function buildDepthImage() {
  const c = document.createElement('canvas'); c.width = dw; c.height = dh;
  const k = c.getContext('2d'), im = k.createImageData(dw, dh), f = maps[cmap];
  for (let i = 0; i < depth.length; i++) {
    const [r, g, b] = f(adjusted(i));
    im.data[i * 4] = r; im.data[i * 4 + 1] = g; im.data[i * 4 + 2] = b; im.data[i * 4 + 3] = 255;
  }
  k.putImageData(im, 0, 0);
  return c;
}

// ---------- Rendering ----------
function setSection(s) {
  section = s;
  mode = s === 'photo' ? 'rgb' : s === 'bokeh' ? 'bokeh' : depthView;
  refreshUI();
  render();
}
document.querySelectorAll('[data-section]').forEach(b => b.onclick = () => setSection(b.dataset.section));

// Depth mode views. Strength means opacity in Mix, relief in 3D, nothing for the plain map.
function setDepthView(v, go = true) {
  depthView = v;
  document.querySelectorAll('[data-view]').forEach(b => b.classList.toggle('on', b.dataset.view === v));
  $('viewOut').textContent = { depth: 'Map', blend: 'Mix', cloud: '3D' }[v];
  $('strengthTab').hidden = v === 'depth';
  document.querySelectorAll('[data-for]').forEach(l => l.hidden = l.dataset.for !== v);
  if (v === 'depth' && $('strengthTab').classList.contains('on')) $('strengthTab').click();   // fold it
  updateStrength();
  if (go) setSection('depth');
}
document.querySelectorAll('[data-view]').forEach(b => b.onclick = () => setDepthView(b.dataset.view));
function updateStrength() {
  $('strengthOut').textContent = depthView === 'cloud' ? num('relief').toFixed(1) : Math.round(num('opacity') * 100) + '%';
}

// Preview: the on-screen canvas at screen resolution (fast).
function render() {
  if (!hasPhoto) return;
  const screenPx = Math.min(2560, Math.max(innerWidth, innerHeight) * (devicePixelRatio || 1));
  const s = Math.min(1, screenPx / Math.max(photo.width, photo.height));
  view.width = Math.round(photo.width * s); view.height = Math.round(photo.height * s);
  draw(view, ctx, peaking);
  applyZoom();
}

// Paint the current mode into any canvas at that canvas's size.
function draw(cv, c, peak = false) {
  if (mode === 'cloud' && depth) return drawCloud(cv, c);
  if (mode === 'bokeh' && depth) return drawBokeh(cv, c, peak);
  c.imageSmoothingQuality = 'high';
  c.drawImage(photo, 0, 0, cv.width, cv.height);
  if (mode === 'rgb' && grade === 'warm') warmFade(cv, c);
  if (!depth || mode === 'rgb') return;
  depthImg ||= buildDepthImage();
  c.globalAlpha = mode === 'blend' ? num('opacity') : 1;
  c.drawImage(depthImg, 0, 0, cv.width, cv.height);
  c.globalAlpha = 1;
}

// Warm, faded colour grade on a 2D canvas. Same maths as the fade in the bokeh
// composite shader (bokeh.js), so Photo and Bokeh modes look alike.
// Worked in bands of 512 rows so a 12 MP export never holds a second full copy.
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
function warmFade(cv, c) {
  const W = cv.width;
  for (let y0 = 0; y0 < cv.height; y0 += 512) {
    const h = Math.min(512, cv.height - y0), im = c.getImageData(0, y0, W, h), d = im.data;
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i] / 255, g = d[i + 1] / 255, b = d[i + 2] / 255;
      const l = 0.299 * r + 0.587 * g + 0.114 * b, t = smooth(0.45, 0.95, l);
      // Less saturation, lifted warm blacks, warmth easing off toward white.
      d[i]     = 255 * (0.07  + (l + (r - l) * 0.78) * (0.95 + (0.93 - 0.95) * t));
      d[i + 1] = 255 * (0.055 + (l + (g - l) * 0.78) * (0.89 + (0.92 - 0.89) * t));
      d[i + 2] = 255 * (0.035 + (l + (b - l) * 0.78) * (0.76 + (0.89 - 0.76) * t));
    }
    c.putImageData(im, 0, y0);
  }
}

// Lens blur from depth. Falls back to the plain photo if WebGL is missing.
// Big outputs are composited in bands of 512 rows so the WebGL canvas stays small;
// a full 12 MP WebGL canvas next to the 2D canvases is what made iOS Safari crash.
function drawBokeh(cv, c, peak) {
  try {
    bokeh ||= new Bokeh();
    bokeh.fade = grade === 'warm';
    if (bokehDirty) { bokeh.setImage(photo, depth, dw, dh); bokehDirty = false; }
    bokeh.prepare(num('aperture'), focus, BLADES, irisRoundness(), num('glow'), CHARACTERS[lensChar]);
    const W = cv.width, H = cv.height, BAND = cv === view ? H : 512;
    for (let y = 0; y < H; y += BAND) {
      const h = Math.min(BAND, H - y);
      c.drawImage(bokeh.composite(W, H, y, h, peak), 0, y);
    }
  } catch (e) {
    c.drawImage(photo, 0, 0, cv.width, cv.height);
    toast('Bokeh needs WebGL: ' + e.message);
  }
}

// Redraw at most once per frame while sliders move.
let pending = 0;
function scheduleRender() { if (!pending) pending = requestAnimationFrame(() => { pending = 0; render(); }); }

// Map a tap on the screen to normalized image coordinates (canvas uses object-fit: contain).
function tapToImage(e) {
  const r = view.getBoundingClientRect(), s = Math.min(r.width / view.width, r.height / view.height);
  const w = view.width * s, h = view.height * s;
  const u = (e.clientX - r.left - (r.width - w) / 2) / w, v = (e.clientY - r.top - (r.height - h) / 2) / h;
  return u >= 0 && u <= 1 && v >= 0 && v <= 1 ? [u, v] : null;
}

// 3D point cloud: each sampled pixel is pushed toward the viewer by its depth,
// rotated by yaw/pitch, then perspective projected and painted back to front.
function drawCloud(cv, ctx) {
  const w = cv.width, h = cv.height;
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, w, h);
  photoData ||= pctx.getImageData(0, 0, photo.width, photo.height).data;
  const rgb = photoData, pw = photo.width, ph = photo.height;
  const step = Math.max(1, Math.ceil(Math.max(dw, dh) / 220));
  const relief = num('relief') * 0.5;
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const aspect = h / w, scale = Math.min(w, h) * 1.1;
  const pts = [];
  for (let y = 0; y < dh; y += step) for (let x = 0; x < dw; x += step) {
    const X = x / dw - 0.5, Y = (y / dh - 0.5) * aspect, Z = (adjusted(y * dw + x) - 0.5) * relief;
    const x1 = X * cy + Z * sy, z1 = Z * cy - X * sy;              // yaw around Y
    const y2 = Y * cp - z1 * sp, z2 = z1 * cp + Y * sp;            // pitch around X
    const persp = scale / (1.6 - z2);
    const src = (Math.min(ph - 1, (y / dh * ph) | 0) * pw + Math.min(pw - 1, (x / dw * pw) | 0)) * 4;
    pts.push([x1 * persp + w / 2, y2 * persp + h / 2, z2, src]);
  }
  pts.sort((a, b) => a[2] - b[2]);
  const size = Math.max(2, w / 150);
  for (const [px, py, , s] of pts) {
    ctx.fillStyle = `rgb(${rgb[s]},${rgb[s + 1]},${rgb[s + 2]})`;
    ctx.fillRect(px, py, size, size);
  }
}

// Preview-only pinch zoom and pan; exports retain the original framing.
let zoom = 1, panX = 0, panY = 0;
const pointers = new Map();
let gesture = null, moved = false, multi = false;
function applyZoom() {
  const stage = $('stage');
  const w = stage.clientWidth, h = stage.clientHeight;
  const fit = Math.min(w / (view.width || 1), h / (view.height || 1));
  const bx = Math.max(0, (view.width * fit * zoom - w) / 2);
  const by = Math.max(0, (view.height * fit * zoom - h) / 2);
  panX = Math.max(-bx, Math.min(bx, panX));
  panY = Math.max(-by, Math.min(by, panY));
  view.style.transform = zoom === 1 ? 'none' : `translate(${panX}px,${panY}px) scale(${zoom})`;
}
function resetZoom() {
  pointers.clear(); gesture = null; moved = false; multi = false;
  zoom = 1; panX = panY = 0; view.style.transform = 'none';
}
function pair() {
  const [a,b] = [...pointers.values()];
  return { x:(a.x+b.x)/2, y:(a.y+b.y)/2, d:Math.max(1,Math.hypot(a.x-b.x,a.y-b.y)) };
}
function focusTap(e) {
  if (mode !== 'bokeh' || !depth) return;
  const uv = tapToImage(e); if (!uv) return;
  // Average a small neighbourhood so a tap on an edge does not pick a stray value.
  focusUV = uv;
  setFocus(sampleDepth(uv[0], uv[1]));
  const ring = $('focusRing');
  ring.style.left = e.clientX + 'px'; ring.style.top = e.clientY + 'px';
  ring.classList.add('show'); setTimeout(() => ring.classList.remove('show'), 50);
  scheduleRender();
}
view.addEventListener('pointerdown', e => {
  if (!hasPhoto) return;
  if (!pointers.size) { moved = false; multi = false; }
  pointers.set(e.pointerId, {x:e.clientX,y:e.clientY});
  view.setPointerCapture(e.pointerId);
  if (pointers.size >= 2) {
    multi = true;
    const p = pair();
    gesture = {...p, zoom, panX, panY};
  } else gesture = {x:e.clientX,y:e.clientY,panX,panY};
});
view.addEventListener('pointermove', e => {
  if (!pointers.has(e.pointerId)) return;
  const prev = pointers.get(e.pointerId);
  pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
  if (pointers.size >= 2) {
    const p = pair(), r = $('stage').getBoundingClientRect();
    zoom = Math.max(1,Math.min(8,gesture.zoom*p.d/gesture.d));
    const k = zoom/gesture.zoom;
    const cx = r.left+r.width/2, cy = r.top+r.height/2;
    panX = p.x-cx-(gesture.x-cx-gesture.panX)*k;
    panY = p.y-cy-(gesture.y-cy-gesture.panY)*k;
    applyZoom(); return;
  }
  if (!gesture || multi) return;
  if (Math.hypot(e.clientX-gesture.x,e.clientY-gesture.y)>6) moved=true;
  if (!moved) return;
  if (mode === 'cloud' && zoom === 1) {
    yaw += (e.clientX-prev.x)*0.008;
    pitch = Math.max(-1.2,Math.min(1.2,pitch-(e.clientY-prev.y)*0.008));
    scheduleRender();
  } else if (zoom>1) {
    panX=gesture.panX+e.clientX-gesture.x;
    panY=gesture.panY+e.clientY-gesture.y;
    applyZoom();
  }
});
function finishPointer(e) {
  if (!pointers.has(e.pointerId)) return;
  pointers.delete(e.pointerId);
  if (!pointers.size) {
    if (!multi && !moved && e.type==='pointerup') focusTap(e);
    gesture=null;
  } else if (pointers.size>=2) gesture={...pair(),zoom,panX,panY};
}
view.addEventListener('pointerup',finishPointer);
view.addEventListener('pointercancel',finishPointer);
view.addEventListener('lostpointercapture',finishPointer);
window.addEventListener('resize',applyZoom);

function setFocus(value) {
  focus = Math.max(0, Math.min(1, value));
  $('focusDepth').value = focus;
  $('focusOut').textContent = Math.round(focus * 100) + '%';
}
$('focusDepth').oninput = () => { setFocus(num('focusDepth')); scheduleRender(); };
$('toggleUI').onclick = () => {
  const hidden = document.body.classList.toggle('clean-view');
  $('toggleUI').setAttribute('aria-pressed', String(hidden));
  $('toggleUI').setAttribute('aria-label', hidden ? 'Show controls' : 'Hide controls');
  $('toggleUI').title = hidden ? 'Show controls' : 'Hide controls';
};

// Aperture: label it in f-stops and redraw.
// The diaphragm itself is fixed (the blade sliders made little visible
// difference): 9 blades, circular wide open, turning slightly polygonal as the
// lens is stopped down, like a real lens. Rounded to 0.02 so the shader
// kernel is only rebuilt when the shape visibly changes.
const BLADES = 9, BLADE_CURVE = 0.6;
function irisRoundness() {
  const r = BLADE_CURVE + (1 - BLADE_CURVE) * num('aperture') ** 3;
  return Math.round(r * 50) / 50;
}
function updateAperture() {
  // Slider 0..1 maps to f/16..f/1.4 on a log scale, like aperture stops.
  const f = 16 * (1.4 / 16) ** num('aperture');
  $('fOut').textContent = 'f/' + (f < 10 ? f.toFixed(1).replace('.0', '') : Math.round(f));
  scheduleRender();
}
$('aperture').oninput = updateAperture;
document.querySelectorAll('[data-char]').forEach(b => b.onclick = () => {
  lensChar = b.dataset.char;
  $('lensOut').textContent = b.textContent;
  document.querySelectorAll('[data-char]').forEach(x => x.classList.toggle('on', x === b));
  scheduleRender();
});
// Colour grade: one setting, shown in both the Photo and the Bokeh toolbar.
document.querySelectorAll('[data-grade]').forEach(b => b.onclick = () => {
  grade = b.dataset.grade;
  document.querySelectorAll('[data-grade]').forEach(x => x.classList.toggle('on', x.dataset.grade === grade));
  document.querySelectorAll('.gradeOut').forEach(o => o.textContent = grade === 'warm' ? 'Warm' : 'Original');
  scheduleRender();
});
$('peak').onclick = () => {
  peaking = !peaking;
  $('peak').setAttribute('aria-pressed', peaking);
  scheduleRender();
};
updateAperture();

const fmt = {
  contrast: v => v.toFixed(2),
  opacity: v => Math.round(v * 100) + '%',
  relief: v => v.toFixed(2),
  glow: v => v ? v.toFixed(1) : 'Off',
};
for (const id of ['contrast', 'opacity', 'relief', 'glow']) {
  $(id).oninput = () => {
    $(id + 'Out').textContent = fmt[id](num(id));
    if (id === 'contrast') depthImg = null;
    updateStrength();
    scheduleRender();
  };
}
$('invert').onchange = () => { depthImg = null; render(); };
document.querySelectorAll('[data-cmap]').forEach(b => b.onclick = () => {
  cmap = b.dataset.cmap; depthImg = null;
  $('cmapOut').textContent = b.textContent;
  document.querySelectorAll('[data-cmap]').forEach(x => x.classList.toggle('on', x === b));
  render();
});

// ---------- Saving ----------
async function save(blob, name) {
  closeSheets();
  const file = new File([blob], name, { type: blob.type });
  if (navigator.canShare?.({ files: [file] })) {       // iOS share sheet: Save Image / Save to Files
    try { await navigator.share({ files: [file] }); return; }
    catch (e) { if (e.name === 'AbortError') return; }
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}

// Render the current view at the photo's full resolution into a detached canvas
// (the on-screen one is never enlarged), encode it, then free the memory.
function exportView(type, ext) {
  closeSheets();
  toast('Rendering full resolution…', 0);
  // Let the toast paint before the heavy work blocks the page.
  setTimeout(() => {
    const out = document.createElement('canvas');
    out.width = photo.width; out.height = photo.height;
    try {
      draw(out, out.getContext('2d'));
      bokeh?.release();
      out.toBlob(b => {
        const w = out.width, h = out.height;
        out.width = out.height = 0;
        if (!b) { toast('Could not encode the image'); return; }
        offerSave(b, `${mode}-${stamp()}.${ext}`, `${w}×${h} ${ext.toUpperCase()} ready`);
        render();
      }, type, 0.95);
    } catch (e) {
      out.width = out.height = 0;
      toast('Export failed: ' + e.message, 6000);
    }
  }, 50);
}

// The share sheet only opens from a fresh tap, and a full-size render takes too
// long to still count as one, so the finished file waits behind a "Save" tap.
function offerSave(blob, name, msg) {
  const t = $('toast');
  toast(msg + ' • tap to save', 0);
  t.classList.add('action');
  t.onclick = () => { t.onclick = null; t.classList.remove('action', 'show'); save(blob, name); };
}

const stamp = () => new Date().toISOString().slice(0, 19).replace(/[-:T]/g, '');
const savers = {
  photo: () => { closeSheets(); toast('Encoding…', 0); photo.toBlob(b => offerSave(b, `photo-${stamp()}.jpg`, 'Photo ready'), 'image/jpeg', 0.95); },
  viewJpg: () => exportView('image/jpeg', 'jpg'),
  viewPng: () => exportView('image/png', 'png'),
  png16: () => save(png16(), `${source}-depth-${stamp()}.png`),
  exr: () => save(exr(), `${source}-depth-${stamp()}.exr`),
};
document.querySelectorAll('[data-save]').forEach(b => b.onclick = () => savers[b.dataset.save]());

// 16-bit grayscale PNG writer (stored, uncompressed deflate blocks).
const cat = (...a) => { const o = new Uint8Array(a.reduce((n, x) => n + x.length, 0)); let p = 0; for (const x of a) { o.set(x, p); p += x.length; } return o; };
const ascii = s => new TextEncoder().encode(s);
const be32 = n => Uint8Array.of(n >>> 24, n >>> 16, n >>> 8, n);
const CRC = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; return c; });
const crc = a => { let c = -1; for (const v of a) c = CRC[(c ^ v) & 255] ^ (c >>> 8); return (c ^ -1) >>> 0; };
const chunk = (t, d) => { const a = cat(ascii(t), d); return cat(be32(d.length), a, be32(crc(a))); };
function zlibStore(a) {
  let s1 = 1, s2 = 0; const parts = [Uint8Array.of(0x78, 1)];
  for (let p = 0; p < a.length; p += 65535) {
    const blk = a.subarray(p, p + 65535), n = blk.length;
    parts.push(Uint8Array.of(p + n >= a.length ? 1 : 0, n & 255, n >>> 8, ~n & 255, (~n >>> 8) & 255), blk);
    for (const v of blk) { s1 = (s1 + v) % 65521; s2 = (s2 + s1) % 65521; }
  }
  return cat(...parts, be32(((s2 << 16) | s1) >>> 0));
}
function png16() {
  const stride = 1 + dw * 2, raw = new Uint8Array(dh * stride);
  for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) {
    const v = Math.round(adjusted(y * dw + x) * 65535), i = y * stride + 1 + x * 2;
    raw[i] = v >>> 8; raw[i + 1] = v & 255;
  }
  const ihdr = cat(be32(dw), be32(dh), Uint8Array.of(16, 0, 0, 0, 0));
  return new Blob([cat(Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10), chunk('IHDR', ihdr), chunk('IDAT', zlibStore(raw)), chunk('IEND', new Uint8Array()))], { type: 'image/png' });
}

// OpenEXR, single FLOAT channel "Y", uncompressed scanlines.
function exr() {
  const le32 = n => { const a = new Uint8Array(4); new DataView(a.buffer).setUint32(0, n, true); return a; };
  const f32 = n => { const a = new Uint8Array(4); new DataView(a.buffer).setFloat32(0, n, true); return a; };
  const z = s => cat(ascii(s), Uint8Array.of(0));
  const attr = (n, t, d) => cat(z(n), z(t), le32(d.length), d);
  const box = cat(le32(0), le32(0), le32(dw - 1), le32(dh - 1));
  const header = cat(le32(20000630), le32(2),
    attr('channels', 'chlist', cat(z('Y'), le32(2), le32(0), le32(1), le32(1), Uint8Array.of(0))),
    attr('compression', 'compression', Uint8Array.of(0)),
    attr('dataWindow', 'box2i', box), attr('displayWindow', 'box2i', box),
    attr('lineOrder', 'lineOrder', Uint8Array.of(0)),
    attr('pixelAspectRatio', 'float', f32(1)),
    attr('screenWindowCenter', 'v2f', cat(f32(0), f32(0))),
    attr('screenWindowWidth', 'float', f32(1)), Uint8Array.of(0));
  const offs = new Uint8Array(dh * 8), od = new DataView(offs.buffer);
  const rowLen = 8 + dw * 4, rows = new Uint8Array(dh * rowLen), rd = new DataView(rows.buffer);
  for (let y = 0; y < dh; y++) {
    const p = y * rowLen;
    od.setBigUint64(y * 8, BigInt(header.length + offs.length + p), true);
    rd.setInt32(p, y, true); rd.setUint32(p + 4, dw * 4, true);
    for (let x = 0; x < dw; x++) rd.setFloat32(p + 8 + x * 4, adjusted(y * dw + x), true);
  }
  return new Blob([header, offs, rows], { type: 'application/octet-stream' });
}

// ---------- Boot ----------
if ('serviceWorker' in navigator) navigator.serviceWorker.register('./sw.js', { updateViaCache: 'none' }).catch(() => {});
setDepthView('depth', false);
refreshUI();
