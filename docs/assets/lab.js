// mooncv matching bench: warps the plate with the engine, detects ORB keypoints
// on both plates, matches them by Hamming distance and paints the result.

import { createEngine } from "./engine-client.js";

const W = 520, H = 400, BX = 580;
const $ = sel => document.querySelector(sel);
const L = (en, zh) => (document.documentElement.lang || "en").startsWith("zh") ? zh : en;

const PIPE = [
  { key: "blur", op: 0, tag: "GAUSSIAN BLUR · 3×3 · σ 1.0", fn: "gaussian_blur(ksize=3, sigma=1.0)" },
  { key: "sharpen", op: 1, tag: "SHARPEN · UNSHARP 3×3", fn: "convolve2d_tile(src, sharp3x3)" },
  { key: "erode", op: 2, tag: "ERODE · 3×3", fn: "morphology_ex(src, Erode, ksize=3)" },
  { key: "edges", op: 3, tag: "CANNY · 50 → 150", fn: "canny(src, 50.0, 150.0)" },
];

let sceneCanvas = null;
let sourceBytes = null;
let warpCanvas = null;
let matchData = null;
let status = { en: "Booting the engine…", zh: "正在启动引擎……" };
const pipeCache = new Map();

const engine = createEngine();

function setStatus(en, zh) {
  status = { en, zh };
  $("#match-status").textContent = L(en, zh);
}

async function rasterScene() {
  const holder = document.querySelector('svg[width="0"]');
  let xml = new XMLSerializer().serializeToString(holder);
  xml = xml.replace(/width="0"[\s\S]{0,30}?height="0"/, `width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"`);
  xml = xml.replace(/<svg([^>]*)>([\s\S]*)<\/svg>/, (m, attrs, body) =>
    `<svg${attrs}><rect width="${W}" height="${H}" fill="#0a1117"/>${body}<use href="#scene" width="${W}" height="${H}"/></svg>`);
  const img = new Image();
  img.decoding = "sync";
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(xml);
  await img.decode();
  const cv = document.createElement("canvas");
  cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, W, H);
  sceneCanvas = cv;
  sourceBytes = new Uint8Array(ctx.getImageData(0, 0, W, H).data);
}

function toImageData(bytes, w = W, h = H) {
  const out = new Uint8ClampedArray(w * h * 4);
  out.set(bytes.subarray(0, w * h * 4));
  return new ImageData(out, w, h);
}

function tintEdges(bytes) {
  const out = new ImageData(W, H);
  const d = out.data;
  for (let i = 0, n = W * H; i < n; i++) {
    const j = i * 4;
    if (bytes[j] > 110) { d[j] = 243; d[j + 1] = 183; d[j + 2] = 106; }
    else { d[j] = 10; d[j + 1] = 16; d[j + 2] = 22; }
    d[j + 3] = 255;
  }
  return out;
}

function drawPoints(ctx, pts) {
  ctx.save();
  ctx.strokeStyle = "#f7cf96";
  ctx.lineWidth = 1.2;
  for (const [x, y] of pts) {
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.fillStyle = "#c7563f";
  for (const [x, y] of pts) {
    ctx.beginPath();
    ctx.arc(x, y, 1.05, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function renderMatch(m) {
  const ca = $("#plate-a"), cb = $("#plate-b");
  const ga = ca.getContext("2d"), gb = cb.getContext("2d");
  ga.clearRect(0, 0, W, H);
  gb.clearRect(0, 0, W, H);
  ga.drawImage(sceneCanvas, 0, 0, W, H);
  if (warpCanvas) gb.drawImage(warpCanvas, 0, 0, W, H); else gb.drawImage(sceneCanvas, 0, 0, W, H);
  const a = m.a || [], b = m.b || [], matches = m.matches || [];
  drawPoints(ga, a);
  drawPoints(gb, b);

  let lines = "";
  for (const [qi, ti, dist] of matches) {
    const pa = a[qi], pb = b[ti];
    if (!pa || !pb) continue;
    const op = Math.max(0.2, Math.min(0.92, 0.95 - dist / 170));
    const wdt = dist < 40 ? 1.35 : 0.95;
    lines += `<line x1="${pa[0].toFixed(1)}" y1="${pa[1].toFixed(1)}" x2="${(pb[0] + BX).toFixed(1)}" y2="${pb[1].toFixed(1)}" stroke="#e0704f" stroke-width="${wdt}" stroke-opacity="${op.toFixed(2)}"/>`;
  }
  $("#match-lines").innerHTML = lines;

  const kpA = m.kp_a ?? a.length;
  const kpB = m.kp_b ?? b.length;
  $("#kp-a-count").textContent = String(kpA);
  $("#kp-b-count").textContent = String(kpB);
  $("#matches-count").textContent = String(matches.length);
  const mean = matches.length ? matches.reduce((s, x) => s + x[2], 0) / matches.length : 0;
  $("#match-distance").textContent = mean ? mean.toFixed(1) : "—";
  setStatus(
    `ORB ready · ${kpA} + ${kpB} keypoints · ${matches.length} matches`,
    `ORB 就绪 · ${kpA} + ${kpB} 个关键点 · ${matches.length} 对匹配`,
  );
}

async function runMatching() {
  const btn = $("#btn-rerun");
  if (btn) btn.disabled = true;
  setStatus("ORB is matching the two plates…", "ORB 正在比对两张底片……");
  try {
    const raw = await engine.call("match_features");
    const m = JSON.parse(raw);
    if (!m.ok) throw new Error("match_features failed");
    matchData = m;
    renderMatch(m);
  } catch (err) {
    setStatus("Matching failed", "匹配失败");
  }
  if (btn) btn.disabled = false;
}

// ---------- pipeline rack ----------
function paintPipe(key, imageData) {
  const item = PIPE.find(p => p.key === key);
  const ctx = $("#pipe-canvas").getContext("2d");
  ctx.clearRect(0, 0, W, H);
  ctx.putImageData(imageData, 0, 0);
  $("#pipe-tag").textContent = item.tag;
  $("#pipe-fn").textContent = item.fn;
}

async function selectPipe(key) {
  const item = PIPE.find(p => p.key === key);
  if (!item) return;
  document.querySelectorAll("#pipe-ops button").forEach(b => b.classList.toggle("on", b.dataset.op === key));
  $("#pipe-tag").textContent = item.tag;
  $("#pipe-fn").textContent = item.fn;
  const cached = pipeCache.get(key);
  if (cached) {
    paintPipe(key, cached.img);
    $("#pipe-time").textContent = `${cached.ms.toFixed(0)} ms · cached`;
    return;
  }
  if (pipeCache.has("__pending_" + key)) return;
  pipeCache.set("__pending_" + key, true);
  $("#pipe-time").textContent = L("running…", "计算中……");
  const t0 = performance.now();
  try {
    const bytes = await engine.call("process", item.op);
    const dt = performance.now() - t0;
    if (bytes && bytes.length === W * H * 4) {
      const img = item.op === 3 ? tintEdges(bytes) : toImageData(bytes);
      pipeCache.set(key, { img, ms: dt });
      paintPipe(key, img);
      if ($("#pipe-ops button.on")?.dataset.op === key) $("#pipe-time").textContent = `${dt.toFixed(0)} ms`;
    }
  } catch (err) {
    if ($("#pipe-ops button.on")?.dataset.op === key) $("#pipe-time").textContent = "—";
  }
  pipeCache.delete("__pending_" + key);
}

function bind() {
  document.querySelectorAll("#pipe-ops button").forEach(btn => {
    btn.addEventListener("click", () => selectPipe(btn.dataset.op));
  });
  const rerun = $("#btn-rerun");
  if (rerun) rerun.addEventListener("click", () => { if (matchData) runMatching(); });
  document.addEventListener("mooncv:lang", () => {
    $("#match-status").textContent = L(status.en, status.zh);
  });
  window.addEventListener("pagehide", () => engine.close(), { once: true });
}

(async function boot() {
  bind();
  try {
    await rasterScene();
  } catch {
    setStatus("Could not rasterise the plate", "底片光栅化失败");
    return;
  }
  const pipeCtx = $("#pipe-canvas").getContext("2d");
  pipeCtx.drawImage(sceneCanvas, 0, 0, W, H);
  const ca = $("#plate-a").getContext("2d");
  ca.drawImage(sceneCanvas, 0, 0, W, H);
  $("#plate-b").getContext("2d").drawImage(sceneCanvas, 0, 0, W, H);

  try {
    const ok = await engine.call("load_scene", sourceBytes.slice(), W, H);
    if (!ok) throw new Error("load_scene refused");
    setStatus("Warping the second plate with warp_affine…", "正在用 warp_affine 扰动第二张底片……");
    const warped = await engine.call("warp_scene");
    if (!warped || warped.length !== W * H * 4) throw new Error("warp_scene failed");
    warpCanvas = document.createElement("canvas");
    warpCanvas.width = W; warpCanvas.height = H;
    warpCanvas.getContext("2d").putImageData(toImageData(warped), 0, 0);
    const ctx = $("#plate-b").getContext("2d");
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(warpCanvas, 0, 0, W, H);
    await runMatching();
    selectPipe("edges");
  } catch (err) {
    setStatus("Engine offline · run the Docs workflow", "引擎离线 · 请运行 Docs 工作流");
  }
})();
