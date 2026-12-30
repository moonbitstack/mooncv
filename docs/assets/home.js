// mooncv home page: rasterises the Baker Street plate and lets the compiled
// mooncv engine do every examination. Nothing here re-implements an operator.

import { createEngine } from "./engine-client.js";

const W = 520, H = 400;
const FW = 114, FH = 90;
// Template boxes inside the plate, used for NCC template matching.
const FACE_TPL = [54, 192, 70, 76];
const SUBJ_TPL = [216, 156, 88, 216];

const OPS = {
  blur:    { idx: 0, short: "BLUR",    en: "Gaussian blur", zh: "高斯模糊",    fn: "gaussian_blur · 3×3 · σ 1.0" },
  sharpen: { idx: 1, short: "SHARPEN", en: "Sharpen",       zh: "锐化",        fn: "convolve2d_tile · unsharp 3×3" },
  erode:   { idx: 2, short: "ERODE",   en: "Erode",         zh: "腐蚀",        fn: "morphology_ex(Erode) · 3×3" },
  edges:   { idx: 3, short: "EDGES",   en: "Sobel / Canny", zh: "Sobel / Canny", fn: "canny(50, 150) · fast_detect" },
  face:    { idx: 4, short: "FACES",   en: "Face frame",    zh: "人脸框",      fn: "match_template(NCC) · frame" },
};

const MICRO = {
  blur: {
    en: { name: "Gaussian blur", note: "Gaussian 3×3 · σ 1.0 · normalized, Σk = 1.000", outLabel: "Output luma", foot: "Each neighbour is multiplied by the Gaussian weight; the nine products are summed." },
    zh: { name: "高斯模糊", note: "高斯 3×3 · σ 1.0 · 已归一化，Σk = 1.000", outLabel: "输出亮度", foot: "每个邻域像素乘以高斯权重，九个乘积相加。" },
  },
  sharpen: {
    en: { name: "Sharpen", note: "Unsharp 3×3 kernel · Σk = 1 · centre weight 5", outLabel: "Output luma", foot: "The centre pixel keeps weight 5; its four orthogonal neighbours are subtracted." },
    zh: { name: "锐化", note: "Unsharp 3×3 卷积核 · Σk = 1 · 中心权重 5", outLabel: "输出亮度", foot: "中心像素保留权重 5，上下左右四个邻域被减去。" },
  },
  erode: {
    en: { name: "Erode", note: "Morphological erosion · min over 3×3 · no weights", outLabel: "Eroded luma", foot: "Erosion keeps the darkest value in the 3×3 support — bright detail shrinks, shadows close in." },
    zh: { name: "腐蚀", note: "形态学腐蚀 · 取 3×3 内最小值 · 无权重", outLabel: "腐蚀后亮度", foot: "腐蚀保留 3×3 范围内最暗的值 —— 高光细节收缩，暗部合拢。" },
  },
  edges: {
    en: { name: "Sobel edge", note: "Sobel X 3×3 · horizontal gradient · |Gx| clamped 0–255", outLabel: "Edge response", foot: "Right column minus left column, with the middle row weighted twice." },
    zh: { name: "Sobel 边缘", note: "Sobel X 3×3 · 水平梯度 · |Gx| 钳制到 0–255", outLabel: "边缘响应", foot: "右列减左列，中间一行的权重加倍。" },
  },
  face: {
    en: { name: "Face frame", note: "Ring probe 3×3 · 8 neighbours weighted 1/8 · centre excluded", outLabel: "Local contrast", foot: "The eight-neighbour ring mean is compared with the centre pixel to score local contrast at the focus." },
    zh: { name: "人脸框", note: "环形探针 3×3 · 8 个邻域权重 1/8 · 不含中心", outLabel: "局部对比度", foot: "把八邻域环均值与中心像素比较，给出焦点处的局部对比度。" },
  },
};

const $ = sel => document.querySelector(sel);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const L = (en, zh) => (document.documentElement.lang || "en").startsWith("zh") ? zh : en;
const round1 = v => Math.round(v * 10) / 10;
const fmt1 = v => {
  const r = round1(v);
  return Number.isInteger(r) ? String(r) : r.toFixed(1);
};
const fmtK = w => {
  if (w === 0) return "0";
  if (Math.abs(w) >= 1) return String(w);
  return String(Number(w.toFixed(4)));
};

let sceneCanvas = null;
let sourceData = null;
let sourceBytes = null;
let detectData = null;

// ---------- rasterise the inline SVG plate to real pixels ----------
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
  sourceData = ctx.getImageData(0, 0, W, H);
  sourceBytes = new Uint8Array(sourceData.data);
}

function toImageData(bytes, w = W, h = H) {
  const out = new Uint8ClampedArray(w * h * 4);
  out.set(bytes.subarray(0, w * h * 4));
  return new ImageData(out, w, h);
}

function tintEdges(bytes, w = W, h = H) {
  const out = new ImageData(w, h);
  const d = out.data;
  for (let i = 0, n = w * h; i < n; i++) {
    const on = bytes[i * 4] > 110;
    const j = i * 4;
    if (on) { d[j] = 243; d[j + 1] = 183; d[j + 2] = 106; }
    else { d[j] = 10; d[j + 1] = 16; d[j + 2] = 22; }
    d[j + 3] = 255;
  }
  return out;
}

function canvasFromImageData(img, w = img.width, h = img.height) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  c.getContext("2d").putImageData(img, 0, 0);
  return c;
}

function paintSource(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(sceneCanvas, 0, 0, canvas.width, canvas.height);
}

// ---------- HUD / frame drawing ----------
function frameMarkup(frame, label) {
  const { x, y, w: fw, h: fh } = frame;
  const text = `${label} ${Number(frame.score).toFixed(3)}`;
  const tw = Math.max(64, text.length * 6.25 + 12);
  const ly = y - 24 < 4 ? y + fh + 4 : y - 22;
  const lx = clamp(x, 2, W - tw - 2);
  const arm = Math.min(20, fw / 4, fh / 4);
  return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${fw.toFixed(1)}" height="${fh.toFixed(1)}" fill="none" stroke="#f3b76a" stroke-width="1" opacity=".42"/>` +
    `<g fill="none" stroke="#f3b76a" stroke-width="3.4" stroke-linecap="square">` +
    `<path d="M${x} ${y + arm}V${y}H${x + arm}M${x + fw - arm} ${y}H${x + fw}V${y + arm}M${x} ${y + fh - arm}V${y + fh}H${x + arm}M${x + fw - arm} ${y + fh}H${x + fw}V${y + fh - arm}"/>` +
    `</g>` +
    `<rect x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" width="${tw.toFixed(1)}" height="17" fill="#f3b76a"/>` +
    `<text x="${(lx + 6).toFixed(1)}" y="${(ly + 12.2).toFixed(1)}" font-family="Courier Prime, monospace" font-size="9.5" font-weight="700" fill="#101921" letter-spacing=".4">${text}</text>`;
}

function heroHudMarkup(det) {
  let s = `<g stroke="#f3b76a" stroke-width="1" opacity=".22"><path d="M173 0V400M347 0V400M0 133H520M0 267H520"/></g>` +
    `<g stroke="#f3b76a" stroke-width="2.2" fill="none" opacity=".8"><path d="M16 36V16h20M484 16h20v20M504 364v20h-20M36 384H16v-20"/></g>`;
  if (det && det.ok) {
    s += frameMarkup(det.subject, "SUBJECT");
    s += frameMarkup(det.face, "FACE");
  }
  return s;
}

function pointsMarkup(points) {
  let s = "";
  for (const [x, y] of points.slice(0, 64)) {
    s += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.2" fill="none" stroke="#f7cf96" stroke-width="1.3"/>` +
      `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="1.15" fill="#c7563f"/>`;
  }
  return s;
}

function drawFramesCanvas(ctx, det) {
  if (!det || !det.ok) return;
  const drawOne = (frame, label) => {
    const { x, y, w: fw, h: fh } = frame;
    ctx.save();
    ctx.strokeStyle = "#c39a56";
    ctx.lineWidth = 1;
    ctx.strokeRect(x, y, fw, fh);
    ctx.lineWidth = 3.2;
    ctx.lineCap = "square";
    const arm = Math.min(20, fw / 4, fh / 4);
    ctx.beginPath();
    ctx.moveTo(x, y + arm); ctx.lineTo(x, y); ctx.lineTo(x + arm, y);
    ctx.moveTo(x + fw - arm, y); ctx.lineTo(x + fw, y); ctx.lineTo(x + fw, y + arm);
    ctx.moveTo(x, y + fh - arm); ctx.lineTo(x, y + fh); ctx.lineTo(x + arm, y + fh);
    ctx.moveTo(x + fw - arm, y + fh); ctx.lineTo(x + fw, y + fh); ctx.lineTo(x + fw, y + fh - arm);
    ctx.stroke();
    const text = `${label} ${Number(frame.score).toFixed(3)}`;
    ctx.font = "700 10px 'Courier Prime', monospace";
    const tw = Math.max(68, ctx.measureText(text).width + 12);
    const ly = y - 24 < 4 ? y + fh + 4 : y - 22;
    const lx = clamp(x, 2, W - tw - 2);
    ctx.fillStyle = "rgba(243,183,106,.94)";
    ctx.fillRect(lx, ly, tw, 17);
    ctx.fillStyle = "#101921";
    ctx.fillText(text, lx + 6, ly + 12.5);
    ctx.restore();
  };
  drawOne(det.subject, "SUBJECT");
  drawOne(det.face, "FACE");
}

function drawPointsCanvas(ctx, points) {
  if (!points) return;
  ctx.save();
  ctx.lineWidth = 1.3;
  ctx.strokeStyle = "#f7cf96";
  for (const [x, y] of points.slice(0, 64)) {
    ctx.beginPath();
    ctx.arc(x, y, 3.2, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.fillStyle = "#c7563f";
  for (const [x, y] of points.slice(0, 64)) {
    ctx.beginPath();
    ctx.arc(x, y, 1.15, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

// ---------- proof prints (a worker of its own so the page stays responsive) ----------
const proofEngine = createEngine();
const proof = {
  started: false,
  done: { blur: false, sharpen: false, erode: false, trace: false, faces: false },
};

function setDev(id, on) {
  const dev = document.querySelector(`#${id}`)?.closest(".img")?.querySelector(".dev");
  if (dev) dev.classList.toggle("gone", !on);
}

async function developProofs() {
  if (proof.started) return;
  proof.started = true;
  try {
    const ok = await proofEngine.call("load_scene", sourceBytes.slice(), W, H);
    if (!ok) throw new Error("load_scene refused the plate");
    const detRaw = await proofEngine.call("detect", ...FACE_TPL, ...SUBJ_TPL);
    try {
      detectData = JSON.parse(detRaw);
      if (detectData && detectData.ok) {
        $("#hero-hud").innerHTML = heroHudMarkup(detectData);
        renderDesk(true);
      }
    } catch {}

    const jobs = [
      ["proof-blur", "mini-blur", 0, "blur"],
      ["proof-sharpen", "mini-sharpen", 1, "sharpen"],
      ["proof-erode", "mini-erode", 2, "erode"],
    ];
    for (const [mainId, miniId, op, key] of jobs) {
      const bytes = await proofEngine.call("process", op);
      if (!bytes || bytes.length !== W * H * 4) continue;
      const img = toImageData(bytes);
      $(`#${mainId}`).getContext("2d").putImageData(img, 0, 0);
      if (miniId) $(`#${miniId}`).getContext("2d").putImageData(img, 0, 0);
      proof.done[key] = true;
      setDev(mainId, false);
    }
    // Trace & points: Canny from the engine, FAST keypoints from detect().
    const edgeBytes = await proofEngine.call("process", 3);
    if (edgeBytes && edgeBytes.length === W * H * 4) {
      const cv = $("#proof-trace");
      const ctx = cv.getContext("2d");
      ctx.putImageData(tintEdges(edgeBytes), 0, 0);
      if (detectData && detectData.ok) drawPointsCanvas(ctx, detectData.keypoints);
      proof.done.trace = true;
      setDev("proof-trace", false);
    }
    // Face & pattern frame: the original plate with the matched frames.
    const cv = $("#proof-faces");
    const ctx = cv.getContext("2d");
    paintSource(cv);
    drawFramesCanvas(ctx, detectData);
    proof.done.faces = true;
    setDev("proof-faces", false);
    renderDesk(true);
  } catch (err) {
    document.querySelectorAll(".proof .dev").forEach(el => {
      el.textContent = L("engine unavailable", "引擎未就绪");
    });
    const msg = $("#stage-msg");
    if (msg) msg.textContent = L("Engine not built · run the Docs workflow", "引擎尚未构建 · 请运行 Docs 工作流");
  }
}

// ---------- the examination desk (its own worker, live window + probe) ----------
const deskEngine = createEngine();
let deskReady = false;
let deskDetect = null;
const state = { op: "blur", mode: "local", x: 270, y: 214, locked: false };

const wholeCache = new Map(); // op index -> canvas
let wholeBusy = false;
let wholeWant = null;
let winBusy = false;
let winWant = null;
let windowData = null; // { key, canvas, x0, y0 }
let probeBusy = false;
let probeWant = null;
let lastProbe = null;
let lastProbeKey = "";
let probeTimer = 0;

const stageCanvas = $("#stage-canvas");
const stageCtx = stageCanvas.getContext("2d");
const loupeCanvas = $("#loupe-canvas");
const loupeCtx = loupeCanvas.getContext("2d");

function opInfo() { return OPS[state.op]; }

function localBounds() {
  const x0 = clamp(Math.round(state.x - FW / 2), 0, W - FW);
  const y0 = clamp(Math.round(state.y - FH / 2), 0, H - FH);
  return { x0, y0 };
}

function stageMessage(text) {
  const el = $("#stage-msg");
  if (!el) return;
  if (text) { el.textContent = text; el.classList.remove("gone"); }
  else el.classList.add("gone");
}

function ensureWhole(opIdx) {
  if (wholeCache.has(opIdx)) return;
  wholeWant = opIdx;
  if (!wholeBusy) pumpWhole();
}
async function pumpWhole() {
  wholeBusy = true;
  while (wholeWant !== null) {
    const op = wholeWant;
    wholeWant = null;
    try {
      const bytes = await deskEngine.call("process", op);
      if (bytes && bytes.length === W * H * 4) {
        const img = op === 3 ? tintEdges(bytes) : toImageData(bytes);
        wholeCache.set(op, canvasFromImageData(img));
      }
    } catch {}
    if (state.mode === "whole" && OPS[state.op].idx === op) paintStage();
  }
  wholeBusy = false;
}

function ensureWindow(opIdx, x0, y0) {
  if (opIdx === 4) return;
  const key = `${opIdx}|${x0}|${y0}`;
  if (windowData && windowData.key === key) return;
  winWant = { key, opIdx, x0, y0 };
  if (!winBusy) pumpWindow();
}
async function pumpWindow() {
  winBusy = true;
  while (winWant) {
    const job = winWant;
    winWant = null;
    try {
      const bytes = await deskEngine.call("window", job.x0, job.y0, FW, FH, job.opIdx);
      if (bytes && bytes.length === FW * FH * 4) {
        const imgData = job.opIdx === 3 ? tintEdges(bytes, FW, FH) : toImageData(bytes, FW, FH);
        const cv = canvasFromImageData(imgData, FW, FH);
        windowData = { key: job.key, canvas: cv, x0: job.x0, y0: job.y0, opIdx: job.opIdx };
      }
    } catch {}
  }
  winBusy = false;
  paintStage();
}

function ensureProbe() {
  if (!deskReady) return;
  const key = `${Math.round(state.x)}|${Math.round(state.y)}|${opInfo().idx}`;
  if (key === lastProbeKey) return;
  probeWant = key;
  if (!probeBusy) pumpProbe();
}
async function pumpProbe() {
  probeBusy = true;
  while (probeWant) {
    const key = probeWant;
    probeWant = null;
    const [x, y, op] = key.split("|").map(Number);
    try {
      const raw = await deskEngine.call("probe", x, y, op);
      const p = JSON.parse(raw);
      if (p && p.ok) {
        lastProbe = p;
        lastProbeKey = key;
        renderMicroscope(p);
      }
    } catch {}
  }
  probeBusy = false;
}

function syncLabels() {
  const op = opInfo();
  const local = state.mode === "local";
  const enMode = local ? "Local window" : "Whole plate";
  const zhMode = local ? "局部窗口" : "整张底片";
  const lockEn = state.locked ? "focus locked" : "aiming";
  const lockZh = state.locked ? "焦点已锁定" : "瞄准中";
  const coord = `x ${Math.round(state.x)} · y ${Math.round(state.y)}`;
  $("#read-coord").textContent = coord;
  $("#read-point").textContent = coord;
  $("#read-mode").textContent = L(enMode, zhMode);
  $("#read-op").textContent = L(op.en, op.zh);
  $("#read-lock").textContent = L(lockEn, lockZh);
  $("#osd-mode").textContent = `${L(local ? "LOCAL WINDOW" : "WHOLE PLATE", local ? "局部窗口" : "整张底片")} · ${op.short}`;
  $("#reticle-label").textContent = `${state.locked ? L("LOCKED · ", "已锁定 · ") : ""}${local ? L("LOCAL", "局部") : L("WHOLE", "整张")} · ${op.short}`;
  $("#pin-hint").textContent = state.locked
    ? L("Focus locked · click again to release", "焦点已锁定 · 再点一次解除")
    : L("Hover to aim · Click to lock / release", "移动瞄准 · 点击锁定 / 解除");
  $("#loupe-coord").textContent = `${Math.round(state.x)} · ${Math.round(state.y)}`;
  $("#loupe-op").textContent = op.fn;
  $("#loupe-title").textContent = L("Loupe ×3 · live", "放大镜 ×3 · 实时");
  const eng = $("#eng-state");
  if (eng) {
    if (deskReady) {
      eng.textContent = L("engine · js · ready", "引擎 · js · 就绪");
      eng.classList.add("ready");
    } else {
      eng.textContent = L("engine · booting", "引擎 · 启动中");
      eng.classList.remove("ready");
    }
  }
}

function drawLoupe(sx, sy) {
  loupeCtx.clearRect(0, 0, 260, 200);
  loupeCtx.imageSmoothingEnabled = true;
  loupeCtx.drawImage(sceneCanvas, sx, sy, 130, 100, 0, 0, 260, 200);
  const opIdx = opInfo().idx;
  if (opIdx === 4) return;
  const lx1 = sx + 130, ly1 = sy + 100;
  if (state.mode === "whole") {
    const cv = wholeCache.get(opIdx);
    if (cv) loupeCtx.drawImage(cv, sx, sy, 130, 100, 0, 0, 260, 200);
  } else if (windowData && windowData.opIdx === opIdx) {
    const wx0 = windowData.x0, wy0 = windowData.y0;
    const ix0 = Math.max(sx, wx0), iy0 = Math.max(sy, wy0);
    const ix1 = Math.min(lx1, wx0 + FW), iy1 = Math.min(ly1, wy0 + FH);
    if (ix1 > ix0 && iy1 > iy0) {
      const dx = (ix0 - sx) * 2, dy = (iy0 - sy) * 2;
      const dw = (ix1 - ix0) * 2, dh = (iy1 - iy0) * 2;
      loupeCtx.drawImage(windowData.canvas, ix0 - wx0, iy0 - wy0, ix1 - ix0, iy1 - iy0, dx, dy, dw, dh);
    }
  }
}

function paintStage() {
  if (!sceneCanvas) return;
  const op = opInfo();
  stageCtx.clearRect(0, 0, W, H);
  stageCtx.drawImage(sceneCanvas, 0, 0, W, H);
  const local = state.mode === "local";
  if (local) {
    if (op.idx !== 4) {
      const { x0, y0 } = localBounds();
      if (windowData && windowData.key === `${op.idx}|${x0}|${y0}`) {
        stageCtx.drawImage(windowData.canvas, x0, y0, FW, FH);
      }
      // dim everything outside the local window
      stageCtx.save();
      stageCtx.beginPath();
      stageCtx.rect(0, 0, W, H);
      stageCtx.rect(x0, y0, FW, FH);
      stageCtx.fillStyle = "rgba(5,9,13,.46)";
      stageCtx.fill("evenodd");
      stageCtx.restore();
    }
  } else if (op.idx !== 4) {
    const cv = wholeCache.get(op.idx);
    if (cv) stageCtx.drawImage(cv, 0, 0);
  }

  // overlays
  const framesGroup = $("#desk-frames");
  const pointsGroup = $("#desk-points");
  const det = detectData || deskDetect;
  framesGroup.innerHTML = op.idx === 4 && det && det.ok
    ? frameMarkup(det.subject, "SUBJECT") + frameMarkup(det.face, "FACE")
    : "";
  pointsGroup.innerHTML = op.idx === 3 && det && det.ok && det.keypoints
    ? pointsMarkup(det.keypoints)
    : "";

  const rx = state.x.toFixed(1), ry = state.y.toFixed(1);
  const ret = $("#reticle");
  ret.setAttribute("transform", `translate(${rx} ${ry})`);
  ret.style.display = op.idx === 4 ? "none" : "";
  const sx = clamp(state.x - 65, 0, W - 130);
  const sy = clamp(state.y - 50, 0, H - 100);
  drawLoupe(sx, sy);
  syncLabels();

  // stage status line
  if (!deskReady) {
    stageMessage(L("Developing · waking the engine", "显影中 · 正在唤醒引擎"));
  } else if (state.mode === "whole" && op.idx !== 4 && !wholeCache.has(op.idx)) {
    stageMessage(L("Processing the whole plate…", "正在处理整张底片……"));
  } else {
    stageMessage("");
  }
}

function scheduleWork() {
  paintStage();
  if (!deskReady) return;
  const op = opInfo();
  if (state.mode === "local" && op.idx !== 4) {
    const { x0, y0 } = localBounds();
    ensureWindow(op.idx, x0, y0);
  } else if (state.mode === "whole" && op.idx !== 4) {
    ensureWhole(op.idx);
  }
  clearTimeout(probeTimer);
  probeTimer = setTimeout(ensureProbe, 60);
}

function renderDesk(force) {
  if (!force && !deskReady && !sceneCanvas) return;
  paintStage();
}

async function bootDesk() {
  try {
    const ok = await deskEngine.call("load_scene", sourceBytes.slice(), W, H);
    if (!ok) throw new Error("load_scene refused");
    deskReady = true;
    scheduleWork();
  } catch {
    stageMessage(L("Engine unavailable", "引擎不可用"));
    syncLabels();
    $("#eng-state").textContent = L("engine · offline", "引擎 · 离线");
  }
}

// ---------- pixel microscope ----------
function renderMicroscope(p) {
  const opKey = state.op;
  const lang = (document.documentElement.lang || "en").startsWith("zh") ? "zh" : "en";
  const cfg = MICRO[opKey][lang];
  const cells = p.cells;
  const center = cells[12];
  const cLuma = p.luma;
  $("#mx-xy").textContent = `x ${p.x} · y ${p.y}`;
  $("#mx-rgb").textContent = `${p.rgb[0]} ${p.rgb[1]} ${p.rgb[2]}`;
  $("#mx-luma").textContent = String(Math.round(cLuma));
  $("#mx-op").textContent = cfg.name;
  $("#mx-scope").textContent = state.mode === "local" ? L("local window", "局部窗口") : L("whole plate", "整张底片");
  $("#mx-out-label").textContent = cfg.outLabel;
  $("#mx-in").textContent = String(Math.round(cLuma));
  $("#mx-kernel-note").textContent = cfg.note;
  $("#mx-foot").textContent = cfg.foot;

  const supportIdx = [];
  for (let j = 1; j <= 3; j++) for (let i = 1; i <= 3; i++) supportIdx.push(j * 5 + i);
  let minAt = 0;
  if (p.kind === "min") {
    let best = Infinity;
    for (let k = 0; k < 9; k++) if (p.kernel[k] < best) { best = p.kernel[k]; minAt = k; }
  }
  let pg = "";
  for (let j = 0; j < 5; j++) for (let i = 0; i < 5; i++) {
    const idx = j * 5 + i;
    const cell = cells[idx];
    const v = Math.round(cell.luma);
    const isSupport = i >= 1 && i <= 3 && j >= 1 && j <= 3;
    const isCenter = i === 2 && j === 2;
    const isMin = p.kind === "min" && supportIdx[minAt] === idx;
    pg += `<div class="pix${v > 148 ? " light" : ""}${isSupport ? " k-support" : ""}${isCenter ? " center" : ""}${isMin ? " min-cell" : ""}" style="background:rgb(${cell.r},${cell.g},${cell.b})" title="x ${cell.x} · y ${cell.y} · luma ${v}">${v}</div>`;
  }
  $("#pixgrid").innerHTML = pg;

  const N = supportIdx.map(idx => cells[idx].luma);
  const K = p.kernel;
  if (p.kind === "min") {
    let kg = "";
    for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) {
      const k = j * 3 + i;
      const v = Math.round(K[k]);
      kg += `<div class="kern${k === minAt ? " minpick" : ""}">${v}</div>`;
    }
    $("#kerngrid").innerHTML = kg;
  } else {
    let kg = "";
    for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) {
      const k = j * 3 + i;
      const w = K[k];
      let cls = "kern";
      if (p.kind === "ring" && k === 4) cls = "kern center";
      else {
        if (w > 0) cls += " pos"; else if (w < 0) cls += " neg"; else cls += " zero";
        if (p.kind === "ring") cls += " ring";
      }
      kg += `<div class="${cls}">${fmtK(w)}</div>`;
    }
    $("#kerngrid").innerHTML = kg;
  }

  let formula = "";
  if (p.kind === "sobel") {
    const pos = N[2] + 2 * N[5] + N[8];
    const neg = N[0] + 2 * N[3] + N[6];
    const raw = pos - neg;
    formula = `<span class="eq">Gx</span> = (p<sub>02</sub> + 2·p<sub>12</sub> + p<sub>22</sub>) − (p<sub>00</sub> + 2·p<sub>10</sub> + p<sub>20</sub>)<br>` +
      `= (${fmt1(N[2])} + 2×${fmt1(N[5])} + ${fmt1(N[8])}) − (${fmt1(N[0])} + 2×${fmt1(N[3])} + ${fmt1(N[6])})<br>` +
      `= <span class="val">${fmt1(pos)} − ${fmt1(neg)} = ${fmt1(raw)}</span> → <span class="eq">|Gx| clamped = ${p.out}</span>`;
  } else if (p.kind === "ring") {
    let ringMean = 0;
    for (let k = 0; k < 9; k++) if (k !== 4) ringMean += K[k] * N[k];
    const contrast = Math.abs(cLuma - ringMean);
    formula = `<span class="eq">ring mean</span> = Σ(⅛ · p<sub>ij</sub>) = <span class="val">${fmt1(ringMean)}</span><br>` +
      `<span class="eq">local contrast</span> = |centre − ring mean|<br>` +
      `= |${fmt1(cLuma)} − ${fmt1(ringMean)}| = <span class="val">${fmt1(contrast)}</span> → <span class="eq">clamp = ${p.out}</span>`;
  } else if (p.kind === "min") {
    const cell = cells[supportIdx[minAt]];
    formula = `<span class="eq">erode(3×3)</span> = min(p<sub>00</sub> … p<sub>22</sub>)<br>` +
      `= min(${N.map(fmt1).join(", ")})<br>` +
      `= <span class="val">${fmt1(K[minAt])}</span> at (x ${cell.x}, y ${cell.y}) → <span class="eq">${p.out}</span>`;
  } else {
    let sum = 0, first = true, expr = "";
    for (let k = 0; k < 9; k++) {
      const kk = K[k], l = N[k];
      sum += kk * l;
      if (kk === 0) continue;
      const sign = first ? (kk < 0 ? "−" : "") : (kk < 0 ? " − " : " + ");
      expr += `${sign}<span class="term">${fmtK(Math.abs(kk))}×${fmt1(l)}</span>`;
      first = false;
    }
    formula = `<span class="eq">Σ k<sub>ij</sub> · p<sub>ij</sub></span> = ${expr}<br>` +
      `<span class="eq">G</span> = <span class="val">${fmt1(p.raw)}</span> → <span class="eq">clamp = ${p.out}</span>`;
  }
  $("#mx-formula").innerHTML = formula;
  $("#mx-out").textContent = String(p.out);
  $("#mx-delta").textContent = `${p.delta >= 0 ? "+" : ""}${fmt1(p.delta)}`;
  const den = Math.max(1, cLuma);
  const sc = v => clamp(Math.round(v * p.out / den), 0, 255);
  $("#mx-swatch").style.background = `rgb(${sc(center.r)},${sc(center.g)},${sc(center.b)})`;
}

// ---------- input ----------
function clampPoint(x, y) {
  return { x: clamp(x, 80, 440), y: clamp(y, 82, 330) };
}
function toScene(e) {
  const r = $("#stage").getBoundingClientRect();
  return clampPoint((e.clientX - r.left) / r.width * W, (e.clientY - r.top) / r.height * H);
}

function bindDesk() {
  const stage = $("#stage");
  stage.addEventListener("pointermove", e => {
    if (state.locked) return;
    const p = toScene(e);
    state.x = p.x; state.y = p.y;
    scheduleWork();
  }, { passive: true });
  stage.addEventListener("pointerdown", e => {
    if (e.button !== undefined && e.button !== 0) return;
    if (!state.locked) {
      const p = toScene(e);
      state.x = p.x; state.y = p.y; state.locked = true;
    } else state.locked = false;
    scheduleWork();
    clearTimeout(probeTimer);
    if (state.locked) ensureProbe();
  });
  stage.addEventListener("keydown", e => {
    const step = 8;
    let used = true;
    if (e.key === "ArrowLeft") state.x -= step;
    else if (e.key === "ArrowRight") state.x += step;
    else if (e.key === "ArrowUp") state.y -= step;
    else if (e.key === "ArrowDown") state.y += step;
    else if (e.key === " " || e.key === "Enter") state.locked = !state.locked;
    else used = false;
    if (used) {
      const p = clampPoint(state.x, state.y);
      state.x = p.x; state.y = p.y;
      e.preventDefault();
      scheduleWork();
    }
  });
  document.querySelectorAll("#op-buttons .op").forEach(btn => {
    btn.addEventListener("click", () => {
      state.op = btn.dataset.op;
      document.querySelectorAll("#op-buttons .op").forEach(b => b.classList.toggle("on", b === btn));
      if (state.op === "face" && state.mode !== "whole") {
        state.mode = "whole";
        document.querySelectorAll("#mode-seg .seg-btn").forEach(b => b.classList.toggle("on", b.dataset.mode === "whole"));
      }
      clearTimeout(probeTimer);
      scheduleWork();
      ensureProbe();
    });
  });
  document.querySelectorAll("#mode-seg .seg-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      document.querySelectorAll("#mode-seg .seg-btn").forEach(b => b.classList.toggle("on", b === btn));
      scheduleWork();
      ensureProbe();
    });
  });
  document.querySelectorAll("#lamp-seg .seg-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      stage.dataset.spectrum = btn.dataset.spectrum;
      document.querySelectorAll("#lamp-seg .seg-btn").forEach(b => b.classList.toggle("on", b === btn));
    });
  });
  document.addEventListener("mooncv:lang", () => {
    syncLabels();
    if (lastProbe) renderMicroscope(lastProbe);
    if (detectData) renderDesk(true);
  });
}

// ---------- boot ----------
(async function boot() {
  bindDesk();
  try {
    await rasterScene();
  } catch (err) {
    stageMessage(L("Could not rasterise the plate", "底片光栅化失败"));
    return;
  }
  // first paint: every frame shows the original plate while the engine works
  const hero = $("#hero-plate");
  paintSource(hero);
  for (const id of ["proof-original", "proof-blur", "proof-sharpen", "proof-erode", "proof-trace", "proof-faces"]) {
    paintSource($(`#${id}`));
  }
  for (const id of ["mini-blur", "mini-sharpen", "mini-erode"]) paintSource($(`#${id}`));
  paintStage();
  developProofs();
  bootDesk();
})();
