"""Write docs/api.html from every package's pkg.generated.mbti and the /// comments
in its sources, so the reference follows the code.

Usage: python scripts/gen_api.py
The script fails if a public declaration in an .mbti file would not reach the page.
"""

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (package path, source folder, section id, English intro, Chinese intro)
PACKAGES = [
    (
        "moonbitstack/mooncv",
        "src",
        "mooncv",
        "The umbrella import: the common operators and types re-exported in one place.",
        "统一入口：常用算子与类型在这里一次重导出。",
    ),
    (
        "moonbitstack/mooncv/core",
        "src/core",
        "core",
        "The plate itself: Mat over moonvec.NDArray, zero-copy ROI views, colour conversion and custom filters.",
        "底片本体：基于 moonvec.NDArray 的 Mat、零拷贝 ROI 视图、色彩空间转换与自定义滤波器。",
    ),
    (
        "moonbitstack/mooncv/imgproc",
        "src/imgproc",
        "imgproc",
        "Tile-compiled convolution filters, morphology, edges, thresholding, warps, contours and template matching.",
        "经 moontile 编译的卷积滤波、形态学、边缘、阈值、几何变换、轮廓与模板匹配。",
    ),
    (
        "moonbitstack/mooncv/features",
        "src/features",
        "features",
        "Keypoints and descriptors: FAST, Harris, Shi-Tomasi, ORB, SIFT and brute-force or FLANN matching.",
        "关键点与描述子：FAST、Harris、Shi-Tomasi、ORB、SIFT 以及暴力 / FLANN 匹配。",
    ),
    (
        "moonbitstack/mooncv/calib3d",
        "src/calib3d",
        "calib3d",
        "Camera geometry: RANSAC homography, fundamental matrix, PnP pose, undistortion and stereo matching.",
        "相机几何：RANSAC 单应、基础矩阵、PnP 位姿、去畸变与立体匹配。",
    ),
    (
        "moonbitstack/mooncv/vision",
        "src/vision",
        "vision",
        "Tracking and bridge helpers: Lucas-Kanade flow, Kalman tracking, line following, integral images and ONNX models.",
        "跟踪与桥接：Lucas-Kanade 光流、卡尔曼跟踪、循线、积分图与 ONNX 视觉模型。",
    ),
    (
        "moonbitstack/mooncv/photo",
        "src/photo",
        "photo",
        "Full-reference and no-reference image quality assessment (MSE, PSNR, SSIM, Laplacian focus score).",
        "全参考与无参考图像质量评估（MSE、PSNR、SSIM、拉普拉斯清晰度分）。",
    ),
    (
        "moonbitstack/mooncv/detect",
        "src/detect",
        "detect",
        "Detection box geometry: IoU, class-aware greedy NMS, and non-maximum merge (NMM).",
        "检测框几何：IoU、按类别贪心 NMS 与非极大合并（NMM）。",
    ),
    (
        "moonbitstack/mooncv/inspect",
        "src/inspect",
        "inspect",
        "Industrial run-length encoded (RLE) Region boolean lattice and geometric moments.",
        "工业游程编码（RLE）Region 布尔格代数与几何矩。",
    ),
    (
        "moonbitstack/mooncv/aug",
        "src/aug",
        "aug",
        "Deterministic seeded image augmentation primitives: MixUp, CutMix and Gaussian noise.",
        "确定性种子图像增强原语：MixUp、CutMix 与高斯噪声。",
    ),
    (
        "moonbitstack/mooncv/recon",
        "src/recon",
        "recon",
        "3D PointCloud, rigid ICP alignment, 1D phase unwrapping, and photometric stereo normals.",
        "三维点云、刚体 ICP 配准、一维相位解包裹与光度立体法向估计。",
    ),
    (
        "moonbitstack/mooncv/stitch",
        "src/stitch",
        "stitch",
        "Cylindrical and spherical panorama projection warpers and feather seam blending.",
        "柱面/球面全景投影与羽化接缝融合。",
    ),
    (
        "moonbitstack/mooncv/video",
        "src/video",
        "video",
        "Middlebury .flo codec, two-stage ByteTracker MOT, and trajectory smoothing stabilization.",
        "Middlebury .flo 编解码、二阶段 ByteTracker 多目标跟踪与轨迹平滑稳像。",
    ),
    (
        "moonbitstack/mooncv/laws",
        "src/laws",
        "laws",
        "Formally proved pixel bounds, coordinate clamping and linear-index laws.",
        "经形式化证明的像素边界、坐标钳制与线性下标定律。",
    ),
]

DECL = re.compile(
    r"^pub(?:\((?:all|open)\))?\s+(fn|let|struct|enum|suberror|trait|type)\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)"
)


def docs_of(folder):
    """Doc comments by declaration name and by `Type.member`."""
    out = {}
    for path in sorted((ROOT / folder).glob("*.mbt")):
        if path.name.endswith("_test.mbt") or path.name.endswith("_wbtest.mbt"):
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        pending, owner = [], None
        for line in lines:
            stripped = line.strip()
            if stripped == "///|":
                pending = []
                continue
            if stripped.startswith("///"):
                pending.append(stripped[3:].strip())
                continue
            if stripped.startswith("#"):
                continue
            m = DECL.match(line)
            if m:
                name = m.group(2)
                if pending:
                    out[name] = " ".join(pending)
                owner = (
                    name
                    if m.group(1) in ("struct", "enum", "suberror", "trait")
                    and line.rstrip().endswith("{")
                    else None
                )
                pending = []
                continue
            if owner and line.startswith("}"):
                owner = None
                pending = []
                continue
            if owner and pending:
                field = re.match(r"\s+(?:mut\s+)?([A-Za-z_]\w*)", line)
                if field:
                    out[owner + "." + field.group(1)] = " ".join(pending)
            pending = []
    return out


def items_of(folder):
    """Parse pkg.generated.mbti into items and count every public line seen."""
    path = ROOT / folder / "pkg.generated.mbti"
    lines = path.read_text(encoding="utf-8").splitlines()
    items = []
    pub_lines = 0
    impl_lines = 0
    derive = []
    i = 0
    last_type = None
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("#derive"):
            derive.append(stripped)
            i += 1
            continue
        if not stripped.startswith("pub"):
            i += 1
            continue
        pub_lines += 1
        block = re.match(r"^pub(?:\((?:all|open)\))?\s+(struct|enum|suberror|trait)\s+(\w+)", line)
        if block:
            kind, name = block.group(1), block.group(2)
            body = [line]
            if line.rstrip().endswith("{"):
                i += 1
                while i < len(lines):
                    body.append(lines[i])
                    if lines[i].startswith("}"):
                        i += 1
                        break
                    i += 1
            else:
                i += 1
            text = "\n".join((derive + body) if derive else body)
            derive = []
            items.append({
                "kind": kind, "name": name, "text": text, "owner": None,
                "group": "errors" if kind == "suberror" else "types",
            })
            last_type = name
            continue
        m = re.match(r"^pub fn(?:\[[^\]]*\])?\s+(\w+)::(\w+)", line)
        if m:
            items.append({
                "kind": "method", "name": f"{m.group(1)}::{m.group(2)}",
                "text": line, "owner": m.group(1), "group": "methods",
            })
            derive = []
            i += 1
            continue
        m = re.match(r"^pub fn(?:\[[^\]]*\])?\s+(\w+)", line)
        if m:
            items.append({
                "kind": "fn", "name": m.group(1), "text": line, "owner": None,
                "group": "values",
            })
            derive = []
            i += 1
            continue
        m = re.match(r"^pub let (\w+)", line)
        if m:
            items.append({
                "kind": "let", "name": m.group(1), "text": line, "owner": None,
                "group": "values",
            })
            derive = []
            i += 1
            continue
        m = re.match(r"^pub type (\w+)", line)
        if m:
            items.append({
                "kind": "type", "name": m.group(1), "text": line, "owner": None,
                "group": "aliases",
            })
            derive = []
            i += 1
            continue
        m = re.match(r"^pub using @(\w+)\s+\{(.*)\}", line)
        if m:
            names = re.findall(r"(?:type|trait)\s+(\w+)", m.group(2))
            label = names[0] if len(names) == 1 else ", ".join(names) or m.group(1)
            items.append({
                "kind": "using", "name": label, "text": line, "owner": m.group(1),
                "group": "aliases",
            })
            derive = []
            i += 1
            continue
        m = re.match(r"^pub impl (.*)$", line)
        if m:
            impl_lines += 1
            attached = False
            for prev in reversed(items):
                if prev["name"] == last_type and prev["kind"] in ("struct", "enum", "suberror", "trait"):
                    prev["text"] = prev["text"] + "\n" + line
                    attached = True
                    break
            if not attached:
                items.append({
                    "kind": "impl", "name": f"impl {m.group(1)}", "text": line,
                    "owner": None, "group": "types",
                })
            derive = []
            i += 1
            continue
        parts = stripped.split()
        items.append({
            "kind": "item", "name": parts[1] if len(parts) > 1 else stripped,
            "text": line, "owner": None, "group": "values",
        })
        derive = []
        i += 1
    return items, pub_lines, impl_lines


def code(text):
    return '<pre class="sig"><code>%s</code></pre>' % html.escape(text.strip())


def prose(text):
    if not text:
        return ""
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return '<p class="doc">%s</p>' % escaped


GROUP_TITLES = {
    "values": ("Values", "值"),
    "errors": ("Errors", "错误"),
    "types": ("Types", "类型"),
    "methods": ("Methods", "方法"),
    "aliases": ("Type aliases &amp; re-exports", "类型别名与重导出"),
}


def anchor(pkg_short, name):
    return (pkg_short + "-" + name).replace("::", "-").replace(" ", "-").lower()


def zh_attr(en, zh):
    return f' data-zh="{html.escape(zh, quote=True)}"'


def render():
    docs = {}
    for _, folder, _, _, _ in reversed(PACKAGES[1:]):
        docs.update(docs_of(folder))
    for _, folder, _, _, _ in PACKAGES[1:]:
        docs.update(docs_of(folder))

    nav, body, total_items = [], [], 0
    for pkg, folder, pkg_id, intro_en, intro_zh in PACKAGES:
        local_docs = docs_of(folder)
        items, pub_lines, impl_lines = items_of(folder)
        total_items += len(items)
        groups = {"values": [], "errors": [], "types": [], "methods": [], "aliases": []}
        for it in items:
            it["doc"] = local_docs.get(it["name"]) or docs.get(it["name"]) or ""
            groups.setdefault(it["group"], []).append(it)

        rendered = sum(len(v) for v in groups.values())
        if rendered != len(items) or rendered == 0:
            raise SystemExit(f"gen_api: {pkg}: rendered {rendered} of {len(items)} items")
        if len(items) < pub_lines - impl_lines:
            raise SystemExit(f"gen_api: {pkg}: public lines {pub_lines} exceed items {rendered}")

        short = "mooncv" if pkg_id == "mooncv" else pkg.split("/")[-1]
        nav.append(
            f'<a class="pkg-link" href="#{pkg_id}"><b>{html.escape(short)}</b>'
            f'<span data-pkg-count="{pkg_id}">{len(items)}</span></a>'
        )
        body.append(f'<section class="api-pkg" id="{pkg_id}" data-pkg="{html.escape(pkg)}">')
        body.append(
            '<div class="api-pkg-head">'
            f'<div><h2><em>{html.escape(short)}</em></h2><div class="pkg-path">{html.escape(pkg)}</div></div>'
            f'<p class="pkg-intro"{zh_attr(intro_en, intro_zh)}>{html.escape(intro_en)}</p>'
            "</div>"
        )
        for gkey in ("values", "types", "methods", "errors", "aliases"):
            glist = groups.get(gkey, [])
            if not glist:
                continue
            gen, gzh = GROUP_TITLES[gkey]
            body.append(f'<div class="api-group" data-group="{gkey}">')
            body.append(f'<h3><span{zh_attr(gen, gzh)}>{gen}</span></h3>')
            body.append('<div class="api-items">')
            for it in glist:
                aid = anchor(pkg_id, it["name"])
                kind_label = {
                    "fn": "fn", "let": "let", "method": "method", "struct": "struct",
                    "enum": "enum", "suberror": "error", "trait": "trait",
                    "type": "type", "using": "using", "impl": "impl", "item": "item",
                }.get(it["kind"], it["kind"])
                body.append(
                    f'<article class="api-item" id="{aid}" data-name="{html.escape(it["name"].lower())}" data-kind="{it["kind"]}">'
                )
                body.append(
                    '<div class="api-item-top">'
                    f'<h4>{html.escape(it["name"])}</h4>'
                    f'<span class="kind">{kind_label}</span>'
                    f'<a class="anchor" href="#{aid}" aria-label="link to {html.escape(it["name"])}">#</a>'
                    "</div>"
                )
                body.append(code(it["text"]))
                if it.get("doc"):
                    body.append(prose(it["doc"]))
                body.append("</article>")
            body.append("</div></div>")
        body.append("</section>")

    total = total_items
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title data-zh="mooncv — API 索引">mooncv — API Index</title>
<meta name="description" content="Complete API reference for mooncv, generated from each package's interface file and doc comments.">
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 96 96' fill='none'%3E%3Cpath d='M34 16H24a8 8 0 0 0-8 8v10M62 16h10a8 8 0 0 1 8 8v10M80 62v10a8 8 0 0 1-8 8H62M16 62v10a8 8 0 0 0 8 8h10' stroke='%23efb269' stroke-width='5.6' stroke-linecap='round'/%3E%3Cpath d='M37.4 35.4l2.4-5a3 3 0 0 1 2.7-1.7h11a3 3 0 0 1 2.7 1.7l2.4 5Z' fill='%23f2e6cd'/%3E%3Crect x='26' y='35' width='44' height='28' rx='5' fill='%23f2e6cd'/%3E%3Ccircle cx='48' cy='48.5' r='9.6' fill='%230c151d'/%3E%3Ccircle cx='48' cy='48.5' r='4.5' fill='%23c8553e'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;0,800;0,900;1,600;1,700;1,800&family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;0,700;1,400;1,500;1,600&family=IM+Fell+English:ital@0;1&family=Special+Elite&family=Courier+Prime:wght@400;700&display=swap" rel="stylesheet">
<link rel="stylesheet" href="assets/base.css">
<link rel="stylesheet" href="assets/page.css">
<script defer src="assets/site.js"></script>
</head>
<body>
<header>
  <div class="nav">
    <a class="brand" href="index.html">
      <img data-logo src="assets/logo.svg" data-logo-dark="assets/logo.svg" data-logo-light="assets/logo-light.svg" alt="mooncv focus frame and camera mark">
      <span><b>mooncv</b><small data-zh="221B 贝克街 · 照片证据">221B Baker Street · Photographic Evidence</small></span>
    </a>
    <ul>
      <li><a href="index.html"><i>I</i><span data-zh="总览">Overview</span></a></li>
      <li><a href="guide.html"><i>II</i><span data-zh="指南">Guide</span></a></li>
      <li><a href="lab.html"><i>III</i><span data-zh="实验台">Lab</span></a></li>
      <li><a class="on" href="api.html"><i>IV</i><span data-zh="API">API</span></a></li>
      <li><a class="gh-inline" href="https://github.com/moonbitstack/mooncv"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>GitHub</a></li>
    </ul>
    <div class="controls">
      <button class="lang-btn" type="button" data-lang-toggle aria-label="Switch language">中文</button>
      <details class="dial">
        <summary aria-label="Reading light and time zone"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.5a4.5 4.5 0 1 0 0 9c1-1.2 1.2-2.3.6-3.5-.8-1.6 0-3.2 1.8-4.2A4.5 4.5 0 0 0 8 1.5Z"/><path d="M8 12.2v2.3M3.6 11.2l-1 1M12.4 11.2l1 1"/></svg><span data-zh="灯">Lamp</span></summary>
        <div class="dial-panel">
          <h5 data-zh="阅读灯">Reading light</h5>
          <label class="radio"><input type="radio" name="lamp" value="system" checked> <span data-zh="跟随系统">Follow the system</span></label>
          <label class="radio"><input type="radio" name="lamp" value="dark"> <span data-zh="煤气灯（深色）">Gaslight (dark)</span></label>
          <label class="radio"><input type="radio" name="lamp" value="light"> <span data-zh="日光（浅色）">Daylight (light)</span></label>
          <label class="radio"><input type="radio" name="lamp" value="scheduled"> <span data-zh="定时 07–19">Timed 07–19</span></label>
          <div class="tz">
            <label for="tz-select" data-zh="时区">Time zone</label>
            <div class="sel"><select id="tz-select"></select></div>
          </div>
        </div>
      </details>
      <a class="gh gh-top" href="https://github.com/moonbitstack/mooncv"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg><span data-zh="案卷">Case File</span></a>
    </div>
  </div>
</header>

<main>
  <div class="wrap">
    <div class="page-head">
      <div class="case-tag"><i></i><span data-zh="案卷 CV–01 · API 索引">Case File CV–01 · The API Index</span></div>
      <h1 data-zh="API <em>索引。</em>">The API <em>index.</em></h1>
      <p class="sub" data-zh="按包归档的全部公开类型、函数、方法与重导出，由各包的 <code>pkg.generated.mbti</code> 与源码里的 <code>///</code> 注释生成。在左侧输入名字就能筛选整本索引。">Every public type, function, method and re-export, filed by package and generated from each <code>pkg.generated.mbti</code> plus the <code>///</code> comments in the sources. Type a name at the left to filter the whole index.</p>
      <div class="meta"><span>packages: <b>{len(PACKAGES)}</b></span><span>entries: <b>{total}</b></span><span>source: <b>pkg.generated.mbti</b></span></div>
    </div>

    <div class="api-layout">
      <aside class="api-side">
        <div class="api-search">
          <label for="api-filter"><span data-zh="检索索引">Search the index</span></label>
          <input id="api-filter" type="search" placeholder="gaussian_blur, Mat, Point2f…" autocomplete="off" spellcheck="false">
          <span class="count" id="api-count">{total} / {total} entries</span>
        </div>
        <nav class="api-nav" aria-label="Packages">
          <h2 data-zh="在档包">Packages on file</h2>
          {chr(10).join(nav)}
          <p class="api-tip">Every entry is generated; rerun <code>scripts/gen_api.py</code> after changing an interface.</p>
        </nav>
      </aside>
      <div class="api-main">
        {chr(10).join(body)}
        <div class="api-empty" id="api-empty" hidden>No exhibit matches that search.</div>
      </div>
    </div>
  </div>
</main>

<footer class="site-footer">
  <div class="wrap foot-in">
    <div class="foot-brand">
      <img data-logo src="assets/logo.svg" data-logo-dark="assets/logo.svg" data-logo-light="assets/logo-light.svg" alt="">
      <div><b data-zh="案子开始了。">The game is afoot.</b><span>mooncv · 221B Baker Street · Pure MoonBit Computer Vision</span></div>
    </div>
    <div class="foot-links"><a href="index.html" data-zh="总览">Overview</a><a href="guide.html" data-zh="指南">Guide</a><a href="lab.html" data-zh="实验台">Lab</a><a href="api.html">API</a><a href="https://mooncakes.io/docs/moonbitstack/mooncv">mooncakes</a><a href="https://github.com/moonbitstack/mooncv">GitHub</a></div>
  </div>
</footer>

<script>
(() => {{
  const input = document.getElementById('api-filter');
  const count = document.getElementById('api-count');
  const empty = document.getElementById('api-empty');
  const items = [...document.querySelectorAll('.api-item')];
  const pkgs = [...document.querySelectorAll('.api-pkg')];
  const total = items.length;
  const label = () => (document.documentElement.lang || 'en').startsWith('zh') ? ' 条结果' : ' entries';
  function apply() {{
    const q = (input.value || '').trim().toLowerCase();
    let shown = 0;
    for (const item of items) {{
      const hay = (item.dataset.name || '') + ' ' + item.textContent.toLowerCase();
      const hit = !q || hay.includes(q);
      item.hidden = !hit;
      if (hit) shown++;
    }}
    for (const pkg of pkgs) {{
      let visible = 0;
      for (const group of pkg.querySelectorAll('.api-group')) {{
        const any = [...group.querySelectorAll('.api-item')].some(x => !x.hidden);
        group.hidden = !any;
        if (any) visible++;
      }}
      pkg.hidden = visible === 0;
    }}
    count.textContent = q ? `${{shown}} / ${{total}}${{label()}}` : `${{total}}${{label()}}`;
    empty.hidden = shown !== 0;
  }}
  input.addEventListener('input', apply);
  document.addEventListener('mooncv:lang', apply);
  apply();
}})();
</script>
</body>
</html>
"""


def main():
    out = ROOT / "docs" / "api.html"
    page = render()
    out.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT).as_posix()} ({len(page)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
