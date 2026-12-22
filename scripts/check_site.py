"""Check the documentation site against the house rules: required pages, links,
favicon, theme/language hooks, CSS scrollbar and border rules, generated API
coverage, workflow wiring and repository ignores.

Usage: python scripts/check_site.py   (exit 0 when everything holds)
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = [DOCS / "index.html", DOCS / "guide.html", DOCS / "lab.html", DOCS / "api.html"]
REQUIRED = [
    "docs/index.html",
    "docs/guide.html",
    "docs/lab.html",
    "docs/api.html",
    "docs/assets/base.css",
    "docs/assets/home.css",
    "docs/assets/page.css",
    "docs/assets/site.js",
    "docs/assets/home.js",
    "docs/assets/lab.js",
    "docs/assets/engine-client.js",
    "docs/assets/engine-worker.js",
    "docs/assets/logo.svg",
    "docs/assets/logo-light.svg",
    "scripts/gen_api.py",
    "scripts/check_snippets.py",
    "scripts/check_site.py",
    ".github/workflows/docs.yml",
]
PACKAGES = [
    ("moonbitstack/mooncv", "src", "mooncv"),
    ("moonbitstack/mooncv/core", "src/core", "core"),
    ("moonbitstack/mooncv/imgproc", "src/imgproc", "imgproc"),
    ("moonbitstack/mooncv/features", "src/features", "features"),
    ("moonbitstack/mooncv/calib3d", "src/calib3d", "calib3d"),
    ("moonbitstack/mooncv/vision", "src/vision", "vision"),
    ("moonbitstack/mooncv/photo", "src/photo", "photo"),
    ("moonbitstack/mooncv/detect", "src/detect", "detect"),
    ("moonbitstack/mooncv/inspect", "src/inspect", "inspect"),
    ("moonbitstack/mooncv/aug", "src/aug", "aug"),
    ("moonbitstack/mooncv/recon", "src/recon", "recon"),
    ("moonbitstack/mooncv/stitch", "src/stitch", "stitch"),
    ("moonbitstack/mooncv/video", "src/video", "video"),
    ("moonbitstack/mooncv/laws", "src/laws", "laws"),
]

errors = []


def fail(msg):
    errors.append(msg)


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def strip_css_comments(css):
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def css_blocks(css, at_rule):
    """Contents of every top-level @supports block whose prelude contains at_rule."""
    out = []
    for m in re.finditer(r"@supports\s+([^{]+)\{", css):
        if at_rule not in m.group(1):
            continue
        depth, start = 1, m.end()
        i = start
        while i < len(css) and depth:
            if css[i] == "{":
                depth += 1
            elif css[i] == "}":
                depth -= 1
            i += 1
        out.append(css[start:i - 1])
    return out


def remove_blocks(css, at_rule):
    res, pos = [], 0
    for m in re.finditer(r"@supports\s+([^{]+)\{", css):
        if at_rule not in m.group(1):
            continue
        depth, i = 1, m.end()
        while i < len(css) and depth:
            if css[i] == "{":
                depth += 1
            elif css[i] == "}":
                depth -= 1
            i += 1
        res.append(css[pos:m.start()])
        pos = i
    res.append(css[pos:])
    return "".join(res)


def check_files_and_css():
    for rel in REQUIRED:
        if not (ROOT / rel).is_file():
            fail(f"missing required file: {rel}")
    css = "\n".join(strip_css_comments(read(p)) for p in sorted((DOCS / "assets").glob("*.css")))
    # Standard scrollbar properties may only live inside @supports not selector(::-webkit-scrollbar).
    outside = remove_blocks(css, "not selector(::-webkit-scrollbar)")
    for prop in ("scrollbar-width", "scrollbar-color"):
        if re.search(rf"\b{prop}\s*:", outside):
            fail(f"CSS: {prop} is set outside @supports not selector(::-webkit-scrollbar)")
    if "::-webkit-scrollbar" not in css:
        fail("CSS: no custom webkit scrollbar rules")
    # A one-sided colour bar must not be given a radius.
    for sel, decl in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        if re.search(r"border-(?:left|top)\s*:", decl) and re.search(r"border-radius\s*:", decl):
            radios = re.findall(r"border-radius\s*:\s*([^;]+)", decl)
            if any(not re.fullmatch(r"\s*0(?:px|rem|em|%)?\s*", r) for r in radios):
                fail(f"CSS: one-sided border with radius on '{sel.strip()[:60]}'")
    for needle, why in [
        ("prefers-reduced-motion", "reduced-motion support"),
        ("-webkit-user-select:none", "copy guard on the page"),
        ("user-select:text", "code selection exception"),
        ("font-variant-ligatures:no-contextual", "ligatures off for code"),
        ("-webkit-user-drag:none", "drag guard"),
    ]:
        if needle not in css.replace(" ", ""):
            fail(f"CSS: missing {why} ({needle})")
    js = read("docs/assets/site.js")
    for needle, why in [
        ("page-scrollbar", "overlay scrollbar"),
        ("mooncv.theme", "theme persistence"),
        ("mooncv.tz", "timezone persistence"),
        ("mooncv.lang", "language persistence"),
        ("navigator.languages", "browser language detection"),
        ("scheduled", "scheduled theme"),
        ("dragstart", "drag guard"),
        ("ctrlKey", "select-all guard"),
        ("has-scrolled", "scrollbar visibility"),
    ]:
        if needle not in js:
            fail(f"site.js: missing {why} ({needle})")
    for needle in ("@media", "prefers-color-scheme"):
        if needle not in js and needle not in css:
            fail(f"missing responsive / colour-scheme hook: {needle}")


def check_page(path):
    rel = path.relative_to(ROOT).as_posix()
    text = path.read_text(encoding="utf-8")
    if not re.search(r'<html\b[^>]*\blang="en"', text):
        fail(f"{rel}: <html lang=\"en\"> missing")
    if "<title" not in text:
        fail(f"{rel}: no <title>")
    if 'name="viewport"' not in text:
        fail(f"{rel}: no viewport meta")
    if 'rel="icon"' not in text:
        fail(f"{rel}: no favicon link")
    for m in list(re.finditer(r'rel="icon"[^>]*href="([^"]+)"', text)) + list(re.finditer(r'href="([^"]+)"[^>]*rel="icon"', text)):
        href = m.group(1)
        if href.startswith("data:image/svg+xml") and ("xmlns='" not in href or '"' in href):
            fail(f"{rel}: favicon data URI needs xmlns with single quotes")
    if "fonts.googleapis.com" not in text:
        fail(f"{rel}: Google Fonts link missing")
    if 'href="assets/base.css"' not in text:
        fail(f"{rel}: base.css missing")
    # consistent header navigation and repository entries
    header = re.search(r"<header>.*?</header>", text, re.S)
    if not header:
        fail(f"{rel}: no header")
    else:
        h = header.group(0)
        for target in ("index.html", "guide.html", "lab.html", "api.html"):
            if f'href="{target}"' not in h:
                fail(f"{rel}: header missing {target}")
        if "github.com/moonbitstack/mooncv" not in h:
            fail(f"{rel}: header missing GitHub link")
        if h.count('href="') < 6:
            fail(f"{rel}: header navigation is incomplete")
    footer = re.search(r'<footer class="site-footer">.*?</footer>', text, re.S)
    if not footer or "github.com/moonbitstack/mooncv" not in footer.group(0):
        fail(f"{rel}: footer missing repository link")
    # local links and assets exist
    for m in re.finditer(r'(?:href|src)="([^"#][^"]*)"', text):
        u = m.group(1)
        if u.startswith(("http://", "https://", "data:", "mailto:")):
            continue
        target = u.split("#")[0].split("?")[0]
        if not target or target.endswith(".html") or target.endswith((".css", ".js", ".svg")):
            if not (path.parent / target).is_file():
                fail(f"{rel}: broken local reference {u}")
        elif not (path.parent / target).exists():
            fail(f"{rel}: broken local reference {u}")
    # in-page anchors
    ids = set(re.findall(r'\bid="([^"]+)"', text))
    for m in re.finditer(r'href="#([^"]+)"', text):
        if m.group(1) not in ids and not m.group(1).startswith(("css", "svg", "f-")):
            fail(f"{rel}: anchor #{m.group(1)} has no target")
    # translations
    for m in re.finditer(r'<[^>]+\bdata-zh="([^"]*)"', text):
        if not m.group(1).strip():
            fail(f"{rel}: empty data-zh attribute")
    if text.count("data-zh=") < 10:
        fail(f"{rel}: expected bilingual attributes (data-zh)")
    for bad in ("CHANGE-ME", "TODO", "Lorem ipsum"):
        if bad in text:
            fail(f"{rel}: placeholder text {bad!r} left on the page")
    # scripts are local
    for m in re.finditer(r'<script[^>]*\bsrc="([^"]+)"', text):
        u = m.group(1)
        if u.startswith(("http://", "https://")):
            fail(f"{rel}: external script {u}")
    return text


def check_api():
    api = read("docs/api.html")
    for pkg, folder, pkg_id in PACKAGES:
        mbti = read(f"{folder}/pkg.generated.mbti")
        declared = []
        for line in mbti.splitlines():
            if not line.startswith("pub"):
                continue
            if line.startswith("pub impl"):
                continue
            m = re.match(r"pub fn(?:\[[^\]]*\])?\s+(\w+(?:::\w+)?)", line)
            if m:
                declared.append(m.group(1))
                continue
            m = re.match(r"pub let (\w+)", line)
            if m:
                declared.append(m.group(1))
                continue
            m = re.match(r"pub(?:\((?:all|open)\))?\s+(?:struct|enum|suberror|trait)\s+(\w+)", line)
            if m:
                declared.append(m.group(1))
                continue
            m = re.match(r"pub type (\w+)", line)
            if m:
                declared.append(m.group(1))
                continue
            m = re.match(r"pub using @(\w+)\s+\{(.*)\}", line)
            if m:
                names = re.findall(r"(?:type|trait)\s+(\w+)", m.group(2))
                declared.extend(names or [m.group(1)])
        marker = f'<section class="api-pkg" id="{pkg_id}"'
        start = api.find(marker)
        if start < 0:
            fail(f"api.html: package section {pkg_id} missing")
            continue
        end = api.find("</section>", start)
        block = api[start:end]
        items = re.findall(r'class="api-item" id="[^"]+" data-name="([^"]+)"', block)
        names_in_page = {x for x in items}
        missing = [name for name in declared if name.lower() not in names_in_page]
        if missing:
            fail(f"api.html: {pkg} missing entries: {', '.join(missing[:8])}")
        if len(items) != len(declared):
            fail(f"api.html: {pkg} lists {len(items)} entries, mbti declares {len(declared)}")
        if f'data-pkg="{pkg}"' not in block:
            fail(f"api.html: {pkg} section does not name its package")
        # umbrella re-exports should point at the implementation pages via anchors
    if "api-filter" not in api or "api-count" not in api:
        fail("api.html: search/filter controls missing")
    if "docs/api.html" in read("scripts/gen_api.py") or "api.html" not in read("scripts/gen_api.py"):
        pass


def check_wiring():
    wf = read(".github/workflows/docs.yml")
    for needle in (
        "name: Docs",
        "ubuntu-26.04",
        "actions/configure-pages@v6",
        "actions/upload-pages-artifact@v5",
        "actions/deploy-pages@v5",
        "moon build --target js --release src/examples/browser",
        "docs/engine/mooncv.js",
        "python3 scripts/gen_api.py",
        "git diff --exit-code docs/api.html",
        "python3 scripts/check_snippets.py",
        "python3 scripts/check_site.py",
    ):
        if needle not in wf:
            fail(f".github/workflows/docs.yml: missing {needle!r}")
    if "gh-pages" in wf:
        fail(".github/workflows/docs.yml: must deploy via Pages workflow, not gh-pages")
    if "docs/engine/" not in read(".gitignore").splitlines():
        fail(".gitignore: docs/engine/ must be ignored (engine build output)")
    if "src/examples/" not in read(".moonignore"):
        fail(".moonignore: src/examples/ must not ship")
    readme = read("README.md")
    for needle in (
        "https://moonbitstack.github.io/mooncv/",
        "https://moonbitstack.github.io/mooncv/guide.html",
        "https://moonbitstack.github.io/mooncv/api.html",
        "https://mooncakes.io/docs/moonbitstack/mooncv",
        "assets/logo.svg",
    ):
        if needle not in readme:
            fail(f"README.md: missing top entry {needle}")
    for page in PAGES:
        if "moonbitstack.github.io/mooncv" in page.read_text(encoding="utf-8"):
            pass


def main():
    check_files_and_css()
    for page in PAGES:
        if page.is_file():
            check_page(page)
    check_api()
    check_wiring()
    if errors:
        print("site check failed:")
        for e in errors:
            print("  -", e)
        return 1
    print(
        f"site check passed: {len(PAGES)} pages, "
        f"{len(list((DOCS / 'assets').glob('*')))} assets, API entries verified against mbti files"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
