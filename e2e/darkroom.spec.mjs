import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url));
const docsRoot = path.resolve(here, "..", "docs");
const origin = "http://moonstack.local";

const mimeTypes = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".wasm": "application/wasm",
  ".md": "text/markdown; charset=utf-8",
};

function resolveDocFile(urlPath) {
  const clean = decodeURIComponent(urlPath.split("?")[0]);
  const rel = clean === "/" ? "index.html" : clean.replace(/^\/+/, "");
  const full = path.resolve(docsRoot, rel);
  if (!full.startsWith(docsRoot)) {
    return null;
  }
  if (fs.existsSync(full) && fs.statSync(full).isFile()) {
    return full;
  }
  return null;
}

async function run() {
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const page = await context.newPage();

  const consoleErrors = [];
  const pageErrors = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") {
      consoleErrors.push(msg.text());
    }
  });
  page.on("pageerror", (err) => {
    pageErrors.push(err.message);
  });

  // Serve docs/ in-process via page.route without opening a loopback port.
  await page.route(`${origin}/**`, async (route) => {
    const u = new URL(route.request().url());
    const file = resolveDocFile(u.pathname);
    if (!file) {
      await route.fulfill({ status: 404, body: "Not found" });
      return;
    }
    const ext = path.extname(file).toLowerCase();
    await route.fulfill({
      status: 200,
      contentType: mimeTypes[ext] || "application/octet-stream",
      body: fs.readFileSync(file),
    });
  });

  await page.goto(`${origin}/index.html`, { waitUntil: "domcontentloaded" });
  const heroCanvas = page.locator("#hero-plate");
  if ((await heroCanvas.count()) !== 1) {
    throw new Error("Expected #hero-plate canvas on darkroom home page");
  }

  // Toggle language button if present.
  const langBtn = page.locator("button.lang-btn").first();
  if ((await langBtn.count()) > 0) {
    await langBtn.click();
    await langBtn.click();
  }

  // Navigate to lab page and confirm zero overflow on desktop and 390px mobile.
  await page.goto(`${origin}/lab.html`, { waitUntil: "domcontentloaded" });
  for (const vp of [
    { width: 1280, height: 800 },
    { width: 390, height: 844 },
  ]) {
    await page.setViewportSize(vp);
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth + 1,
    );
    if (overflow) {
      throw new Error(`Horizontal overflow detected at ${vp.width}px on lab.html`);
    }
  }

  await browser.close();

  if (consoleErrors.length > 0 || pageErrors.length > 0) {
    throw new Error(
      `Browser errors: console=${JSON.stringify(consoleErrors)} page=${JSON.stringify(pageErrors)}`,
    );
  }
  console.log("darkroom e2e: PASS");
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
