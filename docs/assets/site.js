// mooncv — shared chrome: overlay scrollbar, lamp modes, language and copy guards.

(() => {
  const root = document.documentElement;
  const store = {
    get(k) { try { return sessionStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { sessionStorage.setItem(k, v); } catch {} },
  };

  // ---------- overlay scrollbar ----------
  const bar = document.createElement("div");
  bar.className = "page-scrollbar";
  bar.setAttribute("aria-hidden", "true");
  const thumb = document.createElement("div");
  thumb.className = "thumb";
  bar.appendChild(thumb);
  document.body.appendChild(bar);
  let ticking = false;
  function placeThumb() {
    const doc = document.documentElement;
    const max = Math.max(1, doc.scrollHeight - innerHeight);
    const frac = Math.min(1, Math.max(0, scrollY / max));
    const h = Math.max(36, innerHeight * (innerHeight / Math.max(innerHeight, doc.scrollHeight)));
    const top = frac * (innerHeight - h);
    thumb.style.height = h.toFixed(1) + "px";
    thumb.style.transform = `translateY(${top.toFixed(1)}px)`;
    if (scrollY > 4) root.classList.add("has-scrolled");
    ticking = false;
  }
  addEventListener("scroll", () => {
    if (!ticking) { ticking = true; requestAnimationFrame(placeThumb); }
  }, { passive: true });
  addEventListener("resize", () => requestAnimationFrame(placeThumb), { passive: true });
  placeThumb();

  // ---------- lamp modes: system / light / dark / scheduled ----------
  const TIMEZONES = (() => {
    try {
      if (Intl.supportedValuesOf) return Intl.supportedValuesOf("timeZone");
    } catch {}
    return [
      "UTC", "Europe/London", "Europe/Paris", "America/New_York", "America/Chicago",
      "America/Los_Angeles", "Asia/Tokyo", "Asia/Shanghai", "Asia/Singapore",
      "Australia/Sydney",
    ];
  })();
  const localZone = (() => {
    try { return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC"; } catch { return "UTC"; }
  })();
  const themeRadios = [...document.querySelectorAll('input[name="lamp"]')];
  const tzSelect = document.getElementById("tz-select");
  if (tzSelect) {
    const options = [...new Set([localZone, ...TIMEZONES])];
    for (const zone of options) {
      const opt = document.createElement("option");
      opt.value = zone;
      opt.textContent = zone === localZone ? `${zone} · local` : zone;
      tzSelect.appendChild(opt);
    }
  }
  function getMode() {
    const v = store.get("mooncv.theme");
    return ["system", "light", "dark", "scheduled"].includes(v) ? v : "system";
  }
  function getZone() {
    return store.get("mooncv.tz") || localZone;
  }
  function hourIn(zone) {
    try {
      const parts = new Intl.DateTimeFormat("en-US", {
        timeZone: zone, hour: "2-digit", hourCycle: "h23",
      }).formatToParts(new Date());
      const h = parts.find(p => p.type === "hour");
      return h ? Number(h.value) : new Date().getHours();
    } catch {
      return new Date().getHours();
    }
  }
  function resolveTheme(mode) {
    if (mode === "light" || mode === "dark") return mode;
    if (mode === "scheduled") {
      const h = hourIn(getZone());
      return h >= 7 && h < 19 ? "light" : "dark";
    }
    return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function paintLogos(theme) {
    document.querySelectorAll("img[data-logo]").forEach(img => {
      const src = theme === "light" ? img.dataset.logoLight : img.dataset.logoDark;
      if (src && !img.src.endsWith(src)) img.src = src;
    });
  }
  function applyTheme() {
    const mode = getMode();
    const resolved = resolveTheme(mode);
    root.dataset.theme = resolved;
    root.dataset.themeMode = mode;
    paintLogos(resolved);
    for (const r of themeRadios) r.checked = r.value === mode;
    if (tzSelect) tzSelect.value = getZone();
  }
  for (const r of themeRadios) {
    r.addEventListener("change", () => {
      if (r.checked) { store.set("mooncv.theme", r.value); applyTheme(); }
    });
  }
  if (tzSelect) {
    tzSelect.addEventListener("change", () => {
      store.set("mooncv.tz", tzSelect.value || localZone);
      applyTheme();
    });
  }
  const media = matchMedia("(prefers-color-scheme: dark)");
  if (media.addEventListener) media.addEventListener("change", applyTheme);
  setInterval(() => { if (getMode() === "scheduled") applyTheme(); }, 30000);
  const dial = document.querySelector("details.dial");
  if (dial) {
    document.addEventListener("click", e => {
      if (dial.open && !dial.contains(e.target)) dial.open = false;
    });
    document.addEventListener("keydown", e => {
      if (e.key === "Escape" && dial.open) { dial.open = false; dial.querySelector("summary")?.focus(); }
    });
  }
  applyTheme();

  // ---------- language: first visit follows the browser, manual choice lives in sessionStorage ----------
  function detectLang() {
    const saved = store.get("mooncv.lang");
    if (saved === "zh" || saved === "en") return saved;
    const prefs = (navigator.languages && navigator.languages.length)
      ? navigator.languages : [navigator.language || "en"];
    const first = String(prefs[0] || "en");
    if (/^zh/i.test(first)) return "zh";
    if (/^en/i.test(first)) return "en";
    return "en";
  }
  let lang = detectLang();
  function applyLang() {
    root.lang = lang === "zh" ? "zh" : "en";
    document.querySelectorAll("[data-zh]").forEach(el => {
      if (!("en" in el.dataset)) el.dataset.en = el.innerHTML;
      el.innerHTML = lang === "zh" ? el.dataset.zh : el.dataset.en;
    });
    document.querySelectorAll("[data-zh-aria]").forEach(el => {
      if (!("enAria" in el.dataset)) el.dataset.enAria = el.getAttribute("aria-label") || "";
      el.setAttribute("aria-label", lang === "zh" ? el.dataset.zhAria : el.dataset.enAria);
    });
    document.querySelectorAll("[data-lang-toggle]").forEach(btn => {
      btn.textContent = lang === "zh" ? "EN" : "中文";
      btn.title = lang === "zh" ? "Switch to English" : "切换到中文";
      btn.setAttribute("aria-label", btn.title);
    });
    document.dispatchEvent(new CustomEvent("mooncv:lang", { detail: { lang } }));
  }
  document.querySelectorAll("[data-lang-toggle]").forEach(btn => {
    btn.addEventListener("click", () => {
      lang = lang === "zh" ? "en" : "zh";
      store.set("mooncv.lang", lang);
      applyLang();
    });
  });
  applyLang();

  // ---------- guards: no drag ghosting, no page-wide select-all ----------
  document.addEventListener("dragstart", e => {
    if (e.target && e.target.closest && e.target.closest("img,svg,canvas,a")) e.preventDefault();
  });
  document.addEventListener("keydown", e => {
    if (!(e.key === "a" || e.key === "A") || !(e.ctrlKey || e.metaKey) || e.altKey) return;
    const t = e.target;
    const editing = t && (t.closest && t.closest("input,textarea,select,[contenteditable='true']"));
    if (editing) return;
    e.preventDefault();
    const sel = window.getSelection();
    if (!sel) return;
    const anchor = sel.anchorNode && (sel.anchorNode.nodeType === 1 ? sel.anchorNode : sel.anchorNode.parentElement);
    const code = anchor && anchor.closest && anchor.closest("pre");
    if (code) {
      const range = document.createRange();
      range.selectNodeContents(code);
      sel.removeAllRanges();
      sel.addRange(range);
    }
  });
})();
