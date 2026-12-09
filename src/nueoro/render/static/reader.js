/* NeuriRead reader: profiles, toggles, chunked view, focus mode, reading ruler, read-aloud.
   Everything here is local to the browser: no request is made when a setting changes (R3.5). */
(function () {
  "use strict";

  const STORAGE_KEY = "nueoro.profile.v1";
  const cfg = JSON.parse(document.getElementById("nr-config").textContent);
  const body = document.body;
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const status = (msg) => { const s = $("#nr-status"); if (s) s.textContent = msg; };

  // ------------------------------------------------------------ profiles (mirror of profiles.py)
  const FONTS = {
    system: 'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif',
    atkinson: '"Atkinson Hyperlegible", Verdana, system-ui, sans-serif',
    verdana: "Verdana, system-ui, sans-serif",
    arial: "Arial, Helvetica, system-ui, sans-serif",
  };
  const BACKGROUNDS = {
    default: ["#ffffff", "#1a1a1a"], cream: ["#fbf6e9", "#1f1b16"], peach: ["#fef3e8", "#1f1b16"],
    grey: ["#efefef", "#1a1a1a"], blue: ["#eaf2fb", "#14202e"], muted: ["#f5f3ee", "#262626"],
  };
  const TAKE_MIN = new Set(["measure"]);

  function buildProfile(presets, overrides) {
    const features = Object.assign({}, cfg.base.features);
    const display = Object.assign({}, cfg.base.display);
    const seen = {};
    presets.forEach((p) => {
      const def = cfg.presets[p];
      if (!def) return;
      Object.entries(def.features).forEach(([k, v]) => {
        features[k] = typeof v === "boolean" ? features[k] || v : Math.max(features[k], v);
      });
      Object.entries(def.display).forEach(([k, v]) => {
        if (typeof v === "number") {
          seen[k] = k in seen ? (TAKE_MIN.has(k) ? Math.min(seen[k], v) : Math.max(seen[k], v)) : v;
        } else {
          seen[k] = v;
        }
      });
    });
    Object.assign(display, seen);
    if (overrides) {
      Object.assign(features, overrides.features || {});
      Object.assign(display, overrides.display || {});
    }
    return { presets: presets.slice(), features, display, overrides: overrides || { features: {}, display: {} } };
  }

  const CLASS_FOR = {
    simplified: "f-simplified", figurative_inline: "f-figurative", implicit_inline: "f-implicit",
    preview: "f-preview", key_points: "f-keypoints", steps: "f-steps", focus_mode: "f-focus",
    reading_ruler: "f-ruler", low_sensory: "theme-low-sensory", tts: "f-tts",
    tts_prominent: "f-tts-prominent", glossary_open: "f-glossary-open",
  };

  let profile = null;

  function applyProfile(p) {
    profile = p;
    const f = p.features, d = p.display;
    Object.entries(CLASS_FOR).forEach(([k, cls]) => body.classList.toggle(cls, !!f[k]));
    body.classList.toggle("f-chunked", Number(f.chunk_size) > 0);
    let bg = d.bg;
    if (bg === "default" && f.low_sensory) bg = "muted";
    const [bgc, fgc] = BACKGROUNDS[bg] || BACKGROUNDS.default;
    const vars = {
      "--font": FONTS[d.font] || FONTS.system, "--size": d.font_size + "rem",
      "--letter-spacing": d.letter_spacing + "em", "--word-spacing": d.word_spacing + "em",
      "--line-height": String(d.line_height), "--measure": Math.round(d.measure) + "ch",
      "--bg": bgc, "--fg": fgc,
    };
    Object.entries(vars).forEach(([k, v]) => body.style.setProperty(k, v));
    $("#nr-global-toggle").setAttribute("aria-pressed", String(!!f.simplified));
    $("#nr-glossary-toggle").setAttribute("aria-expanded", String(!!f.glossary_open));
    syncForm();
    refreshUnits();
  }

  function save() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ presets: profile.presets, overrides: profile.overrides }));
    } catch (e) { /* storage may be disabled; settings still apply for this visit */ }
  }

  function load() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const s = JSON.parse(raw);
        return buildProfile(s.presets || [], s.overrides);
      }
    } catch (e) { /* fall through to the server default */ }
    return buildProfile(cfg.profile.presets, null);
  }

  function setOverride(kind, key, value) {
    const o = profile.overrides;
    o[kind] = o[kind] || {};
    o[kind][key] = value;
    applyProfile(buildProfile(profile.presets, o));
    save();
  }

  // ------------------------------------------------------------ settings panel
  const form = $("#nr-settings-form");
  function syncForm() {
    if (!form) return;
    $$('input[name="preset"]', form).forEach((el) => { el.checked = profile.presets.includes(el.value); });
    $$("[name^='f:']", form).forEach((el) => {
      const k = el.name.slice(2);
      if (el.type === "checkbox") el.checked = !!profile.features[k];
      else el.value = profile.features[k];
    });
    $$("[name^='d:']", form).forEach((el) => { el.value = profile.display[el.name.slice(2)]; });
  }
  if (form) {
    form.addEventListener("change", (ev) => {
      const el = ev.target;
      if (el.name === "preset") {
        const presets = $$('input[name="preset"]:checked', form).map((x) => x.value);
        applyProfile(buildProfile(presets, null)); // a new preset combination resets overrides
        save();
      } else if (el.name.startsWith("f:")) {
        setOverride("features", el.name.slice(2), el.type === "checkbox" ? el.checked : Number(el.value));
      } else if (el.name.startsWith("d:")) {
        setOverride("display", el.name.slice(2), el.type === "range" ? Number(el.value) : el.value);
      }
    });
    $("#nr-settings-reset").addEventListener("click", () => { applyProfile(buildProfile(profile.presets, null)); save(); });
  }
  const settings = $("#nr-settings");
  const settingsBtn = $("#nr-settings-toggle");
  function toggleSettings(open) {
    settings.hidden = !open;
    settingsBtn.setAttribute("aria-expanded", String(open));
    if (open) { const first = $("input, select, button", settings); if (first) first.focus(); }
    else settingsBtn.focus();
  }
  settingsBtn.addEventListener("click", () => toggleSettings(settings.hidden));
  $("#nr-settings-close").addEventListener("click", () => toggleSettings(false));
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && !settings.hidden) toggleSettings(false); });

  // ------------------------------------------------------------ original / adapted toggles (R11)
  $("#nr-global-toggle").addEventListener("click", () => {
    $$(".nr-para.is-flipped").forEach((p) => {
      p.classList.remove("is-flipped");
      $(".nr-para-toggle", p).setAttribute("aria-pressed", "false");
    });
    setOverride("features", "simplified", !profile.features.simplified);
    status(profile.features.simplified ? "Showing adapted text" : "Showing original text");
  });
  $$(".nr-para").forEach((para) => {
    const btn = $(".nr-para-toggle", para);
    btn.addEventListener("click", () => {
      const flipped = para.classList.toggle("is-flipped");
      btn.setAttribute("aria-pressed", String(flipped));
      refreshUnits();
    });
  });
  function paraShowsOriginal(para) {
    return profile.features.simplified === para.classList.contains("is-flipped");
  }
  function updateParaLabels() {
    $$(".nr-para").forEach((para) => {
      $(".nr-para-toggle", para).textContent = paraShowsOriginal(para) ? "Show adapted" : "Show original";
    });
  }

  $("#nr-glossary-toggle").addEventListener("click", () => setOverride("features", "glossary_open", !profile.features.glossary_open));

  // ------------------------------------------------------------ reading units (shared by chunking, TTS)
  // A unit is a displayed sentence (with its notes) or a non-sentence block.
  let units = [];
  function visibleContainer(para) { return $(paraShowsOriginal(para) ? ".nr-original" : ".nr-adapted", para); }
  function refreshUnits() {
    if (!profile) return;
    updateParaLabels();
    $$(".nr-chunk-hidden").forEach((el) => el.classList.remove("nr-chunk-hidden"));
    units = [];
    $$("main .nr-block").forEach((block) => {
      if (block.classList.contains("nr-para")) {
        $$(".nr-unit", visibleContainer(block)).forEach((u) => units.push({ el: u, block, sentence: true }));
      } else if (getComputedStyle(block).display !== "none") {
        units.push({ el: block, block, sentence: false });
      }
    });
    chunks = buildChunks();
    chunkIndex = Math.min(chunkIndex, Math.max(0, chunks.length - 1));
    showChunk();
  }

  // ------------------------------------------------------------ chunked view (R10.3)
  let chunks = [];
  let chunkIndex = 0;
  function buildChunks() {
    const size = Number(profile.features.chunk_size) || 0;
    if (size <= 0) return [];
    const out = [];
    let cur = [], count = 0;
    units.forEach((u) => {
      if (u.block.classList.contains("nr-heading") && cur.length) { out.push(cur); cur = []; count = 0; }
      cur.push(u);
      if (u.sentence) count += 1;
      if (count >= size) { out.push(cur); cur = []; count = 0; }
    });
    if (cur.length) out.push(cur);
    return out;
  }
  function showChunk() {
    $$(".nr-chunk-hidden").forEach((el) => el.classList.remove("nr-chunk-hidden"));
    if (!chunks.length) return;
    const show = new Set(chunks[chunkIndex].map((u) => u.el));
    const blocksShown = new Set(chunks[chunkIndex].map((u) => u.block));
    units.forEach((u) => { if (!show.has(u.el)) u.el.classList.add("nr-chunk-hidden"); });
    $$("main .nr-block").forEach((b) => { if (!blocksShown.has(b)) b.classList.add("nr-chunk-hidden"); });
    $$("main .nr-section").forEach((s) => {
      const any = chunks[chunkIndex].some((u) => s.contains(u.el));
      s.classList.toggle("nr-chunk-hidden", !any);
      const h = $(".nr-heading", s);
      if (any && h) h.classList.remove("nr-chunk-hidden"); // keep the section heading for context
    });
    const prog = $("#nr-chunk-progress");
    prog.max = chunks.length; prog.value = chunkIndex + 1;
    $("#nr-chunk-label").textContent = `Part ${chunkIndex + 1} of ${chunks.length}`;
    $("#nr-chunk-prev").disabled = chunkIndex === 0;
    $("#nr-chunk-next").disabled = chunkIndex === chunks.length - 1;
  }
  function moveChunk(delta) {
    if (!chunks.length) return;
    chunkIndex = Math.max(0, Math.min(chunks.length - 1, chunkIndex + delta));
    showChunk();
    status(`Part ${chunkIndex + 1} of ${chunks.length}`);
    const first = chunks[chunkIndex][0];
    if (first) setCurrent(first.block);
  }
  $("#nr-chunk-prev").addEventListener("click", () => moveChunk(-1));
  $("#nr-chunk-next").addEventListener("click", () => moveChunk(1));

  // ------------------------------------------------------------ focus mode (R10.4)
  function setCurrent(block) {
    $$(".nr-block.is-current").forEach((b) => b.classList.remove("is-current"));
    if (block) block.classList.add("is-current");
  }
  $$("main .nr-block").forEach((b) => b.addEventListener("click", () => setCurrent(b)));
  document.addEventListener("keydown", (ev) => {
    if (ev.target.closest("input, select, textarea") || ev.altKey || ev.ctrlKey || ev.metaKey) return;
    if (body.classList.contains("f-chunked") && (ev.key === "ArrowRight" || ev.key === "PageDown")) { moveChunk(1); ev.preventDefault(); }
    else if (body.classList.contains("f-chunked") && (ev.key === "ArrowLeft" || ev.key === "PageUp")) { moveChunk(-1); ev.preventDefault(); }
    else if (body.classList.contains("f-focus") && (ev.key === "j" || ev.key === "k")) {
      const blocks = $$("main .nr-block").filter((b) => b.offsetParent !== null);
      const i = blocks.findIndex((b) => b.classList.contains("is-current"));
      const next = blocks[Math.max(0, Math.min(blocks.length - 1, i + (ev.key === "j" ? 1 : -1)))];
      setCurrent(next);
      if (next) next.scrollIntoView({ block: "center" });
    }
  });

  // ------------------------------------------------------------ reading ruler (R10.5)
  const ruler = $(".nr-ruler");
  let rulerY = window.innerHeight / 3;
  function placeRuler(y) {
    const h = ruler.getBoundingClientRect().height || 24;
    rulerY = Math.max(0, Math.min(window.innerHeight - h, y - h / 2));
    ruler.style.top = rulerY + "px";
  }
  document.addEventListener("pointermove", (ev) => { if (body.classList.contains("f-ruler")) placeRuler(ev.clientY); });
  document.addEventListener("keydown", (ev) => {
    if (!body.classList.contains("f-ruler") || ev.target.closest("input, select, textarea, button")) return;
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      const h = ruler.getBoundingClientRect().height || 24;
      placeRuler(rulerY + h / 2 + (ev.key === "ArrowDown" ? h : -h));
      ev.preventDefault();
    }
  });
  placeRuler(rulerY);

  // ------------------------------------------------------------ read aloud (R12)
  const synth = window.speechSynthesis;
  const playBtn = $("#nr-tts-play");
  let ttsIndex = 0, speaking = false, paused = false;
  function clearSpeaking() { $$(".nr-speaking").forEach((e) => e.classList.remove("nr-speaking")); }
  function speakFrom(i) {
    if (!synth) { status("Read aloud is not available in this browser."); return; }
    synth.cancel();
    const list = units.filter((u) => u.sentence);
    if (i < 0 || i >= list.length) { stop(); return; }
    ttsIndex = i;
    const u = list[i];
    if (chunks.length) {
      const ci = chunks.findIndex((c) => c.includes(u));
      if (ci >= 0 && ci !== chunkIndex) { chunkIndex = ci; showChunk(); }
    }
    clearSpeaking();
    const s = $(".nr-s", u.el) || u.el;
    s.classList.add("nr-speaking");
    setCurrent(u.block);
    s.scrollIntoView({ block: "center", behavior: "auto" });
    const utt = new SpeechSynthesisUtterance(s.textContent);
    utt.lang = document.documentElement.lang || "en";
    utt.rate = Number($("#nr-tts-rate").value) || 1;
    utt.onend = () => { if (speaking && !paused) speakFrom(ttsIndex + 1); };
    speaking = true; paused = false;
    playBtn.setAttribute("aria-pressed", "true"); playBtn.textContent = "Pause";
    synth.speak(utt);
  }
  function stop() {
    speaking = false; paused = false;
    if (synth) synth.cancel();
    clearSpeaking();
    playBtn.setAttribute("aria-pressed", "false"); playBtn.textContent = "Read aloud";
  }
  playBtn.addEventListener("click", () => {
    if (!synth) { status("Read aloud is not available in this browser."); return; }
    if (speaking && !paused) { synth.pause(); paused = true; playBtn.textContent = "Resume"; playBtn.setAttribute("aria-pressed", "false"); }
    else if (speaking && paused) { synth.resume(); paused = false; playBtn.textContent = "Pause"; playBtn.setAttribute("aria-pressed", "true"); }
    else {
      const list = units.filter((u) => u.sentence);
      const cur = $(".nr-block.is-current");
      const start = cur ? Math.max(0, list.findIndex((u) => u.block === cur)) : 0;
      speakFrom(start);
    }
  });
  $("#nr-tts-next").addEventListener("click", () => speakFrom(ttsIndex + 1));
  $("#nr-tts-prev").addEventListener("click", () => speakFrom(Math.max(0, ttsIndex - 1)));
  $("#nr-tts-rate").addEventListener("change", () => { if (speaking && !paused) speakFrom(ttsIndex); });

  // ------------------------------------------------------------ start
  applyProfile(load());
})();
