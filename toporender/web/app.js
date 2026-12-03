/* TopoRender 4.0 Studio — Relief, Floor, PBR Ocean & Volumetric Clouds UI */

const $ = (id) => document.getElementById(id);

const state = {
  catalog: null,
  preset: "clay_cycles",
  dem: { source: "demo", path: null, bbox: null, label: "Demo Alpino" },
  terrain: { relief: 0.11, detail: 1.15, smooth_px: 0.0, clamp_sea: true, coast_lift: 0.03 },
  floor: {
    mode: "solid",
    color: "#eceae6",
    aspect_ratio: "free",
    padding: 0.0,
    sea_level_m: 0.0,
    ocean_deep: "#072038",
    ocean_shallow: "#1c6e8c",
    wave_strength: 0.55,
    wave_scale: 1.0,
    sun_glint: 1.15,
    sky_reflect: 0.85,
    coast_foam: 0.45,
  },
  light: {
    azimuth: 310, elevation: 24,
    cast_shadows: true, shadow_strength: 1.0, shadow_blur: 0.0, shadow_lift: 0.0,
    sun_angle: 3.5,
    sun_intensity: 2.6, sky_intensity: 0.58, bounce_intensity: 0.85,
    ambient_occlusion: 0.78, sun_color_auto: false, alpenglow: 0.0,
    sun_tint: "#fffbf4", sky_tint: "#e4ecfa", roughness: 0.90, exposure: 0.0,
  },
  style: {
    palette: "clay_cycles", overlay_path: null, overlay_opacity: 0.92,
    overlay_saturation: 1.0, water_enabled: false, water_depth: 0.45,
    snow: 0.0, aerial_depth: 0.06, tonemap: "agx",
  },
  clouds: {
    type: "none", target: "both", coverage: 0.30, opacity: 0.78, shadow: 0.55,
    scale: 32, height_m: 900, wind_deg: 290, optical_depth: 10, seed: 12,
    paint: [],
  },
  brushMode: "off",
  brushRadius: 0.09,
  paintHistory: [],
  previewRes: 1024,
  zoom: 1,
  panX: 0,
  panY: 0,
  imgW: 0,
  imgH: 0,
  fittedOnce: false,
};

let previewTimer = null;
let previewAbort = null;
let lastBlobUrl = null;
let toastTimer = null;

function showToast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.toggle("is-error", isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, isError ? 4500 : 2400);
}

function buildSpec(longSide, quality, bitDepth = 8) {
  return {
    preset: state.preset,
    dem: { source: state.dem.source, path: state.dem.path, bbox: state.dem.bbox },
    terrain: { ...state.terrain },
    floor: { ...state.floor },
    light: { ...state.light },
    style: { ...state.style },
    clouds: { ...state.clouds },
    render: { long_side: longSide, quality, bit_depth: bitDepth },
  };
}

/* ---------------- Preview & High-Res Export ---------------- */

function schedulePreview(delay = 35) {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(runPreview, delay);
}

async function runPreview() {
  if (previewAbort) previewAbort.abort();
  previewAbort = new AbortController();

  $("perf-dot").classList.add("is-busy");
  const quality = state.previewRes >= 1536 ? "high" : "fast";
  const spec = buildSpec(state.previewRes, quality, 8);

  try {
    const resp = await fetch("/api/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec),
      signal: previewAbort.signal,
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ error: resp.statusText }));
      throw new Error(err.error || "Falha na prévia");
    }
    const ms = resp.headers.get("X-Render-Ms") || "?";
    const rw = Number(resp.headers.get("X-Render-Width") || 0);
    const rh = Number(resp.headers.get("X-Render-Height") || 0);
    const ex = resp.headers.get("X-Render-Exag") || "";
    const hits = resp.headers.get("X-Render-Hits") || "";
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);

    const img = $("stage-img");
    img.onload = () => {
      const dimChanged = state.imgW !== img.naturalWidth || state.imgH !== img.naturalHeight;
      state.imgW = img.naturalWidth;
      state.imgH = img.naturalHeight;
      if (!state.fittedOnce || dimChanged) {
        fitViewport();
        state.fittedOnce = true;
      } else {
        applyTransform();
      }
      if (lastBlobUrl && lastBlobUrl !== url) URL.revokeObjectURL(lastBlobUrl);
      lastBlobUrl = url;
    };
    img.src = url;

    const hitNote = hits ? " · cache" : "";
    $("perf-text").textContent = `${ms} ms · ${rw}×${rh} · ${ex}×${hitNote}`;
  } catch (err) {
    if (err.name !== "AbortError") {
      showToast(err.message, true);
      $("perf-text").textContent = "Erro";
    }
  } finally {
    $("perf-dot").classList.remove("is-busy");
  }
}

async function runHighResDownload() {
  const btn = $("download-btn");
  const res = Number($("export-res").value);
  const bits = Number($("export-bits").value);
  const quality = res >= 4096 ? "high" : "ultra";

  btn.disabled = true;
  btn.textContent = `Renderizando ${res}px…`;
  $("perf-dot").classList.add("is-busy");

  try {
    const resp = await fetch("/api/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildSpec(res, quality, bits)),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Falha ao renderizar");

    const mb = (data.bytes / (1024 * 1024)).toFixed(1);
    showToast(`PNG ${data.width}×${data.height} (${mb} MB) pronto em ${(data.total_ms / 1000).toFixed(2)}s`);
    $("perf-text").textContent = `Export ${data.width}×${data.height} em ${data.total_ms} ms`;

    const a = document.createElement("a");
    a.href = data.url;
    a.download = data.filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Baixar PNG Alta Res.";
    $("perf-dot").classList.remove("is-busy");
  }
}

/* ---------------- Viewport Zoom & Pan + Cloud Brush ---------------- */

function applyTransform() {
  const img = $("stage-img");
  img.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
  img.style.imageRendering = state.zoom >= 3.5 ? "pixelated" : "auto";
  $("zoom-readout").textContent = `${Math.round(state.zoom * 100)}%`;
}

function fitViewport() {
  const vp = $("viewport");
  if (!state.imgW || !state.imgH) return;
  const pad = 28;
  const s = Math.min((vp.clientWidth - pad * 2) / state.imgW, (vp.clientHeight - pad * 2) / state.imgH, 1.5);
  state.zoom = Math.max(0.1, s);
  state.panX = (vp.clientWidth - state.imgW * state.zoom) * 0.5;
  state.panY = (vp.clientHeight - state.imgH * state.zoom) * 0.5;
  applyTransform();
}

function zoomAt(factor, cx, cy) {
  const next = Math.max(0.15, Math.min(10.0, state.zoom * factor));
  const ratio = next / state.zoom;
  state.panX = cx - (cx - state.panX) * ratio;
  state.panY = cy - (cy - state.panY) * ratio;
  state.zoom = next;
  applyTransform();
}

function initViewport() {
  const vp = $("viewport");
  let dragging = false;
  let sx = 0, sy = 0, ox = 0, oy = 0;
  let painting = false;
  let strokeBatch = [];

  vp.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = vp.getBoundingClientRect();
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    zoomAt(factor, e.clientX - rect.left, e.clientY - rect.top);
  }, { passive: false });

  function addPaintPoint(clientX, clientY) {
    if (!state.imgW || !state.imgH) return;
    const rect = vp.getBoundingClientRect();
    const ix = (clientX - rect.left - state.panX) / state.zoom;
    const iy = (clientY - rect.top - state.panY) / state.zoom;
    const nx = ix / state.imgW;
    const ny = iy / state.imgH;
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;
    const strength = state.brushMode === "add" ? 0.95 : -0.95;
    const pt = [Number(nx.toFixed(4)), Number(ny.toFixed(4)), state.brushRadius, strength];
    strokeBatch.push(pt);
    state.clouds.paint.push(pt);
    schedulePreview(40);
  }

  vp.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    vp.setPointerCapture(e.pointerId);
    if (state.brushMode !== "off") {
      painting = true;
      strokeBatch = [];
      addPaintPoint(e.clientX, e.clientY);
      return;
    }
    dragging = true;
    sx = e.clientX; sy = e.clientY;
    ox = state.panX; oy = state.panY;
    vp.classList.add("is-panning");
  });

  vp.addEventListener("pointermove", (e) => {
    if (painting) {
      addPaintPoint(e.clientX, e.clientY);
    } else if (dragging) {
      state.panX = ox + (e.clientX - sx);
      state.panY = oy + (e.clientY - sy);
      applyTransform();
    }
  });

  function stopPointer() {
    if (painting && strokeBatch.length) {
      state.paintHistory.push(strokeBatch.length);
      strokeBatch = [];
    }
    painting = false;
    dragging = false;
    vp.classList.remove("is-panning");
  }
  vp.addEventListener("pointerup", stopPointer);
  vp.addEventListener("pointercancel", stopPointer);

  $("zoom-in").onclick = () => zoomAt(1.3, vp.clientWidth / 2, vp.clientHeight / 2);
  $("zoom-out").onclick = () => zoomAt(1 / 1.3, vp.clientWidth / 2, vp.clientHeight / 2);
  $("zoom-fit").onclick = fitViewport;
  $("zoom-100").onclick = () => {
    state.zoom = 1.0;
    state.panX = (vp.clientWidth - state.imgW) * 0.5;
    state.panY = (vp.clientHeight - state.imgH) * 0.5;
    applyTransform();
  };

  window.addEventListener("resize", () => { if (state.imgW) applyTransform(); });

  const stage = $("stage");
  stage.addEventListener("dragover", (e) => { e.preventDefault(); $("drop-hint").hidden = false; });
  stage.addEventListener("dragleave", (e) => { if (e.target === stage) $("drop-hint").hidden = true; });
  stage.addEventListener("drop", async (e) => {
    e.preventDefault();
    $("drop-hint").hidden = true;
    const file = e.dataTransfer?.files?.[0];
    if (file) await uploadDemFile(file);
  });
}

/* ---------------- File Uploads ---------------- */

async function uploadRawFile(file) {
  const resp = await fetch("/api/upload", {
    method: "POST",
    headers: { "X-Filename": encodeURIComponent(file.name) },
    body: file,
  });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || "Erro no upload");
  return data;
}

async function uploadDemFile(file) {
  try {
    showToast(`Enviando ${file.name}…`);
    const info = await uploadRawFile(file);
    state.dem = { source: "file", path: info.path, bbox: null, label: info.name };
    const dims = info.width ? ` (${info.width}×${info.height} px)` : "";
    $("dem-status").textContent = `DEM local: ${info.name}${dims}`;
    setActiveSourceBtn("src-upload");
    document.querySelectorAll(".place-btn").forEach((b) => b.classList.remove("is-active"));
    state.fittedOnce = false;
    schedulePreview(10);
  } catch (err) {
    showToast(err.message, true);
  }
}

async function uploadOverlayFile(file) {
  try {
    showToast(`Carregando mapa ${file.name}…`);
    const info = await uploadRawFile(file);
    state.style.overlay_path = info.path;
    $("overlay-status").textContent = `Mapa aplicado: ${info.name}`;
    $("overlay-controls").hidden = false;
    $("overlay-clear-btn").hidden = false;
    schedulePreview(10);
  } catch (err) {
    showToast(err.message, true);
  }
}

/* ---------------- Sun Compass ---------------- */

function updateCompassUI() {
  const az = state.light.azimuth;
  const rad = (az * Math.PI) / 180;
  const r = 41;
  $("compass-sun").style.left = `${56 + Math.sin(rad) * r}px`;
  $("compass-sun").style.top = `${56 - Math.cos(rad) * r}px`;
  $("compass-ray").style.transform = `rotate(${az - 90}deg)`;
  $("out-az").textContent = `${Math.round(az)}°`;
}

function initCompass() {
  const el = $("sun-compass");
  let active = false;
  function setFromPointer(e) {
    const rect = el.getBoundingClientRect();
    const dx = e.clientX - (rect.left + rect.width / 2);
    const dy = e.clientY - (rect.top + rect.height / 2);
    let deg = (Math.atan2(dx, -dy) * 180) / Math.PI;
    if (deg < 0) deg += 360;
    state.light.azimuth = Math.round(deg) % 360;
    updateCompassUI();
    schedulePreview(25);
  }
  el.addEventListener("pointerdown", (e) => { active = true; el.setPointerCapture(e.pointerId); setFromPointer(e); });
  el.addEventListener("pointermove", (e) => { if (active) setFromPointer(e); });
  el.addEventListener("pointerup", () => { active = false; });
  el.addEventListener("pointercancel", () => { active = false; });
}

/* ---------------- Preset & Controls Sync ---------------- */

function setActiveSourceBtn(id) {
  ["src-demo", "src-upload", "src-bbox"].forEach((k) => $(k).classList.toggle("is-active", k === id));
  $("bbox-box").hidden = id !== "src-bbox";
}

function applyPreset(presetId) {
  const p = state.catalog?.presets?.find((x) => x.id === presetId);
  if (!p) return;
  state.preset = presetId;
  Object.assign(state.terrain, p.terrain);
  if (p.floor) {
    const keepFrame = { aspect_ratio: state.floor.aspect_ratio, padding: state.floor.padding };
    Object.assign(state.floor, p.floor, keepFrame);
  }
  Object.assign(state.light, p.light);
  const keepOv = {
    overlay_path: state.style.overlay_path,
    overlay_opacity: state.style.overlay_opacity,
    overlay_saturation: state.style.overlay_saturation,
  };
  Object.assign(state.style, p.style, keepOv);
  syncInputsFromState();
  document.querySelectorAll(".preset-card").forEach((c) => c.classList.toggle("is-active", c.dataset.id === presetId));
  schedulePreview(15);
}

function syncInputsFromState() {
  // Terrain & Framing
  $("sel-aspect").value = state.floor.aspect_ratio;
  $("sl-padding").value = Math.round(state.floor.padding * 100);
  $("out-padding").textContent = `${Math.round(state.floor.padding * 100)}%`;
  $("sl-relief").value = (state.terrain.relief * 100).toFixed(1);
  $("out-relief").textContent = `${(state.terrain.relief * 100).toFixed(1)}%`;
  $("sl-detail").value = Math.round(state.terrain.detail * 100);
  $("out-detail").textContent = `${Math.round(state.terrain.detail * 100)}%`;
  $("sl-coast-lift").value = (state.terrain.coast_lift * 100).toFixed(1);
  $("out-coast-lift").textContent = `${(state.terrain.coast_lift * 100).toFixed(1)}%`;
  $("sl-smooth").value = state.terrain.smooth_px.toFixed(1);
  $("out-smooth").textContent = `${state.terrain.smooth_px.toFixed(1)} px`;
  $("chk-clamp-sea").checked = state.terrain.clamp_sea;

  // Floor & Ocean
  document.querySelectorAll(".floor-mode-btn").forEach((b) => b.classList.toggle("is-active", b.dataset.mode === state.floor.mode));
  $("floor-solid-box").hidden = state.floor.mode !== "solid";
  $("floor-ocean-box").hidden = state.floor.mode !== "ocean";
  $("col-floor").value = state.floor.color.toLowerCase();
  $("sl-sea-level").value = Math.round(state.floor.sea_level_m);
  $("out-sea-level").textContent = `${Math.round(state.floor.sea_level_m)} m`;
  $("col-oc-deep").value = state.floor.ocean_deep.toLowerCase();
  $("col-oc-shallow").value = state.floor.ocean_shallow.toLowerCase();
  $("sl-wave-str").value = Math.round(state.floor.wave_strength * 100);
  $("out-wave-str").textContent = `${Math.round(state.floor.wave_strength * 100)}%`;
  $("sl-wave-scale").value = state.floor.wave_scale.toFixed(1);
  $("out-wave-scale").textContent = `${state.floor.wave_scale.toFixed(1)}×`;
  $("sl-sun-glint").value = Math.round(state.floor.sun_glint * 100);
  $("out-sun-glint").textContent = `${Math.round(state.floor.sun_glint * 100)}%`;
  $("sl-sky-ref").value = Math.round(state.floor.sky_reflect * 100);
  $("out-sky-ref").textContent = `${Math.round(state.floor.sky_reflect * 100)}%`;
  $("sl-foam").value = Math.round(state.floor.coast_foam * 100);
  $("out-foam").textContent = `${Math.round(state.floor.coast_foam * 100)}%`;

  // Style
  $("sel-palette").value = state.style.palette;
  $("sel-tonemap").value = state.style.tonemap;
  $("chk-water").checked = state.style.water_enabled;
  $("sl-snow").value = Math.round(state.style.snow * 100);
  $("out-snow").textContent = `${Math.round(state.style.snow * 100)}%`;
  $("sl-aerial").value = Math.round(state.style.aerial_depth * 100);
  $("out-aerial").textContent = `${Math.round(state.style.aerial_depth * 100)}%`;

  // Light & Shadows
  updateCompassUI();
  $("sl-el").value = state.light.elevation;
  $("out-el").textContent = `${Math.round(state.light.elevation)}°`;
  $("sl-sun-angle").value = state.light.sun_angle;
  $("out-sun-angle").textContent = `${Number(state.light.sun_angle).toFixed(1)}°`;
  $("chk-sun-auto").checked = state.light.sun_color_auto;
  $("chk-cast-shadows").checked = state.light.cast_shadows;
  $("shadow-sliders").hidden = !state.light.cast_shadows;
  $("sl-sh-str").value = Math.round(state.light.shadow_strength * 100);
  $("out-sh-str").textContent = `${Math.round(state.light.shadow_strength * 100)}%`;
  $("sl-sh-blur").value = Number(state.light.shadow_blur).toFixed(1);
  $("out-sh-blur").textContent = `${Number(state.light.shadow_blur).toFixed(1)} px`;
  $("sl-sh-lift").value = Math.round(state.light.shadow_lift * 100);
  $("out-sh-lift").textContent = `${Math.round(state.light.shadow_lift * 100)}%`;
  $("sl-sun-i").value = state.light.sun_intensity;
  $("out-sun-i").textContent = Number(state.light.sun_intensity).toFixed(1);
  $("sl-sky-i").value = state.light.sky_intensity;
  $("out-sky-i").textContent = Number(state.light.sky_intensity).toFixed(2);
  $("sl-bnc-i").value = state.light.bounce_intensity;
  $("out-bnc-i").textContent = Number(state.light.bounce_intensity).toFixed(2);
  $("sl-ao").value = Math.round(state.light.ambient_occlusion * 100);
  $("out-ao").textContent = `${Math.round(state.light.ambient_occlusion * 100)}%`;
  $("sl-alpenglow").value = Math.round(state.light.alpenglow * 100);
  $("out-alpenglow").textContent = `${Math.round(state.light.alpenglow * 100)}%`;
  $("sl-rough").value = Math.round(state.light.roughness * 100);
  $("out-rough").textContent = `${Math.round(state.light.roughness * 100)}%`;
  $("sl-exp").value = state.light.exposure;
  $("out-exp").textContent = `${state.light.exposure >= 0 ? "+" : ""}${Number(state.light.exposure).toFixed(2)}`;
  $("col-sun").value = state.light.sun_tint.toLowerCase();
  $("col-sky").value = state.light.sky_tint.toLowerCase();

  // Clouds
  $("cloud-sliders").hidden = state.clouds.type === "none";
  document.querySelectorAll(".cloud-type-btn").forEach((b) => b.classList.toggle("is-active", b.dataset.id === state.clouds.type));
  document.querySelectorAll(".cloud-target-btn").forEach((b) => b.classList.toggle("is-active", b.dataset.target === state.clouds.target));
  $("out-c-seed").textContent = state.clouds.seed;
}

function bindSlider(id, outId, fmt, setter) {
  $(id).addEventListener("input", (e) => {
    const v = Number(e.target.value);
    $(outId).textContent = fmt(v);
    setter(v);
    schedulePreview(30);
  });
}

function bindControls() {
  // Tabs
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("is-active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("is-active"));
      tab.classList.add("is-active");
      $(`pane-${tab.dataset.tab}`).classList.add("is-active");
    });
  });

  $("preview-res").onchange = (e) => { state.previewRes = Number(e.target.value); schedulePreview(10); };
  $("download-btn").onclick = runHighResDownload;

  // Source buttons
  $("src-demo").onclick = () => {
    state.dem = { source: "demo", path: null, bbox: null, label: "Demo Alpino" };
    $("dem-status").textContent = "Terreno demonstrativo de alta definição (erosão fluvial)";
    setActiveSourceBtn("src-demo");
    document.querySelectorAll(".place-btn").forEach((b) => b.classList.remove("is-active"));
    state.fittedOnce = false;
    schedulePreview(10);
  };
  $("src-upload").onclick = () => $("dem-file-input").click();
  $("dem-file-input").onchange = (e) => {
    const f = e.target.files?.[0];
    if (f) uploadDemFile(f);
    e.target.value = "";
  };
  $("src-bbox").onclick = () => setActiveSourceBtn("src-bbox");
  $("apply-bbox").onclick = () => {
    const w = Number($("bbox-w").value), s = Number($("bbox-s").value);
    const e = Number($("bbox-e").value), n = Number($("bbox-n").value);
    if (!(w < e && s < n)) { showToast("Coordenadas inválidas (Oeste < Leste e Sul < Norte)", true); return; }
    state.dem = { source: "terrarium", path: null, bbox: [w, s, e, n], label: "Área customizada" };
    $("dem-status").textContent = `Terrarium: [${w.toFixed(2)}, ${s.toFixed(2)}, ${e.toFixed(2)}, ${n.toFixed(2)}]`;
    state.fittedOnce = false;
    schedulePreview(10);
  };

  // Framing & Terrain sliders
  $("sel-aspect").onchange = (e) => { state.floor.aspect_ratio = e.target.value; state.fittedOnce = false; schedulePreview(15); };
  bindSlider("sl-padding", "out-padding", (v) => `${v}%`, (v) => { state.floor.padding = v / 100; });
  bindSlider("sl-relief", "out-relief", (v) => `${v.toFixed(1)}%`, (v) => { state.terrain.relief = v / 100; });
  bindSlider("sl-detail", "out-detail", (v) => `${v}%`, (v) => { state.terrain.detail = v / 100; });
  bindSlider("sl-coast-lift", "out-coast-lift", (v) => `${v.toFixed(1)}%`, (v) => { state.terrain.coast_lift = v / 100; });
  bindSlider("sl-smooth", "out-smooth", (v) => `${v.toFixed(1)} px`, (v) => { state.terrain.smooth_px = v; });
  $("chk-clamp-sea").onchange = (e) => { state.terrain.clamp_sea = e.target.checked; schedulePreview(20); };

  // Floor & Realistic Ocean
  document.querySelectorAll(".floor-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.floor.mode = btn.dataset.mode;
      syncInputsFromState();
      schedulePreview(15);
    });
  });
  $("col-floor").oninput = (e) => { state.floor.color = e.target.value; schedulePreview(20); };
  document.querySelectorAll(".swatch-dot").forEach((dot) => {
    dot.addEventListener("click", () => {
      state.floor.color = dot.dataset.color;
      $("col-floor").value = dot.dataset.color;
      schedulePreview(15);
    });
  });
  $("col-oc-deep").oninput = (e) => { state.floor.ocean_deep = e.target.value; schedulePreview(20); };
  $("col-oc-shallow").oninput = (e) => { state.floor.ocean_shallow = e.target.value; schedulePreview(20); };
  bindSlider("sl-sea-level", "out-sea-level", (v) => `${v} m`, (v) => { state.floor.sea_level_m = v; });
  bindSlider("sl-wave-str", "out-wave-str", (v) => `${v}%`, (v) => { state.floor.wave_strength = v / 100; });
  bindSlider("sl-wave-scale", "out-wave-scale", (v) => `${v.toFixed(1)}×`, (v) => { state.floor.wave_scale = v; });
  bindSlider("sl-sun-glint", "out-sun-glint", (v) => `${v}%`, (v) => { state.floor.sun_glint = v / 100; });
  bindSlider("sl-sky-ref", "out-sky-ref", (v) => `${v}%`, (v) => { state.floor.sky_reflect = v / 100; });
  bindSlider("sl-foam", "out-foam", (v) => `${v}%`, (v) => { state.floor.coast_foam = v / 100; });

  // Overlay
  $("overlay-upload-btn").onclick = () => $("overlay-file-input").click();
  $("overlay-file-input").onchange = (e) => {
    const f = e.target.files?.[0];
    if (f) uploadOverlayFile(f);
    e.target.value = "";
  };
  $("overlay-clear-btn").onclick = () => {
    state.style.overlay_path = null;
    $("overlay-status").textContent = "Nenhuma imagem aplicada";
    $("overlay-controls").hidden = true;
    $("overlay-clear-btn").hidden = true;
    schedulePreview(10);
  };
  bindSlider("sl-ov-opacity", "out-ov-opacity", (v) => `${v}%`, (v) => { state.style.overlay_opacity = v / 100; });
  bindSlider("sl-ov-sat", "out-ov-sat", (v) => `${v}%`, (v) => { state.style.overlay_saturation = v / 100; });

  // Style
  $("sel-palette").onchange = (e) => { state.style.palette = e.target.value; schedulePreview(15); };
  $("sel-tonemap").onchange = (e) => { state.style.tonemap = e.target.value; schedulePreview(15); };
  $("chk-water").onchange = (e) => { state.style.water_enabled = e.target.checked; schedulePreview(15); };
  bindSlider("sl-snow", "out-snow", (v) => `${v}%`, (v) => { state.style.snow = v / 100; });
  bindSlider("sl-aerial", "out-aerial", (v) => `${v}%`, (v) => { state.style.aerial_depth = v / 100; });

  // Light & Shadows
  bindSlider("sl-el", "out-el", (v) => `${v}°`, (v) => { state.light.elevation = v; });
  bindSlider("sl-sun-angle", "out-sun-angle", (v) => `${v.toFixed(1)}°`, (v) => { state.light.sun_angle = v; });
  $("chk-sun-auto").onchange = (e) => { state.light.sun_color_auto = e.target.checked; schedulePreview(15); };
  $("chk-cast-shadows").onchange = (e) => {
    state.light.cast_shadows = e.target.checked;
    $("shadow-sliders").hidden = !e.target.checked;
    schedulePreview(15);
  };
  bindSlider("sl-sh-str", "out-sh-str", (v) => `${v}%`, (v) => { state.light.shadow_strength = v / 100; });
  bindSlider("sl-sh-blur", "out-sh-blur", (v) => `${v.toFixed(1)} px`, (v) => { state.light.shadow_blur = v; });
  bindSlider("sl-sh-lift", "out-sh-lift", (v) => `${v}%`, (v) => { state.light.shadow_lift = v / 100; });
  bindSlider("sl-sun-i", "out-sun-i", (v) => v.toFixed(1), (v) => { state.light.sun_intensity = v; });
  bindSlider("sl-sky-i", "out-sky-i", (v) => v.toFixed(2), (v) => { state.light.sky_intensity = v; });
  bindSlider("sl-bnc-i", "out-bnc-i", (v) => v.toFixed(2), (v) => { state.light.bounce_intensity = v; });
  bindSlider("sl-ao", "out-ao", (v) => `${v}%`, (v) => { state.light.ambient_occlusion = v / 100; });
  bindSlider("sl-alpenglow", "out-alpenglow", (v) => `${v}%`, (v) => { state.light.alpenglow = v / 100; });
  bindSlider("sl-rough", "out-rough", (v) => `${v}%`, (v) => { state.light.roughness = v / 100; });
  bindSlider("sl-exp", "out-exp", (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`, (v) => { state.light.exposure = v; });
  $("col-sun").oninput = (e) => { state.light.sun_tint = e.target.value; state.light.sun_color_auto = false; $("chk-sun-auto").checked = false; schedulePreview(20); };
  $("col-sky").oninput = (e) => { state.light.sky_tint = e.target.value; schedulePreview(20); };

  // Clouds
  document.querySelectorAll(".cloud-target-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.clouds.target = btn.dataset.target;
      syncInputsFromState();
      schedulePreview(20);
    });
  });
  bindSlider("sl-c-cov", "out-c-cov", (v) => `${v}%`, (v) => { state.clouds.coverage = v / 100; });
  bindSlider("sl-c-op", "out-c-op", (v) => `${v}%`, (v) => { state.clouds.opacity = v / 100; });
  bindSlider("sl-c-sh", "out-c-sh", (v) => `${v}%`, (v) => { state.clouds.shadow = v / 100; });
  bindSlider("sl-c-h", "out-c-h", (v) => `${v} m`, (v) => { state.clouds.height_m = v; });
  bindSlider("sl-c-scale", "out-c-scale", (v) => `${v}`, (v) => { state.clouds.scale = v; });
  bindSlider("sl-c-wind", "out-c-wind", (v) => `${v}°`, (v) => { state.clouds.wind_deg = v; });
  bindSlider("sl-c-od", "out-c-od", (v) => `${v}×`, (v) => { state.clouds.optical_depth = v; });
  $("btn-cloud-seed").onclick = () => {
    state.clouds.seed = Math.floor(Math.random() * 99999);
    $("out-c-seed").textContent = state.clouds.seed;
    schedulePreview(15);
  };

  // Cloud Brush
  function setBrushMode(mode) {
    state.brushMode = state.brushMode === mode ? "off" : mode;
    $("brush-add").classList.toggle("is-active", state.brushMode === "add");
    $("brush-erase").classList.toggle("is-active", state.brushMode === "erase");
    $("viewport").classList.toggle("is-painting", state.brushMode !== "off");
    $("brush-hint").textContent = state.brushMode === "off"
      ? "Ative Pintar ou Apagar e arraste sobre qualquer parte da imagem."
      : `Modo ${state.brushMode === "add" ? "Pintar" : "Apagar"} ativo — arraste no mapa (clique no botão para sair).`;
  }
  $("brush-add").onclick = () => setBrushMode("add");
  $("brush-erase").onclick = () => setBrushMode("erase");
  $("brush-undo").onclick = () => {
    const n = state.paintHistory.pop();
    if (n) { state.clouds.paint.splice(-n, n); schedulePreview(15); }
  };
  $("brush-clear").onclick = () => {
    state.clouds.paint = [];
    state.paintHistory = [];
    schedulePreview(15);
  };
  $("sl-brush-r").oninput = (e) => {
    const v = Number(e.target.value);
    $("out-brush-r").textContent = `${v}%`;
    state.brushRadius = v / 100;
  };
}

async function init() {
  initViewport();
  initCompass();
  bindControls();

  const resp = await fetch("/api/catalog");
  const cat = await resp.json();
  state.catalog = cat;

  // Aspect ratios
  const selAr = $("sel-aspect");
  cat.aspect_ratios.forEach((ar) => {
    const opt = document.createElement("option");
    opt.value = ar.id;
    opt.textContent = ar.name;
    selAr.appendChild(opt);
  });

  // Palettes
  const selPal = $("sel-palette");
  cat.palettes.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.name;
    selPal.appendChild(opt);
  });

  // Presets
  const pg = $("preset-grid");
  cat.presets.forEach((p) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = `preset-card${p.id === state.preset ? " is-active" : ""}`;
    card.dataset.id = p.id;
    const sw = p.swatches.map((c) => `<span style="background:${c}"></span>`).join("");
    card.innerHTML = `<div class="preset-swatches">${sw}</div><strong>${p.name}</strong><small>${p.desc}</small>`;
    card.onclick = () => applyPreset(p.id);
    pg.appendChild(card);
  });

  // Places
  const pl = $("place-list");
  cat.places.forEach((place) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "place-btn";
    btn.innerHTML = `<strong>${place.name}</strong><span>${place.tag}</span>`;
    btn.onclick = () => {
      document.querySelectorAll(".place-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      setActiveSourceBtn("");
      state.dem = { source: "terrarium", path: null, bbox: place.bbox, label: place.name };
      $("dem-status").textContent = `Terrarium: ${place.name} (${place.tag})`;
      state.fittedOnce = false;
      schedulePreview(10);
    };
    pl.appendChild(btn);
  });

  // Cloud Types
  const cg = $("cloud-type-grid");
  cat.cloud_types.forEach((ct) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `btn btn-chip cloud-type-btn${ct.id === state.clouds.type ? " is-active" : ""}`;
    btn.dataset.id = ct.id;
    btn.textContent = ct.name;
    btn.onclick = () => {
      state.clouds.type = ct.id;
      syncInputsFromState();
      schedulePreview(20);
    };
    cg.appendChild(btn);
  });

  syncInputsFromState();
  schedulePreview(10);
}

init().catch((err) => showToast(err.message, true));
