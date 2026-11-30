import { MAX_N, MIN_N, PARAM_IDS, defaultParams } from "./ensemble.js";
import { COLORMAP_NAMES, paintMetric, paintBar, paintBasinBar } from "./colormaps.js";
import { PlaneView, axisTickValues } from "./plane-view.js";
import { OrbitPreview } from "./preview.js";
import { EnsemblePool } from "./pool.js";
import { tryCreateGpuEnsemble } from "./gpu-ensemble.js";

const PARAMS = [
  { id: "x1", digits: 2, angle: false },
  { id: "y1", digits: 2, angle: false },
  { id: "x2", digits: 2, angle: false },
  { id: "y2", digits: 2, angle: false },
  { id: "x3", digits: 2, angle: false },
  { id: "y3", digits: 2, angle: false },
  { id: "v1", digits: 2, angle: false },
  { id: "v2", digits: 2, angle: false },
  { id: "v3", digits: 2, angle: false },
  { id: "a1", digits: 1, angle: true },
  { id: "a2", digits: 1, angle: true },
  { id: "a3", digits: 1, angle: true },
  { id: "G", digits: 2, angle: false },
  { id: "softening", digits: 3, angle: false },
];

const SYMBOL = {
  x1: "x₁",
  y1: "y₁",
  x2: "x₂",
  y2: "y₂",
  x3: "x₃",
  y3: "y₃",
  v1: "|v₁|",
  v2: "|v₂|",
  v3: "|v₃|",
  a1: "θ₁",
  a2: "θ₂",
  a3: "θ₃",
  G: "G",
  softening: "ε",
};

const METRICS = [
  { id: "cm", label: "Center of mass |R|", scale: "linear" },
  { id: "rms", label: "RMS distance from origin", scale: "log" },
  { id: "max", label: "Farthest body from origin", scale: "log" },
  { id: "spread", label: "Spread about CM", scale: "log" },
  { id: "basin", label: "Escape basin (from origin)", scale: "log" },
  { id: "basinCm", label: "Escape basin (from CM)", scale: "log" },
  { id: "theta1", label: "Body 1 polar θ (left)", scale: "linear", angular: true },
  { id: "theta2", label: "Body 2 polar θ (middle)", scale: "linear", angular: true },
  { id: "theta3", label: "Body 3 polar θ (right)", scale: "linear", angular: true },
  { id: "theta1cm", label: "Body 1 polar θ about CM (left)", scale: "linear", angular: true, about: "cm" },
  { id: "theta2cm", label: "Body 2 polar θ about CM (middle)", scale: "linear", angular: true, about: "cm" },
  { id: "theta3cm", label: "Body 3 polar θ about CM (right)", scale: "linear", angular: true, about: "cm" },
];

const $ = (id) => document.getElementById(id);

const els = {
  plane: $("plane"),
  fractal: $("fractal"),
  overlay: $("overlay"),
  preview: $("preview"),
  colorbar: $("colorbar"),
  play: $("play"),
  reset: $("reset"),
  export: $("export"),
  resolution: $("resolution"),
  resolutionCount: $("resolution-count"),
  dt: $("dt"),
  dtVal: $("dt-val"),
  adaptive: $("adaptive"),
  steps: $("steps"),
  stepsVal: $("steps-val"),
  metric: $("metric"),
  colormap: $("colormap"),
  follow: $("follow"),
  time: $("time"),
  systems: $("systems"),
  hover: $("hover"),
  selected: $("selected"),
  energy: $("energy"),
  barMin: $("bar-min"),
  barMax: $("bar-max"),
  barLabel: $("bar-label"),
};

const state = {
  running: true,
  metric: "cm",
  colormap: "copper",
  selected: null,
  hover: null,
  lastTs: 0,
};

const preview = new OrbitPreview(els.preview);
const pool = tryCreateGpuEnsemble(els.fractal) || new EnsemblePool();
let plane = null;
let frameImage = null;
let frameCtx = null;
let selectGen = 0;
let advancing = false;

function resolutionDraft() {
  const raw = els.resolution.value.trim();
  if (!/^\d+$/.test(raw)) return null;
  const n = Number(raw);
  if (!Number.isSafeInteger(n)) return null;
  return n;
}

function parseBound(text) {
  const raw = text.trim();
  if (!/^[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?$/i.test(raw)) return null;
  const value = Number(raw);
  return Number.isFinite(value) ? value : null;
}

function formatLimit(value) {
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 1e-4 || abs >= 1e6)) {
    return value.toExponential(6).replace(/\.?0+e/, "e").replace("e+", "e");
  }
  return String(+value.toPrecision(12));
}

function formatSliderValue(value, step, digits) {
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 0.001 || abs >= 1000)) return value.toExponential(2);
  const fromStep = step > 0 && step < 1 ? Math.ceil(-Math.log10(step) - 1e-12) : digits;
  const places = Math.min(8, Math.max(digits, fromStep));
  return value.toFixed(places);
}

function chooseStep(span, preferred) {
  if (preferred > 0 && span / preferred >= 2) return preferred;
  const raw = span / 100;
  if (!(raw > 0) || !Number.isFinite(raw)) return preferred;
  const exp = Math.floor(Math.log10(raw));
  const base = 10 ** exp;
  const n = raw / base;
  const nice = n < 1.5 ? 1 : n < 3.5 ? 2 : n < 7.5 ? 5 : 10;
  const step = nice * base;
  return step > 0 && Number.isFinite(step) ? step : preferred;
}

function bindBounds(slider, minInput, maxInput, after) {
  const preferredStep = +slider.step;
  const commit = () => {
    const min = parseBound(minInput.value);
    const max = parseBound(maxInput.value);
    const prevMin = +slider.min;
    const prevMax = +slider.max;
    if (min == null || max == null || !(min < max)) {
      minInput.value = formatLimit(prevMin);
      maxInput.value = formatLimit(prevMax);
      return;
    }
    const prevValue = +slider.value;
    if (min > prevMax) {
      slider.max = String(max);
      slider.min = String(min);
    } else {
      slider.min = String(min);
      slider.max = String(max);
    }
    slider.step = String(chooseStep(max - min, preferredStep));
    minInput.value = formatLimit(min);
    maxInput.value = formatLimit(max);
    const next = Math.min(max, Math.max(min, prevValue));
    if (+slider.value !== next) slider.value = String(next);
    const valueChanged = +slider.value !== prevValue;
    const rangeChanged = min !== prevMin || max !== prevMax;
    if (valueChanged) {
      slider.dispatchEvent(new Event("input", { bubbles: true }));
      slider.dispatchEvent(new Event("change", { bubbles: true }));
    }
    if (after) after({ rangeChanged, valueChanged });
  };
  // Apply once focus leaves the pair, so a new minimum can be typed
  // before the maximum (or the reverse) without the first edit snapping back.
  let leaveTimer = 0;
  const commitIfLeft = () => {
    clearTimeout(leaveTimer);
    leaveTimer = setTimeout(() => {
      const active = document.activeElement;
      if (active === minInput || active === maxInput) return;
      commit();
    }, 0);
  };
  for (const input of [minInput, maxInput]) {
    input.addEventListener("focusout", commitIfLeft);
    input.addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      e.preventDefault();
      clearTimeout(leaveTimer);
      commit();
    });
  }
}

function activeMaxN() {
  return pool.maxN || MAX_N;
}

function syncResolutionCount() {
  const n = resolutionDraft();
  if (n == null) {
    els.resolutionCount.textContent = "—";
    return;
  }
  const systems = n * n;
  els.resolutionCount.textContent = `${n.toLocaleString()}² = ${systems.toLocaleString()} systems`;
}

function syncResolutionHint() {
  const cap = activeMaxN();
  const worker = `Without float render targets the cap stays ${MAX_N.toLocaleString()}.`;
  els.resolution.title = pool.paintsOnGpu
    ? `Side length from ${MIN_N} to ${cap.toLocaleString()} on the GPU. A size the GPU cannot allocate steps down. About 1.7 GB of texture state at 4,096 and about 7 GB at 8,192. ${worker}`
    : `Side length from ${MIN_N} to ${cap.toLocaleString()}. ${worker}`;
}

function paramSpec(id) {
  return PARAMS.find((spec) => spec.id === id);
}

function toSim(spec, value) {
  return spec.angle ? (value * Math.PI) / 180 : value;
}

function formatFixed(spec, slider) {
  const value = +slider.value;
  if (spec.angle) return `${value.toFixed(1)}°`;
  return formatSliderValue(value, +slider.step, spec.digits);
}

function roleOf(id) {
  return $(`${id}-axis`).value;
}

function setRole(id, role) {
  const sel = $(`${id}-axis`);
  sel.value = role;
  sel.dataset.role = role;
}

function assignAxis(id, role) {
  const prev = roleOf(id);
  if (role !== "x" && role !== "y") return;
  for (const spec of PARAMS) {
    if (spec.id === id) continue;
    if (roleOf(spec.id) === role) {
      const next = prev === "x" || prev === "y" ? prev : "fixed";
      setRole(spec.id, next);
    }
  }
  setRole(id, role);
}

function syncParamChrome() {
  for (const spec of PARAMS) {
    const role = roleOf(spec.id);
    const slider = $(spec.id);
    const label = $(`${spec.id}-val`);
    slider.disabled = role !== "fixed";
    if (role === "x") label.textContent = "horizontal";
    else if (role === "y") label.textContent = "vertical";
    else label.textContent = formatFixed(spec, slider);
  }
  const xId = PARAMS.find((spec) => roleOf(spec.id) === "x").id;
  const yId = PARAMS.find((spec) => roleOf(spec.id) === "y").id;
  $("x-label").textContent = SYMBOL[xId];
  $("y-label").textContent = SYMBOL[yId];
  syncAxisTicks();
}

const PI_TICKS = [
  [0, "0"],
  [90, "π/2"],
  [180, "π"],
  [270, "3π/2"],
  [360, "2π"],
];

function formatAxisTick(spec, value) {
  if (!spec.angle) {
    if (Math.abs(value) < 5e-4) return "0.000";
    return formatNum(value);
  }
  for (const [deg, label] of PI_TICKS) {
    if (Math.abs(value - deg) < 0.05) return label;
  }
  return `${Math.round(value)}°`;
}

function writeTicks(container, labels) {
  const nodes = container.children;
  for (let k = 0; k < nodes.length && k < labels.length; k++) nodes[k].textContent = labels[k];
}

function syncAxisTicks() {
  const xSpec = PARAMS.find((spec) => roleOf(spec.id) === "x");
  const ySpec = PARAMS.find((spec) => roleOf(spec.id) === "y");
  if (!xSpec || !ySpec) return;
  const view = plane ? plane.view : { scale: 1, panX: 0, panY: 0 };
  const rect = els.plane.getBoundingClientRect();
  const ticks = axisTickValues(
    view,
    rect.width,
    rect.height,
    +$(`${xSpec.id}-min`).value,
    +$(`${xSpec.id}-max`).value,
    +$(`${ySpec.id}-min`).value,
    +$(`${ySpec.id}-max`).value,
  );
  writeTicks($("x-ticks"), ticks.x.map((value) => formatAxisTick(xSpec, value)));
  writeTicks($("y-ticks"), ticks.y.map((value) => formatAxisTick(ySpec, value)));
}

function readParams() {
  const draft = resolutionDraft();
  const fallback = pool.params ? pool.params.n : defaultParams().n;
  const n = draft != null && draft > 0 ? draft : fallback;
  const fixed = {};
  const range = {};
  let axisX = "a2";
  let axisY = "a3";
  for (const spec of PARAMS) {
    const role = roleOf(spec.id);
    fixed[spec.id] = toSim(spec, +$(spec.id).value);
    range[spec.id] = {
      min: toSim(spec, +$(`${spec.id}-min`).value),
      max: toSim(spec, +$(`${spec.id}-max`).value),
    };
    if (role === "x") axisX = spec.id;
    if (role === "y") axisY = spec.id;
  }
  return {
    ...defaultParams(),
    n,
    speed: fixed.v2,
    G: fixed.G,
    softening: fixed.softening,
    axisX,
    axisY,
    fixed,
    range,
  };
}

function formatAxisValue(id, value) {
  if (paramSpec(id).angle) return formatAngle(value);
  return formatNum(value);
}

function previewParams(i, j) {
  return {
    ...pool.params,
    G: pool.valueAt("G", i, j),
    softening: pool.valueAt("softening", i, j),
  };
}

function fillSelects() {
  for (const m of METRICS) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.label;
    if (m.id === state.metric) opt.selected = true;
    els.metric.appendChild(opt);
  }
  for (const name of COLORMAP_NAMES) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    if (name === state.colormap) opt.selected = true;
    els.colormap.appendChild(opt);
  }
}

function bind() {
  plane = new PlaneView(els.plane, els.fractal, els.overlay, {
    side: () => (pool.params ? pool.params.n : els.fractal.width || 1),
    onHover(cell) {
      state.hover = cell;
      drawOverlay();
      updateReadout();
    },
    onSelect(cell) {
      if (cell) selectCell(cell.i, cell.j);
    },
    onChange() {
      drawOverlay();
      syncAxisTicks();
    },
  });
  els.play.addEventListener("click", toggle);
  els.reset.addEventListener("click", resetAll);
  els.export.addEventListener("click", exportPng);
  window.addEventListener("keydown", (e) => {
    if (e.target.matches("input, select, textarea")) return;
    if (e.code === "Space") {
      e.preventDefault();
      toggle();
    } else if (e.key === "r" || e.key === "R") {
      resetAll();
    }
  });

  const slider = (el, label, fmt) => {
    const sync = () => {
      label.textContent = fmt(+el.value, el);
    };
    el.addEventListener("input", sync);
    sync();
  };
  slider(els.dt, els.dtVal, (v) => v.toFixed(3));
  slider(els.steps, els.stepsVal, (v) => String(v));

  const reinit = () => {
    const draft = resolutionDraft();
    if (draft != null && draft > 0) {
      els.resolution.value = String(Math.max(MIN_N, Math.min(activeMaxN(), draft)));
    }
    syncResolutionCount();
    resetAll();
  };
  const commitResolution = () => {
    const draft = resolutionDraft();
    if (draft == null || draft <= 0) {
      els.resolution.value = String(pool.params ? pool.params.n : defaultParams().n);
      syncResolutionCount();
      return;
    }
    const next = Math.max(MIN_N, Math.min(activeMaxN(), draft));
    const changed = !pool.params || next !== pool.params.n;
    els.resolution.value = String(next);
    syncResolutionCount();
    if (changed) {
      plane.reset();
      reinit();
    }
  };
  els.resolution.addEventListener("input", syncResolutionCount);
  els.resolution.addEventListener("change", commitResolution);
  els.resolution.addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    commitResolution();
  });
  for (const spec of PARAMS) {
    const sliderEl = $(spec.id);
    const axis = $(`${spec.id}-axis`);
    axis.dataset.role = axis.value;
    sliderEl.addEventListener("input", () => {
      if (roleOf(spec.id) === "fixed") {
        $(`${spec.id}-val`).textContent = formatFixed(spec, sliderEl);
      }
    });
    sliderEl.addEventListener("change", reinit);
    axis.addEventListener("change", () => {
      const requested = axis.value;
      const prev = axis.dataset.role;
      axis.value = prev;
      if (requested === prev) return;
      if (requested === "fixed" && (prev === "x" || prev === "y")) return;
      assignAxis(spec.id, requested);
      syncParamChrome();
      reinit();
    });
    bindBounds(sliderEl, $(`${spec.id}-min`), $(`${spec.id}-max`), ({ rangeChanged, valueChanged }) => {
      syncParamChrome();
      const role = roleOf(spec.id);
      if (rangeChanged && !valueChanged && (role === "x" || role === "y")) reinit();
    });
  }
  syncParamChrome();

  els.metric.addEventListener("change", () => {
    state.metric = els.metric.value;
    drawColorbar();
    if (!pool.ready) return;
    pool.recolor(state.metric).then(() => updateReadout()).catch((error) => {
      console.error(error);
    });
  });
  els.colormap.addEventListener("change", () => {
    state.colormap = els.colormap.value;
    drawColorbar();
    if (pool.paintsOnGpu) {
      pool.setColormap(state.colormap);
      if (pool.ready) {
        pool.recolor(state.metric).then(() => updateReadout()).catch((error) => {
          console.error(error);
        });
      }
      return;
    }
    renderFractal();
  });
  els.follow.addEventListener("change", () => {
    preview.followCm = els.follow.checked;
  });

  window.addEventListener("resize", () => {
    sizeCanvases();
    renderFractal();
    drawOverlay();
    syncAxisTicks();
  });
}

function toggle() {
  state.running = !state.running;
  els.play.textContent = state.running ? "Pause" : "Run";
  els.play.setAttribute("aria-pressed", String(state.running));
}

function resetAll() {
  preview.ready = false;
  const selected = state.selected ? { i: state.selected.i, j: state.selected.j } : null;
  pool.restart(readParams(), state.metric).then(() => {
    els.resolution.value = String(pool.params.n);
    syncResolutionCount();
    if (selected && selected.i < pool.params.n && selected.j < pool.params.n) {
      selectCell(selected.i, selected.j);
    } else {
      state.selected = null;
    }
    drawOverlay();
    updateReadout();
  }).catch((error) => {
    console.error(error);
    els.hover.textContent = "Simulation failed to start";
  });
}

function selectCell(i, j) {
  state.selected = { i, j };
  const gen = ++selectGen;
  drawOverlay();
  pool.sample(i, j).then((snap) => {
    if (gen !== selectGen || !snap) return;
    preview.attachState(snap, previewParams(i, j));
    drawOverlay();
    updateReadout();
  }).catch((error) => {
    console.error(error);
  });
}

function sizeCanvases() {
  const n = pool.params ? pool.params.n : defaultParams().n;
  if (!pool.paintsOnGpu && (els.fractal.width !== n || els.fractal.height !== n)) {
    els.fractal.width = n;
    els.fractal.height = n;
  }
  const rect = els.overlay.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.floor(rect.width * dpr));
  const h = Math.max(1, Math.floor(rect.height * dpr));
  if (els.overlay.width !== w || els.overlay.height !== h) {
    els.overlay.width = w;
    els.overlay.height = h;
  }
  if (plane) plane.apply();
}

function metricInfo() {
  return METRICS.find((m) => m.id === state.metric) || METRICS[0];
}

function paintResult(result) {
  if (!pool.params || !result) return;
  const info = METRICS.find((m) => m.id === result.kind) || metricInfo();
  const range = info.angular
    ? { min: -Math.PI, max: Math.PI }
    : { min: result.min, max: result.max };
  state.range = range;
  if (pool.paintsOnGpu) {
    if (result.kind !== state.metric) return;
    els.barMin.textContent = formatBound(range.min);
    els.barMax.textContent = formatBound(range.max);
    els.barLabel.textContent = info.label;
    return;
  }
  sizeCanvases();
  const n = pool.params.n;
  if (!frameCtx) frameCtx = els.fractal.getContext("2d");
  if (!frameImage || frameImage.width !== n || frameImage.height !== n) {
    frameImage = frameCtx.createImageData(n, n);
  }
  paintMetric(frameImage, pool.metric, range, {
    kind: result.kind,
    colormap: state.colormap,
    scale: info.scale,
    basin: pool.basin,
  });
  frameCtx.putImageData(frameImage, 0, 0);
  if (result.kind !== state.metric) return;
  els.barMin.textContent = formatBound(range.min);
  els.barMax.textContent = formatBound(range.max);
  els.barLabel.textContent = info.label;
}

function renderFractal() {
  if (pool.paintsOnGpu) {
    if (pool.ready) pool.recolor(state.metric);
    return;
  }
  if (!state.range) return;
  paintResult({
    kind: state.metric,
    min: state.range.min,
    max: state.range.max,
  });
}

function drawColorbar() {
  const ctx = els.colorbar.getContext("2d");
  const w = els.colorbar.width;
  const h = els.colorbar.height;
  if (state.metric === "basin" || state.metric === "basinCm") {
    paintBasinBar(ctx, w, h, state.colormap);
    return;
  }
  paintBar(ctx, w, h, state.colormap);
}

function drawOverlay() {
  sizeCanvases();
  const ctx = els.overlay.getContext("2d");
  const w = els.overlay.width;
  const h = els.overlay.height;
  ctx.clearRect(0, 0, w, h);
  const n = pool.params ? pool.params.n : defaultParams().n;
  const mark = (cell, color, line) => {
    if (!cell || !plane) return;
    const rect = plane.markRect(n, cell.i, cell.j, w, h);
    ctx.strokeStyle = color;
    ctx.lineWidth = line;
    ctx.strokeRect(rect.x + 0.5, rect.y + 0.5, Math.max(1, rect.w - 1), Math.max(1, rect.h - 1));
  };
  mark(state.hover, "rgba(255,255,255,0.55)", 1);
  mark(state.selected, "rgba(232,168,124,0.95)", 1.5);
}

function formatNum(v) {
  if (!Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a !== 0 && (a < 0.001 || a >= 1000)) return v.toExponential(2);
  return v.toFixed(3);
}

function formatBound(v) {
  if (!Number.isFinite(v)) return "—";
  if (!metricInfo().angular) return formatNum(v);
  const deg = (v * 180) / Math.PI;
  const shown = Math.abs(deg) < 0.05 ? 0 : deg;
  return `${shown.toFixed(0)}°`;
}

function formatMetricValue(v) {
  if (!Number.isFinite(v)) return "—";
  if (!metricInfo().angular) return formatNum(v);
  return `${((v * 180) / Math.PI).toFixed(1)}°`;
}

function formatAngle(rad) {
  const deg = ((rad * 180) / Math.PI + 360) % 360;
  return `${deg.toFixed(1)}°`;
}

function describeCell(cell) {
  if (!cell || !pool.params) return "—";
  const xId = pool.params.axisX;
  const yId = pool.params.axisY;
  const x = pool.valueAt(xId, cell.i, cell.j);
  const y = pool.valueAt(yId, cell.i, cell.j);
  const value = pool.paintsOnGpu
    ? state.metric === "cm"
      ? pool.analyticCmDistance(cell.i, cell.j)
      : pool.cachedMetric(cell.i, cell.j)
    : pool.metric[cell.j * pool.params.n + cell.i];
  const analytic = pool.analyticCmDistance(cell.i, cell.j);
  const valueText = metricInfo().angular
    ? `${metricInfo().about === "cm" ? "polar θ about CM" : "polar θ"} ${formatMetricValue(value)}`
    : formatMetricValue(value);
  const axes = `${SYMBOL[xId]} ${formatAxisValue(xId, x)}  ·  ${SYMBOL[yId]} ${formatAxisValue(yId, y)}`;
  return {
    text: `${axes}  ·  ${valueText}`,
    axes,
    x,
    y,
    value,
    analytic,
  };
}

function updateReadout() {
  els.time.textContent = pool.time.toFixed(2);
  els.systems.textContent = pool.count.toLocaleString();

  const hover = describeCell(state.hover);
  els.hover.textContent = typeof hover === "string" ? hover : hover.text;

  if (!state.selected) {
    els.selected.textContent = "None — click the plane";
    els.energy.textContent = "—";
    return;
  }
  const sel = describeCell(state.selected);
  const snap = preview.snapshot();
  if (typeof sel === "string") {
    els.selected.textContent = sel;
    return;
  }
  els.selected.textContent = sel.axes + (snap ? `  ·  |R_cm| ${formatNum(snap.cmR)}` : "");
  if (snap) {
    els.energy.textContent =
      `E ${formatNum(snap.energy.total)}  ·  T ${formatNum(snap.energy.ke)}  ·  V ${formatNum(snap.energy.pe)}`;
  }
}

function exportPng() {
  if (!pool.params) return;
  if (pool.paintsOnGpu) {
    pool.copyColor().then((pixels) => composeExport(pixels)).catch((error) => {
      console.error(error);
    });
    return;
  }
  composeExport(null);
}

function exportCanvas(n) {
  const pad = 72;
  const out = document.createElement("canvas");
  const want = n + pad * 2;
  try {
    out.width = want;
    out.height = want;
  } catch (error) {
    out.width = 0;
    out.height = 0;
  }
  if (out.width === want && out.height === want) return { canvas: out, pad };
  try {
    out.width = n;
    out.height = n;
  } catch (error) {
    return null;
  }
  if (out.width !== n || out.height !== n) return null;
  return { canvas: out, pad: 0 };
}

function saveCanvas(out) {
  const name = `gravity-fractal-t${pool.time.toFixed(2)}.png`;
  const click = (href) => {
    const a = document.createElement("a");
    a.href = href;
    a.download = name;
    a.click();
  };
  if (typeof out.toBlob === "function") {
    out.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      click(url);
      setTimeout(() => URL.revokeObjectURL(url), 4000);
    }, "image/png");
    return;
  }
  click(out.toDataURL("image/png"));
}

function composeExport(pixels) {
  const n = pool.params.n;
  const made = exportCanvas(n);
  if (!made) return;
  const { canvas: out, pad } = made;
  const ctx = out.getContext("2d");
  if (!ctx) return;
  ctx.fillStyle = "#0c0d10";
  ctx.fillRect(0, 0, out.width, out.height);
  if (pixels) {
    const img = ctx.createImageData(n, n);
    img.data.set(pixels);
    ctx.putImageData(img, pad, pad);
  } else {
    ctx.drawImage(els.fractal, pad, pad);
  }
  if (pad > 0) {
    ctx.strokeStyle = "rgba(212,208,200,0.25)";
    ctx.strokeRect(pad - 0.5, pad - 0.5, n + 1, n + 1);
    ctx.fillStyle = "#d4d0c8";
    ctx.font = "14px 'IBM Plex Sans', sans-serif";
    const xId = pool.params.axisX;
    const yId = pool.params.axisY;
    ctx.fillText(`${SYMBOL[xId]} →`, pad, pad + n + 28);
    ctx.save();
    ctx.translate(28, pad + n);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`${SYMBOL[yId]} →`, 0, 0);
    ctx.restore();
    ctx.font = "12px 'IBM Plex Mono', monospace";
    ctx.fillStyle = "#7a756c";
    ctx.fillText(
      `t = ${pool.time.toFixed(2)}   ${SYMBOL[xId]} × ${SYMBOL[yId]}   ${metricInfo().label}`,
      pad,
      36,
    );
  }
  saveCanvas(out);
}

function frame(ts) {
  const dtSim = +els.dt.value;
  const steps = +els.steps.value | 0;
  const canStep = state.running && !advancing && pool.ready;
  if (pool.paintsOnGpu && !advancing) pool.pollHover(state.hover);
  if (canStep) {
    advancing = true;
    const adaptive = els.adaptive.checked;
    pool
      .step(dtSim, steps, state.metric, adaptive)
      .then(() => {
        if (!pool.paintsOnGpu) {
          if (preview.ready) preview.step(dtSim, steps, adaptive);
          updateReadout();
          return;
        }
        const selected = state.selected;
        const gen = selectGen;
        if (!selected || !preview.ready) {
          updateReadout();
          return;
        }
        return pool.sample(selected.i, selected.j).then((snap) => {
          if (gen === selectGen && preview.ready && snap) {
            preview.syncState(snap, previewParams(selected.i, selected.j));
          }
          updateReadout();
        });
      })
      .catch((error) => {
        console.error(error);
      })
      .finally(() => {
        advancing = false;
      });
  }
  preview.draw();
  drawOverlay();
  updateReadout();
  state.lastTs = ts;
  requestAnimationFrame(frame);
}

function applyQuery() {
  const q = new URLSearchParams(location.search);
  const known = (id) => PARAM_IDS.includes(id);
  const x = q.get("x");
  const y = q.get("y");
  const xOk = known(x);
  const yOk = known(y);
  if (q.has("x") || q.has("y")) {
    if (xOk && yOk && x !== y) {
      for (const spec of PARAMS) {
        const role = spec.id === x ? "x" : spec.id === y ? "y" : "fixed";
        setRole(spec.id, role);
      }
    } else {
      if (xOk && x !== y) assignAxis(x, "x");
      if (yOk && x !== y) assignAxis(y, "y");
    }
    syncParamChrome();
  }
  if (q.has("metric") && METRICS.some((m) => m.id === q.get("metric"))) {
    state.metric = q.get("metric");
    els.metric.value = state.metric;
  }
  if (q.has("map") && COLORMAP_NAMES.includes(q.get("map"))) {
    state.colormap = q.get("map");
    els.colormap.value = state.colormap;
  }
  const seek = +q.get("seek");
  if (q.get("paused") === "1") {
    state.running = false;
    els.play.textContent = "Run";
    els.play.setAttribute("aria-pressed", "false");
  }
  if (q.get("adaptive") === "1") els.adaptive.checked = true;
  return seek > 0 ? Math.min(20000, seek | 0) : 0;
}

async function boot() {
  pool.onPaint = paintResult;
  fillSelects();
  bind();
  syncResolutionHint();
  syncResolutionCount();
  const seek = applyQuery();
  if (pool.setColormap) pool.setColormap(state.colormap);
  await pool.restart(readParams(), state.metric);
  els.resolution.value = String(pool.params.n);
  syncResolutionCount();
  if (seek > 0) {
    await pool.step(+els.dt.value || 0.008, seek, state.metric, els.adaptive.checked);
  }
  sizeCanvases();
  drawColorbar();
  updateReadout();
  if (state.running) els.play.textContent = "Pause";
  requestAnimationFrame(frame);
}

boot().catch((error) => {
  console.error(error);
  els.hover.textContent = "Simulation failed to start";
});
