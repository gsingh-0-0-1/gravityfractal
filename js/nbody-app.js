import { COLORMAP_NAMES, paintBar, paintMetric } from "./colormaps.js";
import { BODY_CAP, MIN_SIDE, PARAM_IDS, bodyCount, defaultParams, seed32 } from "./nbody.js";
import { NBodyPool } from "./nbody-pool.js";
import { PlaneView, axisTickValues } from "./plane-view.js";
import { NBodyPreview } from "./nbody-preview.js";
import { tryCreateNBodyGpu } from "./nbody-gpu.js";

const PARAMS = [
  { id: "N", digits: 0, step: 1 },
  { id: "mass_mu", digits: 2, step: 0.01 },
  { id: "mass_sigma", digits: 2, step: 0.01, sigma: true },
  { id: "r", digits: 2, step: 0.01 },
  { id: "vel_mag_mu", digits: 2, step: 0.01 },
  { id: "vel_mag_sigma", digits: 2, step: 0.01, sigma: true },
  { id: "spin", digits: 2, step: 0.01 },
];

const SYMBOL = {
  N: "N",
  mass_mu: "μₘ",
  mass_sigma: "σₘ",
  r: "r",
  vel_mag_mu: "μᵥ",
  vel_mag_sigma: "σᵥ",
  spin: "ω",
};

const METRICS = [
  { id: "spread", label: "Spread from center of mass", scale: "log" },
  { id: "entropy", label: "Entropy of the mass distribution", scale: "linear" },
];

const $ = (id) => document.getElementById(id);

const els = {
  play: $("play"),
  reset: $("reset"),
  export: $("export"),
  plane: $("plane"),
  fractal: $("fractal"),
  overlay: $("overlay"),
  colorbar: $("colorbar"),
  barMin: $("bar-min"),
  barMax: $("bar-max"),
  barLabel: $("bar-label"),
  preview: $("preview"),
  follow: $("follow"),
  time: $("time"),
  systems: $("systems"),
  hover: $("hover"),
  selected: $("selected"),
  energy: $("energy"),
  resolution: $("resolution"),
  resolutionCount: $("resolution-count"),
  seed: $("seed"),
  seedVal: $("seed-val"),
  dt: $("dt"),
  dtVal: $("dt-val"),
  adaptive: $("adaptive"),
  steps: $("steps"),
  stepsVal: $("steps-val"),
  softening: $("softening"),
  softeningVal: $("softening-val"),
  metric: $("metric"),
  colormap: $("colormap"),
  xLabel: $("x-label"),
  yLabel: $("y-label"),
  xTicks: $("x-ticks"),
};

const state = {
  running: true,
  metric: "spread",
  colormap: "copper",
  hover: null,
  selected: null,
  range: null,
  lastTs: 0,
};

let pool = null;
let preview = null;
let plane = null;
let frameCtx = null;
let frameImage = null;
let advancing = false;
let selectGen = 0;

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

function bindBounds(slider, minInput, maxInput, after, limit) {
  const preferredStep = +slider.step;
  const commit = () => {
    let min = parseBound(minInput.value);
    let max = parseBound(maxInput.value);
    const prevMin = +slider.min;
    const prevMax = +slider.max;
    if (min == null || max == null) {
      minInput.value = formatLimit(prevMin);
      maxInput.value = formatLimit(prevMax);
      return;
    }
    if (limit) {
      const bounded = limit(min, max);
      min = bounded.min;
      max = bounded.max;
    }
    if (!(min < max)) {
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
  return pool.maxN || 64;
}

function syncResolutionCount() {
  const n = resolutionDraft();
  if (n == null) {
    els.resolutionCount.textContent = "—";
    return;
  }
  els.resolutionCount.textContent = `${n.toLocaleString()}² = ${(n * n).toLocaleString()} systems`;
}

function paramSpec(id) {
  return PARAMS.find((spec) => spec.id === id);
}

function formatFixed(spec, slider) {
  const value = +slider.value;
  if (spec.id === "N") return String(bodyCount(value));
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
  els.xLabel.textContent = SYMBOL[xId];
  els.yLabel.textContent = SYMBOL[yId];
  syncAxisTicks();
}

function formatTick(value) {
  if (Math.abs(value) < 5e-4) return "0.000";
  return formatNum(value);
}

function writeTicks(container, labels) {
  const nodes = container.children;
  for (let k = 0; k < nodes.length && k < labels.length; k++) nodes[k].textContent = labels[k];
}

function syncAxisTicks() {
  const xSpec = PARAMS.find((spec) => roleOf(spec.id) === "x");
  const ySpec = PARAMS.find((spec) => roleOf(spec.id) === "y");
  if (!xSpec || !ySpec || !els.plane) return;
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
  writeTicks(els.xTicks, ticks.x.map(formatTick));
  writeTicks($("y-ticks"), ticks.y.map(formatTick));
}

function readParams() {
  const fixed = {};
  const range = {};
  let axisX = null;
  let axisY = null;
  for (const spec of PARAMS) {
    const role = roleOf(spec.id);
    let value = +$(spec.id).value;
    let min = +$(`${spec.id}-min`).value;
    let max = +$(`${spec.id}-max`).value;
    if (spec.sigma) {
      if (value < 0) value = 0;
      if (min < 0) min = 0;
    }
    fixed[spec.id] = spec.id === "N" ? bodyCount(value) : value;
    range[spec.id] = { min, max };
    if (role === "x") axisX = spec.id;
    if (role === "y") axisY = spec.id;
  }
  const draft = resolutionDraft();
  const n = draft == null ? defaultParams().n : Math.max(MIN_SIDE, Math.min(activeMaxN(), draft));
  return {
    n,
    seed: seed32(els.seed.value),
    softening: +els.softening.value,
    axisX,
    axisY,
    fixed,
    range,
  };
}

function formatAxisValue(id, value) {
  if (id === "N") return String(bodyCount(value));
  return formatNum(value);
}

function fillSelects() {
  for (const metric of METRICS) {
    const opt = document.createElement("option");
    opt.value = metric.id;
    opt.textContent = metric.label;
    if (metric.id === state.metric) opt.selected = true;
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
    side: () => (pool && pool.params ? pool.params.n : els.fractal.width || 1),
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
      label.textContent = fmt(+el.value);
    };
    el.addEventListener("input", sync);
    sync();
  };
  slider(els.dt, els.dtVal, (v) => v.toFixed(3));
  slider(els.steps, els.stepsVal, (v) => String(v));
  slider(els.softening, els.softeningVal, (v) => v.toFixed(3));

  const syncSeed = () => {
    els.seedVal.textContent = String(seed32(els.seed.value));
  };
  els.seed.addEventListener("input", syncSeed);
  els.seed.addEventListener("change", () => {
    syncSeed();
    reinit();
  });
  syncSeed();

  const reinit = () => {
    const draft = resolutionDraft();
    if (draft != null && draft > 0) {
      els.resolution.value = String(Math.max(MIN_SIDE, Math.min(activeMaxN(), draft)));
    }
    syncResolutionCount();
    resetAll();
  };
  els.softening.addEventListener("change", reinit);
  const commitResolution = () => {
    const draft = resolutionDraft();
    if (draft == null || draft <= 0) {
      els.resolution.value = String(pool.params ? pool.params.n : defaultParams().n);
      syncResolutionCount();
      return;
    }
    const next = Math.max(MIN_SIDE, Math.min(activeMaxN(), draft));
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
    const limit = spec.id === "N"
      ? (min, max) => {
          let lo = Math.round(min);
          let hi = Math.round(max);
          if (lo < 2) lo = 2;
          if (hi > BODY_CAP) hi = BODY_CAP;
          return { min: lo, max: hi };
        }
      : null;
    bindBounds(sliderEl, $(`${spec.id}-min`), $(`${spec.id}-max`), ({ rangeChanged, valueChanged }) => {
      if (spec.sigma && +$(`${spec.id}-min`).value < 0) {
        sliderEl.min = "0";
        $(`${spec.id}-min`).value = "0";
      }
      syncParamChrome();
      const role = roleOf(spec.id);
      if (rangeChanged && !valueChanged && (role === "x" || role === "y")) reinit();
    }, limit);
  }
  syncParamChrome();

  els.metric.addEventListener("change", () => {
    state.metric = els.metric.value;
    drawColorbar();
    if (!pool.ready) return;
    pool.recolor(state.metric).then(() => updateReadout()).catch((error) => console.error(error));
  });
  els.colormap.addEventListener("change", () => {
    state.colormap = els.colormap.value;
    drawColorbar();
    if (pool.setColormap) pool.setColormap(state.colormap);
    renderFractal();
  });
  els.follow.addEventListener("change", () => {
    preview.followCm = els.follow.checked;
  });

  window.addEventListener("resize", () => {
    sizeCanvases();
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
    syncParamChrome();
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
    preview.attachState(snap);
    drawOverlay();
    updateReadout();
  }).catch((error) => console.error(error));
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
  return METRICS.find((metric) => metric.id === state.metric) || METRICS[0];
}

function paintResult(result) {
  if (!pool.params || !result) return;
  const info = METRICS.find((metric) => metric.id === result.kind) || metricInfo();
  const range = { min: result.min, max: result.max };
  state.range = range;
  if (pool.paintsOnGpu) {
    if (result.kind !== state.metric) return;
    els.barMin.textContent = formatNum(range.min);
    els.barMax.textContent = formatNum(range.max);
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
  });
  frameCtx.putImageData(frameImage, 0, 0);
  if (result.kind !== state.metric) return;
  els.barMin.textContent = formatNum(range.min);
  els.barMax.textContent = formatNum(range.max);
  els.barLabel.textContent = info.label;
}

function renderFractal() {
  if (pool.paintsOnGpu) {
    if (pool.ready) pool.recolor(state.metric);
    return;
  }
  if (!state.range) return;
  paintResult({ kind: state.metric, min: state.range.min, max: state.range.max });
}

function drawColorbar() {
  const ctx = els.colorbar.getContext("2d");
  paintBar(ctx, els.colorbar.width, els.colorbar.height, state.colormap);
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

function describeCell(cell) {
  if (!cell || !pool.params) return "—";
  const xId = pool.params.axisX;
  const yId = pool.params.axisY;
  const x = pool.valueAt(xId, cell.i, cell.j);
  const y = pool.valueAt(yId, cell.i, cell.j);
  const value = pool.paintsOnGpu
    ? pool.cachedMetric(cell.i, cell.j)
    : pool.metric[cell.j * pool.params.n + cell.i];
  const axes = `${SYMBOL[xId]} ${formatAxisValue(xId, x)}  ·  ${SYMBOL[yId]} ${formatAxisValue(yId, y)}`;
  return { text: `${axes}  ·  ${formatNum(value)}`, axes };
}

function updateReadout() {
  els.time.textContent = (pool.time || 0).toFixed(2);
  els.systems.textContent = (pool.count || 0).toLocaleString();
  const hover = describeCell(state.hover);
  els.hover.textContent = typeof hover === "string" ? hover : hover.text;
  if (!state.selected) {
    els.selected.textContent = "None — click the plane";
    els.energy.textContent = "—";
    return;
  }
  const sel = describeCell(state.selected);
  const snap = preview.snapshot();
  if (typeof sel === "string" || !snap) {
    els.selected.textContent = typeof sel === "string" ? sel : sel.axes;
    if (!snap) els.energy.textContent = "—";
    return;
  }
  els.selected.textContent =
    `${sel.axes}  ·  spread ${formatNum(snap.spread)}  ·  H ${formatNum(snap.entropy)}`;
  els.energy.textContent =
    `E ${formatNum(snap.energy.total)}  ·  T ${formatNum(snap.energy.ke)}  ·  V ${formatNum(snap.energy.pe)}`;
}

function exportPng() {
  if (!pool.params) return;
  if (pool.paintsOnGpu) {
    pool.copyColor().then((pixels) => composeExport(pixels)).catch((error) => console.error(error));
    return;
  }
  composeExport(null);
}

function composeExport(pixels) {
  const n = pool.params.n;
  const pad = 72;
  const out = document.createElement("canvas");
  out.width = n + pad * 2;
  out.height = n + pad * 2;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#0c0d10";
  ctx.fillRect(0, 0, out.width, out.height);
  if (pixels) {
    const img = ctx.createImageData(n, n);
    img.data.set(pixels);
    ctx.putImageData(img, pad, pad);
  } else {
    ctx.drawImage(els.fractal, pad, pad);
  }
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
  const a = document.createElement("a");
  a.href = out.toDataURL("image/png");
  a.download = `nbody-fractal-t${pool.time.toFixed(2)}.png`;
  a.click();
}

function frame() {
  const dtSim = +els.dt.value;
  const steps = +els.steps.value | 0;
  const canStep = state.running && !advancing && pool.ready;
  if (pool.paintsOnGpu && !advancing) pool.pollHover(state.hover);
  if (canStep) {
    advancing = true;
    const gen = selectGen;
    const adaptive = els.adaptive.checked;
    pool.step(dtSim, steps, state.metric, adaptive).then(() => {
      if (!pool.paintsOnGpu) {
        if (preview.ready) preview.step(dtSim, steps, adaptive);
        updateReadout();
        return;
      }
      const selected = state.selected;
      if (!selected || !preview.ready || gen !== selectGen) {
        updateReadout();
        return;
      }
      return pool.sample(selected.i, selected.j).then((snap) => {
        if (gen === selectGen && preview.ready && snap) preview.syncState(snap);
        updateReadout();
      });
    }).catch((error) => {
      console.error(error);
    }).finally(() => {
      advancing = false;
    });
  }
  preview.draw();
  drawOverlay();
  updateReadout();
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
  if (q.has("metric") && METRICS.some((metric) => metric.id === q.get("metric"))) {
    state.metric = q.get("metric");
    els.metric.value = state.metric;
  }
  if (q.has("map") && COLORMAP_NAMES.includes(q.get("map"))) {
    state.colormap = q.get("map");
    els.colormap.value = state.colormap;
  }
  if (q.has("seed")) {
    els.seed.value = String(seed32(q.get("seed")));
    els.seedVal.textContent = els.seed.value;
  }
  const seek = +q.get("seek");
  if (q.get("paused") === "1") {
    state.running = false;
    els.play.textContent = "Run";
    els.play.setAttribute("aria-pressed", "false");
  }
  if (q.get("adaptive") === "0") els.adaptive.checked = false;
  if (q.get("adaptive") === "1") els.adaptive.checked = true;
  return seek > 0 ? Math.min(20000, seek | 0) : 0;
}

async function boot() {
  const gpu = tryCreateNBodyGpu(els.fractal);
  pool = gpu || new NBodyPool();
  preview = new NBodyPreview(els.preview);
  pool.onPaint = paintResult;
  fillSelects();
  bind();
  syncResolutionCount();
  const seek = applyQuery();
  if (pool.setColormap) pool.setColormap(state.colormap);
  await pool.restart(readParams(), state.metric);
  els.resolution.value = String(pool.params.n);
  syncResolutionCount();
  if (seek > 0) await pool.step(+els.dt.value || 0.008, seek, state.metric, els.adaptive.checked);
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
