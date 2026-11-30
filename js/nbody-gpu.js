/**
 * WebGL2 ping-pong ensemble for the 3D N-body page.
 * One texel per body: position (x, y, z, mass) and velocity (vx, vy, vz).
 * The fractal canvas is touched only after a throwaway float-target probe.
 * A machine without float targets keeps the worker pool. If this constructor
 * fails after taking the canvas, the page reports that failure.
 */
import { colormapLut } from "./colormaps.js";
import {
  ADAPTIVE_MICRO_MAX,
  BODY_CAP,
  MIN_SIDE,
  PARAM_IDS,
  PARAM_INDEX,
  bodyCount,
  defaultParams,
  gpuSideCap,
  massEntropy,
  massSpread,
  energyOf,
  normalizeParams,
  paramValue,
  slotCount,
} from "./nbody.js";
import {
  accelFrag,
  colorFrag,
  driftFrag,
  fullscreenVert,
  kickFrag,
  mergeFrag,
  metricFrag,
  packMetricFrag,
  reduceFrag,
  resetFrag,
  stepFrag,
} from "./nbody-shaders.js";

const MERGE_PASSES = 4;
const SENTINEL = 1e19;
const KIND = { spread: 0, entropy: 1 };
const LOG_KIND = { spread: true, entropy: false };

const PARAM_UNIFORMS = [
  "uFixed0",
  "uFixed1",
  "uFixed2",
  "uFixed3",
  "uFixed4",
  "uFixed5",
  "uFixed6",
  "uAxisX",
  "uAxisY",
  "uMinX",
  "uMaxX",
  "uMinY",
  "uMaxY",
  "uCount",
  "uSlots",
  "uSeed",
  "uSoftening",
];

const GL_ATTR = {
  alpha: false,
  antialias: false,
  depth: false,
  stencil: false,
  preserveDrawingBuffer: false,
  powerPreference: "high-performance",
};

function compile(gl, type, source, label) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) || "compile failed";
    gl.deleteShader(shader);
    throw new Error(`${label}: ${log}`);
  }
  return shader;
}

function link(gl, fragSrc, label, names) {
  const vert = compile(gl, gl.VERTEX_SHADER, fullscreenVert, `${label} vertex`);
  const frag = compile(gl, gl.FRAGMENT_SHADER, fragSrc, `${label} fragment`);
  const program = gl.createProgram();
  gl.attachShader(program, vert);
  gl.attachShader(program, frag);
  gl.linkProgram(program);
  gl.deleteShader(vert);
  gl.deleteShader(frag);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program) || "link failed";
    gl.deleteProgram(program);
    throw new Error(`${label}: ${log}`);
  }
  const u = {};
  for (const name of names) u[name] = gl.getUniformLocation(program, name);
  return { program, u };
}

function bindSamplers(gl, prog, pairs) {
  gl.useProgram(prog.program);
  for (const [name, unit] of pairs) {
    if (prog.u[name]) gl.uniform1i(prog.u[name], unit);
  }
}

function failingEnsemble(error) {
  const reject = () => Promise.reject(error);
  return {
    paintsOnGpu: true,
    maxN: gpuSideCap(16),
    time: 0,
    count: 0,
    ready: false,
    params: null,
    onPaint: () => {},
    setColormap() {},
    restart: reject,
    step: reject,
    recolor: reject,
    sample: reject,
    copyColor: reject,
    pollHover() {},
    cachedMetric() {
      return NaN;
    },
    valueAt() {
      return NaN;
    },
  };
}

function probeFloatTargets() {
  const canvas = document.createElement("canvas");
  canvas.width = 4;
  canvas.height = 4;
  const gl = canvas.getContext("webgl2", GL_ATTR);
  if (!gl) return false;
  const lose = () => {
    const ext = gl.getExtension("WEBGL_lose_context");
    if (ext) ext.loseContext();
  };
  try {
    if (!gl.getExtension("EXT_color_buffer_float")) return false;
    if (gl.getParameter(gl.MAX_DRAW_BUFFERS) < 2) return false;
    if (gl.getParameter(gl.MAX_COLOR_ATTACHMENTS) < 2) return false;
    const tex = [];
    for (let i = 0; i < 2; i++) {
      const t = gl.createTexture();
      tex.push(t);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 4, 4, 0, gl.RGBA, gl.FLOAT, null);
    }
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex[0], 0);
    const oneOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, tex[1], 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    const twoOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, new Float32Array(4));
    const readOk = gl.getError() === gl.NO_ERROR;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fbo);
    for (const t of tex) gl.deleteTexture(t);
    return oneOk && twoOk && readOk;
  } catch (error) {
    console.warn(error);
    return false;
  } finally {
    lose();
  }
}

export function tryCreateNBodyGpu(canvas) {
  if (typeof document === "undefined") return null;
  if (!probeFloatTargets()) {
    console.warn("WebGL2 float targets unavailable; using the worker ensemble.");
    return null;
  }
  try {
    return new NBodyGpu(canvas);
  } catch (error) {
    console.error(error);
    if (error.fallback) return null;
    return failingEnsemble(error);
  }
}

export class NBodyGpu {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", GL_ATTR);
    if (!gl) {
      const error = new Error("WebGL2 context failed");
      error.fallback = true;
      throw error;
    }
    this.gl = gl;
    this.canvas = canvas;
    this.paintsOnGpu = true;
    this.maxN = gpuSideCap(16, gl.getParameter(gl.MAX_TEXTURE_SIZE) | 0);
    this.time = 0;
    this.count = 0;
    this.slots = 16;
    this.params = null;
    this.ready = false;
    this.onPaint = () => {};
    this._busy = false;
    this._tail = Promise.resolve();
    this._posFront = 0;
    this._velFront = 0;
    this._kind = "spread";
    this._range = null;
    this._colormap = "";
    this._metricGen = 0;
    this._imageGen = 0;
    this._hoverCache = null;
    this._hoverPending = null;
    this._hoverBuf = new Float32Array(4);
    this._reduceBuf = new Float32Array(4);
    this._pos = null;
    this._vel = null;
    this._acc = null;
    this._metricTex = null;
    this._reduceTex = null;
    this._stepTex = null;
    this._stepFront = 0;

    if (!gl.getExtension("EXT_color_buffer_float")) {
      throw new Error("EXT_color_buffer_float missing on the fractal canvas");
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
    gl.disable(gl.DITHER);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.STENCIL_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    this._vao = gl.createVertexArray();
    gl.bindVertexArray(this._vao);
    this._fbo = gl.createFramebuffer();
    this._packFbo = gl.createFramebuffer();

    const shared = PARAM_UNIFORMS;
    this._prog = {
      reset: link(gl, resetFrag, "reset", shared),
      drift: link(gl, driftFrag, "drift", ["uPos", "uVel", "uAcc", "uStep", "uDt", "uAdaptive", ...shared]),
      merge: link(gl, mergeFrag, "merge", ["uPos", "uVel", ...shared]),
      accel: link(gl, accelFrag, "accel", ["uPos", ...shared]),
      kick: link(gl, kickFrag, "kick", ["uVel", "uAcc", "uStep", "uDt", "uAdaptive", ...shared]),
      step: link(gl, stepFrag, "step", ["uPos", "uVel", "uStep", "uDt", "uContinue", "uForceFinish", "uBudgetLeft", ...shared]),
      metric: link(gl, metricFrag, "metric", ["uPos", "uKind", ...shared]),
      reduce: link(gl, reduceFrag, "reduce", ["uSrc", "uSrcSize", "uFromMetric"]),
      color: link(gl, colorFrag, "color", ["uMetric", "uLut", "uLog", "uLo", "uHi"]),
      packMetric: link(gl, packMetricFrag, "pack metric", ["uMetric", "uTexel"]),
    };
    bindSamplers(gl, this._prog.drift, [["uPos", 0], ["uVel", 1], ["uAcc", 2], ["uStep", 6]]);
    bindSamplers(gl, this._prog.merge, [["uPos", 0], ["uVel", 1]]);
    bindSamplers(gl, this._prog.accel, [["uPos", 0]]);
    bindSamplers(gl, this._prog.kick, [["uVel", 1], ["uAcc", 2], ["uStep", 6]]);
    bindSamplers(gl, this._prog.step, [["uPos", 0], ["uVel", 1], ["uStep", 6]]);
    bindSamplers(gl, this._prog.metric, [["uPos", 0]]);
    bindSamplers(gl, this._prog.reduce, [["uSrc", 5]]);
    bindSamplers(gl, this._prog.color, [["uMetric", 3], ["uLut", 4]]);
    bindSamplers(gl, this._prog.packMetric, [["uMetric", 3]]);

    this._lutTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this._lutTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.setColormap("copper");

    this._packTex = this._allocTex(gl.RGBA32F, gl.RGBA, 1, 1);
    if (!this._packTex) throw new Error("pack target failed to allocate");
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._packFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._packTex, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error("pack target is not color-renderable");
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this._pbo = gl.createBuffer();
    this._reducePbo = gl.createBuffer();
  }

  _allocTex(internal, format, w, h) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, gl.FLOAT, null);
    if (gl.getError() !== gl.NO_ERROR) {
      gl.deleteTexture(tex);
      return null;
    }
    return tex;
  }

  _freeGrid() {
    const gl = this.gl;
    for (const list of [this._pos, this._vel, this._reduceTex]) {
      if (!list) continue;
      for (const tex of list) if (tex) gl.deleteTexture(tex);
    }
    if (this._acc) gl.deleteTexture(this._acc);
    if (this._metricTex) gl.deleteTexture(this._metricTex);
    if (this._stepTex) {
      for (const tex of this._stepTex) if (tex) gl.deleteTexture(tex);
    }
    this._pos = null;
    this._vel = null;
    this._acc = null;
    this._metricTex = null;
    this._reduceTex = null;
    this._stepTex = null;
  }

  setColormap(name) {
    const lut = colormapLut(name);
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this._lutTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB8, 256, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, lut);
    this._colormap = name;
  }

  _enqueue(fn) {
    const run = this._tail.then(
      () => {
        this._busy = true;
        return fn();
      },
      () => {
        this._busy = true;
        return fn();
      },
    );
    this._tail = run.then(
      () => {
        this._busy = false;
      },
      () => {
        this._busy = false;
      },
    );
    return run;
  }

  restart(params, metric) {
    return this._enqueue(() => this._restart(params, metric));
  }

  step(dt, substeps, metric, adaptive = false) {
    return this._enqueue(() => this._step(dt, substeps, metric, adaptive));
  }

  recolor(metric) {
    return this._enqueue(() => this._recolor(metric));
  }

  sample(i, j) {
    return this._enqueue(() => this._sample(i, j));
  }

  copyColor() {
    return this._enqueue(() => this._copyColor());
  }

  valueAt(id, i, j) {
    return paramValue(this.params || defaultParams(), id, i, j);
  }

  cachedMetric(i, j) {
    const cached = this._hoverCache;
    if (!cached || cached.i !== i || cached.j !== j) return NaN;
    return cached.value;
  }

  pollHover(cell) {
    if (this._busy || !this.ready) return;
    this._harvestHover();
    if (this._hoverPending) return;
    if (!cell) return;
    const cached = this._hoverCache;
    if (
      cached &&
      cached.i === cell.i &&
      cached.j === cell.j &&
      cached.gen === this._metricGen &&
      cached.image === this._imageGen
    ) {
      return;
    }
    this._submitHover(cell.i, cell.j);
  }

  _invalidateHover(dropValue) {
    this._metricGen += 1;
    this._imageGen += 1;
    if (dropValue) this._hoverCache = null;
  }

  _harvestHover() {
    const pending = this._hoverPending;
    if (!pending) return;
    const gl = this.gl;
    const status = gl.clientWaitSync(pending.sync, 0, 0);
    if (status === gl.TIMEOUT_EXPIRED) return;
    gl.deleteSync(pending.sync);
    this._hoverPending = null;
    if (status === gl.WAIT_FAILED || pending.gen !== this._metricGen) return;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this._pbo);
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this._hoverBuf);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    let value = this._hoverBuf[0];
    if (!Number.isFinite(value) || Math.abs(value) > SENTINEL) value = NaN;
    this._hoverCache = {
      i: pending.i,
      j: pending.j,
      value,
      gen: pending.gen,
      image: pending.image,
    };
  }

  _submitHover(i, j) {
    const n = this.params.n;
    this._drawPackMetric(i, n - 1 - j);
    const gl = this.gl;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this._pbo);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, 16, gl.STREAM_READ);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    this._hoverPending = { i, j, sync, gen: this._metricGen, image: this._imageGen };
  }

  async _restart(params, metric) {
    this.ready = false;
    this._invalidateHover(true);
    const draft = normalizeParams(null, params);
    const slots = slotCount(draft);
    const maxTex = this.gl.getParameter(this.gl.MAX_TEXTURE_SIZE) | 0;
    this.maxN = gpuSideCap(slots, maxTex);
    const n = this._allocate(draft.n, slots);
    if (!n) throw new Error("float render targets failed to allocate");
    this.params = normalizeParams(null, { ...draft, n });
    this.slots = slots;
    this.count = n * n;
    this.time = 0;
    this._posFront = 0;
    this._velFront = 0;
    this._drawReset();
    for (let pass = 0; pass < MERGE_PASSES; pass++) this._drawMerge();
    this._drawAccel();
    await this._present(metric || "spread", 0);
    this.ready = true;
  }

  async _step(dt, substeps, metric, adaptive = false) {
    const kind = metric || this._kind || "spread";
    if (kind !== this._kind) this._invalidateHover(true);
    else this._imageGen += 1;
    const steps = substeps | 0;
    for (let s = 0; s < steps; s++) {
      if (adaptive) await this._adaptiveSubstep(dt);
      else this._fixedSubstep(dt);
    }
    await this._present(kind, this.time + dt * steps);
  }

  _fixedSubstep(dt) {
    this._drawDrift(dt, false);
    for (let pass = 0; pass < MERGE_PASSES; pass++) this._drawMerge();
    this._drawAccel();
    this._drawKick(dt, false);
  }

  async _adaptiveSubstep(dt) {
    const tol = Math.max(1e-6, Math.abs(dt) * 1e-4);
    let cont = 0;
    for (let micro = 0; micro < ADAPTIVE_MICRO_MAX; micro++) {
      const budgetLeft = ADAPTIVE_MICRO_MAX - micro;
      this._drawChooseStep(dt, cont, budgetLeft <= 64 ? 1 : 0, budgetLeft);
      cont = 1;
      this._drawDrift(0, true);
      for (let pass = 0; pass < MERGE_PASSES; pass++) this._drawMerge();
      this._drawAccel();
      this._drawKick(0, true);
      if (this._remainderMax() <= tol) return;
    }
  }

  async _recolor(metric) {
    const kind = metric || this._kind || "spread";
    if (kind === this._kind && this._range) {
      this._drawColor(kind, this._range);
      await this._fence();
      this.onPaint({ min: this._range.min, max: this._range.max, kind });
      return;
    }
    this._invalidateHover(true);
    await this._present(kind, this.time);
  }

  _sample(i, j) {
    const n = this.params.n;
    if (i < 0 || j < 0 || i >= n || j >= n) return null;
    const count = bodyCount(this.valueAt("N", i, j));
    const slots = Math.min(this.slots, BODY_CAP);
    const height = Math.max(count, 1);
    const y = (n - 1 - j) * slots;
    const pos = new Float32Array(height * 4);
    const vel = new Float32Array(height * 4);
    this._readColumn(this._pos[this._posFront], i, y, height, pos);
    this._readColumn(this._vel[this._velFront], i, y, height, vel);
    const bodies = new Array(count);
    for (let b = 0; b < count; b++) {
      const o = b * 4;
      bodies[b] = {
        x: pos[o],
        y: pos[o + 1],
        z: pos[o + 2],
        m: pos[o + 3],
        vx: vel[o],
        vy: vel[o + 1],
        vz: vel[o + 2],
      };
    }
    return {
      i,
      j,
      time: this.time,
      bodies,
      spread: massSpread(bodies),
      entropy: massEntropy(bodies),
      energy: energyOf(bodies, this.params.softening),
      softening: this.params.softening,
    };
  }

  _copyColor() {
    const n = this.params.n;
    if (!this._range) return new Uint8Array(n * n * 4);
    this._drawColor(this._kind, this._range);
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const pixels = new Uint8Array(n * n * 4);
    gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
    gl.readPixels(0, 0, n, n, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    const row = n * 4;
    const tmp = new Uint8Array(row);
    for (let y = 0; y < (n >> 1); y++) {
      const top = y * row;
      const bot = (n - 1 - y) * row;
      tmp.set(pixels.subarray(bot, bot + row));
      pixels.copyWithin(bot, top, top + row);
      pixels.set(tmp, top);
    }
    return pixels;
  }

  async _present(kind, time) {
    this._kind = kind;
    this._drawMetric(kind);
    this._drawReduce();
    this._beginReduceRead();
    await this._fence();
    const range = this._harvestReduce();
    this._range = range;
    this._drawColor(kind, range);
    await this._fence();
    this.time = time;
    this.onPaint({ min: range.min, max: range.max, kind });
  }

  _allocate(requested, slots) {
    const gl = this.gl;
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) | 0;
    const cap = gpuSideCap(slots, maxTex);
    let n = requested | 0;
    if (n < MIN_SIDE) n = MIN_SIDE;
    if (n > cap) n = cap;
    const tries = [];
    let size = n;
    while (tries.length < 16) {
      if (size * slots <= maxTex) tries.push(size);
      if (size <= MIN_SIDE) break;
      const next = Math.max(MIN_SIDE, size >> 1);
      if (next === size) break;
      size = next;
    }
    for (const candidate of tries) {
      if (this._tryAllocate(candidate, slots)) return candidate;
    }
    return 0;
  }

  _tryAllocate(n, slots) {
    const gl = this.gl;
    for (let i = 0; i < 8 && gl.getError() !== gl.NO_ERROR; i++) {}
    const height = n * slots;
    if (this.canvas.width !== n || this.canvas.height !== n) {
      this.canvas.width = n;
      this.canvas.height = n;
    }
    if (gl.drawingBufferWidth !== n || gl.drawingBufferHeight !== n) return false;
    const pos = [];
    const vel = [];
    const makePair = (list) => {
      for (let i = 0; i < 2; i++) {
        const tex = this._allocTex(gl.RGBA32F, gl.RGBA, n, height);
        if (!tex) return false;
        list.push(tex);
      }
      return true;
    };
    const fail = () => {
      for (const tex of pos) gl.deleteTexture(tex);
      for (const tex of vel) gl.deleteTexture(tex);
      return false;
    };
    if (!makePair(pos) || !makePair(vel)) return fail();
    const acc = this._allocTex(gl.RGBA32F, gl.RGBA, n, height);
    const metric = this._allocTex(gl.RGBA32F, gl.RGBA, n, n);
    if (!acc || !metric) {
      if (acc) gl.deleteTexture(acc);
      if (metric) gl.deleteTexture(metric);
      return fail();
    }
    const side = Math.max(1, Math.ceil(n / 4));
    const reduce = [];
    const step = [];
    const dropExtra = () => {
      gl.deleteTexture(acc);
      gl.deleteTexture(metric);
      for (const t of reduce) gl.deleteTexture(t);
      for (const t of step) gl.deleteTexture(t);
      return fail();
    };
    for (let i = 0; i < 2; i++) {
      const tex = this._allocTex(gl.RGBA32F, gl.RGBA, side, side);
      if (!tex) return dropExtra();
      reduce.push(tex);
    }
    for (let i = 0; i < 2; i++) {
      const tex = this._allocTex(gl.RGBA32F, gl.RGBA, n, n);
      if (!tex) return dropExtra();
      step.push(tex);
    }
    this._freeGrid();
    this._pos = pos;
    this._vel = vel;
    this._acc = acc;
    this._metricTex = metric;
    this._reduceTex = reduce;
    this._stepTex = step;
    this._stepFront = 0;
    return true;
  }

  _bind(unit, tex) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
  }

  _prepare(fbo, w, h) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.viewport(0, 0, w, h);
  }

  _useBody(prog) {
    const gl = this.gl;
    const n = this.params.n;
    const h = n * this.slots;
    this._prepare(this._fbo, n, h);
    gl.useProgram(prog.program);
    this._upload(prog);
    return { gl, n, h };
  }

  _targets(count) {
    const gl = this.gl;
    const bufs = [gl.COLOR_ATTACHMENT0];
    if (count > 1) bufs.push(gl.COLOR_ATTACHMENT1);
    gl.drawBuffers(bufs);
    if (count < 2) {
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, null, 0);
    }
  }

  _upload(prog) {
    const gl = this.gl;
    const p = this.params;
    for (let k = 0; k < PARAM_IDS.length; k++) {
      const loc = prog.u[`uFixed${k}`];
      if (loc) gl.uniform1f(loc, p.fixed[PARAM_IDS[k]]);
    }
    if (prog.u.uAxisX) gl.uniform1i(prog.u.uAxisX, PARAM_INDEX[p.axisX]);
    if (prog.u.uAxisY) gl.uniform1i(prog.u.uAxisY, PARAM_INDEX[p.axisY]);
    const rx = p.range[p.axisX];
    const ry = p.range[p.axisY];
    if (prog.u.uMinX) gl.uniform1f(prog.u.uMinX, rx.min);
    if (prog.u.uMaxX) gl.uniform1f(prog.u.uMaxX, rx.max);
    if (prog.u.uMinY) gl.uniform1f(prog.u.uMinY, ry.min);
    if (prog.u.uMaxY) gl.uniform1f(prog.u.uMaxY, ry.max);
    if (prog.u.uCount) gl.uniform1i(prog.u.uCount, p.n);
    if (prog.u.uSlots) gl.uniform1i(prog.u.uSlots, this.slots);
    if (prog.u.uSeed) gl.uniform1ui(prog.u.uSeed, p.seed >>> 0);
    if (prog.u.uSoftening) gl.uniform1f(prog.u.uSoftening, p.softening);
  }

  _drawReset() {
    const prog = this._prog.reset;
    const { gl } = this._useBody(prog);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._pos[0], 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this._vel[0], 0);
    this._targets(2);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this._posFront = 0;
    this._velFront = 0;
  }

  _drawChooseStep(dt, cont, force, budgetLeft) {
    const prog = this._prog.step;
    const gl = this.gl;
    const n = this.params.n;
    const back = this._stepFront ^ 1;
    this._prepare(this._fbo, n, n);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._stepTex[back], 0);
    this._targets(1);
    gl.useProgram(prog.program);
    this._upload(prog);
    this._bind(0, this._pos[this._posFront]);
    this._bind(1, this._vel[this._velFront]);
    this._bind(6, this._stepTex[this._stepFront]);
    gl.uniform1f(prog.u.uDt, dt);
    gl.uniform1i(prog.u.uContinue, cont);
    gl.uniform1i(prog.u.uForceFinish, force);
    gl.uniform1i(prog.u.uBudgetLeft, budgetLeft);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this._stepFront = back;
  }

  _drawDrift(dt, adaptive = false) {
    const prog = this._prog.drift;
    const { gl } = this._useBody(prog);
    const posBack = this._posFront ^ 1;
    const velBack = this._velFront ^ 1;
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._pos[posBack], 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this._vel[velBack], 0);
    this._targets(2);
    this._bind(0, this._pos[this._posFront]);
    this._bind(1, this._vel[this._velFront]);
    this._bind(2, this._acc);
    this._bind(6, this._stepTex[this._stepFront]);
    gl.uniform1f(prog.u.uDt, dt);
    gl.uniform1i(prog.u.uAdaptive, adaptive ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this._posFront = posBack;
    this._velFront = velBack;
  }

  _drawMerge() {
    const prog = this._prog.merge;
    const { gl } = this._useBody(prog);
    const posBack = this._posFront ^ 1;
    const velBack = this._velFront ^ 1;
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._pos[posBack], 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this._vel[velBack], 0);
    this._targets(2);
    this._bind(0, this._pos[this._posFront]);
    this._bind(1, this._vel[this._velFront]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this._posFront = posBack;
    this._velFront = velBack;
  }

  _drawAccel() {
    const prog = this._prog.accel;
    const { gl } = this._useBody(prog);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._acc, 0);
    this._targets(1);
    this._bind(0, this._pos[this._posFront]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _drawKick(dt, adaptive = false) {
    const prog = this._prog.kick;
    const { gl } = this._useBody(prog);
    const velBack = this._velFront ^ 1;
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._vel[velBack], 0);
    this._targets(1);
    this._bind(1, this._vel[this._velFront]);
    this._bind(2, this._acc);
    this._bind(6, this._stepTex[this._stepFront]);
    gl.uniform1f(prog.u.uDt, dt);
    gl.uniform1i(prog.u.uAdaptive, adaptive ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this._velFront = velBack;
  }

  _remainderMax() {
    const gl = this.gl;
    const prog = this._prog.reduce;
    gl.useProgram(prog.program);
    let srcTex = this._stepTex[this._stepFront];
    let srcW = this.params.n;
    let srcH = this.params.n;
    let fromMetric = 1;
    let destIndex = 0;
    while (srcW > 1 || srcH > 1) {
      const dw = Math.ceil(srcW / 4);
      const dh = Math.ceil(srcH / 4);
      const dest = this._reduceTex[destIndex];
      this._prepare(this._fbo, dw, dh);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dest, 0);
      this._targets(1);
      this._bind(5, srcTex);
      gl.uniform1i(prog.u.uFromMetric, fromMetric);
      gl.uniform2i(prog.u.uSrcSize, srcW, srcH);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      srcTex = dest;
      srcW = dw;
      srcH = dh;
      fromMetric = 0;
      destIndex ^= 1;
    }
    const direct = fromMetric === 1;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, srcTex, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, this._reduceBuf);
    const value = direct ? this._reduceBuf[0] : this._reduceBuf[1];
    return Number.isFinite(value) && value >= 0 ? value : Infinity;
  }

  _drawMetric(kind) {
    const gl = this.gl;
    const n = this.params.n;
    this._prepare(this._fbo, n, n);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._metricTex, 0);
    this._targets(1);
    this._bind(0, this._pos[this._posFront]);
    const prog = this._prog.metric;
    gl.useProgram(prog.program);
    gl.uniform1i(prog.u.uKind, KIND[kind] || 0);
    this._upload(prog);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _drawReduce() {
    const gl = this.gl;
    const prog = this._prog.reduce;
    gl.useProgram(prog.program);
    let srcTex = this._metricTex;
    let srcW = this.params.n;
    let srcH = this.params.n;
    let fromMetric = 1;
    let destIndex = 0;
    while (srcW > 1 || srcH > 1) {
      const dw = Math.ceil(srcW / 4);
      const dh = Math.ceil(srcH / 4);
      const dest = this._reduceTex[destIndex];
      this._prepare(this._fbo, dw, dh);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dest, 0);
      this._targets(1);
      this._bind(5, srcTex);
      gl.uniform1i(prog.u.uFromMetric, fromMetric);
      gl.uniform2i(prog.u.uSrcSize, srcW, srcH);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      srcTex = dest;
      srcW = dw;
      srcH = dh;
      fromMetric = 0;
      destIndex ^= 1;
    }
    this._reduceReadTex = srcTex;
  }

  _beginReduceRead() {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._reduceReadTex, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this._reducePbo);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, 16, gl.STREAM_READ);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
  }

  _harvestReduce() {
    const gl = this.gl;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this._reducePbo);
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this._reduceBuf);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    const lo = this._reduceBuf[0];
    const hi = this._reduceBuf[1];
    if (!(lo <= hi)) return { min: 0, max: 0 };
    return { min: lo, max: hi };
  }

  _drawColor(kind, range) {
    const gl = this.gl;
    let lo = range.min;
    let hi = range.max;
    if (!(hi > lo)) hi = lo + 1e-12;
    this._prepare(null, gl.drawingBufferWidth, gl.drawingBufferHeight);
    this._bind(3, this._metricTex);
    this._bind(4, this._lutTex);
    const prog = this._prog.color;
    gl.useProgram(prog.program);
    gl.uniform1i(prog.u.uLog, LOG_KIND[kind] ? 1 : 0);
    gl.uniform1f(prog.u.uLo, lo);
    gl.uniform1f(prog.u.uHi, hi);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _drawPackMetric(x, y) {
    const gl = this.gl;
    this._prepare(this._packFbo, 1, 1);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._packTex, 0);
    this._targets(1);
    this._bind(3, this._metricTex);
    const prog = this._prog.packMetric;
    gl.useProgram(prog.program);
    gl.uniform2i(prog.u.uTexel, x, y);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _readColumn(tex, x, y, height, dest) {
    const gl = this.gl;
    this._prepare(this._fbo, this.params.n, this.params.n * this.slots);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    this._targets(1);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.readPixels(x, y, 1, height, gl.RGBA, gl.FLOAT, dest);
  }

  _fence() {
    const gl = this.gl;
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    return new Promise((resolve) => {
      if (!sync) {
        resolve();
        return;
      }
      const poll = () => {
        const status = gl.clientWaitSync(sync, 0, 0);
        if (status === gl.TIMEOUT_EXPIRED) {
          requestAnimationFrame(poll);
          return;
        }
        gl.deleteSync(sync);
        resolve();
      };
      poll();
    });
  }
}
