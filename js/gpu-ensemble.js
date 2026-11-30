/**
 * WebGL2 ping-pong ensemble. One texel per body holds (x, y, vx, vy).
 * The worker pool remains the fallback when float render targets are missing;
 * this module never takes the fractal canvas until a throwaway probe succeeds.
 */
import { colormapLut } from "./colormaps.js";
import {
  ADAPTIVE_MICRO_MAX,
  ADAPTIVE_PASS,
  MIN_N,
  PAIR_PARAM_IDS,
  PAIR_PARAM_INDEX,
  PARAM_IDS,
  PARAM_INDEX,
  cmDistance,
  defaultParams,
  normalizeParams,
  pairCmDistance,
  paramValue,
} from "./ensemble.js";
import {
  fullscreenVert,
  packMetricFrag,
  planarShaders,
  reduceFrag,
} from "./shaders.js";

export const GPU_MAX_N = 16384;
export const GPU_FLOORS = [16384, 8192, 4096, 2048, 1024, 512, 256];
const CHUNK = 64;
const SENTINEL = 1e19;

const KIND_ID = {
  cm: 0,
  rms: 1,
  max: 2,
  spread: 3,
  basin: 4,
  theta1: 5,
  theta2: 6,
  theta3: 7,
  basinCm: 8,
  theta1cm: 9,
  theta2cm: 10,
  theta3cm: 11,
  period: 12,
};

const LOG_KIND = { rms: true, max: true, spread: true, basin: true, basinCm: true, period: true };
const ANGULAR = {
  theta1: true,
  theta2: true,
  theta3: true,
  theta1cm: true,
  theta2cm: true,
  theta3cm: true,
};

function paramUniforms(ids) {
  return [
    ...ids.map((_, k) => `uFixed${k}`),
    "uAxisX",
    "uAxisY",
    "uMinX",
    "uMaxX",
    "uMinY",
    "uMaxY",
  ];
}

function bodySamplerNames(count) {
  const names = [];
  for (let b = 0; b < count; b++) names.push(`uB${b}`);
  return names;
}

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

/**
 * Sides to try, largest first. The request is clamped to [MIN_N, limit],
 * then each floor below that request is appended. A floor above the
 * request is not inserted, so 6,000 tries 4,096 next rather than 8,192.
 */
export function allocationSizes(requested, limit) {
  let cap = limit | 0;
  if (!(cap >= MIN_N)) cap = GPU_MAX_N;
  if (cap > GPU_MAX_N) cap = GPU_MAX_N;
  let n = requested | 0;
  if (n < MIN_N) n = MIN_N;
  if (n > cap) n = cap;
  const sizes = [n];
  for (const floor of GPU_FLOORS) {
    if (floor < n && floor <= cap && sizes.indexOf(floor) === -1) sizes.push(floor);
  }
  return sizes;
}

/** Largest side this context can address. Memory may still force a smaller one. */
export function gpuSideLimit(gl) {
  if (!gl) return GPU_MAX_N;
  const tex = gl.getParameter(gl.MAX_TEXTURE_SIZE) | 0;
  const rb = gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) | 0;
  const vp = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
  const view = vp && vp.length ? vp[0] | 0 : 0;
  let cap = GPU_MAX_N;
  for (const edge of [tex, rb, view]) {
    if (edge >= MIN_N && edge < cap) cap = edge;
  }
  return cap;
}

function failingEnsemble(error) {
  const reject = () => Promise.reject(error);
  return {
    paintsOnGpu: true,
    maxN: GPU_MAX_N,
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
    anglesAt() {
      return { theta: 0, phi: 0 };
    },
    valueAt() {
      return NaN;
    },
    analyticCmDistance() {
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
    if (gl.getParameter(gl.MAX_DRAW_BUFFERS) < 4) return false;
    if (gl.getParameter(gl.MAX_COLOR_ATTACHMENTS) < 4) return false;
    if (gl.getParameter(gl.MAX_TEXTURE_SIZE) < 256) return false;
    const rgba = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, rgba);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 4, 4, 0, gl.RGBA, gl.FLOAT, null);
    const red = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, red);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, 4, 4, 0, gl.RED, gl.FLOAT, null);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rgba, 0);
    const rgbaOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, red, 0);
    const redOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    let readOk = false;
    if (rgbaOk) {
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rgba, 0);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, new Float32Array(4));
      readOk = gl.getError() === gl.NO_ERROR;
    }
    const extra = [];
    for (let i = 0; i < 2; i++) {
      const tex = gl.createTexture();
      extra.push(tex);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 4, 4, 0, gl.RGBA, gl.FLOAT, null);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rgba, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, extra[0], 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, extra[1], 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT3, gl.TEXTURE_2D, red, 0);
    gl.drawBuffers([
      gl.COLOR_ATTACHMENT0,
      gl.COLOR_ATTACHMENT1,
      gl.COLOR_ATTACHMENT2,
      gl.COLOR_ATTACHMENT3,
    ]);
    const multiOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(rgba);
    gl.deleteTexture(red);
    for (const tex of extra) gl.deleteTexture(tex);
    return rgbaOk && redOk && readOk && multiOk;
  } catch (error) {
    console.warn(error);
    return false;
  } finally {
    lose();
  }
}

export function tryCreateGpuEnsemble(canvas, bodyCount) {
  if (typeof document === "undefined") return null;
  if (!probeFloatTargets()) {
    console.warn("WebGL2 float targets unavailable; using the worker ensemble.");
    return null;
  }
  try {
    return new GpuEnsemble(canvas, bodyCount);
  } catch (error) {
    console.error(error);
    if (error.fallback) return null;
    return failingEnsemble(error);
  }
}

export class GpuEnsemble {
  constructor(canvas, bodyCount) {
    const gl = canvas.getContext("webgl2", GL_ATTR);
    if (!gl) {
      const error = new Error("WebGL2 context failed");
      error.fallback = true;
      throw error;
    }
    const nBodies = bodyCount === 2 ? 2 : 3;
    this.nBodies = nBodies;
    this._paramIds = nBodies === 2 ? PAIR_PARAM_IDS : PARAM_IDS;
    this._paramIndex = nBodies === 2 ? PAIR_PARAM_INDEX : PARAM_INDEX;
    this.gl = gl;
    this.canvas = canvas;
    this.paintsOnGpu = true;
    this.maxN = gpuSideLimit(gl);
    this.time = 0;
    this.count = 0;
    this.params = null;
    this.ready = false;
    this.onPaint = () => {};
    this._busy = false;
    this._tail = Promise.resolve();
    this._front = 0;
    this._kind = "cm";
    this._range = null;
    this._colormap = "";
    this._metricGen = 0;
    this._imageGen = 0;
    this._hoverCache = null;
    this._hoverPending = null;
    this._hoverBuf = new Float32Array(4);
    this._sampleBuf = new Float32Array(4 * nBodies);
    this._reduceBuf = new Float32Array(4);
    this._leftBuf = new Float32Array(4);
    this._bodyTex = null;
    this._metricTex = null;
    this._reduceTex = null;
    this._leftTex = null;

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

    const shaders = planarShaders(nBodies);
    const names = bodySamplerNames(nBodies);
    const uniforms = paramUniforms(this._paramIds);
    this._prog = {
      reset: link(gl, shaders.resetFrag, "reset", ["uN", ...uniforms]),
      step: link(gl, shaders.stepFrag, "step", [
        "uN", "uDt", "uSubsteps", "uMass", ...names, "uLeft",
        "uAdaptive", "uContinue", "uForceFinish", ...uniforms,
      ]),
      metric: link(gl, shaders.metricFrag, "metric", [
        "uN", "uKind", "uTime", "uMass", ...names, ...uniforms,
      ]),
      reduce: link(gl, reduceFrag, "reduce", ["uSrc", "uSrcSize", "uFromMetric"]),
      color: link(gl, shaders.colorFrag, "color", [
        ...names, "uMetric", "uLut", "uKind", "uLog", "uLo", "uHi",
      ]),
      packState: link(gl, shaders.packStateFrag, "pack state", [...names, "uTexel"]),
      packMetric: link(gl, packMetricFrag, "pack metric", ["uMetric", "uTexel"]),
    };
    const bodies = names.map((name, unit) => [name, unit]);
    bindSamplers(gl, this._prog.step, bodies.concat([["uLeft", 6]]));
    bindSamplers(gl, this._prog.metric, bodies);
    bindSamplers(gl, this._prog.packState, bodies);
    bindSamplers(gl, this._prog.color, bodies.concat([["uMetric", 3], ["uLut", 4]]));
    bindSamplers(gl, this._prog.packMetric, [["uMetric", 3]]);
    bindSamplers(gl, this._prog.reduce, [["uSrc", 5]]);

    this._stepFbo = gl.createFramebuffer();
    this._metricFbo = gl.createFramebuffer();
    this._reduceFbo = gl.createFramebuffer();
    this._packFbo = gl.createFramebuffer();
    this._lutTex = this._emptyTex();
    gl.bindTexture(gl.TEXTURE_2D, this._lutTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.setColormap("copper");

    this._packTex = this._allocTex(gl.RGBA32F, gl.RGBA, nBodies, 1);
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

  _emptyTex() {
    const tex = this.gl.createTexture();
    this.gl.bindTexture(this.gl.TEXTURE_2D, tex);
    return tex;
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

  _deleteList(list) {
    if (!list) return;
    for (const tex of list) {
      if (tex) this.gl.deleteTexture(tex);
    }
  }

  _freeGrid() {
    this._deleteList(this._bodyTex);
    if (this._metricTex) this.gl.deleteTexture(this._metricTex);
    this._deleteList(this._reduceTex);
    this._deleteList(this._leftTex);
    this._bodyTex = null;
    this._metricTex = null;
    this._reduceTex = null;
    this._leftTex = null;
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

  anglesAt(i, j) {
    if (this.nBodies === 2) {
      return {
        theta: this.valueAt("a1", i, j),
        phi: this.valueAt("a2", i, j),
      };
    }
    return {
      theta: this.valueAt("a2", i, j),
      phi: this.valueAt("a3", i, j),
    };
  }

  analyticCmDistance(i, j, time = this.time) {
    const params = this.params || (this.nBodies === 2 ? null : defaultParams());
    if (!params) return NaN;
    if (this.nBodies === 2) return pairCmDistance(params, i, j, time);
    return cmDistance(params, i, j, time);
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
    if (!cell || this._kind === "cm") return;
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
    this._metricGen++;
    this._imageGen++;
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
    const n = this._allocate(params && params.n);
    if (!n) throw new Error("float render targets failed to allocate");
    const incoming = { ...params, n };
    if (this.nBodies === 2) incoming.bodies = 2;
    this.params = normalizeParams(null, incoming);
    this.count = n * n;
    this.time = 0;
    this._front = 0;
    this._drawReset();
    await this._present(metric || "cm", 0);
    this.ready = true;
  }

  async _step(dt, substeps, metric, adaptive = false) {
    const kind = metric || this._kind || "cm";
    if (kind !== this._kind) this._invalidateHover(true);
    else this._imageGen++;
    const steps = substeps | 0;
    let left = steps > 0 ? steps : 0;
    if (adaptive) {
      const passes = ADAPTIVE_MICRO_MAX / ADAPTIVE_PASS;
      // Dust from subtracting float32 steps is ~1e-9 on a 0.008 remainder.
      // A real leftover is much larger. Stopping on one would drop time,
      // because the next user step restarts the remainder from dt.
      const tol = Math.max(1e-6, Math.abs(dt) * 1e-4);
      while (left > 0) {
        let cont = 0;
        for (let pass = 0; pass < passes; pass++) {
          const force = pass === passes - 1;
          this._drawAdaptivePass(dt, cont, force);
          cont = 1;
          if (force) break;
          if (this._readRemainderMax() <= tol) break;
        }
        left -= 1;
      }
    } else {
      while (left > 0) {
        const chunk = Math.min(CHUNK, left);
        this._drawStep(chunk, dt);
        left -= chunk;
      }
    }
    await this._present(kind, this.time + dt * steps);
  }

  async _recolor(metric) {
    const kind = metric || this._kind || "cm";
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
    this._drawPackState(i, n - 1 - j);
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._packFbo);
    gl.readPixels(0, 0, this.nBodies, 1, gl.RGBA, gl.FLOAT, this._sampleBuf);
    const buf = this._sampleBuf;
    const bodies = [];
    for (let b = 0; b < this.nBodies; b++) {
      bodies.push({
        x: buf[b * 4],
        y: buf[b * 4 + 1],
        vx: buf[b * 4 + 2],
        vy: buf[b * 4 + 3],
      });
    }
    const { theta, phi } = this.anglesAt(i, j);
    return { i, j, theta, phi, time: this.time, bodies };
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
    this._drawMetric(kind, time);
    let range;
    if (ANGULAR[kind]) {
      range = { min: -Math.PI, max: Math.PI };
      this._drawColor(kind, range);
      await this._fence();
    } else {
      this._drawReduce();
      this._beginReduceRead();
      await this._fence();
      range = this._harvestReduce();
      this._drawColor(kind, range);
      await this._fence();
    }
    this._range = range;
    this.time = time;
    this.onPaint({ min: range.min, max: range.max, kind });
  }

  _gridReady(n) {
    const gl = this.gl;
    return !!(
      this._bodyTex
      && this._metricTex
      && this._reduceTex
      && this._leftTex
      && this.canvas.width === n
      && this.canvas.height === n
      && gl.drawingBufferWidth === n
      && gl.drawingBufferHeight === n
    );
  }

  _allocate(requested) {
    const sizes = allocationSizes(requested, gpuSideLimit(this.gl));
    if (this._gridReady(sizes[0])) return sizes[0];
    // Drop the old grid first. Holding both copies peaks near twice the
    // texture memory, which is enough to fail an 8,192 reset on its own.
    this._freeGrid();
    for (const size of sizes) {
      if (this.gl.isContextLost()) return 0;
      if (this._tryAllocate(size)) return size;
    }
    return 0;
  }

  _discardAlloc(bodies, metric, reduce, left) {
    const gl = this.gl;
    this._deleteList(bodies);
    if (metric) gl.deleteTexture(metric);
    this._deleteList(reduce);
    this._deleteList(left);
  }

  _canvasSized(n) {
    const gl = this.gl;
    try {
      if (this.canvas.width !== n || this.canvas.height !== n) {
        this.canvas.width = n;
        this.canvas.height = n;
      }
    } catch (error) {
      return false;
    }
    return !gl.isContextLost()
      && gl.drawingBufferWidth === n
      && gl.drawingBufferHeight === n;
  }

  _tryAllocate(n) {
    const gl = this.gl;
    if (gl.isContextLost()) return false;
    for (let i = 0; i < 8 && gl.getError() !== gl.NO_ERROR; i++) {}

    const bodies = [];
    for (let i = 0; i < this.nBodies * 2; i++) {
      const tex = this._allocTex(gl.RGBA32F, gl.RGBA, n, n);
      if (!tex) {
        this._discardAlloc(bodies);
        return false;
      }
      bodies.push(tex);
    }
    const metric = this._allocTex(gl.R32F, gl.RED, n, n);
    if (!metric) {
      this._discardAlloc(bodies);
      return false;
    }
    const side = Math.max(1, Math.ceil(n / 4));
    const reduce = [];
    for (let i = 0; i < 2; i++) {
      const tex = this._allocTex(gl.RGBA32F, gl.RGBA, side, side);
      if (!tex) {
        this._discardAlloc(bodies, metric, reduce);
        return false;
      }
      reduce.push(tex);
    }
    const left = [];
    for (let i = 0; i < 2; i++) {
      const tex = this._allocTex(gl.R32F, gl.RED, n, n);
      if (!tex) {
        this._discardAlloc(bodies, metric, reduce, left);
        return false;
      }
      left.push(tex);
    }
    if (!this._framebuffersOk(bodies, metric, reduce, left)) {
      this._discardAlloc(bodies, metric, reduce, left);
      return false;
    }
    if (!this._canvasSized(n) || !this._framebuffersOk(bodies, metric, reduce, left)) {
      this._discardAlloc(bodies, metric, reduce, left);
      return false;
    }
    this._freeGrid();
    this._bodyTex = bodies;
    this._metricTex = metric;
    this._reduceTex = reduce;
    this._leftTex = left;
    this._front = 0;
    return true;
  }

  _framebuffersOk(bodies, metric, reduce, left) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._stepFbo);
    for (let i = 0; i < this.nBodies; i++) {
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0 + i,
        gl.TEXTURE_2D,
        bodies[i],
        0,
      );
    }
    const leftAttach = gl.COLOR_ATTACHMENT0 + this.nBodies;
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      leftAttach,
      gl.TEXTURE_2D,
      left[0],
      0,
    );
    gl.drawBuffers(this._colorBuffers(this.nBodies + 1));
    let ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.framebufferTexture2D(gl.FRAMEBUFFER, leftAttach, gl.TEXTURE_2D, null, 0);
    gl.drawBuffers(this._colorBuffers(this.nBodies));
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._metricFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, metric, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    ok = ok && gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._reduceFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, reduce[0], 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    ok = ok && gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return ok && gl.getError() === gl.NO_ERROR;
  }

  _colorBuffers(count) {
    const gl = this.gl;
    const list = [];
    for (let i = 0; i < count; i++) list.push(gl.COLOR_ATTACHMENT0 + i);
    return list;
  }

  _set(slot) {
    const base = (this._front ^ slot) * this.nBodies;
    const out = [];
    for (let i = 0; i < this.nBodies; i++) out.push(this._bodyTex[base + i]);
    return out;
  }

  _prepare(fbo, w, h) {
    const gl = this.gl;
    gl.bindVertexArray(this._vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.viewport(0, 0, w, h);
  }

  _bindBodies(textures) {
    const gl = this.gl;
    for (let i = 0; i < this.nBodies; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, textures[i]);
    }
  }

  _bindUnit(unit, tex) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
  }

  _attachBack() {
    const gl = this.gl;
    const back = this._set(1);
    for (let i = 0; i < this.nBodies; i++) {
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0 + i,
        gl.TEXTURE_2D,
        back[i],
        0,
      );
    }
    gl.drawBuffers(this._colorBuffers(this.nBodies));
  }

  _drawReset() {
    const gl = this.gl;
    const n = this.params.n;
    const front = this._set(0);
    this._prepare(this._stepFbo, n, n);
    for (let i = 0; i < this.nBodies; i++) {
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0 + i,
        gl.TEXTURE_2D,
        front[i],
        0,
      );
    }
    gl.drawBuffers(this._colorBuffers(this.nBodies));
    const prog = this._prog.reset;
    gl.useProgram(prog.program);
    gl.uniform1f(prog.u.uN, n);
    this._uploadParams(prog);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _bindStepTargets() {
    const gl = this.gl;
    this._attachBack();
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0 + this.nBodies,
      gl.TEXTURE_2D,
      this._leftTex[this._front ^ 1],
      0,
    );
    gl.drawBuffers(this._colorBuffers(this.nBodies + 1));
    this._bindBodies(this._set(0));
    this._bindUnit(6, this._leftTex[this._front]);
  }

  _drawStep(substeps, dt) {
    const gl = this.gl;
    const n = this.params.n;
    this._prepare(this._stepFbo, n, n);
    this._bindStepTargets();
    const prog = this._prog.step;
    gl.useProgram(prog.program);
    if (prog.u.uN) gl.uniform1f(prog.u.uN, n);
    gl.uniform1f(prog.u.uDt, dt);
    gl.uniform1i(prog.u.uSubsteps, substeps);
    gl.uniform1f(prog.u.uMass, this.params.mass);
    gl.uniform1i(prog.u.uAdaptive, 0);
    gl.uniform1i(prog.u.uContinue, 0);
    gl.uniform1i(prog.u.uForceFinish, 0);
    this._uploadParams(prog);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this._front ^= 1;
  }

  _drawAdaptivePass(dt, cont, forceFinish) {
    const gl = this.gl;
    const n = this.params.n;
    this._prepare(this._stepFbo, n, n);
    this._bindStepTargets();
    const prog = this._prog.step;
    gl.useProgram(prog.program);
    if (prog.u.uN) gl.uniform1f(prog.u.uN, n);
    gl.uniform1f(prog.u.uDt, dt);
    gl.uniform1i(prog.u.uSubsteps, ADAPTIVE_PASS);
    gl.uniform1f(prog.u.uMass, this.params.mass);
    gl.uniform1i(prog.u.uAdaptive, 1);
    gl.uniform1i(prog.u.uContinue, cont ? 1 : 0);
    gl.uniform1i(prog.u.uForceFinish, forceFinish ? 1 : 0);
    this._uploadParams(prog);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this._front ^= 1;
  }

  _drawMetric(kind, time) {
    const gl = this.gl;
    const n = this.params.n;
    this._prepare(this._metricFbo, n, n);
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      this._metricTex,
      0,
    );
    this._bindBodies(this._set(0));
    const prog = this._prog.metric;
    gl.useProgram(prog.program);
    gl.uniform1f(prog.u.uN, n);
    gl.uniform1i(prog.u.uKind, KIND_ID[kind] || 0);
    gl.uniform1f(prog.u.uTime, time);
    if (prog.u.uMass) gl.uniform1f(prog.u.uMass, this.params.mass);
    this._uploadParams(prog);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _uploadParams(prog) {
    const gl = this.gl;
    const p = this.params;
    for (let k = 0; k < this._paramIds.length; k++) {
      const loc = prog.u[`uFixed${k}`];
      if (loc) gl.uniform1f(loc, p.fixed[this._paramIds[k]]);
    }
    if (prog.u.uAxisX) gl.uniform1i(prog.u.uAxisX, this._paramIndex[p.axisX]);
    if (prog.u.uAxisY) gl.uniform1i(prog.u.uAxisY, this._paramIndex[p.axisY]);
    const rx = p.range[p.axisX];
    const ry = p.range[p.axisY];
    if (prog.u.uMinX) gl.uniform1f(prog.u.uMinX, rx.min);
    if (prog.u.uMaxX) gl.uniform1f(prog.u.uMaxX, rx.max);
    if (prog.u.uMinY) gl.uniform1f(prog.u.uMinY, ry.min);
    if (prog.u.uMaxY) gl.uniform1f(prog.u.uMaxY, ry.max);
  }

  _drawReduce(srcTex, srcW, srcH) {
    const gl = this.gl;
    const prog = this._prog.reduce;
    gl.useProgram(prog.program);
    if (srcTex == null) {
      srcTex = this._metricTex;
      srcW = this.params.n;
      srcH = this.params.n;
    }
    let fromMetric = 1;
    let destIndex = 0;
    while (srcW > 1 || srcH > 1) {
      const dw = Math.ceil(srcW / 4);
      const dh = Math.ceil(srcH / 4);
      const dest = this._reduceTex[destIndex];
      this._prepare(this._reduceFbo, dw, dh);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dest, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      this._bindUnit(5, srcTex);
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

  _readRemainderMax() {
    const gl = this.gl;
    this._drawReduce(this._leftTex[this._front], this.params.n, this.params.n);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._reduceFbo);
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      this._reduceReadTex,
      0,
    );
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, this._leftBuf);
    const hi = this._leftBuf[1];
    return Number.isFinite(hi) && hi >= 0 ? hi : Infinity;
  }

  _beginReduceRead() {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._reduceFbo);
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      this._reduceReadTex,
      0,
    );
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
    const n = this.params.n;
    let lo = range.min;
    let hi = range.max;
    if (!(hi > lo)) hi = lo + 1e-12;
    this._prepare(null, gl.drawingBufferWidth, gl.drawingBufferHeight);
    this._bindBodies(this._set(0));
    this._bindUnit(3, this._metricTex);
    this._bindUnit(4, this._lutTex);
    const prog = this._prog.color;
    gl.useProgram(prog.program);
    gl.uniform1i(prog.u.uKind, KIND_ID[kind] || 0);
    gl.uniform1i(prog.u.uLog, LOG_KIND[kind] ? 1 : 0);
    gl.uniform1f(prog.u.uLo, lo);
    gl.uniform1f(prog.u.uHi, hi);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _drawPackState(x, y) {
    const gl = this.gl;
    this._prepare(this._packFbo, this.nBodies, 1);
    this._bindBodies(this._set(0));
    const prog = this._prog.packState;
    gl.useProgram(prog.program);
    gl.uniform2i(prog.u.uTexel, x, y);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _drawPackMetric(x, y) {
    const gl = this.gl;
    this._prepare(this._packFbo, 1, 1);
    this._bindUnit(3, this._metricTex);
    const prog = this._prog.packMetric;
    gl.useProgram(prog.program);
    gl.uniform2i(prog.u.uTexel, x, y);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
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
