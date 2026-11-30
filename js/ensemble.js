/**
 * Batched planar 3-body ensemble.
 *
 * Each system is three equal masses. Fourteen numbers describe the initial
 * data: x and y for each body, a speed and a heading for each body, plus G
 * and the Plummer softening. Two of them are the axes of the fractal; the
 * other twelve are one number for every system. The default places are
 * (−1, 0), (0, 0), and (1, 0).
 *
 * Integration is leapfrog (kick–drift–kick) with Plummer softening so
 * close encounters stay finite. All systems share one clock.
 * Dynamic timestep computation, off by default, shortens one system's
 * step while a pair is close. Those steps add up to the requested dt.
 * With the option off, the fixed step is unchanged.
 */

export const TWO_PI = Math.PI * 2;
export const MIN_N = 8;
export const MAX_N = 2048;

/**
 * Body positions, speeds, headings, G, and softening.
 * Indices match the GPU uniforms. Positions are appended so G stays 6
 * and softening stays 7.
 */
export const PARAM_IDS = [
  "v1",
  "v2",
  "v3",
  "a1",
  "a2",
  "a3",
  "G",
  "softening",
  "x1",
  "y1",
  "x2",
  "y2",
  "x3",
  "y3",
];

export const PARAM_INDEX = {
  v1: 0,
  v2: 1,
  v3: 2,
  a1: 3,
  a2: 4,
  a3: 5,
  G: 6,
  softening: 7,
  x1: 8,
  y1: 9,
  x2: 10,
  y2: 11,
  x3: 12,
  y3: 13,
};

/**
 * Polar angle of a position about the origin, atan2(y, x), in (−π, π].
 * Undefined at the origin. This is the direction of a body. A heading
 * a1, a2, or a3 is the initial direction of that body's velocity.
 */
export function polarAngle(x, y) {
  if (x === 0 && y === 0) return NaN;
  return Math.atan2(y, x);
}

function defaultFixed() {
  return {
    v1: 0,
    v2: 0.7,
    v3: 0.7,
    a1: 0,
    a2: 0,
    a3: 0,
    G: 1,
    softening: 0.05,
    x1: -1,
    y1: 0,
    x2: 0,
    y2: 0,
    x3: 1,
    y3: 0,
  };
}

function defaultRange() {
  return {
    v1: { min: 0, max: 2 },
    v2: { min: 0, max: 2 },
    v3: { min: 0, max: 2 },
    a1: { min: 0, max: TWO_PI },
    a2: { min: 0, max: TWO_PI },
    a3: { min: 0, max: TWO_PI },
    G: { min: 0.1, max: 4 },
    softening: { min: 0.005, max: 0.2 },
    x1: { min: -2, max: 2 },
    y1: { min: -2, max: 2 },
    x2: { min: -2, max: 2 },
    y2: { min: -2, max: 2 },
    x3: { min: -2, max: 2 },
    y3: { min: -2, max: 2 },
  };
}

export function defaultParams() {
  return {
    n: 256,
    G: 1,
    mass: 1,
    spacing: 1,
    speed: 0.7,
    softening: 0.05,
    axisX: "a2",
    axisY: "a3",
    fixed: defaultFixed(),
    range: defaultRange(),
  };
}

function finite(value, fallback) {
  const n = +value;
  return Number.isFinite(n) ? n : fallback;
}

function hasOwn(obj, key) {
  return !!obj && Object.prototype.hasOwnProperty.call(obj, key);
}

function knownParam(id) {
  return PARAM_IDS.indexOf(id) !== -1;
}

/**
 * Merge an incoming parameter object onto a previous one.
 * `{ speed }` with no per-body speeds still means v2 = v3 = speed and v1 = 0.
 * An explicit fixed.v2 or fixed.v3 is left alone. Top-level G and softening
 * fill fixed.G and fixed.softening when those keys are absent.
 * `{ spacing }` fills a missing fixed.x1 with −spacing and a missing fixed.x3
 * with +spacing. An explicit x wins. y and body 2's x are left alone.
 * n is not clamped here; Ensemble.setParams applies the CPU cap.
 */
export function normalizeParams(base, incoming) {
  const prev = base || defaultParams();
  const src = incoming || {};
  const fixed = { ...defaultFixed(), ...(prev.fixed || {}) };
  if (src.fixed) {
    for (const id of PARAM_IDS) {
      if (hasOwn(src.fixed, id)) fixed[id] = finite(src.fixed[id], fixed[id]);
    }
  }

  const prevRange = prev.range || defaultRange();
  const fallbackRange = defaultRange();
  const range = {};
  for (const id of PARAM_IDS) {
    const prevR = prevRange[id] || fallbackRange[id];
    const incomingR = src.range && src.range[id];
    let min = prevR.min;
    let max = prevR.max;
    if (incomingR) {
      if (hasOwn(incomingR, "min")) min = finite(incomingR.min, min);
      if (hasOwn(incomingR, "max")) max = finite(incomingR.max, max);
    }
    if (!(min < max)) {
      min = fallbackRange[id].min;
      max = fallbackRange[id].max;
    }
    range[id] = { min, max };
  }

  if (src.speed != null) {
    const speed = finite(src.speed, fixed.v2);
    const named = hasOwn(src.fixed, "v1") || hasOwn(src.fixed, "v2") || hasOwn(src.fixed, "v3");
    if (!hasOwn(src.fixed, "v2")) fixed.v2 = speed;
    if (!hasOwn(src.fixed, "v3")) fixed.v3 = speed;
    if (!named) fixed.v1 = 0;
  }
  if (src.G != null && !hasOwn(src.fixed, "G")) fixed.G = finite(src.G, fixed.G);
  if (src.softening != null && !hasOwn(src.fixed, "softening")) {
    fixed.softening = finite(src.softening, fixed.softening);
  }
  if (src.spacing != null) {
    const spacing = finite(src.spacing, 1);
    if (!hasOwn(src.fixed, "x1")) fixed.x1 = -spacing;
    if (!hasOwn(src.fixed, "x3")) fixed.x3 = spacing;
  }

  let axisX = knownParam(src.axisX) ? src.axisX : knownParam(prev.axisX) ? prev.axisX : "a2";
  let axisY = knownParam(src.axisY) ? src.axisY : knownParam(prev.axisY) ? prev.axisY : "a3";
  if (axisX === axisY) axisY = PARAM_IDS.find((id) => id !== axisX);

  const next = {
    n: (src.n != null ? src.n : prev.n) | 0,
    mass: finite(src.mass != null ? src.mass : prev.mass, 1),
    spacing: finite(src.spacing != null ? src.spacing : prev.spacing, 1),
    speed: src.speed != null ? finite(src.speed, fixed.v2) : finite(prev.speed, fixed.v2),
    G: fixed.G,
    softening: fixed.softening,
    axisX,
    axisY,
    fixed,
    range,
  };
  if (src.j0 != null || prev.j0 != null) next.j0 = src.j0 != null ? src.j0 : prev.j0;
  if (src.j1 != null || prev.j1 != null) next.j1 = src.j1 != null ? src.j1 : prev.j1;
  return next;
}

/**
 * Value of one initial quantity at pixel (i, j). j = 0 is the top row.
 * An axis uses the pixel center: horizontal (i+½)/n, vertical 1−(j+½)/n,
 * so the top of the image is the high value. Anything else is the fixed number.
 */
export function paramValue(params, id, i, j) {
  const n = params.n;
  if (id === params.axisX) {
    const r = params.range[id];
    return r.min + ((i + 0.5) / n) * (r.max - r.min);
  }
  if (id === params.axisY) {
    const r = params.range[id];
    return r.min + (1 - (j + 0.5) / n) * (r.max - r.min);
  }
  return params.fixed[id];
}

/** |v₁ + v₂ + v₃| / 3. Headings are radians. */
export function cmSpeed(v1, a1, v2, a2, v3, a3) {
  const vx = v1 * Math.cos(a1) + v2 * Math.cos(a2) + v3 * Math.cos(a3);
  const vy = v1 * Math.sin(a1) + v2 * Math.sin(a2) + v3 * Math.sin(a3);
  return Math.hypot(vx, vy) / 3;
}

export function cmDistance(params, i, j, time) {
  return (
    cmSpeed(
      paramValue(params, "v1", i, j),
      paramValue(params, "a1", i, j),
      paramValue(params, "v2", i, j),
      paramValue(params, "a2", i, j),
      paramValue(params, "v3", i, j),
      paramValue(params, "a3", i, j),
    ) * time
  );
}

/**
 * Fraction of the local timescale used as a leapfrog step.
 * shaders.js duplicates this; GLSL cannot import it.
 */
export const ADAPTIVE_ETA = 0.2;
/** Microsteps one requested step may spend: 64 GPU passes of ADAPTIVE_PASS. */
export const ADAPTIVE_MICRO_MAX = 4096;
/** Microsteps in one GPU pass. The step shader's loop bound matches this. */
export const ADAPTIVE_PASS = 64;

const ADAPTIVE_SENTINEL = 1e20;
const ADAPTIVE_DUST = 1e-20;

/**
 * Dynamical / crossing timescale of one softened pair.
 * d = sqrt(r² + ε²) and tDyn = sqrt(d³ / (2 |gm|)), because each body
 * feels gm and the relative acceleration is 2 gm / d². tCross uses the
 * inward radial speed only, so a separating pair is not limited by it.
 * Vanishing |gm| or a zero separation returns a sentinel and the caller
 * keeps its own dt. Negative G uses |gm|.
 */
export function pairStepLimit(dx, dy, dvx, dvy, gm, eps2) {
  const d2 = dx * dx + dy * dy + eps2;
  const d = Math.sqrt(d2);
  const agm = Math.abs(gm);
  if (!(agm > 0) || !(d > 0)) return ADAPTIVE_SENTINEL;
  const tDyn = Math.sqrt((d2 * d) / (2 * agm));
  let tCross = ADAPTIVE_SENTINEL;
  const closing = -(dx * dvx + dy * dvy);
  if (closing > 0) tCross = (d * d) / closing;
  const t = tDyn < tCross ? tDyn : tCross;
  return t === t && t >= 0 ? t : ADAPTIVE_SENTINEL;
}

function trioStepLimit(px, py, vx, vy, i0, gm, eps2) {
  const i1 = i0 + 1;
  const i2 = i0 + 2;
  let t = pairStepLimit(
    px[i1] - px[i0],
    py[i1] - py[i0],
    vx[i1] - vx[i0],
    vy[i1] - vy[i0],
    gm,
    eps2,
  );
  const t02 = pairStepLimit(
    px[i2] - px[i0],
    py[i2] - py[i0],
    vx[i2] - vx[i0],
    vy[i2] - vy[i0],
    gm,
    eps2,
  );
  const t12 = pairStepLimit(
    px[i2] - px[i1],
    py[i2] - py[i1],
    vx[i2] - vx[i1],
    vy[i2] - vy[i1],
    gm,
    eps2,
  );
  if (t02 < t) t = t02;
  if (t12 < t) t = t12;
  return ADAPTIVE_ETA * t;
}

function kickTrio(px, py, ax, ay, i0, gm, eps2) {
  const i1 = i0 + 1;
  const i2 = i0 + 2;
  const x0 = px[i0];
  const y0 = py[i0];
  const x1 = px[i1];
  const y1 = py[i1];
  const x2 = px[i2];
  const y2 = py[i2];
  let ax0 = 0;
  let ay0 = 0;
  let ax1 = 0;
  let ay1 = 0;
  let ax2 = 0;
  let ay2 = 0;

  let dx = x1 - x0;
  let dy = y1 - y0;
  let inv = 1 / Math.sqrt(dx * dx + dy * dy + eps2);
  let k = gm * inv * inv * inv;
  ax0 += k * dx;
  ay0 += k * dy;
  ax1 -= k * dx;
  ay1 -= k * dy;

  dx = x2 - x0;
  dy = y2 - y0;
  inv = 1 / Math.sqrt(dx * dx + dy * dy + eps2);
  k = gm * inv * inv * inv;
  ax0 += k * dx;
  ay0 += k * dy;
  ax2 -= k * dx;
  ay2 -= k * dy;

  dx = x2 - x1;
  dy = y2 - y1;
  inv = 1 / Math.sqrt(dx * dx + dy * dy + eps2);
  k = gm * inv * inv * inv;
  ax1 += k * dx;
  ay1 += k * dy;
  ax2 -= k * dx;
  ay2 -= k * dy;

  ax[i0] = ax0;
  ay[i0] = ay0;
  ax[i1] = ax1;
  ay[i1] = ay1;
  ax[i2] = ax2;
  ay[i2] = ay2;
}

/**
 * Consume exactly `dt` with variable kick–drift–kick steps.
 * Accelerations for this trio must already match the positions.
 * Only the last pass widens a step that would otherwise run past the
 * microstep budget, so earlier passes keep the fine step.
 */
function subcycleTrio(px, py, vx, vy, ax, ay, i0, dt, gm, eps2) {
  let left = dt;
  const passes = ADAPTIVE_MICRO_MAX / ADAPTIVE_PASS;
  const i1 = i0 + 1;
  const i2 = i0 + 2;
  for (let pass = 0; pass < passes; pass++) {
    const force = pass === passes - 1;
    for (let s = 0; s < ADAPTIVE_PASS; s++) {
      if (!(left > ADAPTIVE_DUST)) return;
      let h = Math.min(left, trioStepLimit(px, py, vx, vy, i0, gm, eps2));
      if (force) {
        const floor = left / (ADAPTIVE_PASS - s);
        if (floor > h) h = floor;
      }
      if (!(h > 0) || h > left) h = left;
      const half = 0.5 * h;
      vx[i0] += ax[i0] * half;
      vy[i0] += ay[i0] * half;
      vx[i1] += ax[i1] * half;
      vy[i1] += ay[i1] * half;
      vx[i2] += ax[i2] * half;
      vy[i2] += ay[i2] * half;
      px[i0] += vx[i0] * h;
      py[i0] += vy[i0] * h;
      px[i1] += vx[i1] * h;
      py[i1] += vy[i1] * h;
      px[i2] += vx[i2] * h;
      py[i2] += vy[i2] * h;
      kickTrio(px, py, ax, ay, i0, gm, eps2);
      vx[i0] += ax[i0] * half;
      vy[i0] += ay[i0] * half;
      vx[i1] += ax[i1] * half;
      vy[i1] += ay[i1] * half;
      vx[i2] += ax[i2] * half;
      vy[i2] += ay[i2] * half;
      left -= h;
      if (!(left > ADAPTIVE_DUST)) left = 0;
    }
  }
}

export class Ensemble {
  constructor(params = defaultParams()) {
    this.setParams(params, { allocate: true });
    this.reset();
  }

  setParams(params, { allocate = false } = {}) {
    const next = normalizeParams(this.params, params);
    const n = Math.max(MIN_N, Math.min(MAX_N, next.n | 0));
    next.n = n;
    const j0 = Math.max(0, Math.min(n, next.j0 == null ? 0 : next.j0 | 0));
    const j1 = Math.max(j0, Math.min(n, next.j1 == null ? n : next.j1 | 0));
    next.j0 = j0;
    next.j1 = j1;
    this.params = next;

    const count = (j1 - j0) * n;
    if (allocate || !this.px || this.count !== count) {
      this.count = count;
      this.bodies = count * 3;
      this.px = new Float32Array(this.bodies);
      this.py = new Float32Array(this.bodies);
      this.vx = new Float32Array(this.bodies);
      this.vy = new Float32Array(this.bodies);
      this.ax = new Float32Array(this.bodies);
      this.ay = new Float32Array(this.bodies);
      this.metric = new Float32Array(count);
      this.basin = new Uint8Array(count);
    }
  }

  /** Initial quantity at this pixel. See paramValue. */
  valueAt(id, i, j) {
    return paramValue(this.params, id, i, j);
  }

  /**
   * Velocity headings of body 2 and body 3 at this pixel.
   * With the default axes and a full turn on each, these are
   * θ = 2π (i+½)/n and φ = 2π (1 − (j+½)/n).
   */
  anglesAt(i, j) {
    return {
      theta: this.valueAt("a2", i, j),
      phi: this.valueAt("a3", i, j),
    };
  }

  pixelAtAngles(theta, phi) {
    const n = this.params.n;
    const wrap = (a) => {
      let x = a % TWO_PI;
      if (x < 0) x += TWO_PI;
      return x;
    };
    const t = wrap(theta);
    const p = wrap(phi);
    const i = Math.min(n - 1, Math.max(0, Math.floor((t / TWO_PI) * n)));
    const j = Math.min(n - 1, Math.max(0, Math.floor((1 - p / TWO_PI) * n)));
    return { i, j };
  }

  reset() {
    const { n, j0, j1 } = this.params;
    const { px, py, vx, vy } = this;

    for (let j = j0; j < j1; j++) {
      for (let i = 0; i < n; i++) {
        const s = ((j - j0) * n + i) * 3;
        const v1 = this.valueAt("v1", i, j);
        const v2 = this.valueAt("v2", i, j);
        const v3 = this.valueAt("v3", i, j);
        const a1 = this.valueAt("a1", i, j);
        const a2 = this.valueAt("a2", i, j);
        const a3 = this.valueAt("a3", i, j);

        px[s] = this.valueAt("x1", i, j);
        py[s] = this.valueAt("y1", i, j);
        px[s + 1] = this.valueAt("x2", i, j);
        py[s + 1] = this.valueAt("y2", i, j);
        px[s + 2] = this.valueAt("x3", i, j);
        py[s + 2] = this.valueAt("y3", i, j);

        vx[s] = v1 * Math.cos(a1);
        vy[s] = v1 * Math.sin(a1);
        vx[s + 1] = v2 * Math.cos(a2);
        vy[s + 1] = v2 * Math.sin(a2);
        vx[s + 2] = v3 * Math.cos(a3);
        vy[s + 2] = v3 * Math.sin(a3);
      }
    }

    this.time = 0;
    this.steps = 0;
    this._accelerations();
  }

  _accelerations() {
    const { n, j0, mass, axisX, axisY, fixed } = this.params;
    const { px, py, ax, ay, count } = this;
    const gVaries = axisX === "G" || axisY === "G";
    const eVaries = axisX === "softening" || axisY === "softening";

    const kick = (gm, eps2, i0, i1, i2) => {
      const x0 = px[i0];
      const y0 = py[i0];
      const x1 = px[i1];
      const y1 = py[i1];
      const x2 = px[i2];
      const y2 = py[i2];

      let ax0 = 0;
      let ay0 = 0;
      let ax1 = 0;
      let ay1 = 0;
      let ax2 = 0;
      let ay2 = 0;

      let dx = x1 - x0;
      let dy = y1 - y0;
      let inv = 1 / Math.sqrt(dx * dx + dy * dy + eps2);
      let k = gm * inv * inv * inv;
      ax0 += k * dx;
      ay0 += k * dy;
      ax1 -= k * dx;
      ay1 -= k * dy;

      dx = x2 - x0;
      dy = y2 - y0;
      inv = 1 / Math.sqrt(dx * dx + dy * dy + eps2);
      k = gm * inv * inv * inv;
      ax0 += k * dx;
      ay0 += k * dy;
      ax2 -= k * dx;
      ay2 -= k * dy;

      dx = x2 - x1;
      dy = y2 - y1;
      inv = 1 / Math.sqrt(dx * dx + dy * dy + eps2);
      k = gm * inv * inv * inv;
      ax1 += k * dx;
      ay1 += k * dy;
      ax2 -= k * dx;
      ay2 -= k * dy;

      ax[i0] = ax0;
      ay[i0] = ay0;
      ax[i1] = ax1;
      ay[i1] = ay1;
      ax[i2] = ax2;
      ay[i2] = ay2;
    };

    if (!gVaries && !eVaries) {
      const gm = fixed.G * mass;
      const eps2 = fixed.softening * fixed.softening;
      for (let s = 0; s < count; s++) {
        const i0 = s * 3;
        kick(gm, eps2, i0, i0 + 1, i0 + 2);
      }
      return;
    }

    for (let s = 0; s < count; s++) {
      const i = s % n;
      const j = j0 + ((s / n) | 0);
      const G = gVaries ? this.valueAt("G", i, j) : fixed.G;
      const softening = eVaries ? this.valueAt("softening", i, j) : fixed.softening;
      const i0 = s * 3;
      kick(G * mass, softening * softening, i0, i0 + 1, i0 + 2);
    }
  }

  /**
   * Advance every system by `dt` using leapfrog. `substeps` repeats the
   * kick–drift–kick without recomputing metrics in between.
   * With `adaptive`, each system shortens its step while a pair is close.
   * Those steps add up to `dt`, and `this.time` advances by that requested
   * amount. Off, every system takes the fixed step.
   */
  step(dt, substeps = 1, adaptive = false) {
    if (adaptive) {
      this._stepAdaptive(dt, substeps);
      return;
    }
    const { px, py, vx, vy, ax, ay, bodies } = this;
    const h = dt;
    const half = 0.5 * h;

    for (let k = 0; k < substeps; k++) {
      for (let i = 0; i < bodies; i++) {
        vx[i] += ax[i] * half;
        vy[i] += ay[i] * half;
        px[i] += vx[i] * h;
        py[i] += vy[i] * h;
      }
      this._accelerations();
      for (let i = 0; i < bodies; i++) {
        vx[i] += ax[i] * half;
        vy[i] += ay[i] * half;
      }
      this.time += h;
      this.steps += 1;
    }
  }

  _stepAdaptive(dt, substeps) {
    const { px, py, vx, vy, ax, ay, count } = this;
    const { n, j0, mass, axisX, axisY, fixed } = this.params;
    const gVaries = axisX === "G" || axisY === "G";
    const eVaries = axisX === "softening" || axisY === "softening";
    const gmFixed = fixed.G * mass;
    const eps2Fixed = fixed.softening * fixed.softening;

    for (let k = 0; k < substeps; k++) {
      for (let s = 0; s < count; s++) {
        let gm = gmFixed;
        let eps2 = eps2Fixed;
        if (gVaries || eVaries) {
          const i = s % n;
          const j = j0 + ((s / n) | 0);
          if (gVaries) gm = this.valueAt("G", i, j) * mass;
          if (eVaries) {
            const soft = this.valueAt("softening", i, j);
            eps2 = soft * soft;
          }
        }
        subcycleTrio(px, py, vx, vy, ax, ay, s * 3, dt, gm, eps2);
      }
      this.time += dt;
      this.steps += 1;
    }
  }

  /**
   * Fill `this.metric` (and `this.basin` when relevant) for the current
   * snapshot. Returns { min, max } of the plotted scalar.
   *
   * Metrics:
   *   cm      — |R_cm| from the initial net momentum
   *   rms     — RMS body distance from the origin
   *   spread  — RMS body distance from the system's own CM
   *   max     — farthest body from the origin
   *   basin   — which body is farthest from the origin (0/1/2), metric = that distance
   *   basinCm — which body is farthest from that system's CM (0/1/2), metric = that distance
   *   theta1  — polar angle of body 1 (left) about the origin
   *   theta2  — polar angle of body 2 (middle) about the origin
   *   theta3  — polar angle of body 3 (right) about the origin
   *   theta1cm, theta2cm, theta3cm — the same angles about that system's CM
   */
  computeMetric(kind = "cm") {
    const { px, py, count, metric, basin, params } = this;
    const { n, j0, j1 } = params;
    let min = Infinity;
    let max = -Infinity;

    const record = (s, value) => {
      metric[s] = value;
      if (!Number.isFinite(value)) return;
      if (value < min) min = value;
      if (value > max) max = value;
    };
    const done = () => {
      if (!Number.isFinite(min)) min = 0;
      if (!Number.isFinite(max)) max = min;
      return { min, max };
    };

    if (kind === "cm") {
      let s = 0;
      for (let j = j0; j < j1; j++) {
        for (let i = 0; i < n; i++, s++) {
          record(s, this.analyticCmDistance(i, j));
        }
      }
      return done();
    }

    if (kind === "theta1" || kind === "theta2" || kind === "theta3") {
      const body = kind === "theta2" ? 1 : kind === "theta3" ? 2 : 0;
      for (let s = 0; s < count; s++) {
        record(s, polarAngle(px[s * 3 + body], py[s * 3 + body]));
      }
      return done();
    }

    if (kind === "theta1cm" || kind === "theta2cm" || kind === "theta3cm") {
      const body = kind === "theta2cm" ? 1 : kind === "theta3cm" ? 2 : 0;
      for (let s = 0; s < count; s++) {
        const b = s * 3;
        const cx = (px[b] + px[b + 1] + px[b + 2]) / 3;
        const cy = (py[b] + py[b + 1] + py[b + 2]) / 3;
        record(s, polarAngle(px[b + body] - cx, py[b + body] - cy));
      }
      return done();
    }

    for (let s = 0; s < count; s++) {
      const b = s * 3;
      const x0 = px[b];
      const y0 = py[b];
      const x1 = px[b + 1];
      const y1 = py[b + 1];
      const x2 = px[b + 2];
      const y2 = py[b + 2];
      let value;

      if (kind === "rms") {
        value = Math.sqrt((x0 * x0 + y0 * y0 + x1 * x1 + y1 * y1 + x2 * x2 + y2 * y2) / 3);
      } else if (kind === "spread") {
        const cx = (x0 + x1 + x2) / 3;
        const cy = (y0 + y1 + y2) / 3;
        const d0 = (x0 - cx) * (x0 - cx) + (y0 - cy) * (y0 - cy);
        const d1 = (x1 - cx) * (x1 - cx) + (y1 - cy) * (y1 - cy);
        const d2 = (x2 - cx) * (x2 - cx) + (y2 - cy) * (y2 - cy);
        value = Math.sqrt((d0 + d1 + d2) / 3);
      } else if (kind === "basinCm") {
        const cx = (x0 + x1 + x2) / 3;
        const cy = (y0 + y1 + y2) / 3;
        const r0 = Math.hypot(x0 - cx, y0 - cy);
        const r1 = Math.hypot(x1 - cx, y1 - cy);
        const r2 = Math.hypot(x2 - cx, y2 - cy);
        let which = 0;
        if (r1 >= r0 && r1 >= r2) which = 1;
        else if (r2 >= r0 && r2 >= r1) which = 2;
        basin[s] = which;
        value = which === 0 ? r0 : which === 1 ? r1 : r2;
      } else {
        const r0 = Math.hypot(x0, y0);
        const r1 = Math.hypot(x1, y1);
        const r2 = Math.hypot(x2, y2);
        let which = 0;
        if (r1 >= r0 && r1 >= r2) which = 1;
        else if (r2 >= r0 && r2 >= r1) which = 2;
        basin[s] = which;
        value = which === 0 ? r0 : which === 1 ? r1 : r2;
      }
      record(s, value);
    }

    return done();
  }

  systemState(i, j) {
    const { n, j0, j1 } = this.params;
    if (i < 0 || j < j0 || i >= n || j >= j1) return null;
    const s = ((j - j0) * n + i) * 3;
    return {
      i,
      j,
      theta: this.valueAt("a2", i, j),
      phi: this.valueAt("a3", i, j),
      time: this.time,
      bodies: [0, 1, 2].map((b) => ({
        x: this.px[s + b],
        y: this.py[s + b],
        vx: this.vx[s + b],
        vy: this.vy[s + b],
      })),
    };
  }

  /**
   * Analytic |R_cm|(t). Internal forces cancel, so the barycenter coasts
   * at |v₁ + v₂ + v₃| / 3. G and ε do not appear. In the default family
   * (body 1 at rest, bodies 2 and 3 at speed V) this is (2V/3)|cos((θ−φ)/2)| t.
   */
  analyticCmDistance(i, j, time = this.time) {
    return cmDistance(this.params, i, j, time);
  }
}

/**
 * A single 3-body system with the same initial-condition family,
 * used for the orbit preview.
 */
export class ThreeBody {
  constructor(params = {}) {
    this.params = normalizeParams(null, params);
    this.px = new Float64Array(3);
    this.py = new Float64Array(3);
    this.vx = new Float64Array(3);
    this.vy = new Float64Array(3);
    this.ax = new Float64Array(3);
    this.ay = new Float64Array(3);
    this.time = 0;
  }

  copySystem(ensemble, i, j) {
    this.params = normalizeParams(null, ensemble.params);
    this.params.G = ensemble.valueAt("G", i, j);
    this.params.softening = ensemble.valueAt("softening", i, j);
    this.theta = ensemble.valueAt("a2", i, j);
    this.phi = ensemble.valueAt("a3", i, j);
    const j0 = ensemble.params.j0 || 0;
    const s = ((j - j0) * ensemble.params.n + i) * 3;
    for (let b = 0; b < 3; b++) {
      this.px[b] = ensemble.px[s + b];
      this.py[b] = ensemble.py[s + b];
      this.vx[b] = ensemble.vx[s + b];
      this.vy[b] = ensemble.vy[s + b];
    }
    this.time = ensemble.time;
    this._accelerations();
  }

  /**
   * Default-family helper: body 1 at rest, bodies 2 and 3 at params.speed
   * with the given headings. Headings are radians.
   */
  setAngles(theta, phi) {
    const { spacing, speed } = this.params;
    this.theta = theta;
    this.phi = phi;
    this.px[0] = -spacing;
    this.py[0] = 0;
    this.px[1] = 0;
    this.py[1] = 0;
    this.px[2] = spacing;
    this.py[2] = 0;
    this.vx[0] = 0;
    this.vy[0] = 0;
    this.vx[1] = speed * Math.cos(theta);
    this.vy[1] = speed * Math.sin(theta);
    this.vx[2] = speed * Math.cos(phi);
    this.vy[2] = speed * Math.sin(phi);
    this.time = 0;
    this._accelerations();
  }

  _accelerations() {
    const { G, mass, softening } = this.params;
    const gm = G * mass;
    const eps2 = softening * softening;
    const { px, py, ax, ay } = this;
    ax[0] = ay[0] = ax[1] = ay[1] = ax[2] = ay[2] = 0;
    for (let i = 0; i < 3; i++) {
      for (let j = i + 1; j < 3; j++) {
        const dx = px[j] - px[i];
        const dy = py[j] - py[i];
        const inv = 1 / Math.sqrt(dx * dx + dy * dy + eps2);
        const k = gm * inv * inv * inv;
        ax[i] += k * dx;
        ay[i] += k * dy;
        ax[j] -= k * dx;
        ay[j] -= k * dy;
      }
    }
  }

  step(dt, substeps = 1, adaptive = false) {
    if (adaptive) {
      const { G, mass, softening } = this.params;
      const gm = G * mass;
      const eps2 = softening * softening;
      for (let k = 0; k < substeps; k++) {
        subcycleTrio(this.px, this.py, this.vx, this.vy, this.ax, this.ay, 0, dt, gm, eps2);
        this.time += dt;
      }
      return;
    }
    const { px, py, vx, vy, ax, ay } = this;
    const h = dt;
    const half = 0.5 * h;
    for (let k = 0; k < substeps; k++) {
      for (let i = 0; i < 3; i++) {
        vx[i] += ax[i] * half;
        vy[i] += ay[i] * half;
        px[i] += vx[i] * h;
        py[i] += vy[i] * h;
      }
      this._accelerations();
      for (let i = 0; i < 3; i++) {
        vx[i] += ax[i] * half;
        vy[i] += ay[i] * half;
      }
      this.time += h;
    }
  }

  cm() {
    return {
      x: (this.px[0] + this.px[1] + this.px[2]) / 3,
      y: (this.py[0] + this.py[1] + this.py[2]) / 3,
    };
  }

  energy() {
    const { G, mass, softening } = this.params;
    const eps2 = softening * softening;
    let ke = 0;
    let pe = 0;
    for (let i = 0; i < 3; i++) {
      ke += 0.5 * mass * (this.vx[i] * this.vx[i] + this.vy[i] * this.vy[i]);
    }
    for (let i = 0; i < 3; i++) {
      for (let j = i + 1; j < 3; j++) {
        const dx = this.px[j] - this.px[i];
        const dy = this.py[j] - this.py[i];
        const r = Math.sqrt(dx * dx + dy * dy + eps2);
        pe -= (G * mass * mass) / r;
      }
    }
    return { ke, pe, total: ke + pe };
  }
}
