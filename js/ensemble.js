/**
 * Batched planar ensemble for the 2-body and 3-body pages.
 *
 * Each system is two or three equal masses. The 3-body page uses fourteen
 * numbers: x and y for each body, a speed and a heading for each body, plus G
 * and the Plummer softening. Two of them are the axes of the fractal; the
 * other twelve are one number for every system. The default places are
 * (−1, 0), (0, 0), and (1, 0). The 2-body page drops the middle mass and
 * uses the same layout, with both speeds at 0.7. Absent `bodies` means 3.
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
 * Speeds, headings, G, softening, then each body's x and y.
 * Both pages use this order. For three bodies G stays at index 6 and
 * softening at 7. For two bodies the same rule puts G at 4 and softening at 5.
 */
function paramIdsFor(count) {
  const ids = [];
  for (let b = 1; b <= count; b++) ids.push(`v${b}`);
  for (let b = 1; b <= count; b++) ids.push(`a${b}`);
  ids.push("G", "softening");
  for (let b = 1; b <= count; b++) ids.push(`x${b}`, `y${b}`);
  return ids;
}

function indexMap(ids) {
  const index = {};
  for (let i = 0; i < ids.length; i++) index[ids[i]] = i;
  return index;
}

export const PARAM_IDS = paramIdsFor(3);
export const PARAM_INDEX = indexMap(PARAM_IDS);

/** Ten numbers for the 2-body page. Not the 3-body uniform indices. */
export const PAIR_PARAM_IDS = paramIdsFor(2);
export const PAIR_PARAM_INDEX = indexMap(PAIR_PARAM_IDS);

/**
 * Polar angle of a position about the origin, atan2(y, x), in (−π, π].
 * Undefined at the origin. This is the direction of a body. A heading
 * a1, a2, or a3 is the initial direction of that body's velocity.
 */
export function polarAngle(x, y) {
  if (x === 0 && y === 0) return NaN;
  return Math.atan2(y, x);
}

/** Equal masses on a line. Three bodies rest the left one. Two bodies move both. */
function planarFixed(count) {
  const fixed = {};
  for (let b = 1; b <= count; b++) fixed[`v${b}`] = count === 3 && b === 1 ? 0 : 0.7;
  for (let b = 1; b <= count; b++) fixed[`a${b}`] = 0;
  fixed.G = 1;
  fixed.softening = 0.05;
  for (let b = 1; b <= count; b++) {
    fixed[`x${b}`] = b === 1 ? -1 : b === count ? 1 : 0;
    fixed[`y${b}`] = 0;
  }
  return fixed;
}

function planarRange(ids) {
  const range = {};
  for (const id of ids) {
    if (id.startsWith("v")) range[id] = { min: 0, max: 2 };
    else if (id.startsWith("a")) range[id] = { min: 0, max: TWO_PI };
    else if (id === "G") range[id] = { min: 0.1, max: 4 };
    else if (id === "softening") range[id] = { min: 0.005, max: 0.2 };
    else range[id] = { min: -2, max: 2 };
  }
  return range;
}

function defaultFixed() {
  return planarFixed(3);
}

function defaultRange() {
  return planarRange(PARAM_IDS);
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

function pairFixed() {
  return planarFixed(2);
}

function pairRange() {
  return planarRange(PAIR_PARAM_IDS);
}

/** Initial data for the 2-body page. Both masses move, at the ends of the line. */
export function pairParams() {
  return {
    n: 256,
    G: 1,
    mass: 1,
    spacing: 1,
    speed: 0.7,
    softening: 0.05,
    axisX: "a1",
    axisY: "a2",
    fixed: pairFixed(),
    range: pairRange(),
    bodies: 2,
  };
}

function finite(value, fallback) {
  const n = +value;
  return Number.isFinite(n) ? n : fallback;
}

function hasOwn(obj, key) {
  return !!obj && Object.prototype.hasOwnProperty.call(obj, key);
}

function isPairRequest(base, incoming) {
  const src = incoming || {};
  if (src.bodies === 2) return true;
  return !!(base && base.bodies === 2 && src.bodies == null);
}

function applyScalar(fixed, src) {
  if (src.G != null && !hasOwn(src.fixed, "G")) fixed.G = finite(src.G, fixed.G);
  if (src.softening != null && !hasOwn(src.fixed, "softening")) {
    fixed.softening = finite(src.softening, fixed.softening);
  }
}

/**
 * One merge for both pages. `{ speed }` and `{ spacing }` differ:
 * three bodies rest body 1 and move the outer x's; two bodies set both
 * speeds and both x's. An explicit fixed value wins either way.
 * A `bodies: 2` request takes the pair rules and does not add a third body.
 * n is not clamped here; Ensemble.setParams applies the CPU cap.
 */
function normalizePlanar(spec, base, incoming) {
  const src = incoming || {};
  const prev = spec.previous(base);
  const ids = spec.ids;
  const fallbackFixed = spec.fixed();
  const fixed = { ...fallbackFixed, ...(prev && prev.fixed ? prev.fixed : {}) };
  if (src.fixed) {
    for (const id of ids) {
      if (hasOwn(src.fixed, id)) fixed[id] = finite(src.fixed[id], fixed[id]);
    }
  }

  const fallbackRange = spec.range();
  const prevRange = (prev && prev.range) || fallbackRange;
  const range = {};
  for (const id of ids) {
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

  spec.applyLegacy(fixed, src);

  const known = (id) => ids.indexOf(id) !== -1;
  let axisX = known(src.axisX) ? src.axisX : prev && known(prev.axisX) ? prev.axisX : spec.axisX;
  let axisY = known(src.axisY) ? src.axisY : prev && known(prev.axisY) ? prev.axisY : spec.axisY;
  if (axisX === axisY) axisY = ids.find((id) => id !== axisX);

  const next = {
    n: (src.n != null ? src.n : prev ? prev.n : spec.n) | 0,
    mass: finite(src.mass != null ? src.mass : prev ? prev.mass : 1, 1),
    spacing: finite(src.spacing != null ? src.spacing : prev ? prev.spacing : 1, 1),
    speed: src.speed != null ? finite(src.speed, fixed.v2) : finite(prev ? prev.speed : fixed.v2, fixed.v2),
    G: fixed.G,
    softening: fixed.softening,
    axisX,
    axisY,
    fixed,
    range,
  };
  if (spec.bodies != null) next.bodies = spec.bodies;
  if (src.j0 != null || (prev && prev.j0 != null)) next.j0 = src.j0 != null ? src.j0 : prev.j0;
  if (src.j1 != null || (prev && prev.j1 != null)) next.j1 = src.j1 != null ? src.j1 : prev.j1;
  return next;
}

const TRIO = {
  ids: PARAM_IDS,
  fixed: defaultFixed,
  range: defaultRange,
  axisX: "a2",
  axisY: "a3",
  n: 256,
  bodies: null,
  previous(base) {
    return base || defaultParams();
  },
  applyLegacy(fixed, src) {
    if (src.speed != null) {
      const speed = finite(src.speed, fixed.v2);
      const named = hasOwn(src.fixed, "v1") || hasOwn(src.fixed, "v2") || hasOwn(src.fixed, "v3");
      if (!hasOwn(src.fixed, "v2")) fixed.v2 = speed;
      if (!hasOwn(src.fixed, "v3")) fixed.v3 = speed;
      if (!named) fixed.v1 = 0;
    }
    applyScalar(fixed, src);
    if (src.spacing != null) {
      const spacing = finite(src.spacing, 1);
      if (!hasOwn(src.fixed, "x1")) fixed.x1 = -spacing;
      if (!hasOwn(src.fixed, "x3")) fixed.x3 = spacing;
    }
  },
};

const PAIR = {
  ids: PAIR_PARAM_IDS,
  fixed: pairFixed,
  range: pairRange,
  axisX: "a1",
  axisY: "a2",
  n: 256,
  bodies: 2,
  previous(base) {
    return base && base.bodies === 2 ? base : null;
  },
  applyLegacy(fixed, src) {
    if (src.speed != null) {
      const speed = finite(src.speed, fixed.v2);
      if (!hasOwn(src.fixed, "v1")) fixed.v1 = speed;
      if (!hasOwn(src.fixed, "v2")) fixed.v2 = speed;
    }
    applyScalar(fixed, src);
    if (src.spacing != null) {
      const spacing = finite(src.spacing, 1);
      if (!hasOwn(src.fixed, "x1")) fixed.x1 = -spacing;
      if (!hasOwn(src.fixed, "x2")) fixed.x2 = spacing;
    }
  },
};

export function normalizeParams(base, incoming) {
  if (isPairRequest(base, incoming)) return normalizePlanar(PAIR, base, incoming);
  return normalizePlanar(TRIO, base, incoming);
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

/** |v₁ + v₂| / 2. Headings are radians. */
export function pairCmSpeed(v1, a1, v2, a2) {
  const vx = v1 * Math.cos(a1) + v2 * Math.cos(a2);
  const vy = v1 * Math.sin(a1) + v2 * Math.sin(a2);
  return Math.hypot(vx, vy) / 2;
}

export function pairCmDistance(params, i, j, time) {
  return (
    pairCmSpeed(
      paramValue(params, "v1", i, j),
      paramValue(params, "a1", i, j),
      paramValue(params, "v2", i, j),
      paramValue(params, "a2", i, j),
    ) * time
  );
}

/** Midpoint samples of the radial integral. The pair metric shader uses the same bound. */
export const PERIOD_QUAD = 64;
/** Bisection steps for each turning point, and the outer-radius search. */
export const PERIOD_BISECT = 60;
/** Relative gap at which the orbit is treated as circular. */
export const PERIOD_CIRCULAR = 1e-5;
/** Outer search stops here. A wider bound orbit is reported as having no period. */
export const PERIOD_HI_CAP = 1e8;

/**
 * Time for the separation of two equal masses to repeat.
 * The force is the Plummer force the integrator uses: α = G m²,
 * reduced mass μ = m/2. A circular orbit uses
 * T = 2π sqrt(r / |a_rel|), |a_rel| = 2 G m r / (r²+ε²)^(3/2).
 * Anything unbound, repulsive (G m ≤ 0), or sitting on itself has no period.
 * shaders.js duplicates this for the 2-body metric shader.
 */
export function pairPeriod(p0x, p0y, v0x, v0y, p1x, p1y, v1x, v1y, G, softening, mass) {
  const rx = p1x - p0x;
  const ry = p1y - p0y;
  const vx = v1x - v0x;
  const vy = v1y - v0y;
  const r2 = rx * rx + ry * ry;
  const r = Math.sqrt(r2);
  const mu = mass * 0.5;
  const alpha = G * mass * mass;
  if (!(alpha > 0) || !(mu > 0) || !(r > 0)) return NaN;
  const eps2 = softening * softening;
  const E = 0.5 * mu * (vx * vx + vy * vy) - alpha / Math.sqrt(r2 + eps2);
  if (!(E < 0)) return NaN;
  const L = mu * (rx * vy - ry * vx);
  const l2 = L * L;
  const veff = (s) => {
    const s2 = s * s;
    const cent = l2 === 0 ? 0 : l2 / (2 * mu * s2);
    return cent - alpha / Math.sqrt(s2 + eps2);
  };
  let lo = r;
  let hi = r;
  if (!(veff(r) >= E)) {
    let found = false;
    for (let i = 0; i < PERIOD_BISECT; i++) {
      hi *= 2;
      if (veff(hi) >= E) {
        found = true;
        break;
      }
      if (!(hi < PERIOD_HI_CAP)) break;
    }
    if (!found) return NaN;
    for (let i = 0; i < PERIOD_BISECT; i++) {
      const mid = 0.5 * (lo + hi);
      if (veff(mid) < E) lo = mid;
      else hi = mid;
    }
  }
  const rout = 0.5 * (lo + hi);
  let rin = 0;
  if (l2 > 0) {
    let a = 0;
    let b = r;
    for (let i = 0; i < PERIOD_BISECT; i++) {
      const mid = 0.5 * (a + b);
      if (!(veff(mid) < E)) a = mid;
      else b = mid;
    }
    rin = 0.5 * (a + b);
  }
  const width = rout - rin;
  if (!(width > PERIOD_CIRCULAR * Math.max(rout, 1))) {
    const d2 = r2 + eps2;
    const d = Math.sqrt(d2);
    const aRel = (2 * G * mass * r) / (d2 * d);
    if (!(aRel > 0)) return NaN;
    return 2 * Math.PI * Math.sqrt(r / aRel);
  }
  const coef = Math.sqrt(2 / mu);
  let sum = 0;
  for (let k = 0; k < PERIOD_QUAD; k++) {
    const th = (k + 0.5) * Math.PI / PERIOD_QUAD;
    const s = (rin + rout) * 0.5 + (rout - rin) * 0.5 * Math.cos(th);
    const slack = E - veff(s);
    if (!(slack > 0)) continue;
    sum += Math.sin(th) / (coef * Math.sqrt(slack));
  }
  const T = width * (Math.PI / PERIOD_QUAD) * sum;
  return T > 0 && Number.isFinite(T) ? T : NaN;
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

/**
 * Softened kicks for `count` bodies packed at `i0`. Pair order is
 * (0,1), (0,2), … so a trio matches the unrolled three-pair kick.
 */
function kickBodies(px, py, ax, ay, i0, count, gm, eps2) {
  for (let i = 0; i < count; i++) {
    ax[i0 + i] = 0;
    ay[i0 + i] = 0;
  }
  for (let i = 0; i < count; i++) {
    for (let j = i + 1; j < count; j++) {
      const dx = px[i0 + j] - px[i0 + i];
      const dy = py[i0 + j] - py[i0 + i];
      const inv = 1 / Math.sqrt(dx * dx + dy * dy + eps2);
      const k = gm * inv * inv * inv;
      ax[i0 + i] += k * dx;
      ay[i0 + i] += k * dy;
      ax[i0 + j] -= k * dx;
      ay[i0 + j] -= k * dy;
    }
  }
}

function bodiesStepLimit(px, py, vx, vy, i0, count, gm, eps2) {
  let t = ADAPTIVE_SENTINEL;
  for (let i = 0; i < count; i++) {
    for (let j = i + 1; j < count; j++) {
      const lim = pairStepLimit(
        px[i0 + j] - px[i0 + i],
        py[i0 + j] - py[i0 + i],
        vx[i0 + j] - vx[i0 + i],
        vy[i0 + j] - vy[i0 + i],
        gm,
        eps2,
      );
      if (lim < t) t = lim;
    }
  }
  return ADAPTIVE_ETA * t;
}

/**
 * Consume exactly `dt` with variable kick–drift–kick steps.
 * Accelerations at `i0` must already match the positions.
 * Only the last pass widens a step that would otherwise run past the
 * microstep budget, so earlier passes keep the fine step.
 */
function subcycleBodies(px, py, vx, vy, ax, ay, i0, count, dt, gm, eps2) {
  let left = dt;
  const passes = ADAPTIVE_MICRO_MAX / ADAPTIVE_PASS;
  for (let pass = 0; pass < passes; pass++) {
    const force = pass === passes - 1;
    for (let s = 0; s < ADAPTIVE_PASS; s++) {
      if (!(left > ADAPTIVE_DUST)) return;
      let h = Math.min(left, bodiesStepLimit(px, py, vx, vy, i0, count, gm, eps2));
      if (force) {
        const floor = left / (ADAPTIVE_PASS - s);
        if (floor > h) h = floor;
      }
      if (!(h > 0) || h > left) h = left;
      const half = 0.5 * h;
      for (let b = 0; b < count; b++) {
        vx[i0 + b] += ax[i0 + b] * half;
        vy[i0 + b] += ay[i0 + b] * half;
        px[i0 + b] += vx[i0 + b] * h;
        py[i0 + b] += vy[i0 + b] * h;
      }
      kickBodies(px, py, ax, ay, i0, count, gm, eps2);
      for (let b = 0; b < count; b++) {
        vx[i0 + b] += ax[i0 + b] * half;
        vy[i0 + b] += ay[i0 + b] * half;
      }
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
    const stride = next.bodies === 2 ? 2 : 3;
    if (allocate || !this.px || this.count !== count || this.stride !== stride) {
      this.stride = stride;
      this.count = count;
      this.bodies = count * stride;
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
    if (this.params.bodies === 2) {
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
    const stride = this.stride || 3;
    const { n, j0, j1 } = this.params;
    const { px, py, vx, vy } = this;
    for (let j = j0; j < j1; j++) {
      for (let i = 0; i < n; i++) {
        const s = ((j - j0) * n + i) * stride;
        for (let b = 0; b < stride; b++) {
          const k = b + 1;
          const speed = this.valueAt(`v${k}`, i, j);
          const angle = this.valueAt(`a${k}`, i, j);
          px[s + b] = this.valueAt(`x${k}`, i, j);
          py[s + b] = this.valueAt(`y${k}`, i, j);
          vx[s + b] = speed * Math.cos(angle);
          vy[s + b] = speed * Math.sin(angle);
        }
      }
    }
    this.time = 0;
    this.steps = 0;
    this._accelerations();
  }

  _accelerations() {
    const stride = this.stride || 3;
    const { n, j0, mass, axisX, axisY, fixed } = this.params;
    const { px, py, ax, ay, count } = this;
    const gVaries = axisX === "G" || axisY === "G";
    const eVaries = axisX === "softening" || axisY === "softening";
    const gmOf = (s) => {
      if (!gVaries && !eVaries) return fixed.G * mass;
      const i = s % n;
      const j = j0 + ((s / n) | 0);
      return (gVaries ? this.valueAt("G", i, j) : fixed.G) * mass;
    };
    const epsOf = (s) => {
      if (!eVaries) return fixed.softening * fixed.softening;
      const i = s % n;
      const j = j0 + ((s / n) | 0);
      const soft = this.valueAt("softening", i, j);
      return soft * soft;
    };
    if (!gVaries && !eVaries) {
      const gm = fixed.G * mass;
      const eps2 = fixed.softening * fixed.softening;
      for (let s = 0; s < count; s++) kickBodies(px, py, ax, ay, s * stride, stride, gm, eps2);
      return;
    }
    for (let s = 0; s < count; s++) {
      kickBodies(px, py, ax, ay, s * stride, stride, gmOf(s), epsOf(s));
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
    const stride = this.stride || 3;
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
        subcycleBodies(px, py, vx, vy, ax, ay, s * stride, stride, dt, gm, eps2);
      }
      this.time += dt;
      this.steps += 1;
    }
  }

  /**
   * Fill `this.metric` (and `this.basin` when relevant) for the current
   * snapshot. Returns { min, max } of the plotted scalar.
   *
   * Metrics divide by the body count. The tie goes to the earliest body
   * that is at least as far as every other body, which keeps the old
   * three-body order: body 2 beats a tie, then body 3, else body 1.
   */
  computeMetric(kind = "cm") {
    const stride = this.stride || 3;
    const { px, py, vx, vy, count, metric, basin, params } = this;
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
        for (let i = 0; i < n; i++, s++) record(s, this.analyticCmDistance(i, j));
      }
      return done();
    }

    const polar = /^theta(\d)(cm)?$/.exec(kind);
    if (polar) {
      const body = +polar[1] - 1;
      const about = polar[2] === "cm";
      for (let s = 0; s < count; s++) {
        const base = s * stride;
        if (body < 0 || body >= stride) {
          record(s, NaN);
          continue;
        }
        let x = px[base + body];
        let y = py[base + body];
        if (about) {
          let cx = 0;
          let cy = 0;
          for (let b = 0; b < stride; b++) {
            cx += px[base + b];
            cy += py[base + b];
          }
          x -= cx / stride;
          y -= cy / stride;
        }
        record(s, polarAngle(x, y));
      }
      return done();
    }

    if (kind === "period") {
      const mass = params.mass;
      for (let s = 0; s < count; s++) {
        if (stride !== 2) {
          record(s, NaN);
          continue;
        }
        const base = s * stride;
        const i = s % n;
        const j = j0 + ((s / n) | 0);
        record(
          s,
          pairPeriod(
            px[base],
            py[base],
            vx[base],
            vy[base],
            px[base + 1],
            py[base + 1],
            vx[base + 1],
            vy[base + 1],
            this.valueAt("G", i, j),
            this.valueAt("softening", i, j),
            mass,
          ),
        );
      }
      return done();
    }

    for (let s = 0; s < count; s++) {
      const base = s * stride;
      let cx = 0;
      let cy = 0;
      for (let b = 0; b < stride; b++) {
        cx += px[base + b];
        cy += py[base + b];
      }
      cx /= stride;
      cy /= stride;
      let value;
      if (kind === "rms") {
        let sum = 0;
        for (let b = 0; b < stride; b++) {
          const x = px[base + b];
          const y = py[base + b];
          sum += x * x + y * y;
        }
        value = Math.sqrt(sum / stride);
      } else if (kind === "spread") {
        let sum = 0;
        for (let b = 0; b < stride; b++) {
          const dx = px[base + b] - cx;
          const dy = py[base + b] - cy;
          sum += dx * dx + dy * dy;
        }
        value = Math.sqrt(sum / stride);
      } else {
        const about = kind === "basinCm";
        const radii = [];
        for (let b = 0; b < stride; b++) {
          const x = px[base + b] - (about ? cx : 0);
          const y = py[base + b] - (about ? cy : 0);
          radii.push(Math.hypot(x, y));
        }
        let which = 0;
        for (let b = 1; b < stride; b++) {
          let wins = true;
          for (let k = 0; k < stride; k++) if (radii[b] < radii[k]) wins = false;
          if (wins) {
            which = b;
            break;
          }
        }
        basin[s] = which;
        value = radii[which];
      }
      record(s, value);
    }
    return done();
  }

  systemState(i, j) {
    const { n, j0, j1 } = this.params;
    if (i < 0 || j < j0 || i >= n || j >= j1) return null;
    const stride = this.stride === 2 ? 2 : 3;
    const s = ((j - j0) * n + i) * stride;
    const angles = this.anglesAt(i, j);
    const bodies = [];
    for (let b = 0; b < stride; b++) {
      bodies.push({
        x: this.px[s + b],
        y: this.py[s + b],
        vx: this.vx[s + b],
        vy: this.vy[s + b],
      });
    }
    return {
      i,
      j,
      theta: angles.theta,
      phi: angles.phi,
      time: this.time,
      bodies,
    };
  }

  /**
   * Analytic |R_cm|(t). Internal forces cancel, so the barycenter coasts
   * at |v₁ + v₂ + v₃| / 3. G and ε do not appear. In the default family
   * (body 1 at rest, bodies 2 and 3 at speed V) this is (2V/3)|cos((θ−φ)/2)| t.
   */
  analyticCmDistance(i, j, time = this.time) {
    if (this.params.bodies === 2) return pairCmDistance(this.params, i, j, time);
    return cmDistance(this.params, i, j, time);
  }
}

/**
 * One planar system of `count` equal masses. The grid and the preview
 * both call kickBodies, so a change to the force or the adaptive step
 * lands in one place. ThreeBody keeps the legacy line helper.
 */
class PlanarBody {
  constructor(count, params) {
    this.count = count;
    const incoming = { ...(params || {}) };
    if (count === 2) incoming.bodies = 2;
    this.params = normalizeParams(null, incoming);
    this.px = new Float64Array(count);
    this.py = new Float64Array(count);
    this.vx = new Float64Array(count);
    this.vy = new Float64Array(count);
    this.ax = new Float64Array(count);
    this.ay = new Float64Array(count);
    this.time = 0;
  }

  copySystem(ensemble, i, j) {
    const incoming = { ...ensemble.params };
    if (this.count === 2) incoming.bodies = 2;
    this.params = normalizeParams(null, incoming);
    this.params.G = ensemble.valueAt("G", i, j);
    this.params.softening = ensemble.valueAt("softening", i, j);
    const angles = ensemble.anglesAt(i, j);
    this.theta = angles.theta;
    this.phi = angles.phi;
    const j0 = ensemble.params.j0 || 0;
    const stride = ensemble.stride || 3;
    const s = ((j - j0) * ensemble.params.n + i) * stride;
    const n = Math.min(this.count, stride);
    for (let b = 0; b < n; b++) {
      this.px[b] = ensemble.px[s + b];
      this.py[b] = ensemble.py[s + b];
      this.vx[b] = ensemble.vx[s + b];
      this.vy[b] = ensemble.vy[s + b];
    }
    this.time = ensemble.time;
    this._accelerations();
  }

  _accelerations() {
    const { G, mass, softening } = this.params;
    const eps2 = softening * softening;
    kickBodies(this.px, this.py, this.ax, this.ay, 0, this.count, G * mass, eps2);
  }

  step(dt, substeps = 1, adaptive = false) {
    if (adaptive) {
      const { G, mass, softening } = this.params;
      const gm = G * mass;
      const eps2 = softening * softening;
      for (let k = 0; k < substeps; k++) {
        subcycleBodies(this.px, this.py, this.vx, this.vy, this.ax, this.ay, 0, this.count, dt, gm, eps2);
        this.time += dt;
      }
      return;
    }
    const { px, py, vx, vy, ax, ay, count } = this;
    const h = dt;
    const half = 0.5 * h;
    for (let k = 0; k < substeps; k++) {
      for (let i = 0; i < count; i++) {
        vx[i] += ax[i] * half;
        vy[i] += ay[i] * half;
        px[i] += vx[i] * h;
        py[i] += vy[i] * h;
      }
      this._accelerations();
      for (let i = 0; i < count; i++) {
        vx[i] += ax[i] * half;
        vy[i] += ay[i] * half;
      }
      this.time += h;
    }
  }

  cm() {
    let x = 0;
    let y = 0;
    for (let i = 0; i < this.count; i++) {
      x += this.px[i];
      y += this.py[i];
    }
    return { x: x / this.count, y: y / this.count };
  }

  energy() {
    const { G, mass, softening } = this.params;
    const eps2 = softening * softening;
    let ke = 0;
    let pe = 0;
    for (let i = 0; i < this.count; i++) {
      ke += 0.5 * mass * (this.vx[i] * this.vx[i] + this.vy[i] * this.vy[i]);
    }
    for (let i = 0; i < this.count; i++) {
      for (let j = i + 1; j < this.count; j++) {
        const dx = this.px[j] - this.px[i];
        const dy = this.py[j] - this.py[i];
        const r = Math.sqrt(dx * dx + dy * dy + eps2);
        pe -= (G * mass * mass) / r;
      }
    }
    return { ke, pe, total: ke + pe };
  }
}

/**
 * A single 3-body system with the same initial-condition family,
 * used for the orbit preview.
 */
export class ThreeBody extends PlanarBody {
  constructor(params = {}) {
    super(3, params);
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
}

/** The selected system on the 2-body page. Same integrator as ThreeBody. */
export class PairBody extends PlanarBody {
  constructor(params = {}) {
    super(2, params);
  }
}
