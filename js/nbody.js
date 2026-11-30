/**
 * 3D N-body ensemble.
 *
 * Each pixel is one cloud. Every system restarts from the same seed: a
 * counter hash of (seed, body, stream) draws that body's mass, place, and
 * velocity, so body k does not depend on the pixel, on N, or on another
 * body's rejects. The pixel's parameters only scale those shared picks.
 * Two of the seven quantities are the image axes. The seed never is.
 *
 * Radius comes from a fixed density: volume is mass / DENSITY. Bodies whose
 * surfaces touch merge. Mass and momentum are kept; the survivor is the
 * lowest index in the overlapping group and sits at that group's center of
 * mass. Gravity is leapfrog with Plummer softening. G is 1.
 *
 * Spread is the mass-weighted RMS distance from the barycenter. Entropy is
 * the Shannon entropy of a histogram of the masses. Bin k is [k, k+1), and
 * each body with positive mass is one sample.
 */

export const MIN_SIDE = 8;
export const MAX_SIDE = 64;
/** Assumed texture edge when the GPU has not reported one yet. */
export const TEXTURE_EDGE = 16384;
/** Largest cloud that still fits in one texture at the smallest side. */
export const BODY_CAP = Math.floor(TEXTURE_EDGE / MIN_SIDE);
export const DENSITY = 40;
export const G = 1;
/** Longest fraction of a pair's timescale used as a leapfrog step. */
export const ADAPTIVE_ETA = 0.2;
/** Microsteps one requested step may spend before the remainder is forced. */
export const ADAPTIVE_MICRO_MAX = 4096;

const ADAPTIVE_SENTINEL = 1e20;
const ADAPTIVE_DUST = 1e-20;

export const PARAM_IDS = [
  "N",
  "mass_mu",
  "mass_sigma",
  "r",
  "vel_mag_mu",
  "vel_mag_sigma",
  "spin",
];

export const PARAM_INDEX = {
  N: 0,
  mass_mu: 1,
  mass_sigma: 2,
  r: 3,
  vel_mag_mu: 4,
  vel_mag_sigma: 5,
  spin: 6,
};

const SIGMA_IDS = { mass_sigma: true, vel_mag_sigma: true };

function defaultFixed() {
  return {
    N: 16,
    mass_mu: 1,
    mass_sigma: 0.25,
    r: 1,
    vel_mag_mu: 0.3,
    vel_mag_sigma: 0.1,
    spin: 0,
  };
}

function defaultRange() {
  return {
    N: { min: 4, max: 48 },
    mass_mu: { min: 0.2, max: 3 },
    mass_sigma: { min: 0, max: 1 },
    r: { min: 0.25, max: 2.5 },
    vel_mag_mu: { min: 0, max: 1.5 },
    vel_mag_sigma: { min: 0, max: 0.6 },
    spin: { min: -1, max: 1 },
  };
}

export function defaultParams() {
  return {
    n: 128,
    seed: 1,
    softening: 0.05,
    axisX: "r",
    axisY: "spin",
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

/** Round half up, then clamp to 2…BODY_CAP. Matches GLSL int(floor(x + 0.5)). */
export function bodyCount(value) {
  let n = Math.floor(Number(value) + 0.5);
  if (!Number.isFinite(n)) n = 2;
  if (n < 2) n = 2;
  if (n > BODY_CAP) n = BODY_CAP;
  return n;
}

/** 32-bit unsigned seed. Non-finite input becomes 1. */
export function seed32(value) {
  const n = Math.trunc(Number(value));
  if (!Number.isFinite(n)) return 1;
  return n >>> 0;
}

export function normalizeParams(base, incoming) {
  const prev = base || defaultParams();
  const src = incoming || {};
  const fixed = { ...defaultFixed(), ...(prev.fixed || {}) };
  if (src.fixed) {
    for (const id of PARAM_IDS) {
      if (hasOwn(src.fixed, id)) fixed[id] = finite(src.fixed[id], fixed[id]);
    }
  }
  for (const id of Object.keys(SIGMA_IDS)) {
    if (fixed[id] < 0) fixed[id] = 0;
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
    if (SIGMA_IDS[id] && min < 0) min = 0;
    if (!(min < max)) {
      min = fallbackRange[id].min;
      max = fallbackRange[id].max;
    }
    range[id] = { min, max };
  }

  let axisX = knownParam(src.axisX) ? src.axisX : knownParam(prev.axisX) ? prev.axisX : "r";
  let axisY = knownParam(src.axisY) ? src.axisY : knownParam(prev.axisY) ? prev.axisY : "spin";
  if (axisX === axisY) axisY = PARAM_IDS.find((id) => id !== axisX);

  const next = {
    n: (src.n != null ? src.n : prev.n) | 0,
    seed: seed32(src.seed != null ? src.seed : prev.seed),
    softening: finite(src.softening != null ? src.softening : prev.softening, 0.05),
    axisX,
    axisY,
    fixed,
    range,
  };
  if (src.j0 != null || prev.j0 != null) next.j0 = src.j0 != null ? src.j0 : prev.j0;
  if (src.j1 != null || prev.j1 != null) next.j1 = src.j1 != null ? src.j1 : prev.j1;
  return next;
}

/** Pixel center. j = 0 is the top row, which carries the high vertical value. */
export function paramValue(params, id, i, j) {
  const n = params.n;
  if (id === params.axisX) {
    const span = params.range[id];
    return span.min + ((i + 0.5) / n) * (span.max - span.min);
  }
  if (id === params.axisY) {
    const span = params.range[id];
    return span.min + (1 - (j + 0.5) / n) * (span.max - span.min);
  }
  return params.fixed[id];
}

/** Allocated body slots. An N axis uses the rounded top of its range. */
export function slotCount(params) {
  if (params.axisX === "N" || params.axisY === "N") {
    const span = params.range.N;
    return bodyCount(Math.max(span.min, span.max));
  }
  return bodyCount(params.fixed.N);
}

/**
 * Largest side whose body texture still fits in one GPU texture.
 * The texture is n wide and n·slots tall, so the side is
 * floor(textureEdge / slots). Time is not part of the limit.
 */
export function gpuSideCap(slots, maxTex = TEXTURE_EDGE) {
  const edge = Number.isFinite(+maxTex) && +maxTex >= MIN_SIDE ? Math.floor(+maxTex) : TEXTURE_EDGE;
  const count = Math.max(1, slots | 0);
  let cap = Math.floor(edge / count);
  if (cap > edge) cap = edge;
  if (cap < MIN_SIDE) cap = MIN_SIDE;
  return cap;
}

function u32(x) {
  return x >>> 0;
}

/** mix32 / counter hash. Low 32 bits match the GLSL uint version. */
export function hashU32(seed, body, stream) {
  let x = u32(seed);
  x ^= Math.imul(u32(body + 1), 0xc2b2ae35);
  x ^= Math.imul(u32(stream + 1), 0x27d4eb2f);
  x = u32(x);
  x ^= x >>> 16;
  x = u32(Math.imul(x, 0x7feb352d));
  x ^= x >>> 15;
  x = u32(Math.imul(x, 0x846ca68b));
  x ^= x >>> 16;
  return u32(x);
}

export function uniform01(seed, body, stream) {
  return (hashU32(seed, body, stream) + 0.5) / 4294967296;
}

function gaussian(seed, body, stream) {
  const u1 = Math.max(1e-12, uniform01(seed, body, stream));
  const u2 = uniform01(seed, body, stream + 1);
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(Math.PI * 2 * u2);
}

/**
 * Normal(mu, sigma), negatives redrawn up to 16 times, then 0.
 * sigma <= 0 returns max(mu, 0) and does not touch the generator.
 */
function sampleNonneg(mu, sigma, seed, body, stream0) {
  if (!(sigma > 0)) return Math.max(mu, 0);
  for (let t = 0; t < 16; t++) {
    const value = mu + sigma * gaussian(seed, body, stream0 + t * 2);
    if (value >= 0) return value;
  }
  return 0;
}

function sphereDir(u, v) {
  const z = 2 * u - 1;
  const phi = Math.PI * 2 * v;
  const rxy = Math.sqrt(Math.max(0, 1 - z * z));
  return [rxy * Math.cos(phi), rxy * Math.sin(phi), z];
}

/** Sphere radius at the fixed density. Mass 0 has radius 0. */
export function bodyRadius(mass) {
  if (!(mass > 0)) return 0;
  return Math.cbrt((3 * mass) / (4 * Math.PI * DENSITY));
}

/**
 * Raw cloud, before mergers. Length is the rounded body count.
 * Streams: direction 0–1, radius 2, mass attempts 10–41, speed 50–81, velocity direction 90–91.
 */
export function initBodies(params, i, j) {
  const count = bodyCount(paramValue(params, "N", i, j));
  const massMu = paramValue(params, "mass_mu", i, j);
  const massSigma = Math.max(0, paramValue(params, "mass_sigma", i, j));
  const radius = Math.max(0, paramValue(params, "r", i, j));
  const velMu = paramValue(params, "vel_mag_mu", i, j);
  const velSigma = Math.max(0, paramValue(params, "vel_mag_sigma", i, j));
  const spin = paramValue(params, "spin", i, j);
  const seed = params.seed >>> 0;
  const bodies = new Array(count);
  for (let b = 0; b < count; b++) {
    const dir = sphereDir(uniform01(seed, b, 0), uniform01(seed, b, 1));
    const rad = radius * Math.cbrt(uniform01(seed, b, 2));
    const x = dir[0] * rad;
    const y = dir[1] * rad;
    const z = dir[2] * rad;
    const m = sampleNonneg(massMu, massSigma, seed, b, 10);
    const speed = sampleNonneg(velMu, velSigma, seed, b, 50);
    const vd = sphereDir(uniform01(seed, b, 90), uniform01(seed, b, 91));
    bodies[b] = {
      x,
      y,
      z,
      vx: speed * vd[0] + spin * -y,
      vy: speed * vd[1] + spin * x,
      vz: speed * vd[2],
      m,
    };
  }
  return bodies;
}

function findRoot(parent, x) {
  while (parent[x] !== x) {
    parent[x] = parent[parent[x]];
    x = parent[x];
  }
  return x;
}

/** One connected-component merge. True when a body was absorbed. */
function mergePass(bodies) {
  const n = bodies.length;
  const parent = new Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  for (let i = 0; i < n; i++) {
    if (!(bodies[i].m > 0)) continue;
    const ri = bodyRadius(bodies[i].m);
    for (let j = i + 1; j < n; j++) {
      if (!(bodies[j].m > 0)) continue;
      const dx = bodies[j].x - bodies[i].x;
      const dy = bodies[j].y - bodies[i].y;
      const dz = bodies[j].z - bodies[i].z;
      const reach = ri + bodyRadius(bodies[j].m);
      if (dx * dx + dy * dy + dz * dz > reach * reach) continue;
      let a = findRoot(parent, i);
      let b = findRoot(parent, j);
      if (a === b) continue;
      if (a > b) {
        const tmp = a;
        a = b;
        b = tmp;
      }
      parent[b] = a;
    }
  }
  const groups = new Map();
  for (let i = 0; i < n; i++) {
    if (!(bodies[i].m > 0)) continue;
    const root = findRoot(parent, i);
    let group = groups.get(root);
    if (!group) {
      group = { m: 0, x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, size: 0 };
      groups.set(root, group);
    }
    const m = bodies[i].m;
    group.m += m;
    group.x += m * bodies[i].x;
    group.y += m * bodies[i].y;
    group.z += m * bodies[i].z;
    group.vx += m * bodies[i].vx;
    group.vy += m * bodies[i].vy;
    group.vz += m * bodies[i].vz;
    group.size += 1;
  }
  let absorbed = false;
  for (let i = 0; i < n; i++) {
    if (!(bodies[i].m > 0)) continue;
    const root = findRoot(parent, i);
    const group = groups.get(root);
    if (group.size < 2) continue;
    absorbed = true;
    if (i !== root) {
      bodies[i].m = 0;
      bodies[i].vx = 0;
      bodies[i].vy = 0;
      bodies[i].vz = 0;
      continue;
    }
    bodies[i].m = group.m;
    bodies[i].x = group.x / group.m;
    bodies[i].y = group.y / group.m;
    bodies[i].z = group.z / group.m;
    bodies[i].vx = group.vx / group.m;
    bodies[i].vy = group.vy / group.m;
    bodies[i].vz = group.vz / group.m;
  }
  return absorbed;
}

/**
 * Merge overlapping bodies until the field is stable. A merged sphere can
 * reach a neighbor the separate spheres missed, so this repeats.
 */
export function resolveMerges(bodies) {
  const cap = Math.max(1, bodies.length);
  for (let pass = 0; pass < cap; pass++) {
    if (!mergePass(bodies)) break;
  }
  return bodies;
}

export function massSpread(bodies) {
  let total = 0;
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < bodies.length; i++) {
    const m = bodies[i].m;
    if (!(m > 0)) continue;
    total += m;
    cx += m * bodies[i].x;
    cy += m * bodies[i].y;
    cz += m * bodies[i].z;
  }
  if (!(total > 0)) return NaN;
  cx /= total;
  cy /= total;
  cz /= total;
  let acc = 0;
  for (let i = 0; i < bodies.length; i++) {
    const m = bodies[i].m;
    if (!(m > 0)) continue;
    const dx = bodies[i].x - cx;
    const dy = bodies[i].y - cy;
    const dz = bodies[i].z - cz;
    acc += m * (dx * dx + dy * dy + dz * dz);
  }
  return Math.sqrt(acc / total);
}

/** Shannon entropy of the integer-bin mass histogram. Bin k is [k, k+1). */
export function massEntropy(bodies) {
  const keys = [];
  const counts = [];
  let n = 0;
  for (let i = 0; i < bodies.length; i++) {
    const m = bodies[i].m;
    if (!(m > 0)) continue;
    const bin = Math.floor(m);
    n += 1;
    let slot = -1;
    for (let b = 0; b < keys.length; b++) {
      if (keys[b] === bin) {
        slot = b;
        break;
      }
    }
    if (slot < 0) {
      keys.push(bin);
      counts.push(1);
    } else {
      counts[slot] += 1;
    }
  }
  if (n === 0) return NaN;
  let h = 0;
  for (let b = 0; b < counts.length; b++) {
    const p = counts[b] / n;
    h -= p * Math.log(p);
  }
  return h;
}

export function energyOf(bodies, softening) {
  const eps2 = softening * softening;
  let ke = 0;
  let pe = 0;
  for (let i = 0; i < bodies.length; i++) {
    const bi = bodies[i];
    if (!(bi.m > 0)) continue;
    ke += 0.5 * bi.m * (bi.vx * bi.vx + bi.vy * bi.vy + bi.vz * bi.vz);
    for (let j = i + 1; j < bodies.length; j++) {
      const bj = bodies[j];
      if (!(bj.m > 0)) continue;
      const dx = bj.x - bi.x;
      const dy = bj.y - bi.y;
      const dz = bj.z - bi.z;
      pe -= (bi.m * bj.m) / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
    }
  }
  return { ke, pe, total: ke + pe };
}

export function momentumOf(bodies) {
  let m = 0;
  let px = 0;
  let py = 0;
  let pz = 0;
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];
    if (!(b.m > 0)) continue;
    m += b.m;
    px += b.m * b.vx;
    py += b.m * b.vy;
    pz += b.m * b.vz;
  }
  return {
    m,
    px,
    py,
    pz,
    vx: m > 0 ? px / m : 0,
    vy: m > 0 ? py / m : 0,
    vz: m > 0 ? pz / m : 0,
  };
}

export function angularMomentumZ(bodies) {
  let lz = 0;
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];
    lz += b.m * (b.x * b.vy - b.y * b.vx);
  }
  return lz;
}

function accelerations(bodies, eps2) {
  const acc = new Array(bodies.length);
  for (let i = 0; i < bodies.length; i++) acc[i] = { x: 0, y: 0, z: 0 };
  for (let i = 0; i < bodies.length; i++) {
    const bi = bodies[i];
    if (!(bi.m > 0)) continue;
    for (let j = i + 1; j < bodies.length; j++) {
      const bj = bodies[j];
      if (!(bj.m > 0)) continue;
      const dx = bj.x - bi.x;
      const dy = bj.y - bi.y;
      const dz = bj.z - bi.z;
      const inv = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
      const inv3 = inv * inv * inv;
      acc[i].x += bj.m * dx * inv3;
      acc[i].y += bj.m * dy * inv3;
      acc[i].z += bj.m * dz * inv3;
      acc[j].x -= bi.m * dx * inv3;
      acc[j].y -= bi.m * dy * inv3;
      acc[j].z -= bi.m * dz * inv3;
    }
  }
  return acc;
}

/**
 * Dynamical and closing time of one softened pair. d = sqrt(r² + ε²) and
 * tDyn = sqrt(d³ / (m_i + m_j)), because the relative acceleration is
 * (m_i + m_j) / d². tCross uses the inward radial speed only. A non-positive
 * mass returns a sentinel so a retired body does not set the step.
 */
export function pairStepLimit(dx, dy, dz, dvx, dvy, dvz, mi, mj, eps2) {
  const d2 = dx * dx + dy * dy + dz * dz + eps2;
  const d = Math.sqrt(d2);
  if (!(mi > 0) || !(mj > 0) || !(d > 0)) return ADAPTIVE_SENTINEL;
  const mass = mi + mj;
  const tDyn = Math.sqrt((d2 * d) / mass);
  let tCross = ADAPTIVE_SENTINEL;
  const closing = -(dx * dvx + dy * dvy + dz * dvz);
  if (closing > 0) tCross = (d * d) / closing;
  const t = tDyn < tCross ? tDyn : tCross;
  return t === t && t >= 0 ? t : ADAPTIVE_SENTINEL;
}

function cloudStepLimit(bodies, eps2) {
  let t = ADAPTIVE_SENTINEL;
  for (let i = 0; i < bodies.length; i++) {
    const bi = bodies[i];
    if (!(bi.m > 0)) continue;
    for (let j = i + 1; j < bodies.length; j++) {
      const bj = bodies[j];
      if (!(bj.m > 0)) continue;
      const lim = pairStepLimit(
        bj.x - bi.x,
        bj.y - bi.y,
        bj.z - bi.z,
        bj.vx - bi.vx,
        bj.vy - bi.vy,
        bj.vz - bi.vz,
        bi.m,
        bj.m,
        eps2,
      );
      if (lim < t) t = lim;
    }
  }
  return ADAPTIVE_ETA * t;
}

function microstep(bodies, h, acc, eps2) {
  const half = h * 0.5;
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];
    const a = acc[i];
    const vmx = b.vx + a.x * half;
    const vmy = b.vy + a.y * half;
    const vmz = b.vz + a.z * half;
    b.x += vmx * h;
    b.y += vmy * h;
    b.z += vmz * h;
    b.vx = vmx;
    b.vy = vmy;
    b.vz = vmz;
  }
  resolveMerges(bodies);
  const next = accelerations(bodies, eps2);
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];
    if (!(b.m > 0)) {
      b.vx = 0;
      b.vy = 0;
      b.vz = 0;
      continue;
    }
    b.vx += next[i].x * half;
    b.vy += next[i].y * half;
    b.vz += next[i].z * half;
  }
  return next;
}

/** Leapfrog kick–drift–kick, with a merge after each drift. */
export function stepBodies(bodies, dt, substeps, softening, adaptive = false) {
  const eps2 = softening * softening;
  const n = substeps | 0;
  let acc = accelerations(bodies, eps2);
  for (let s = 0; s < n; s++) {
    if (!adaptive) {
      acc = microstep(bodies, dt, acc, eps2);
      continue;
    }
    let left = dt;
    for (let micro = 0; micro < ADAPTIVE_MICRO_MAX; micro++) {
      if (!(left > ADAPTIVE_DUST)) break;
      const budgetLeft = ADAPTIVE_MICRO_MAX - micro;
      let h = Math.min(left, cloudStepLimit(bodies, eps2));
      if (budgetLeft <= 64) {
        const floor = left / budgetLeft;
        if (floor > h) h = floor;
      }
      if (!(h > 0) || h > left) h = left;
      acc = microstep(bodies, h, acc, eps2);
      left -= h;
      if (!(left > ADAPTIVE_DUST)) left = 0;
    }
  }
  return bodies;
}

function liveBodies(pos, vel, base, count) {
  const bodies = new Array(count);
  for (let b = 0; b < count; b++) {
    const o = base + b * 4;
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
  return bodies;
}

function storeBodies(pos, vel, base, bodies) {
  for (let b = 0; b < bodies.length; b++) {
    const o = base + b * 4;
    const body = bodies[b];
    pos[o] = body.x;
    pos[o + 1] = body.y;
    pos[o + 2] = body.z;
    pos[o + 3] = body.m;
    vel[o] = body.vx;
    vel[o + 1] = body.vy;
    vel[o + 2] = body.vz;
    vel[o + 3] = 0;
  }
}

export class NBodyEnsemble {
  constructor(params = defaultParams()) {
    this.params = null;
    this.pos = null;
    this.vel = null;
    this.metric = null;
    this.slots = 0;
    this.count = 0;
    this.time = 0;
    this.setParams(params, { allocate: true });
    this.reset();
  }

  setParams(params, { allocate = false } = {}) {
    const next = normalizeParams(this.params, params);
    const n = Math.max(MIN_SIDE, Math.min(MAX_SIDE, next.n | 0));
    next.n = n;
    const j0 = Math.max(0, Math.min(n, next.j0 == null ? 0 : next.j0 | 0));
    const j1 = Math.max(j0, Math.min(n, next.j1 == null ? n : next.j1 | 0));
    next.j0 = j0;
    next.j1 = j1;
    const slots = slotCount(next);
    const count = (j1 - j0) * n;
    this.params = next;
    if (allocate || !this.pos || this.count !== count || this.slots !== slots) {
      this.count = count;
      this.slots = slots;
      const texels = count * slots;
      this.pos = new Float32Array(texels * 4);
      this.vel = new Float32Array(texels * 4);
      this.metric = new Float32Array(count);
    }
  }

  valueAt(id, i, j) {
    return paramValue(this.params, id, i, j);
  }

  _base(i, j) {
    const { n, j0 } = this.params;
    return ((j - j0) * n + i) * this.slots * 4;
  }

  reset() {
    const { n, j0, j1 } = this.params;
    this.time = 0;
    this.pos.fill(0);
    this.vel.fill(0);
    for (let j = j0; j < j1; j++) {
      for (let i = 0; i < n; i++) {
        const bodies = initBodies(this.params, i, j);
        resolveMerges(bodies);
        const base = this._base(i, j);
        storeBodies(this.pos, this.vel, base, bodies);
      }
    }
  }

  step(dt, substeps, adaptive = false) {
    const { n, j0, j1, softening } = this.params;
    const steps = substeps | 0;
    if (!(steps > 0) || !(dt > 0) || dt !== dt) return;
    for (let j = j0; j < j1; j++) {
      for (let i = 0; i < n; i++) {
        const count = bodyCount(paramValue(this.params, "N", i, j));
        const base = this._base(i, j);
        const bodies = liveBodies(this.pos, this.vel, base, count);
        stepBodies(bodies, dt, steps, softening, adaptive);
        storeBodies(this.pos, this.vel, base, bodies);
      }
    }
    this.time += dt * steps;
  }

  computeMetric(kind) {
    const { n, j0, j1 } = this.params;
    const which = kind === "entropy" ? "entropy" : "spread";
    let min = Infinity;
    let max = -Infinity;
    let s = 0;
    for (let j = j0; j < j1; j++) {
      for (let i = 0; i < n; i++) {
        const count = bodyCount(paramValue(this.params, "N", i, j));
        const bodies = liveBodies(this.pos, this.vel, this._base(i, j), count);
        const value = which === "entropy" ? massEntropy(bodies) : massSpread(bodies);
        this.metric[s] = value;
        s += 1;
        if (value === value) {
          if (value < min) min = value;
          if (value > max) max = value;
        }
      }
    }
    if (!Number.isFinite(min)) min = 0;
    if (!Number.isFinite(max)) max = min;
    return { min, max };
  }

  systemState(i, j) {
    const { n, j0, j1, softening } = this.params;
    if (i < 0 || j < j0 || i >= n || j >= j1) return null;
    const count = bodyCount(paramValue(this.params, "N", i, j));
    const bodies = liveBodies(this.pos, this.vel, this._base(i, j), count);
    return {
      i,
      j,
      time: this.time,
      bodies,
      spread: massSpread(bodies),
      entropy: massEntropy(bodies),
      energy: energyOf(bodies, softening),
      softening,
    };
  }
}
