import {
  BODY_CAP,
  DENSITY,
  NBodyEnsemble,
  angularMomentumZ,
  bodyCount,
  bodyRadius,
  defaultParams,
  energyOf,
  initBodies,
  massEntropy,
  gpuSideCap,
  massSpread,
  momentumOf,
  normalizeParams,
  paramValue,
  resolveMerges,
  seed32,
  pairStepLimit,
  stepBodies,
} from "../js/nbody.js";

let failed = 0;
let passed = 0;

function assert(cond, msg) {
  if (cond) {
    passed += 1;
    console.log(`  ok  ${msg}`);
  } else {
    failed += 1;
    console.error(`  FAIL  ${msg}`);
  }
}

function almost(a, b, eps, msg) {
  const d = Math.abs(a - b);
  assert(d <= eps, `${msg} (got ${a}, expected ${b}, |Δ|=${d})`);
}

function sameBody(a, b, eps = 0) {
  return (
    Math.abs(a.x - b.x) <= eps &&
    Math.abs(a.y - b.y) <= eps &&
    Math.abs(a.z - b.z) <= eps &&
    Math.abs(a.vx - b.vx) <= eps &&
    Math.abs(a.vy - b.vy) <= eps &&
    Math.abs(a.vz - b.vz) <= eps &&
    Math.abs(a.m - b.m) <= eps
  );
}

function cloudParams(extra = {}) {
  return normalizeParams(null, {
    n: 8,
    seed: 1,
    axisX: "r",
    axisY: "spin",
    fixed: {
      N: 12,
      mass_mu: 1,
      mass_sigma: 0.25,
      r: 1.2,
      vel_mag_mu: 0.3,
      vel_mag_sigma: 0.1,
      spin: 0,
    },
    range: {
      r: { min: 0.25, max: 2.5 },
      spin: { min: -1, max: 1 },
    },
    ...extra,
  });
}

console.log("seed and sampling");
{
  const params = cloudParams();
  const a = initBodies(params, 3, 4);
  const b = initBodies(params, 3, 4);
  assert(a.length === b.length && a.every((body, i) => sameBody(body, b[i])), "one seed reproduces the cloud");
  const other = initBodies(cloudParams({ seed: 2 }), 3, 4);
  assert(other.some((body, i) => !sameBody(body, a[i])), "a different seed draws a different cloud");

  const left = initBodies(params, 0, 0);
  const right = initBodies(params, 5, 7);
  const rLeft = paramValue(params, "r", 0, 0);
  const rRight = paramValue(params, "r", 5, 7);
  const spinLeft = paramValue(params, "spin", 0, 0);
  const spinRight = paramValue(params, "spin", 5, 7);
  assert(rLeft !== rRight && spinLeft !== spinRight, "the two pixels sit on different axis values");
  assert(
    left.length === right.length &&
      left.every((body, k) => {
        const otherBody = right[k];
        const vx = body.vx + spinLeft * body.y;
        const vy = body.vy - spinLeft * body.x;
        const ovx = otherBody.vx + spinRight * otherBody.y;
        const ovy = otherBody.vy - spinRight * otherBody.x;
        return (
          body.m === otherBody.m &&
          Math.abs(body.x / rLeft - otherBody.x / rRight) <= 1e-12 &&
          Math.abs(body.y / rLeft - otherBody.y / rRight) <= 1e-12 &&
          Math.abs(body.z / rLeft - otherBody.z / rRight) <= 1e-12 &&
          Math.abs(vx - ovx) <= 1e-12 &&
          Math.abs(vy - ovy) <= 1e-12 &&
          Math.abs(body.vz - otherBody.vz) <= 1e-12
        );
      }),
    "two pixels share masses, directions, and random velocities",
  );

  const heavier = cloudParams({ fixed: { ...params.fixed, mass_mu: 3 } });
  const heavy = initBodies(heavier, 0, 0);
  const heavyFar = initBodies(heavier, 5, 7);
  assert(left.some((body, k) => Math.abs(body.m - heavy[k].m) > 1e-9), "a different mass mean changes the mass");
  assert(
    left.every(
      (body, k) =>
        Math.abs(body.x - heavy[k].x) <= 1e-12 &&
        Math.abs(body.y - heavy[k].y) <= 1e-12 &&
        Math.abs(body.z - heavy[k].z) <= 1e-12 &&
        Math.abs(body.vx - heavy[k].vx) <= 1e-12 &&
        Math.abs(body.vy - heavy[k].vy) <= 1e-12 &&
        Math.abs(body.vz - heavy[k].vz) <= 1e-12,
    ),
    "a different mass mean keeps the shared direction",
  );
  assert(
    heavy.every((body, k) => body.m === heavyFar[k].m),
    "the new mass mean is still shared across pixels",
  );

  const radius = paramValue(params, "r", 3, 4);
  for (const body of a) {
    assert(Math.hypot(body.x, body.y, body.z) <= radius + 1e-12, "every body starts inside the ball");
    assert(body.m >= 0, "drawn mass is non-negative");
  }

  const pinned = cloudParams({
    axisX: "r",
    axisY: "N",
    fixed: {
      N: 10,
      mass_mu: 1.5,
      mass_sigma: 0,
      r: 1,
      vel_mag_mu: 0.4,
      vel_mag_sigma: 0,
      spin: 0,
    },
  });
  for (const body of initBodies(pinned, 1, 2)) {
    almost(body.m, 1.5, 1e-12, "zero mass sigma sits on the mean");
    almost(Math.hypot(body.vx, body.vy, body.vz), 0.4, 1e-9, "zero speed sigma sits on the mean");
  }

  const rejected = cloudParams({
    fixed: {
      N: 24,
      mass_mu: 0,
      mass_sigma: 1,
      r: 1,
      vel_mag_mu: 0,
      vel_mag_sigma: 1,
      spin: 0,
    },
  });
  let sawMass = false;
  for (let j = 0; j < 4; j++) {
    for (const body of initBodies(rejected, 2, j)) {
      assert(body.m >= 0, "a normal centered at 0 still yields a non-negative mass");
      assert(Math.hypot(body.vx, body.vy, body.vz) >= 0, "a redrawn speed stays non-negative");
      if (body.m > 0) sawMass = true;
    }
  }
  assert(sawMass, "rejection still accepts some positive draws");

  const wide = cloudParams({ fixed: { ...cloudParams().fixed, N: 20 } });
  const narrow = cloudParams({ fixed: { ...cloudParams().fixed, N: 10 } });
  const first = initBodies(wide, 5, 6);
  const second = initBodies(narrow, 5, 6);
  assert(first.length === 20 && second.length === 10, "N rounds to the requested count");
  assert(
    second.every((body, i) => sameBody(body, first[i])),
    "a larger N keeps the smaller run as a prefix",
  );
}

console.log("spin, spread, entropy");
{
  const spinFixed = {
    axisX: "r",
    axisY: "N",
    fixed: {
      N: 12,
      mass_mu: 1,
      mass_sigma: 0.25,
      r: 1.2,
      vel_mag_mu: 0.3,
      vel_mag_sigma: 0.1,
      spin: 0,
    },
  };
  const still = cloudParams(spinFixed);
  const spinning = cloudParams({
    ...spinFixed,
    fixed: { ...spinFixed.fixed, spin: 0.7 },
  });
  const calm = initBodies(still, 2, 3);
  const turned = initBodies(spinning, 2, 3);
  const extra = turned.reduce((sum, body, i) => {
    const calmBody = calm[i];
    return sum + body.m * 0.7 * (calmBody.x * calmBody.x + calmBody.y * calmBody.y);
  }, 0);
  almost(
    angularMomentumZ(turned) - angularMomentumZ(calm),
    extra,
    1e-9,
    "positive spin adds Lz = ω Σ m (x² + y²)",
  );
  assert(angularMomentumZ(turned) > angularMomentumZ(calm), "positive spin raises total Lz");

  const placed = [
    { x: 1, y: 0, z: 0, m: 1, vx: 0, vy: 0, vz: 0 },
    { x: -1, y: 0, z: 0, m: 3, vx: 0, vy: 0, vz: 0 },
  ];
  const cx = (1 * 1 + 3 * -1) / 4;
  const rms = Math.sqrt((1 * (1 - cx) ** 2 + 3 * (-1 - cx) ** 2) / 4);
  almost(massSpread(placed), rms, 1e-12, "spread is the mass-weighted RMS");
  assert(Number.isNaN(massSpread([{ x: 0, y: 0, z: 0, m: 0 }])), "no mass has no spread");

  const one = [
    { m: 5, x: 0, y: 0, z: 0 },
    { m: 0, x: 4, y: 0, z: 0 },
  ];
  almost(massEntropy(one), 0, 1e-12, "one body holding the mass has entropy 0");
  const even = [{ m: 1 }, { m: 1 }, { m: 1 }, { m: 1 }];
  almost(massEntropy(even), 0, 1e-12, "equal masses in one integer bin score 0");
  const spreadBins = [{ m: 0.5 }, { m: 1.5 }, { m: 2.5 }, { m: 3.5 }];
  almost(massEntropy(spreadBins), Math.log(4), 1e-12, "one body in each of four bins scores ln 4");
  almost(massEntropy([{ m: 1.2 }, { m: 1.8 }]), 0, 1e-12, "masses inside one integer interval score 0");
  almost(massEntropy([{ m: 0.9 }, { m: 1.1 }]), Math.log(2), 1e-12, "masses on either side of 1 score ln 2");
  almost(massEntropy([{ m: 2 }, { m: 2.5 }]), 0, 1e-12, "a mass of 2 shares the bin that starts at 2");
  almost(massEntropy([{ m: 1.9 }, { m: 2.5 }]), Math.log(2), 1e-12, "a mass of 1.9 is outside the bin that starts at 2");
  const uneven = [{ m: 1.1 }, { m: 1.2 }, { m: 1.4 }, { m: 5.2 }];
  assert(massEntropy(uneven) < Math.log(2), "an uneven occupancy scores below ln 2");
  const moved = uneven.map((body, i) => ({ ...body, x: i * 10, y: -i, z: i }));
  almost(massEntropy(moved), massEntropy(uneven), 0, "entropy ignores position");
  assert(Number.isNaN(massEntropy([{ m: 0 }, { m: 0 }])), "no mass has no entropy");
}

console.log("collisions and leapfrog");
{
  const unit = bodyRadius(1);
  almost(unit, Math.cbrt(3 / (4 * Math.PI * DENSITY)), 1e-12, "radius follows the fixed density");
  almost(bodyRadius(8), 2 * unit, 1e-12, "eight times the mass doubles the radius");
  assert(bodyRadius(0) === 0, "a massless slot has no radius");

  const pair = [
    { x: 0, y: 0, z: 0, vx: 1, vy: 0, vz: 0, m: 2 },
    { x: unit, y: 0, z: 0, vx: -1, vy: 2, vz: 0, m: 2 },
  ];
  const before = momentumOf(pair);
  resolveMerges(pair);
  const after = momentumOf(pair);
  almost(after.px, before.px, 1e-12, "a merger keeps px");
  almost(after.py, before.py, 1e-12, "a merger keeps py");
  almost(after.pz, before.pz, 1e-12, "a merger keeps pz");
  almost(pair[0].m, 4, 1e-12, "the lower index keeps the combined mass");
  assert(pair[1].m === 0 && pair[1].vx === 0 && pair[1].vy === 0, "the absorbed body is retired");
  almost(pair[0].x, unit / 2, 1e-12, "the survivor sits at the center of mass");

  const apart = [
    { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, m: 1 },
    { x: unit * 3, y: 0, z: 0, vx: 0.2, vy: 0, vz: 0, m: 1 },
  ];
  resolveMerges(apart);
  assert(apart[0].m === 1 && apart[1].m === 1, "separated bodies do not merge");

  const reach = unit * 1.15;
  const chain = [
    { x: 0, y: 0, z: 0, vx: 1, vy: 0, vz: 0, m: 1 },
    { x: 0, y: 0, z: 0, vx: -1, vy: 0, vz: 0, m: 1 },
    { x: reach, y: 0, z: 0, vx: 0, vy: 0, vz: 4, m: 0.001 },
  ];
  const touch = unit + bodyRadius(0.001);
  assert(reach > touch, "the third body starts outside both progenitors");
  assert(reach < bodyRadius(2) + bodyRadius(0.001), "the merged sphere reaches the third body");
  const chainMom = momentumOf(chain);
  resolveMerges(chain);
  almost(chain[0].m, 2.001, 1e-12, "a grown sphere absorbs the next body");
  assert(chain[1].m === 0 && chain[2].m === 0, "the rest of the chain is absorbed");
  almost(momentumOf(chain).px, chainMom.px, 1e-9, "the chain merger keeps momentum");

  const orbit = [
    { x: -0.6, y: 0, z: 0, vx: 0, vy: 0.2, vz: 0, m: 1 },
    { x: 0.6, y: 0, z: 0, vx: 0, vy: -0.2, vz: 0, m: 1 },
  ];
  assert(1.2 > bodyRadius(1) * 2, "the leapfrog pair starts separated");
  const v0 = momentumOf(orbit);
  stepBodies(orbit, 0.002, 40, 0.05);
  const v1 = momentumOf(orbit);
  almost(v1.vx, v0.vx, 1e-6, "leapfrog keeps barycenter vx");
  almost(v1.vy, v0.vy, 1e-6, "leapfrog keeps barycenter vy");
  almost(v1.vz, v0.vz, 1e-6, "leapfrog keeps barycenter vz");
  assert(energyOf(orbit, 0.05).total < 0, "the bound pair has negative energy");
}

console.log("ensemble");
{
  assert(bodyCount(2.5) === 3, "half rounds away from zero");
  assert(bodyCount(-4) === 2 && bodyCount(BODY_CAP + 1) === BODY_CAP, "body count stays inside 2…BODY_CAP");
  assert(bodyCount(80) === 80 && bodyCount(100) === 100, "a count above 64 is kept");
  assert(gpuSideCap(16) === 1024, "16 slots fit a side of 1024 in a 16384 texture");
  assert(gpuSideCap(32) === 512, "32 slots fit a side of 512");
  assert(gpuSideCap(48) === 341, "48 slots fit a side of 341");
  assert(gpuSideCap(64) === 256, "64 slots fit a side of 256");
  assert(gpuSideCap(128) === 128, "128 slots reach a side of 128");
  assert(gpuSideCap(256) === 64, "256 slots reach a side of 64");
  assert(gpuSideCap(BODY_CAP) === Math.floor(16384 / BODY_CAP), "the full cap reaches floor(16384 / cap)");
  assert(gpuSideCap(16, 8192) === 512, "a smaller texture edge lowers the side");
  assert(gpuSideCap(2, 16384) === 8192, "the side also stays inside the texture edge");
  assert(seed32(-1) === 4294967295 && seed32("nope") === 1, "seed is a 32-bit integer");

  const params = normalizeParams(null, {
    n: 4,
    seed: 7,
    axisX: "mass_mu",
    axisY: "spin",
    fixed: { N: 6, mass_sigma: -1, vel_mag_sigma: 0.05 },
    range: { mass_sigma: { min: -2, max: 0.5 }, spin: { min: -1, max: 1 }, mass_mu: { min: 0.2, max: 3 } },
  });
  assert(params.fixed.mass_sigma === 0, "a negative mass sigma is clamped");
  assert(params.range.mass_sigma.min === 0, "a negative sigma bound is clamped");
  const top = paramValue(params, "spin", 0, 0);
  const bottom = paramValue(params, "spin", 0, 7);
  assert(top > bottom, "the top row is the high vertical value");

  const ensemble = new NBodyEnsemble({ n: 8, seed: 3, axisX: "r", axisY: "spin" });
  assert(ensemble.count === 64, "an 8×8 ensemble has 64 systems");
  const state = ensemble.systemState(7, 2);
  assert(state.bodies.length === 16, "the default cloud has 16 slots");
  assert(Number.isFinite(state.spread) && state.spread > 0, "the initial spread is finite");
  assert(Number.isFinite(state.entropy) && state.entropy > 0, "the initial entropy is finite");
  const v0 = momentumOf(state.bodies);
  ensemble.step(0.004, 8);
  const later = ensemble.systemState(7, 2);
  const v1 = momentumOf(later.bodies);
  almost(v1.vx, v0.vx, 1e-5, "the ensemble keeps barycenter vx");
  almost(v1.vy, v0.vy, 1e-5, "the ensemble keeps barycenter vy");
  almost(v1.vz, v0.vz, 1e-5, "the ensemble keeps barycenter vz");
  const range = ensemble.computeMetric("entropy");
  assert(range.max >= range.min, "entropy reduction has a span");
  assert(ensemble.metric.length === 64, "the metric covers the grid");

  const wide = new NBodyEnsemble({
    n: 8,
    seed: 11,
    axisX: "r",
    axisY: "spin",
    j0: 0,
    j1: 1,
    fixed: { N: 80 },
  });
  const before = wide.systemState(0, 0);
  assert(before.bodies.length === 80, "an 80-body cloud keeps every slot");
  const mom0 = momentumOf(before.bodies);
  wide.step(0.004, 4);
  const mom1 = momentumOf(wide.systemState(0, 0).bodies);
  almost(mom1.vx, mom0.vx, 1e-5, "an 80-body cloud keeps barycenter vx");
  almost(mom1.vy, mom0.vy, 1e-5, "an 80-body cloud keeps barycenter vy");
  almost(mom1.vz, mom0.vz, 1e-5, "an 80-body cloud keeps barycenter vz");

  const at80 = initBodies(normalizeParams(null, { seed: 11, fixed: { N: 80 } }), 3, 4);
  const at96 = initBodies(normalizeParams(null, { seed: 11, fixed: { N: 96 } }), 3, 4);
  for (const key of ["x", "y", "z", "vx", "vy", "vz", "m"]) {
    almost(at80[70][key], at96[70][key], 0, `body 70 keeps ${key} when the count grows`);
  }
}

console.log("adaptive");
{
  const clock = new NBodyEnsemble({ n: 8, seed: 1, axisX: "r", axisY: "spin" });
  clock.step(0.008, 3, true);
  almost(clock.time, 0.024, 0, "the adaptive clock equals the requested time");

  const plantFar = () => [
    { x: -5, y: 0, z: 0, vx: 0, vy: 0, vz: 0, m: 1 },
    { x: 5, y: 0, z: 0, vx: 0, vy: 0, vz: 0, m: 1 },
  ];
  const farFixed = plantFar();
  const farAdapt = plantFar();
  stepBodies(farFixed, 0.008, 1, 0.05, false);
  stepBodies(farAdapt, 0.008, 1, 0.05, true);
  assert(
    sameBody(farAdapt[0], farFixed[0], 1e-12) && sameBody(farAdapt[1], farFixed[1], 1e-12),
    "a wide pair moves the same amount as one fixed step",
  );

  const positiveRadius = (bodies) => {
    let radius = 0;
    for (const body of bodies) {
      if (!(body.m > 0)) continue;
      radius = Math.max(radius, Math.hypot(body.x, body.y, body.z));
    }
    return radius;
  };
  const plantTight = () => [
    { x: -0.0005, y: 0, z: 0, vx: 0, vy: 0, vz: 0, m: 1 },
    { x: 0.0005, y: 0, z: 0, vx: 0, vy: 0, vz: 0, m: 1 },
  ];
  const tightFixed = plantTight();
  const tightAdapt = plantTight();
  stepBodies(tightFixed, 0.008, 1, 0.001, false);
  stepBodies(tightAdapt, 0.008, 1, 0.001, true);
  const fixedSpan = positiveRadius(tightFixed);
  const adaptSpan = positiveRadius(tightAdapt);
  assert(fixedSpan > 1, `the fixed step leaves the softening core (span ${fixedSpan})`);
  assert(adaptSpan < 0.05, `the adaptive step keeps the close pair near its start (span ${adaptSpan})`);
  assert(
    tightAdapt.every((body) => Number.isFinite(body.x) && Number.isFinite(body.vx)),
    "the adaptive close passage stays finite",
  );

  const orbit = [
    { x: -0.6, y: 0, z: 0, vx: 0, vy: 0.2, vz: 0, m: 1 },
    { x: 0.6, y: 0, z: 0, vx: 0, vy: -0.2, vz: 0, m: 1 },
  ];
  const before = momentumOf(orbit);
  stepBodies(orbit, 0.002, 40, 0.05, true);
  const after = momentumOf(orbit);
  almost(after.vx, before.vx, 1e-6, "the adaptive step keeps barycenter vx");
  almost(after.vy, before.vy, 1e-6, "the adaptive step keeps barycenter vy");
  almost(after.vz, before.vz, 1e-6, "the adaptive step keeps barycenter vz");

  const ghostLimit = pairStepLimit(1e-5, 0, 0, -1e6, 0, 0, 1, 0, 0.05 * 0.05);
  assert(ghostLimit > 1e10, "a zero-mass body does not set the pair limit");
  const plantGhost = () => [
    { x: -5, y: 0, z: 0, vx: 0, vy: 0, vz: 0, m: 1 },
    { x: 5, y: 0, z: 0, vx: 0, vy: 0, vz: 0, m: 1 },
    { x: 5.00001, y: 0, z: 0, vx: -1e6, vy: 0, vz: 0, m: 0 },
  ];
  const ghostFixed = plantGhost();
  const ghostAdapt = plantGhost();
  stepBodies(ghostFixed, 0.008, 1, 0.05, false);
  stepBodies(ghostAdapt, 0.008, 1, 0.05, true);
  assert(
    sameBody(ghostAdapt[0], ghostFixed[0], 1e-9) && sameBody(ghostAdapt[1], ghostFixed[1], 1e-9),
    "a zero-mass body does not shorten the step",
  );
}

if (failed) {
  console.error(`\n${failed} failed, ${passed} passed`);
  process.exit(1);
}
console.log(`\n${passed} passed`);
