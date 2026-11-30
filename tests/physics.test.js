import { ADAPTIVE_ETA, Ensemble, ThreeBody, cmSpeed, pairStepLimit } from "../js/ensemble.js";
import { GPU_MAX_N, allocationSizes } from "../js/gpu-ensemble.js";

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

function momentum(sys) {
  let px = 0;
  let py = 0;
  for (let i = 0; i < 3; i++) {
    px += sys.vx[i];
    py += sys.vy[i];
  }
  return { px, py };
}

console.log("initial conditions");
{
  const e = new Ensemble({ n: 8, speed: 0.7, G: 1, mass: 1, spacing: 1, softening: 0.05 });
  assert(e.count === 64, "8×8 ensemble has 64 systems");
  const { theta, phi } = e.anglesAt(0, 7);
  assert(theta > 0 && theta < Math.PI / 4, "left column is near θ = 0");
  assert(phi > 0 && phi < Math.PI / 4, "bottom row is near φ = 0");

  for (let s = 0; s < e.count; s++) {
    const i = s * 3;
    if (e.px[i] !== -1 || e.px[i + 1] !== 0 || e.px[i + 2] !== 1) {
      assert(false, "bodies start at x = −1, 0, +1");
      break;
    }
    if (e.vx[i] !== 0 || e.vy[i] !== 0) {
      assert(false, "leftmost body starts at rest");
      break;
    }
    if (s === e.count - 1) {
      assert(true, "bodies start at x = −1, 0, +1");
      assert(true, "leftmost body starts at rest");
    }
  }

  const mid = e.systemState(4, 4);
  const v1 = Math.hypot(mid.bodies[1].vx, mid.bodies[1].vy);
  const v2 = Math.hypot(mid.bodies[2].vx, mid.bodies[2].vy);
  almost(v1, 0.7, 1e-6, "middle body speed is V");
  almost(v2, 0.7, 1e-6, "right body speed is V");
}

console.log("barycenter coasts; |R_cm| matches the two-angle formula");
{
  const speed = 0.8;
  const e = new Ensemble({ n: 12, speed, G: 1, mass: 1, spacing: 1, softening: 0.04 });
  const dt = 0.005;
  e.step(dt, 400);
  e.computeMetric("cm");

  let maxNumerical = 0;
  let maxMetric = 0;
  for (let j = 0; j < e.params.n; j++) {
    for (let i = 0; i < e.params.n; i++) {
      const { theta, phi } = e.anglesAt(i, j);
      const base = (j * e.params.n + i) * 3;
      const cx = (e.px[base] + e.px[base + 1] + e.px[base + 2]) / 3;
      const cy = (e.py[base] + e.py[base + 1] + e.py[base + 2]) / 3;
      const want = e.analyticCmDistance(i, j);
      const classic = ((2 * speed) / 3) * Math.abs(Math.cos((theta - phi) / 2)) * e.time;
      maxNumerical = Math.max(maxNumerical, Math.abs(Math.hypot(cx, cy) - want));
      maxMetric = Math.max(maxMetric, Math.abs(e.metric[j * e.params.n + i] - want));
      maxMetric = Math.max(maxMetric, Math.abs(want - classic));
    }
  }
  assert(maxNumerical < 1e-4, `integrated barycenter matches the formula (max ${maxNumerical})`);
  assert(maxMetric < 1e-5, `cm color uses the analytic formula (max ${maxMetric})`);

  const aligned = cmSpeed(0, 0, speed, 0, speed, 0) * e.time;
  const opposed = cmSpeed(0, 0, speed, 0, speed, Math.PI) * e.time;
  almost(aligned, ((2 * speed) / 3) * e.time, 1e-12, "θ = φ = 0 ⇒ |v_cm| = 2V/3");
  almost(opposed, 0, 1e-12, "θ = 0, φ = π ⇒ |v_cm| = 0");
}

console.log("body 2 speed against G: momentum coasts, and G scales the force");
{
  const spec = {
    n: 8,
    axisX: "v2",
    axisY: "G",
    fixed: { v1: 0.2, v3: 0.5, a1: 0.3, a2: 1.1, a3: 2.4, softening: 0.05 },
    range: {
      v2: { min: 0.2, max: 1.5 },
      G: { min: 0.25, max: 3 },
    },
    mass: 1,
    spacing: 1,
  };
  const e = new Ensemble(spec);
  const i = 3;
  const j = 6;
  const probe = new ThreeBody({
    G: e.valueAt("G", i, j),
    softening: e.valueAt("softening", i, j),
    mass: 1,
    spacing: 1,
    speed: 0,
  });
  probe.setAngles(0, 0);
  const base = (j * e.params.n + i) * 3;
  almost(e.ax[base], probe.ax[0], 1e-6, "cell acceleration uses that cell's G");
  almost(e.ay[base], probe.ay[0], 1e-6, "cell acceleration uses that cell's G (y)");

  const coast = (ii, jj) => e.analyticCmDistance(ii, jj, 1);
  almost(coast(i, 0), coast(i, e.params.n - 1), 1e-12, "G axis does not change |v_cm|");
  assert(Math.abs(coast(0, j) - coast(e.params.n - 1, j)) > 1e-3, "body 2 speed axis changes |v_cm|");
  const expectSpeed = cmSpeed(
    e.valueAt("v1", i, j),
    e.valueAt("a1", i, j),
    e.valueAt("v2", i, j),
    e.valueAt("a2", i, j),
    e.valueAt("v3", i, j),
    e.valueAt("a3", i, j),
  );
  almost(coast(i, j), expectSpeed, 1e-12, "|v_cm| is |v1+v2+v3|/3");

  e.step(0.004, 200);
  let maxNumerical = 0;
  for (let jj = 0; jj < e.params.n; jj++) {
    for (let ii = 0; ii < e.params.n; ii++) {
      const b = (jj * e.params.n + ii) * 3;
      const cx = (e.px[b] + e.px[b + 1] + e.px[b + 2]) / 3;
      const cy = (e.py[b] + e.py[b + 1] + e.py[b + 2]) / 3;
      maxNumerical = Math.max(maxNumerical, Math.abs(Math.hypot(cx, cy) - e.analyticCmDistance(ii, jj)));
    }
  }
  assert(maxNumerical < 1e-4, `integrated barycenter matches the momentum (max ${maxNumerical})`);

  const band = new Ensemble({ ...spec, j0: 4, j1: 8 });
  band.step(0.004, 200);
  let maxBand = 0;
  for (let jj = 4; jj < 8; jj++) {
    for (let ii = 0; ii < 8; ii++) {
      const a = (jj * 8 + ii) * 3;
      const b = ((jj - 4) * 8 + ii) * 3;
      maxBand = Math.max(maxBand, Math.abs(e.px[a] - band.px[b]), Math.abs(e.ax[a] - band.ax[b]));
    }
  }
  assert(maxBand < 1e-5, `a G-axis row band matches the full grid (max |Δ| ${maxBand})`);

  const soft = new Ensemble({
    n: 8,
    axisY: "softening",
    range: { softening: { min: 0.01, max: 0.18 } },
    speed: 0.7,
    G: 1.2,
    mass: 1,
    spacing: 1,
  });
  const softProbe = new ThreeBody({
    G: soft.valueAt("G", 1, 2),
    softening: soft.valueAt("softening", 1, 2),
    mass: 1,
    spacing: 1,
    speed: 0,
  });
  softProbe.setAngles(0, 0);
  almost(soft.ax[(2 * 8 + 1) * 3], softProbe.ax[0], 1e-6, "cell acceleration uses that cell's softening");

  const named = new Ensemble({
    n: 8,
    speed: 0.9,
    fixed: { v2: 0.3 },
    G: 1.5,
    mass: 1,
    spacing: 1,
    softening: 0.05,
  });
  almost(named.valueAt("v2", 0, 0), 0.3, 1e-12, "an explicit body 2 speed is kept");
  almost(named.valueAt("v3", 0, 0), 0.9, 1e-12, "body 3 speed takes the legacy speed");
  almost(named.valueAt("v1", 0, 0), 0, 1e-12, "body 1 stays at rest");
  almost(named.params.G, 1.5, 1e-12, "top-level G fills the fixed value");
}

console.log("momentum conserved; energy stays bounded");
{
  const sys = new ThreeBody({ speed: 0.6, G: 1, mass: 1, spacing: 1, softening: 0.05 });
  sys.setAngles(0.7, 2.2);
  const p0 = momentum(sys);
  const e0 = sys.energy().total;
  sys.step(0.004, 2500);
  const p1 = momentum(sys);
  const e1 = sys.energy().total;
  almost(p1.px, p0.px, 1e-8, "px conserved");
  almost(p1.py, p0.py, 1e-8, "py conserved");
  const rel = Math.abs(e1 - e0) / Math.max(1, Math.abs(e0));
  assert(rel < 0.05, `energy drift under 5% (relative ${rel.toExponential(2)})`);
}

console.log("spread metric is not a function of |θ − φ| alone");
{
  const e = new Ensemble({ n: 16, speed: 0.7, G: 1, mass: 1, spacing: 1, softening: 0.05 });
  e.step(0.006, 500);
  e.computeMetric("spread");

  // θ − φ is constant along diagonals i + j = const, so compare two
  // systems that share a net-momentum class but a different orientation.
  const pairs = [
    [2, 6],
    [5, 3],
    [7, 1],
  ];
  const spreads = pairs.map(([i, j]) => e.metric[j * e.params.n + i]);
  const maxDiff = Math.max(...spreads) - Math.min(...spreads);
  assert(maxDiff > 0.05, `spread varies at equal θ−φ (max Δ ${maxDiff.toFixed(3)})`);
}

console.log("polar angle of each body, distinct from the velocity angles");
{
  const e = new Ensemble({ n: 8, speed: 0.7, G: 1, mass: 1, spacing: 1, softening: 0.05 });
  e.computeMetric("theta1");
  let theta1err = 0;
  let confused = 0;
  for (let j = 0; j < e.params.n; j++) {
    for (let i = 0; i < e.params.n; i++) {
      const s = j * e.params.n + i;
      theta1err = Math.max(theta1err, Math.abs(e.metric[s] - Math.PI));
      const { theta } = e.anglesAt(i, j);
      if (Math.abs(e.metric[s] - theta) < 0.2) confused += 1;
    }
  }
  assert(theta1err < 1e-5, `body 1 starts on the −x axis (max |Δ| ${theta1err})`);
  assert(confused === 0, "body 1 polar θ is not the velocity angle θ");

  e.computeMetric("theta3");
  let theta3err = 0;
  for (let s = 0; s < e.count; s++) theta3err = Math.max(theta3err, Math.abs(e.metric[s]));
  assert(theta3err < 1e-5, "body 3 starts on the +x axis");

  e.computeMetric("theta2");
  let undefinedCount = 0;
  for (let s = 0; s < e.count; s++) {
    if (!Number.isFinite(e.metric[s])) undefinedCount += 1;
  }
  assert(undefinedCount === e.count, "body 2 starts at the origin, so polar θ is undefined");

  const s0 = 0;
  e.px[s0 * 3 + 1] = 0;
  e.py[s0 * 3 + 1] = 2;
  e.computeMetric("theta2");
  almost(e.metric[s0], Math.PI / 2, 1e-5, "body 2 on the +y axis has polar θ = π/2");

  e.px[s0 * 3 + 1] = -2;
  e.py[s0 * 3 + 1] = -2;
  e.computeMetric("theta2");
  almost(e.metric[s0], (-3 * Math.PI) / 4, 1e-5, "body 2 in the third quadrant has polar θ = −3π/4");

  e.px[s0 * 3 + 1] = 0;
  e.py[s0 * 3 + 1] = 0;
  e.computeMetric("theta2");
  assert(!Number.isFinite(e.metric[s0]), "polar θ is undefined when the body is on the origin");

  e.reset();
  e.step(0.006, 400);
  for (const [kind, body] of [
    ["theta1", 0],
    ["theta2", 1],
    ["theta3", 2],
  ]) {
    e.computeMetric(kind);
    let maxErr = 0;
    let compared = 0;
    for (let s = 0; s < e.count; s++) {
      const x = e.px[s * 3 + body];
      const y = e.py[s * 3 + body];
      if (x === 0 && y === 0) {
        assert(!Number.isFinite(e.metric[s]), `${kind} stays undefined at the origin`);
        continue;
      }
      maxErr = Math.max(maxErr, Math.abs(e.metric[s] - Math.atan2(y, x)));
      compared += 1;
    }
    assert(compared > 0 && maxErr < 1e-5, `${kind} matches atan2 after integration (max |Δ| ${maxErr})`);
  }

  e.computeMetric("theta2");
  let separated = 0;
  for (let j = 0; j < e.params.n; j++) {
    for (let i = 0; i < e.params.n; i++) {
      const { theta } = e.anglesAt(i, j);
      const got = e.metric[j * e.params.n + i];
      if (Number.isFinite(got) && Math.abs(got - theta) > 0.3) separated += 1;
    }
  }
  assert(separated > e.count / 2, `body 2 polar θ diverges from velocity θ (${separated}/${e.count})`);

  e.computeMetric("theta1");
  const saved = Float32Array.from(e.metric);
  for (let s = 0; s < e.count; s++) {
    e.px[s * 3 + 1] = 40;
    e.py[s * 3 + 1] = -12;
    e.px[s * 3 + 2] = 7;
    e.py[s * 3 + 2] = 19;
  }
  e.computeMetric("theta1");
  let drifted = 0;
  for (let s = 0; s < e.count; s++) {
    if (!Object.is(e.metric[s], saved[s])) drifted += 1;
  }
  assert(drifted === 0, "body 1 polar θ does not read the other bodies");
}

console.log("polar angle about the center of mass");
{
  const shared = { n: 4, speed: 0.7, G: 1, mass: 1, spacing: 1, softening: 0.05 };
  const fresh = new Ensemble(shared);
  fresh.computeMetric("theta1cm");
  let leftErr = 0;
  for (let s = 0; s < fresh.count; s++) leftErr = Math.max(leftErr, Math.abs(fresh.metric[s] - Math.PI));
  assert(leftErr < 1e-5, "at the start, body 1's CM angle is π");
  fresh.computeMetric("theta3cm");
  let rightErr = 0;
  for (let s = 0; s < fresh.count; s++) rightErr = Math.max(rightErr, Math.abs(fresh.metric[s]));
  assert(rightErr < 1e-5, "at the start, body 3's CM angle is 0");
  fresh.computeMetric("theta2cm");
  let onCenter = 0;
  for (let s = 0; s < fresh.count; s++) {
    if (!Number.isFinite(fresh.metric[s])) onCenter += 1;
  }
  assert(onCenter === fresh.count, "at the start, body 2 sits on the center of mass");

  const e = new Ensemble(shared);
  const s0 = 0;
  e.px[0] = -1;
  e.py[0] = 0;
  e.px[1] = 0;
  e.py[1] = 1;
  e.px[2] = 1;
  e.py[2] = 0;
  const cx = 0;
  const cy = 1 / 3;
  const expect = [
    Math.atan2(0 - cy, -1 - cx),
    Math.atan2(1 - cy, 0 - cx),
    Math.atan2(0 - cy, 1 - cx),
  ];
  for (const [kind, body] of [
    ["theta1cm", 0],
    ["theta2cm", 1],
    ["theta3cm", 2],
  ]) {
    e.computeMetric(kind);
    almost(e.metric[s0], expect[body], 1e-6, `${kind} matches atan2 about the center`);
  }

  for (let b = 0; b < 3; b++) {
    e.px[b] += 5;
    e.py[b] += -2;
  }
  e.computeMetric("theta1cm");
  almost(e.metric[s0], expect[0], 1e-6, "a translation leaves body 1's CM angle fixed");
  e.computeMetric("theta1");
  almost(e.metric[s0], Math.atan2(e.py[0], e.px[0]), 1e-6, "body 1 origin angle follows the translated position");
  assert(Math.abs(e.metric[s0] - expect[0]) > 0.2, "the translated origin angle differs from the CM angle");

  e.px[0] = 0;
  e.py[0] = 0;
  e.px[1] = 1;
  e.py[1] = 0;
  e.px[2] = -1;
  e.py[2] = 0;
  e.computeMetric("theta1cm");
  assert(!Number.isFinite(e.metric[s0]), "body 1 on the center of mass has no CM angle");
  e.computeMetric("theta2cm");
  almost(e.metric[s0], 0, 1e-6, "body 2 stays finite when body 1 is on the CM");
  e.computeMetric("theta3cm");
  almost(e.metric[s0], Math.PI, 1e-6, "body 3 stays finite when body 1 is on the CM");

  e.px[0] = -1;
  e.py[0] = 0;
  e.px[1] = 0;
  e.py[1] = 1;
  e.px[2] = 1;
  e.py[2] = 0;
  e.computeMetric("theta1");
  const originBefore = e.metric[s0];
  e.computeMetric("theta1cm");
  const cmBefore = e.metric[s0];
  e.px[1] = -2;
  e.py[1] = 2;
  e.px[2] = -2;
  e.py[2] = -2;
  e.computeMetric("theta1");
  assert(Object.is(e.metric[s0], originBefore), "body 1 origin angle does not read the other bodies");
  e.computeMetric("theta1cm");
  assert(Math.abs(e.metric[s0] - cmBefore) > 0.2, "moving the other bodies changes body 1's CM angle");

  e.reset();
  e.step(0.006, 80);
  e.computeMetric("theta1cm");
  let separated = 0;
  let finite = 0;
  for (let j = 0; j < e.params.n; j++) {
    for (let i = 0; i < e.params.n; i++) {
      const got = e.metric[j * e.params.n + i];
      if (!Number.isFinite(got)) continue;
      finite += 1;
      const { theta } = e.anglesAt(i, j);
      if (Math.abs(got - theta) > 0.3) separated += 1;
    }
  }
  assert(
    finite > 0 && separated > finite / 2,
    `body 1 CM angle is not the velocity heading (${separated}/${finite})`,
  );
}

console.log("row bands match a full ensemble");
{
  const shared = { n: 16, speed: 0.7, G: 1, mass: 1, spacing: 1, softening: 0.05 };
  const full = new Ensemble(shared);
  const upper = new Ensemble({ ...shared, j0: 0, j1: 8 });
  const lower = new Ensemble({ ...shared, j0: 8, j1: 16 });
  full.step(0.006, 40);
  upper.step(0.006, 40);
  lower.step(0.006, 40);

  let maxPos = 0;
  for (let j = 0; j < 16; j++) {
    const band = j < 8 ? upper : lower;
    for (let i = 0; i < 16; i++) {
      const a = (j * 16 + i) * 3;
      const b = ((j - band.params.j0) * 16 + i) * 3;
      for (let k = 0; k < 3; k++) {
        maxPos = Math.max(maxPos, Math.abs(full.px[a + k] - band.px[b + k]));
        maxPos = Math.max(maxPos, Math.abs(full.py[a + k] - band.py[b + k]));
      }
    }
  }
  assert(maxPos === 0, `banded positions match the full grid (max |Δ| ${maxPos})`);

  full.computeMetric("theta2");
  upper.computeMetric("theta2");
  lower.computeMetric("theta2");
  let maxMetric = 0;
  let nanMismatch = 0;
  for (let j = 0; j < 16; j++) {
    const band = j < 8 ? upper : lower;
    for (let i = 0; i < 16; i++) {
      const got = band.metric[(j - band.params.j0) * 16 + i];
      const want = full.metric[j * 16 + i];
      if (Number.isNaN(got) !== Number.isNaN(want)) nanMismatch += 1;
      else if (Number.isFinite(got)) maxMetric = Math.max(maxMetric, Math.abs(got - want));
    }
  }
  assert(nanMismatch === 0 && maxMetric === 0, `banded polar θ matches (max |Δ| ${maxMetric}, nan ${nanMismatch})`);
}

console.log("escape basins");
{
  // (0, 0), (10, 0), (11, 0): origin distances 0, 10, 11; CM at x = 7, distances 7, 3, 4.
  const e = new Ensemble({ n: 8, speed: 0.7, G: 1, mass: 1, spacing: 1, softening: 0.05 });
  e.px[0] = 0;
  e.py[0] = 0;
  e.px[1] = 10;
  e.py[1] = 0;
  e.px[2] = 11;
  e.py[2] = 0;
  e.computeMetric("basin");
  assert(e.basin[0] === 2, "origin basin picks the body farthest from the origin");
  almost(e.metric[0], 11, 1e-9, "origin basin distance is |r| of that body");
  e.computeMetric("basinCm");
  assert(e.basin[0] === 0, "CM basin picks the body farthest from the center of mass");
  almost(e.metric[0], 7, 1e-9, "CM basin distance is that body's distance from the CM");
  e.computeMetric("max");
  almost(e.metric[0], 11, 1e-9, "farthest-from-origin stays the origin distance");
}

console.log("dynamic timestep");
{
  const apart = pairStepLimit(1, 0, 10, 0, 1, 0);
  const closing = pairStepLimit(1, 0, -10, 0, 1, 0);
  assert(closing < apart * 0.5, "only an inward radial speed shortens the step");
  almost(pairStepLimit(1, 0, 0.2, 0, -1, 0.01), pairStepLimit(1, 0, 0.2, 0, 1, 0.01), 0, "negative G uses |gm|");
  assert(pairStepLimit(1, 0, 0, 0, 0, 0.01) > 1e19, "no force leaves the step at dt");
  assert(pairStepLimit(0, 0, 0, 0, 1, 0) > 1e19, "zero separation does not produce a NaN limit");
  const wideLimit = ADAPTIVE_ETA * pairStepLimit(1, 0, 0, 0, 1, 0.05 * 0.05);
  assert(wideLimit > 0.008, "a separated pair at moderate ε keeps the slider step");

  const dt = 0.008;
  const fixedBody = new ThreeBody({ speed: 0.7, G: 1, mass: 1, spacing: 1, softening: 0.05 });
  const adaptBody = new ThreeBody({ speed: 0.7, G: 1, mass: 1, spacing: 1, softening: 0.05 });
  fixedBody.setAngles(0.4, 1.2);
  adaptBody.setAngles(0.4, 1.2);
  fixedBody.step(dt, 4);
  adaptBody.step(dt, 4, true);
  let maxWide = 0;
  for (let i = 0; i < 3; i++) {
    maxWide = Math.max(maxWide, Math.abs(fixedBody.px[i] - adaptBody.px[i]));
    maxWide = Math.max(maxWide, Math.abs(fixedBody.py[i] - adaptBody.py[i]));
    maxWide = Math.max(maxWide, Math.abs(fixedBody.vx[i] - adaptBody.vx[i]));
    maxWide = Math.max(maxWide, Math.abs(fixedBody.vy[i] - adaptBody.vy[i]));
  }
  assert(maxWide === 0, `wide pair matches the fixed step (max |Δ| ${maxWide})`);
  assert(adaptBody.time === fixedBody.time, "adaptive time matches the fixed clock");
  almost(adaptBody.time, dt * 4, 0, "adaptive time equals the requested steps");

  const eps = 0.001;
  const plantCore = (sys, soft) => {
    sys.params.G = 1;
    sys.params.mass = 1;
    sys.params.softening = soft;
    const r = soft / Math.SQRT2;
    sys.px[0] = -r / 2;
    sys.py[0] = 0;
    sys.px[1] = r / 2;
    sys.py[1] = 0;
    sys.px[2] = 3;
    sys.py[2] = 0;
    sys.vx.fill(0);
    sys.vy.fill(0);
    sys.time = 0;
    sys._accelerations();
  };
  const blown = new ThreeBody({ G: 1, mass: 1, spacing: 1, softening: eps });
  const held = new ThreeBody({ G: 1, mass: 1, spacing: 1, softening: eps });
  plantCore(blown, eps);
  plantCore(held, eps);
  const e0 = held.energy().total;
  blown.step(dt, 1);
  held.step(dt, 1, true);
  const pair = (sys) => Math.hypot(sys.px[1] - sys.px[0], sys.py[1] - sys.py[0]);
  const radius = (sys) => {
    let m = 0;
    for (let i = 0; i < 3; i++) m = Math.max(m, Math.hypot(sys.px[i], sys.py[i]));
    return m;
  };
  assert(pair(blown) > 1, `fixed step leaves the softening core (separation ${pair(blown)})`);
  assert(pair(held) < 0.05, `adaptive step keeps the close pair (separation ${pair(held)})`);
  assert(radius(blown) > 1, `fixed step sends a body far (radius ${radius(blown)})`);
  assert(radius(held) < 4, `adaptive radii stay put (radius ${radius(held)})`);
  const heldE = held.energy().total;
  assert(
    Number.isFinite(heldE) && Math.abs(heldE - e0) < Math.abs(e0),
    `adaptive energy stays bounded (E0 ${e0}, E ${heldE})`,
  );
  assert(held.time === dt, "adaptive close passage still reports the requested time");

  const gridOpts = { n: 4, speed: 0.7, G: 1, mass: 1, spacing: 1, softening: eps };
  const gridFixed = new Ensemble(gridOpts);
  const gridAdapt = new Ensemble(gridOpts);
  const r = eps / Math.SQRT2;
  for (const e of [gridFixed, gridAdapt]) {
    e.px[0] = -r / 2;
    e.py[0] = 0;
    e.px[1] = r / 2;
    e.py[1] = 0;
    e.px[2] = 3;
    e.py[2] = 0;
    e.vx[0] = e.vy[0] = e.vx[1] = e.vy[1] = e.vx[2] = e.vy[2] = 0;
    e._accelerations();
  }
  gridFixed.step(dt, 1);
  gridAdapt.step(dt, 1, true);
  let ordinary = 0;
  for (let k = 3; k < 6; k++) {
    ordinary = Math.max(ordinary, Math.abs(gridFixed.px[k] - gridAdapt.px[k]));
    ordinary = Math.max(ordinary, Math.abs(gridFixed.py[k] - gridAdapt.py[k]));
    ordinary = Math.max(ordinary, Math.abs(gridFixed.vx[k] - gridAdapt.vx[k]));
    ordinary = Math.max(ordinary, Math.abs(gridFixed.vy[k] - gridAdapt.vy[k]));
  }
  assert(ordinary === 0, `an ordinary cell matches the fixed integrator (max |Δ| ${ordinary})`);
  assert(gridAdapt.time === dt, "ensemble adaptive time equals the requested dt");
  const tightSep = Math.hypot(gridAdapt.px[1] - gridAdapt.px[0], gridAdapt.py[1] - gridAdapt.py[0]);
  const fixedSep = Math.hypot(gridFixed.px[1] - gridFixed.px[0], gridFixed.py[1] - gridFixed.py[0]);
  assert(fixedSep > 1 && tightSep < 0.05, `only the tight cell is rescued (fixed ${fixedSep}, adaptive ${tightSep})`);

  const tiny = new ThreeBody({ G: 1, mass: 1, spacing: 1, softening: 1e-8 });
  plantCore(tiny, 1e-8);
  tiny.step(dt, 1, true);
  assert(tiny.time === dt, "a softening below the budget still lands on the requested time");
  assert(
    tiny.px.every((v) => Number.isFinite(v)) && tiny.py.every((v) => Number.isFinite(v)),
    "a capped step stays finite",
  );
}

console.log("positions are initial data");
{
  const e = new Ensemble({ n: 4, speed: 0.7, G: 1, mass: 1, softening: 0.05 });
  almost(e.px[0], -1, 1e-12, "body 1 starts at x = −1");
  almost(e.py[0], 0, 1e-12, "body 1 starts at y = 0");
  almost(e.px[1], 0, 1e-12, "body 2 starts at the origin");
  almost(e.py[1], 0, 1e-12, "body 2 starts at y = 0");
  almost(e.px[2], 1, 1e-12, "body 3 starts at x = 1");
  almost(e.py[2], 0, 1e-12, "body 3 starts at y = 0");

  const sweep = new Ensemble({
    n: 8,
    axisX: "x1",
    axisY: "y2",
    range: {
      x1: { min: -2, max: 2 },
      y2: { min: -2, max: 2 },
    },
    fixed: { x2: 0.25, y1: 0.1, x3: 1.5, y3: -0.2 },
    spacing: 4,
    speed: 0.7,
    G: 1,
    mass: 1,
    softening: 0.05,
  });
  const i = 1;
  const j = 2;
  const s = (j * 8 + i) * 3;
  const sRight = (j * 8 + (i + 3)) * 3;
  const sDown = ((j + 3) * 8 + i) * 3;
  almost(sweep.px[s], sweep.valueAt("x1", i, j), 1e-12, "pixel stores body 1 x");
  almost(sweep.py[s], 0.1, 1e-6, "body 1 y stays fixed on an x1 axis");
  almost(sweep.px[s + 1], 0.25, 1e-12, "body 2 x stays fixed");
  almost(sweep.py[s + 1], sweep.valueAt("y2", i, j), 1e-12, "pixel stores body 2 y");
  almost(sweep.px[s + 2], 1.5, 1e-12, "an explicit body 3 x wins over spacing");
  almost(sweep.py[s + 2], -0.2, 1e-6, "body 3 y stays fixed");
  assert(sweep.px[s] !== sweep.px[sRight], "a different column has a different body 1 x");
  almost(sweep.py[s + 1], sweep.py[sRight + 1], 1e-12, "body 2 y does not follow the horizontal axis");
  almost(sweep.px[s], sweep.px[sDown], 1e-12, "body 1 x does not follow the vertical axis");
  assert(Math.abs(sweep.py[s + 1] - sweep.py[sDown + 1]) > 1e-3, "body 2 y follows the vertical axis");
  almost(sweep.px[s + 1], sweep.px[sRight + 1], 1e-12, "body 2 x is shared across the row");
  almost(sweep.px[s + 2], sweep.px[sDown + 2], 1e-12, "body 3 x is shared down the column");

  const wide = new Ensemble({ n: 4, spacing: 2, speed: 0.7, G: 1, mass: 1, softening: 0.05 });
  almost(wide.px[0], -2, 1e-12, "spacing sets body 1 x when x1 is absent");
  almost(wide.px[1], 0, 1e-12, "spacing leaves body 2 at the origin");
  almost(wide.py[1], 0, 1e-12, "spacing leaves body 2 y at 0");
  almost(wide.px[2], 2, 1e-12, "spacing sets body 3 x when x3 is absent");
  almost(wide.py[0], 0, 1e-12, "spacing leaves body 1 y at 0");

  const kept = new Ensemble({
    n: 4,
    spacing: 2,
    fixed: { x1: 0.4 },
    speed: 0.7,
    G: 1,
    mass: 1,
    softening: 0.05,
  });
  almost(kept.valueAt("x1", 0, 0), 0.4, 1e-12, "an explicit body 1 x wins over spacing");
  almost(kept.px[0], 0.4, 1e-6, "the grid keeps that explicit body 1 x");
  almost(kept.valueAt("x3", 0, 0), 2, 1e-12, "spacing still fills the unset body 3 x");
  almost(kept.px[2], 2, 1e-12, "the grid stores the spacing-filled body 3 x");
}

console.log("gpu side list");
{
  assert(GPU_MAX_N === 16384, "gpu ceiling is 16384");
  const above = allocationSizes(20000, 16384);
  assert(above.join(",") === "16384,8192,4096,2048,1024,512,256", "a request above the cap starts at the cap, then the floors");
  const six = allocationSizes(6000, 16384);
  assert(six[0] === 6000, "6000 is tried first");
  assert(six[1] === 4096, "the next floor under 6000 is 4096");
  assert(!six.includes(8192), "8192 is not inserted under a 6000 request");
  const eight = allocationSizes(8192, 8192);
  assert(eight[0] === 8192 && !eight.includes(16384), "an 8192 cap does not try 16384");
  const small = allocationSizes(100, 16384);
  assert(small.length === 1 && small[0] === 100, "a side below the first floor is tried alone");
}

console.log("\n" + `${passed} passed, ${failed} failed`);
if (failed > 0) process.exit(1);
