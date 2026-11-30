import { sampleBasin } from "../js/colormaps.js";
import {
  Ensemble,
  PairBody,
  normalizeParams,
  pairCmDistance,
  pairPeriod,
} from "../js/ensemble.js";
import { planarShaders } from "../js/shaders.js";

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

console.log("2-body defaults");
{
  const e = new Ensemble({ bodies: 2, n: 8 });
  assert(e.stride === 2, "pair stride is 2");
  assert(e.params.bodies === 2, "params keep bodies 2");
  assert(e.params.axisX === "a1" && e.params.axisY === "a2", "default axes are a1 and a2");
  assert(e.systemState(0, 0).bodies.length === 2, "a system has two bodies");
  let positions = true;
  let speeds = true;
  for (let s = 0; s < e.count; s++) {
    const i = s * 2;
    if (Math.abs(e.px[i] - -1) > 1e-6 || Math.abs(e.py[i]) > 1e-6) positions = false;
    if (Math.abs(e.px[i + 1] - 1) > 1e-6 || Math.abs(e.py[i + 1]) > 1e-6) positions = false;
    if (Math.abs(Math.hypot(e.vx[i], e.vy[i]) - 0.7) > 1e-6) speeds = false;
    if (Math.abs(Math.hypot(e.vx[i + 1], e.vy[i + 1]) - 0.7) > 1e-6) speeds = false;
  }
  assert(positions, "bodies start at (−1, 0) and (1, 0)");
  assert(speeds, "both speeds are 0.7");
  almost(e.valueAt("x1", 1, 2), -1, 1e-12, "valueAt keeps x1 exactly");
  almost(e.valueAt("x2", 1, 2), 1, 1e-12, "valueAt keeps x2 exactly");
  almost(e.valueAt("v1", 1, 2), 0.7, 1e-12, "valueAt keeps v1 exactly");
}

console.log("3-body path stays the default");
{
  const e = new Ensemble({ n: 8 });
  assert(e.stride === 3, "absent bodies is still stride 3");
  assert(e.params.bodies == null, "3-body params do not grow a bodies field");
  assert(e.systemState(0, 0).bodies.length === 3, "a 3-body system still has three bodies");
  const spaced = normalizeParams(null, { spacing: 2, speed: 0.4 });
  assert(spaced.bodies == null, "3-body normalize does not add bodies");
  assert(spaced.fixed.v1 === 0 && spaced.fixed.v2 === 0.4 && spaced.fixed.v3 === 0.4, "3-body speed still rests body 1");
  assert(spaced.fixed.x1 === -2 && spaced.fixed.x2 === 0 && spaced.fixed.x3 === 2, "3-body spacing still fills x1 and x3");
}

console.log("a1 across changes body 1's heading only");
{
  const n = 16;
  const e = new Ensemble({ bodies: 2, n, axisX: "a1", axisY: "a2" });
  const column = 3;
  const row = 4;
  const a1 = e.valueAt("a1", column, 0);
  const a2 = e.valueAt("a2", 0, row);
  let down = true;
  let across = true;
  for (let j = 0; j < n; j++) {
    if (e.valueAt("a1", column, j) !== a1) down = false;
    if (Math.abs(e.px[(j * n + column) * 2] - -1) > 1e-6) down = false;
    if (Math.abs(e.px[(j * n + column) * 2 + 1] - 1) > 1e-6) down = false;
    if (e.py[(j * n + column) * 2] !== 0 || e.py[(j * n + column) * 2 + 1] !== 0) down = false;
  }
  for (let i = 0; i < n; i++) {
    if (e.valueAt("a2", i, row) !== a2) across = false;
    if (Math.abs(e.px[(row * n + i) * 2] - -1) > 1e-6) across = false;
    if (Math.abs(e.px[(row * n + i) * 2 + 1] - 1) > 1e-6) across = false;
  }
  assert(down, "down a column, body 1's heading and the four coordinates stay put");
  assert(across, "across a row, body 2's heading and the four coordinates stay put");
  assert(e.valueAt("a1", 0, row) < e.valueAt("a1", n - 1, row), "a1 increases left to right");
  assert(e.valueAt("a2", column, 0) > e.valueAt("a2", column, n - 1), "a2 is high at the top");
}

console.log("equal-speed center of mass");
{
  const n = 12;
  const V = 0.7;
  const e = new Ensemble({ bodies: 2, n });
  e.step(0.008, 20);
  e.computeMetric("cm");
  let ok = true;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const a1 = e.valueAt("a1", i, j);
      const a2 = e.valueAt("a2", i, j);
      const want = V * Math.abs(Math.cos((a1 - a2) / 2)) * e.time;
      if (Math.abs(e.analyticCmDistance(i, j) - want) > 1e-12) ok = false;
      if (Math.abs(e.metric[j * n + i] - want) > 1e-6) ok = false;
      if (Math.abs(pairCmDistance(e.params, i, j, e.time) - want) > 1e-12) ok = false;
    }
  }
  assert(ok, "equal-speed |R_cm| is V|cos((α1−α2)/2)| t");
}

console.log("one leapfrog step");
{
  const sys = new PairBody();
  sys.px[0] = -1;
  sys.py[0] = 0;
  sys.px[1] = 1;
  sys.py[1] = 0;
  sys.vx[0] = 0.7;
  sys.vy[0] = 0;
  sys.vx[1] = 0.7;
  sys.vy[1] = 0;
  sys._accelerations();
  const eps = sys.params.softening;
  const dx = sys.px[1] - sys.px[0];
  const dy = sys.py[1] - sys.py[0];
  const inv = 1 / Math.sqrt(dx * dx + dy * dy + eps * eps);
  const k = sys.params.G * sys.params.mass * inv * inv * inv;
  almost(sys.ax[0], k * dx, 1e-12, "body 1 acceleration is k Δx");
  almost(sys.ay[0], k * dy, 1e-12, "body 1 acceleration is k Δy");
  almost(sys.ax[1], -k * dx, 1e-12, "body 2 acceleration is −k Δx");
  almost(sys.ay[1], -k * dy, 1e-12, "body 2 acceleration is −k Δy");

  const dt = 0.01;
  const px = [sys.px[0], sys.px[1]];
  const py = [sys.py[0], sys.py[1]];
  const vx = [sys.vx[0], sys.vx[1]];
  const vy = [sys.vy[0], sys.vy[1]];
  const ax = [sys.ax[0], sys.ax[1]];
  const ay = [sys.ay[0], sys.ay[1]];
  const half = 0.5 * dt;
  for (let b = 0; b < 2; b++) {
    vx[b] += ax[b] * half;
    vy[b] += ay[b] * half;
    px[b] += vx[b] * dt;
    py[b] += vy[b] * dt;
  }
  const ndx = px[1] - px[0];
  const ndy = py[1] - py[0];
  const ninv = 1 / Math.sqrt(ndx * ndx + ndy * ndy + eps * eps);
  const nk = sys.params.G * sys.params.mass * ninv * ninv * ninv;
  ax[0] = nk * ndx;
  ay[0] = nk * ndy;
  ax[1] = -nk * ndx;
  ay[1] = -nk * ndy;
  for (let b = 0; b < 2; b++) {
    vx[b] += ax[b] * half;
    vy[b] += ay[b] * half;
  }
  sys.step(dt, 1, false);
  almost(sys.px[0], px[0], 1e-12, "leapfrog x1");
  almost(sys.py[0], py[0], 1e-12, "leapfrog y1");
  almost(sys.px[1], px[1], 1e-12, "leapfrog x2");
  almost(sys.py[1], py[1], 1e-12, "leapfrog y2");
  almost(sys.vx[0], vx[0], 1e-12, "leapfrog vx1");
  almost(sys.vx[1], vx[1], 1e-12, "leapfrog vx2");
  almost(sys.time, dt, 0, "one step advances the requested time");
}

console.log("spacing and explicit x");
{
  const spaced = normalizeParams(null, { bodies: 2, spacing: 2 });
  assert(spaced.fixed.x1 === -2 && spaced.fixed.x2 === 2, "spacing 2 sets x1 = −2 and x2 = 2");
  assert(spaced.fixed.y1 === 0 && spaced.fixed.y2 === 0, "spacing leaves y alone");
  const kept = normalizeParams(null, { bodies: 2, spacing: 2, fixed: { x1: 0.4 } });
  almost(kept.fixed.x1, 0.4, 0, "explicit x1 wins");
  assert(kept.fixed.x2 === 2, "the unnamed x2 still follows spacing");
  const both = normalizeParams(null, { bodies: 2, speed: 0.4 });
  assert(both.fixed.v1 === 0.4 && both.fixed.v2 === 0.4, "pair speed sets both speeds");
  assert(!Object.prototype.hasOwnProperty.call(both.fixed, "v3"), "pair fixed has no v3");
}

console.log("stored coordinates and basin tie");
{
  const e = new Ensemble({
    bodies: 2,
    n: 8,
    fixed: { x1: 0.4, y1: 0.1, x2: 1, y2: -0.2, v1: 0, v2: 0 },
  });
  almost(e.px[0], 0.4, 1e-6, "Float32 x1");
  almost(e.py[0], 0.1, 1e-6, "Float32 y1");
  almost(e.py[1], -0.2, 1e-6, "Float32 y2");
  almost(e.valueAt("x1", 0, 0), 0.4, 1e-12, "valueAt x1 stays exact");
  almost(e.valueAt("y1", 0, 0), 0.1, 1e-12, "valueAt y1 stays exact");
  almost(e.valueAt("y2", 0, 0), -0.2, 1e-12, "valueAt y2 stays exact");

  const tied = new Ensemble({
    bodies: 2,
    n: 8,
    fixed: { x1: 1, y1: 0, x2: -1, y2: 0, v1: 0, v2: 0 },
  });
  tied.computeMetric("basin");
  assert(tied.basin[0] === 1, "a tie picks body 2");
  const leftFar = new Ensemble({
    bodies: 2,
    n: 8,
    fixed: { x1: 2, y1: 0, x2: 0.5, y2: 0, v1: 0, v2: 0 },
  });
  leftFar.computeMetric("basin");
  assert(leftFar.basin[0] === 0, "the farther left body wins");
}

console.log("adaptive close pair");
{
  const e = new Ensemble({
    bodies: 2,
    n: 8,
    softening: 0.001,
    fixed: {
      x1: 0,
      y1: 0,
      x2: 0.002,
      y2: 0,
      v1: 0,
      v2: 0,
      a1: 0,
      a2: 0,
      G: 1,
      softening: 0.001,
    },
  });
  const dt = 0.008;
  e.step(dt, 4, true);
  almost(e.time, dt * 4, 1e-9, "adaptive pair reaches the requested time");
  assert(e.steps === 4, "the clock counts user steps, not microsteps");
  assert(e.stride === 2 && e.px.length === 8 * 8 * 2, "adaptive does not add a third body");
  assert(e.systemState(3, 3).bodies.length === 2, "sampled state stays a pair");
  let finite = true;
  for (let i = 0; i < e.px.length; i++) {
    if (!Number.isFinite(e.px[i]) || !Number.isFinite(e.py[i])) finite = false;
  }
  assert(finite, "a close pair stays finite");
}

console.log("period");
{
  const circular = pairPeriod(-1, 0, 0, -0.5, 1, 0, 0, 0.5, 1, 0, 1);
  almost(circular, 4 * Math.PI, 1e-12, "a unit circular pair at separation 2 has period 4π");

  const mu = 0.5;
  const vRel = 0.5;
  const separation = 2;
  const energy = 0.5 * mu * vRel * vRel - 1 / separation;
  const semi = 1 / (-2 * energy);
  const kepler = 2 * Math.PI * Math.sqrt(semi ** 3 / 2);
  const eccentric = pairPeriod(-1, 0, 0, -0.25, 1, 0, 0, 0.25, 1, 0, 1);
  almost(eccentric, kepler, 1e-9, "an eccentric point-mass period matches Kepler");

  const eps = 0.05;
  const d = Math.hypot(separation, eps);
  const aRel = (2 * separation) / (d * d * d);
  const vSoft = Math.sqrt(aRel * separation);
  const soft = pairPeriod(-1, 0, 0, -vSoft / 2, 1, 0, 0, vSoft / 2, 1, eps, 1);
  almost(soft, 2 * Math.PI * Math.sqrt(separation / aRel), 1e-9, "a softened circular orbit uses the closed form");

  assert(!Number.isFinite(pairPeriod(-1, 0, 0, -2, 1, 0, 0, 2, 1, eps, 1)), "an unbound pair has no period");
  assert(!Number.isFinite(pairPeriod(-1, 0, 0, -0.5, 1, 0, 0, 0.5, -1, eps, 1)), "negative G has no period");
  assert(!Number.isFinite(pairPeriod(0, 0, 0, 0, 0, 0, 0, 0, 1, eps, 1)), "coincident bodies have no period");

  const e = new Ensemble({ bodies: 2, n: 8 });
  const range = e.computeMetric("period");
  let min = Infinity;
  let max = -Infinity;
  let matched = true;
  for (let s = 0; s < e.count; s++) {
    const base = s * 2;
    const i = s % e.params.n;
    const j = (s / e.params.n) | 0;
    const expect = pairPeriod(
      e.px[base], e.py[base], e.vx[base], e.vy[base],
      e.px[base + 1], e.py[base + 1], e.vx[base + 1], e.vy[base + 1],
      e.valueAt("G", i, j),
      e.valueAt("softening", i, j),
      e.params.mass,
    );
    if (e.metric[s] !== Math.fround(expect)) matched = false;
    if (expect < min) min = expect;
    if (expect > max) max = expect;
  }
  assert(matched, "computeMetric stores pairPeriod for every pair");
  assert(Number.isFinite(min) && Number.isFinite(max) && max > min, "the default heading plane is bound and not flat");
  almost(range.min, min, 0, "period min skips nothing finite");
  almost(range.max, max, 0, "period max is the longest bound pair");

  const trio = new Ensemble({ n: 4 });
  const trioRange = trio.computeMetric("period");
  let finite = false;
  for (let s = 0; s < trio.count; s++) if (Number.isFinite(trio.metric[s])) finite = true;
  assert(!finite, "a 3-body period metric has no finite values");
  assert(trioRange.min === 0 && trioRange.max === 0, "an empty period range stays at zero");
}

console.log("shared shaders");
{
  const trio = planarShaders(3);
  const pair = planarShaders(2);
  assert(trio.stepFrag.includes("float gm = param(6) * uMass"), "3-body G is param 6");
  assert(trio.stepFrag.includes("float soft = param(7);"), "3-body softening is param 7");
  assert(trio.stepFrag.includes("layout(location = 3) out vec4 outLeft"), "3-body remainder stays at location 3");
  assert(trio.metricFrag.includes("if (r1 >= r0 && r1 >= r2)"), "3-body tie still prefers body 2");
  assert(!trio.metricFrag.includes("r1 >= r1") && !trio.colorFrag.includes("r1 >= r1"), "3-body shaders skip a self comparison");
  assert(
    trio.colorFrag.includes("which == 1 ? 0.5 : which == 2 ? 0.88 : 0.12"),
    "3-body basin anchors stay left, middle, right",
  );
  assert(trio.resetFrag.includes("param(8)") && trio.resetFrag.includes("param(13)"), "3-body positions stay 8 through 13");
  assert(pair.stepFrag.includes("float gm = param(4) * uMass"), "pair G is param 4");
  assert(pair.stepFrag.includes("float soft = param(5);"), "pair softening is param 5");
  assert(pair.stepFrag.includes("layout(location = 2) out vec4 outLeft"), "pair remainder is at location 2");
  assert(pair.metricFrag.includes("if (r1 >= r0)"), "pair tie prefers body 2 when the distances match");
  assert(!pair.metricFrag.includes("r1 >= r1"), "pair metric skips a self comparison");
  assert(pair.colorFrag.includes("which == 1 ? 0.88 : 0.12"), "pair basin anchors are the two ends");
  assert(!pair.colorFrag.includes("0.5"), "pair color shader skips the middle anchor");
  assert(pair.resetFrag.includes("param(6)") && pair.resetFrag.includes("param(9)"), "pair positions are 6 through 9");
  assert(pair.metricFrag.includes("uKind == 12"), "pair period is kind 12");
  assert(!trio.metricFrag.includes("uKind == 12"), "3-body shader has no period kind");

  const pairColor = sampleBasin(1, 1, "copper", [0.12, 0.88]);
  const right = sampleBasin(2, 1, "copper");
  const middle = sampleBasin(1, 1, "copper");
  assert(
    pairColor[0] === right[0] && pairColor[1] === right[1] && pairColor[2] === right[2],
    "pair body 2 samples the right anchor",
  );
  assert(
    middle[0] !== pairColor[0] || middle[1] !== pairColor[1] || middle[2] !== pairColor[2],
    "the default basin sample is still the middle anchor",
  );
}

console.log(`\n${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
