import { BASIN_ANCHORS, COLORMAP_NAMES, sample, sampleBasin } from "../js/colormaps.js";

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

const expected = [
  "copper",
  "magma",
  "inferno",
  "viridis",
  "ice",
  "plasma",
  "cividis",
  "turbo",
  "hot",
  "twilight",
];

console.log("colormap names");
assert(COLORMAP_NAMES.join(",") === expected.join(","), `menu is ${expected.join(", ")}`);

console.log("basin anchors");
const indices = BASIN_ANCHORS.map((t) => (t * 255) | 0);
assert(indices.length === 3 && new Set(indices).size === 3, `three distinct LUT indices (${indices})`);
assert(indices[0] < indices[1] && indices[1] < indices[2], "anchors run from the left body to the right");

console.log("basin hue follows the selected map");
for (const name of COLORMAP_NAMES) {
  const anchors = BASIN_ANCHORS.map((t) => sample(name, t));
  for (let which = 0; which < 3; which++) {
    const full = sampleBasin(which, 1, name);
    const base = anchors[which];
    assert(
      full[0] === base[0] && full[1] === base[1] && full[2] === base[2],
      `${name} body ${which} at full distance is its anchor`,
    );
    const dark = sampleBasin(which, 0, name);
    const shade = 0.18;
    for (let k = 0; k < 3; k++) {
      assert(dark[k] === ((base[k] * shade) | 0), `${name} body ${which} channel ${k} shades in place`);
    }
  }
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  assert(
    dist(anchors[0], anchors[1]) > 20 &&
      dist(anchors[1], anchors[2]) > 20 &&
      dist(anchors[0], anchors[2]) > 20,
    `${name} gives the three bodies different colors`,
  );
}

console.log(`\n${passed} passed, ${failed} failed`);
if (failed) process.exit(1);
