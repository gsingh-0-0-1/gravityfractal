import {
  PLANE_DRAG,
  ZOOM_MAX as PLANE_ZOOM_MAX,
  ZOOM_MIN as PLANE_ZOOM_MIN,
  dragPlane,
  projectPlane,
  viewScale as planeViewScale,
  wheelZoom as planeWheelZoom,
} from "../js/preview.js";
import {
  DEFAULT_PITCH,
  DEFAULT_YAW,
  ORBIT_DRAG,
  PITCH_LIMIT,
  ZOOM_MAX,
  ZOOM_MIN,
  dragOrbit,
  projectOrbit,
  viewScale,
  wheelZoom,
} from "../js/nbody-preview.js";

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

const right = projectOrbit(0, 1, 0, 0, 0);
const up = projectOrbit(0, 0, 1, 0, 0);
const along = projectOrbit(1, 0, 0, 0, 0);
almost(right.x, 1, 1e-12, "yaw 0 pitch 0 puts +y to the right");
almost(right.y, 0, 1e-12, "yaw 0 pitch 0 keeps +y off the vertical");
almost(up.x, 0, 1e-12, "yaw 0 pitch 0 keeps +z off the horizontal");
almost(up.y, 1, 1e-12, "yaw 0 pitch 0 puts +z up");
almost(along.x, 0, 1e-12, "the view axis sits at the origin");
almost(along.y, 0, 1e-12, "the view axis sits at the origin vertically");

const dragged = dragOrbit(0.2, 0.1, 10, 0);
almost(dragged.yaw, 0.2 - 10 * ORBIT_DRAG, 1e-12, "a rightward drag decreases yaw");
almost(dragged.pitch, 0.1, 1e-12, "a horizontal drag leaves pitch");
const pitched = dragOrbit(0.2, 0.1, 0, 10);
almost(pitched.pitch, 0.1 + 10 * ORBIT_DRAG, 1e-12, "a downward drag increases pitch");
almost(dragOrbit(0, PITCH_LIMIT - 0.01, 0, 10000).pitch, PITCH_LIMIT, 1e-12, "pitch stops at the upper clamp");
almost(dragOrbit(0, -PITCH_LIMIT + 0.01, 0, -10000).pitch, -PITCH_LIMIT, 1e-12, "pitch stops at the lower clamp");
assert(Math.abs(DEFAULT_PITCH) < PITCH_LIMIT, "the opening pitch is inside the clamp");
assert(Number.isFinite(DEFAULT_YAW), "the opening yaw is finite");

const flat = projectPlane(1, 0, 0);
const raised = projectPlane(0, 1, 0);
almost(flat.x, 1, 1e-12, "plane angle 0 puts +x to the right");
almost(flat.y, 0, 1e-12, "plane angle 0 keeps +x on the horizontal");
almost(raised.x, 0, 1e-12, "plane angle 0 keeps +y on the vertical");
almost(raised.y, 1, 1e-12, "plane angle 0 puts +y up");
const turned = projectPlane(0, 1, dragPlane(0, 10));
assert(turned.x > 0, "a rightward drag moves a body above the pivot toward the right");
almost(dragPlane(0, 10), 10 * PLANE_DRAG, 1e-12, "a rightward drag increases the plane angle");

almost(viewScale(100, 10, 1), 10, 1e-12, "a zoom of 1 is the fit scale");
almost(viewScale(100, 10, 2), 20, 1e-12, "zoom multiplies the fit scale");
almost(planeViewScale(100, 10, 2), viewScale(100, 10, 2), 1e-12, "both previews share the fit scale");
const enlarged = wheelZoom(1, -180);
assert(enlarged > 1 && enlarged < ZOOM_MAX, "scrolling up enlarges");
almost(wheelZoom(ZOOM_MAX, -1000), ZOOM_MAX, 1e-12, "zoom stops at the high end");
almost(wheelZoom(ZOOM_MIN, 1000), ZOOM_MIN, 1e-12, "zoom stops at the low end");
almost(planeWheelZoom(PLANE_ZOOM_MAX, -1000), PLANE_ZOOM_MAX, 1e-12, "the planar zoom stops at the high end");
almost(planeWheelZoom(PLANE_ZOOM_MIN, 1000), PLANE_ZOOM_MIN, 1e-12, "the planar zoom stops at the low end");
assert(wheelZoom(1, -1, 1) > wheelZoom(1, -1, 0), "a line of scroll zooms more than one pixel");

const cm = { x: 2, y: -3, z: 0.5 };
const parked = projectOrbit(cm.x - cm.x, cm.y - cm.y, cm.z - cm.z, 0.4, -0.2);
almost(parked.x, 0, 1e-12, "a body at the center of mass projects to the origin");
almost(parked.y, 0, 1e-12, "a body at the center of mass stays on the vertical origin");
const parkedPlane = projectPlane(cm.x - cm.x, cm.y - cm.y, 0.7);
almost(parkedPlane.x, 0, 1e-12, "a planar body at the pivot projects to the origin");
almost(parkedPlane.y, 0, 1e-12, "a planar body at the pivot stays on the vertical origin");

if (failed) {
  console.error(`\n${failed} failed, ${passed} passed`);
  process.exit(1);
}
console.log(`\n${passed} passed`);
