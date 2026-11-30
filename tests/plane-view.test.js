import {
  axisTickValues,
  cellAt,
  cellBitmapRect,
  clampPlane,
  edgeFractions,
  maxScale,
  planeRendering,
  resizePlane,
  tickSamples,
  wheelFactor,
  zoomAt,
} from "../js/plane-view.js";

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

const fit = { scale: 1, panX: 0, panY: 0 };

almost(maxScale(4096, 800, 800, 2), 4096 / 1600, 1e-12, "4096 on a retina square zooms out to one device pixel");
almost(maxScale(256, 800, 800, 2), 1, 1e-12, "a grid smaller than the screen stays at the fit");
almost(maxScale(100, 50, 200, 1), 2, 1e-12, "the long side of the stack sets the one-pixel scale");

assert(planeRendering(4096, 800, 800, 1, 2) === "auto", "shrinking 4096 onto the square filters the grid");
assert(planeRendering(4096, 800, 800, 4096 / 1600, 2) === "pixelated", "one device pixel per system stays crisp");
assert(planeRendering(256, 800, 800, 1, 2) === "pixelated", "a magnified small grid stays crisp");

const fitted = clampPlane({ scale: 0.2, panX: 40, panY: -10 }, 100, 100, 4);
almost(fitted.scale, 1, 1e-12, "the plane does not shrink past the fit");
almost(fitted.panX, 0, 1e-12, "a fitted plane has no horizontal pan");
almost(fitted.panY, 0, 1e-12, "a fitted plane has no vertical pan");
const over = clampPlane({ scale: 9, panX: 20, panY: -500 }, 100, 100, 4);
almost(over.scale, 4, 1e-12, "zoom stops at one device pixel per system");
almost(over.panX, 0, 1e-12, "pan cannot reveal the left of the grid");
almost(over.panY, 100 * (1 - 4), 1e-12, "pan stops when the grid edge meets the square");

const zoomed = zoomAt(fit, 100, 100, 4, 25, 40, 2);
almost(zoomed.scale, 2, 1e-12, "scrolling up doubles a fitted view");
almost((25 - zoomed.panX) / (100 * zoomed.scale), 0.25, 1e-12, "the point under the cursor stays fixed across");
almost((40 - zoomed.panY) / (100 * zoomed.scale), 0.4, 1e-12, "the point under the cursor stays fixed down");
const stuck = zoomAt(fit, 100, 100, 4, 50, 50, 0.5);
almost(stuck.scale, 1, 1e-12, "scrolling down at the fit does not zoom out");
almost(stuck.panX, 0, 1e-12, "a rejected zoom-out leaves the pan");
const capped = zoomAt({ scale: 4, panX: -50, panY: -50 }, 100, 100, 4, 20, 20, 3);
almost(capped.scale, 4, 1e-12, "further enlargement stops at one device pixel");
almost(capped.panX, -50, 1e-12, "a capped zoom leaves the pan where it was");

assert(wheelFactor(-180, 0) > 2.7 && wheelFactor(-180, 0) < 2.8, "a scroll up of 180 pixels enlarges by e");
assert(wheelFactor(180, 0) < 0.4, "a scroll down shrinks");
assert(wheelFactor(-1, 1) > wheelFactor(-1, 0), "a line of scroll zooms more than one pixel");

const center = cellAt(fit, 200, 200, 8, 100, 100);
assert(center.i === 4 && center.j === 4, "the middle of a fitted plane is the middle cell");
const gap = cellAt({ scale: 2, panX: 10, panY: 0 }, 100, 100, 10, 4, 20);
assert(gap === null, "a gap beside the grid hits no cell");
const shown = cellAt(zoomed, 100, 100, 10, 25, 40);
assert(shown.i === 2 && shown.j === 4, "a zoomed cursor still names the system under it");

const box = cellBitmapRect(fit, 100, 100, 200, 200, 4, 1, 2);
almost(box.x, 50, 1e-12, "a fitted cell starts at its column in the overlay");
almost(box.y, 100, 1e-12, "a fitted cell starts at its row in the overlay");
almost(box.w, 50, 1e-12, "a fitted cell spans the overlay column");
almost(box.h, 50, 1e-12, "a fitted cell spans the overlay row");
const tight = cellBitmapRect(zoomed, 100, 100, 100, 100, 10, shown.i, shown.j);
assert(tight.x <= 25 && tight.x + tight.w >= 25, "the named cell covers the cursor across");
assert(tight.y <= 40 && tight.y + tight.h >= 40, "the named cell covers the cursor down");

const edges = edgeFractions(0, 0, 1);
almost(edges.start, 0, 1e-12, "an unmeasured square starts at the low end");
almost(edges.end, 1, 1e-12, "an unmeasured square ends at the high end");
const fittedTicks = axisTickValues(fit, 200, 200, 0, 360, 0, 360);
almost(fittedTicks.x[0], 0, 1e-12, "the left tick is the low horizontal value");
almost(fittedTicks.x[2], 180, 1e-12, "the center tick is the middle horizontal value");
almost(fittedTicks.x[4], 360, 1e-12, "the right tick is the high horizontal value");
almost(fittedTicks.y[0], 360, 1e-12, "the top tick is the high vertical value");
almost(fittedTicks.y[4], 0, 1e-12, "the bottom tick is the low vertical value");
const centered = axisTickValues({ scale: 2, panX: -100, panY: -100 }, 200, 200, 0, 360, -1, 1);
almost(centered.x[0], 90, 1e-12, "zooming in raises the left tick");
almost(centered.x[4], 270, 1e-12, "zooming in lowers the right tick");
almost(centered.y[0], 0.5, 1e-12, "zooming in lowers the top tick");
almost(centered.y[4], -0.5, 1e-12, "zooming in raises the bottom tick");
const samples = tickSamples(0, 8, 0.25, 0.75, 3);
almost(samples[0], 2, 1e-12, "a partial span starts inside the range");
almost(samples[2], 6, 1e-12, "a partial span ends inside the range");

const grown = resizePlane({ scale: 2, panX: -20, panY: -40 }, 100, 100, 200, 200, 4);
almost((100 - grown.panX) / (200 * grown.scale), (50 - -20) / (100 * 2), 1e-12, "resizing keeps the center system fixed across");
almost((100 - grown.panY) / (200 * grown.scale), (50 - -40) / (100 * 2), 1e-12, "resizing keeps the center system fixed down");

if (failed) {
  console.error(`\n${failed} failed, ${passed} passed`);
  process.exit(1);
}
console.log(`\n${passed} passed`);
