/**
 * Sampled 256-stop colormaps. Stops are [r, g, b] in 0–1.
 * `sample(name, t)` returns [r, g, b] as 0–255 bytes.
 */

const STOPS = {
  copper: [
    [0.035, 0.04, 0.055],
    [0.12, 0.08, 0.16],
    [0.28, 0.1, 0.22],
    [0.55, 0.18, 0.2],
    [0.82, 0.38, 0.22],
    [0.95, 0.68, 0.38],
    [0.99, 0.9, 0.72],
    [1, 0.98, 0.92],
  ],
  magma: [
    [0.001, 0.0, 0.014],
    [0.105, 0.03, 0.228],
    [0.317, 0.072, 0.424],
    [0.545, 0.128, 0.424],
    [0.784, 0.207, 0.351],
    [0.945, 0.377, 0.365],
    [0.992, 0.637, 0.427],
    [0.987, 0.991, 0.749],
  ],
  inferno: [
    [0.001, 0.0, 0.014],
    [0.087, 0.045, 0.211],
    [0.258, 0.039, 0.406],
    [0.445, 0.123, 0.507],
    [0.643, 0.216, 0.509],
    [0.828, 0.341, 0.415],
    [0.953, 0.534, 0.259],
    [0.987, 0.766, 0.18],
    [0.988, 0.998, 0.645],
  ],
  viridis: [
    [0.267, 0.005, 0.329],
    [0.283, 0.141, 0.458],
    [0.254, 0.265, 0.53],
    [0.207, 0.372, 0.553],
    [0.164, 0.471, 0.558],
    [0.128, 0.567, 0.551],
    [0.135, 0.659, 0.518],
    [0.267, 0.749, 0.441],
    [0.478, 0.821, 0.318],
    [0.741, 0.873, 0.15],
    [0.993, 0.906, 0.144],
  ],
  ice: [
    [0.02, 0.03, 0.05],
    [0.04, 0.08, 0.18],
    [0.05, 0.18, 0.36],
    [0.06, 0.36, 0.52],
    [0.12, 0.58, 0.62],
    [0.35, 0.78, 0.72],
    [0.72, 0.92, 0.88],
    [0.95, 0.98, 0.97],
  ],
  plasma: [
    [0.051, 0.031, 0.529],
    [0.286, 0.016, 0.62],
    [0.494, 0.012, 0.658],
    [0.698, 0.165, 0.541],
    [0.863, 0.365, 0.42],
    [0.973, 0.58, 0.255],
    [0.988, 0.812, 0.145],
    [0.94, 0.976, 0.131],
  ],
  cividis: [
    [0.0, 0.133, 0.306],
    [0.09, 0.216, 0.388],
    [0.227, 0.31, 0.4],
    [0.4, 0.404, 0.345],
    [0.58, 0.51, 0.275],
    [0.765, 0.635, 0.18],
    [0.925, 0.765, 0.09],
    [0.996, 0.91, 0.145],
  ],
  turbo: [
    [0.19, 0.07, 0.23],
    [0.18, 0.31, 0.76],
    [0.1, 0.64, 0.86],
    [0.17, 0.82, 0.48],
    [0.55, 0.9, 0.18],
    [0.95, 0.86, 0.12],
    [0.98, 0.48, 0.08],
    [0.8, 0.12, 0.08],
    [0.48, 0.02, 0.02],
  ],
  hot: [
    [0.02, 0.0, 0.02],
    [0.35, 0.0, 0.0],
    [0.7, 0.0, 0.0],
    [1, 0.15, 0.0],
    [1, 0.55, 0.0],
    [1, 0.92, 0.15],
    [1, 1, 0.65],
    [1, 1, 1],
  ],
  twilight: [
    [0.08, 0.07, 0.22],
    [0.32, 0.16, 0.62],
    [0.64, 0.22, 0.55],
    [0.9, 0.5, 0.52],
    [0.97, 0.86, 0.68],
    [0.9, 0.42, 0.34],
    [0.74, 0.28, 0.42],
    [0.62, 0.18, 0.48],
    [0.1, 0.08, 0.28],
  ],
};

const LUTS = {};

function buildLut(stops) {
  const lut = new Uint8Array(256 * 3);
  const n = stops.length - 1;
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    const x = t * n;
    const k = Math.min(n - 1, Math.floor(x));
    const f = x - k;
    const a = stops[k];
    const b = stops[k + 1];
    lut[i * 3] = Math.round((a[0] + (b[0] - a[0]) * f) * 255);
    lut[i * 3 + 1] = Math.round((a[1] + (b[1] - a[1]) * f) * 255);
    lut[i * 3 + 2] = Math.round((a[2] + (b[2] - a[2]) * f) * 255);
  }
  return lut;
}

for (const [name, stops] of Object.entries(STOPS)) {
  LUTS[name] = buildLut(stops);
}

/** 256×RGB bytes. The GPU colormap samples this with the same index as `sample`. */
export function colormapLut(name) {
  return LUTS[name] || LUTS.copper;
}

/**
 * Where each body samples the active colormap. Left, middle, right.
 * The GPU color shader repeats these three numbers.
 */
export const BASIN_ANCHORS = [0.12, 0.5, 0.88];

export const COLORMAP_NAMES = Object.keys(LUTS);

export function sample(name, t) {
  const lut = LUTS[name] || LUTS.copper;
  const i = Math.max(0, Math.min(255, (t * 255) | 0));
  const o = i * 3;
  return [lut[o], lut[o + 1], lut[o + 2]];
}

export function sampleBasin(which, t, name = "copper", anchors = BASIN_ANCHORS) {
  const list = anchors && anchors.length ? anchors : BASIN_ANCHORS;
  const anchor = list[which] ?? list[0];
  const c = sample(name, anchor);
  const s = 0.18 + 0.82 * Math.max(0, Math.min(1, t));
  return [(c[0] * s) | 0, (c[1] * s) | 0, (c[2] * s) | 0];
}

/**
 * Map a scalar field into RGBA ImageData. `scale` is "linear" or "log".
 * For kind === "basin" or "basinCm", `basin` is a Uint8Array of {0,1,2}.
 */
export function paintMetric(imageData, metric, { min, max }, opts) {
  const { kind = "cm", colormap = "copper", scale = "linear", basin = null, anchors = null } = opts;
  const data = imageData.data;
  const n = metric.length;
  const lo = min;
  let hi = max;
  if (hi <= lo) hi = lo + 1e-12;

  const toT = (v) => {
    if (scale === "log") {
      const a = Math.log1p(Math.max(0, v - lo));
      const b = Math.log1p(Math.max(0, hi - lo));
      return b > 0 ? a / b : 0;
    }
    return (v - lo) / (hi - lo);
  };

  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const raw = metric[i];
    if (!Number.isFinite(raw)) {
      data[o] = 12;
      data[o + 1] = 13;
      data[o + 2] = 16;
      data[o + 3] = 255;
      continue;
    }
    const t = Math.max(0, Math.min(1, toT(raw)));
    let r, g, b;
    if (kind === "basin" || kind === "basinCm") {
      [r, g, b] = sampleBasin(basin ? basin[i] : 0, t, colormap, anchors || BASIN_ANCHORS);
    } else {
      [r, g, b] = sample(colormap, t);
    }
    data[o] = r;
    data[o + 1] = g;
    data[o + 2] = b;
    data[o + 3] = 255;
  }
}

export function paintBar(ctx, width, height, colormap) {
  const img = ctx.createImageData(width, height);
  const data = img.data;
  for (let x = 0; x < width; x++) {
    const [r, g, b] = sample(colormap, width <= 1 ? 0 : x / (width - 1));
    for (let y = 0; y < height; y++) {
      const o = (y * width + x) * 4;
      data[o] = r;
      data[o + 1] = g;
      data[o + 2] = b;
      data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/** Solid swatches, one unshaded anchor color per body. Defaults to the three-body anchors. */
export function paintBasinBar(ctx, width, height, colormap, anchors = BASIN_ANCHORS) {
  const img = ctx.createImageData(width, height);
  const data = img.data;
  const list = anchors && anchors.length ? anchors : BASIN_ANCHORS;
  const colors = list.map((t) => sample(colormap, t));
  const n = list.length;
  for (let x = 0; x < width; x++) {
    const which = Math.min(n - 1, Math.floor((x / Math.max(width, 1)) * n));
    const [r, g, b] = colors[which];
    for (let y = 0; y < height; y++) {
      const o = (y * width + x) * 4;
      data[o] = r;
      data[o + 1] = g;
      data[o + 2] = b;
      data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}
