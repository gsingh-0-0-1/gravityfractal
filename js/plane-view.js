/** Pixels of wheel movement that multiply the plane scale by e. */
export const PLANE_WHEEL_PX = 180;
export const DRAG_THRESHOLD = 4;

/**
 * Scale at which the grid is one device pixel per system.
 * The fit scale is 1. A result below 1 means the fitted square already magnifies the grid.
 */
export function maxScale(side, cssW, cssH, dpr) {
  if (!(side > 0) || !(cssW > 0) || !(cssH > 0) || !(dpr > 0)) return 1;
  return Math.max(1, side / (cssW * dpr), side / (cssH * dpr));
}

/** Smooth while the grid is shrunk onto the screen. Crisp once each system covers a device pixel. */
export function planeRendering(side, cssW, cssH, scale, dpr) {
  const dw = cssW * scale * dpr;
  const dh = cssH * scale * dpr;
  return dw + 0.5 >= side && dh + 0.5 >= side ? "pixelated" : "auto";
}

export function clampPlane(view, cssW, cssH, limit) {
  const scale = Math.min(limit, Math.max(1, view.scale));
  const minX = cssW * (1 - scale);
  const minY = cssH * (1 - scale);
  return {
    scale,
    panX: Math.min(0, Math.max(minX, view.panX)),
    panY: Math.min(0, Math.max(minY, view.panY)),
  };
}

/** Keep the image point under the cursor fixed. Scrolling up enlarges. */
export function zoomAt(view, cssW, cssH, limit, cursorX, cursorY, factor) {
  const u = (cursorX - view.panX) / (cssW * view.scale);
  const v = (cursorY - view.panY) / (cssH * view.scale);
  const scale = Math.min(limit, Math.max(1, view.scale * factor));
  return clampPlane({
    scale,
    panX: cursorX - u * cssW * scale,
    panY: cursorY - v * cssH * scale,
  }, cssW, cssH, limit);
}

export function wheelFactor(deltaY, deltaMode = 0) {
  const unit = deltaMode === 1 ? 16 : deltaMode === 2 ? 160 : 1;
  return Math.exp((-deltaY * unit) / PLANE_WHEEL_PX);
}

/** Image fraction at the near and far edges of one axis of the square. */
export function edgeFractions(pan, cssSize, scale) {
  if (!(cssSize > 0) || !(scale > 0)) return { start: 0, end: 1 };
  const span = cssSize * scale;
  return { start: (0 - pan) / span, end: (cssSize - pan) / span };
}

/** Values from `start` to `end` across an axis that runs from `min` to `max`. */
export function tickSamples(min, max, start, end, count = 5) {
  const steps = Math.max(1, count - 1);
  const samples = [];
  for (let k = 0; k < count; k++) {
    const u = start + (end - start) * (k / steps);
    samples.push(min + (max - min) * u);
  }
  return samples;
}

/**
 * Tick values for the visible square.
 * Horizontal runs left to right, low to high.
 * Vertical runs top to bottom, high to low.
 */
export function axisTickValues(view, cssW, cssH, xMin, xMax, yMin, yMax, count = 5) {
  const x = edgeFractions(view.panX, cssW, view.scale);
  const y = edgeFractions(view.panY, cssH, view.scale);
  return {
    x: tickSamples(xMin, xMax, x.start, x.end, count),
    y: tickSamples(yMax, yMin, y.start, y.end, count),
  };
}

/** Keep the image point at the container center when the square changes size. */
export function resizePlane(view, oldW, oldH, newW, newH, limit) {
  if (!(oldW > 0) || !(oldH > 0) || !(newW > 0) || !(newH > 0)) {
    return clampPlane(view, newW, newH, limit);
  }
  const u = (oldW / 2 - view.panX) / (oldW * view.scale);
  const v = (oldH / 2 - view.panY) / (oldH * view.scale);
  return clampPlane({
    scale: view.scale,
    panX: newW / 2 - u * newW * view.scale,
    panY: newH / 2 - v * newH * view.scale,
  }, newW, newH, limit);
}

export function cellAt(view, cssW, cssH, n, x, y) {
  if (!(cssW > 0) || !(cssH > 0) || !(n > 0)) return null;
  const u = (x - view.panX) / (cssW * view.scale);
  const v = (y - view.panY) / (cssH * view.scale);
  const i = Math.floor(u * n);
  const j = Math.floor(v * n);
  if (i < 0 || j < 0 || i >= n || j >= n) return null;
  return { i, j };
}

/** Cell rectangle in an overlay bitmap that covers the stack. */
export function cellBitmapRect(view, cssW, cssH, bw, bh, n, i, j) {
  if (!(cssW > 0) || !(cssH > 0) || !(n > 0)) return { x: 0, y: 0, w: 0, h: 0 };
  const sx = bw / cssW;
  const sy = bh / cssH;
  return {
    x: (view.panX + (i / n) * cssW * view.scale) * sx,
    y: (view.panY + (j / n) * cssH * view.scale) * sy,
    w: (cssW * view.scale / n) * sx,
    h: (cssH * view.scale / n) * sy,
  };
}

function sameView(a, b) {
  return a.scale === b.scale && a.panX === b.panX && a.panY === b.panY;
}

/**
 * Fitted square with a smooth shrink, and wheel / drag / double-click
 * to open the grid until one device pixel is one system.
 */
export class PlaneView {
  constructor(stack, fractal, overlay, handlers = {}) {
    this.stack = stack;
    this.fractal = fractal;
    this.overlay = overlay;
    this.view = { scale: 1, panX: 0, panY: 0 };
    this._drag = null;
    this._w = 0;
    this._h = 0;
    this.onHover = handlers.onHover || null;
    this.onSelect = handlers.onSelect || null;
    this.onChange = handlers.onChange || null;
    this.side = handlers.side || (() => fractal.width || 1);
    this._bind();
  }

  reset() {
    this.view = { scale: 1, panX: 0, panY: 0 };
    this.apply();
    if (this.onChange) this.onChange();
  }

  apply() {
    const rect = this.stack.getBoundingClientRect();
    if (!(rect.width > 0) || !(rect.height > 0)) return;
    const dpr = window.devicePixelRatio || 1;
    const n = this.fractal.width || 1;
    const limit = maxScale(n, rect.width, rect.height, dpr);
    if (this._w > 0 && (Math.abs(rect.width - this._w) > 0.5 || Math.abs(rect.height - this._h) > 0.5)) {
      this.view = resizePlane(this.view, this._w, this._h, rect.width, rect.height, limit);
    } else {
      this.view = clampPlane(this.view, rect.width, rect.height, limit);
    }
    this._w = rect.width;
    this._h = rect.height;
    const { scale, panX, panY } = this.view;
    this.fractal.style.left = `${panX}px`;
    this.fractal.style.top = `${panY}px`;
    this.fractal.style.width = `${rect.width * scale}px`;
    this.fractal.style.height = `${rect.height * scale}px`;
    this.fractal.style.imageRendering = planeRendering(n, rect.width, rect.height, scale, dpr);
  }

  markRect(n, i, j, bw, bh) {
    const rect = this.stack.getBoundingClientRect();
    return cellBitmapRect(this.view, rect.width, rect.height, bw, bh, n, i, j);
  }

  _cell(event) {
    const rect = this.stack.getBoundingClientRect();
    return cellAt(
      this.view,
      rect.width,
      rect.height,
      this.side(),
      event.clientX - rect.left,
      event.clientY - rect.top,
    );
  }

  _hover(event) {
    if (this.onHover) this.onHover(this._cell(event));
  }

  _bind() {
    const overlay = this.overlay;
    overlay.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      this._drag = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
      overlay.setPointerCapture(event.pointerId);
    });
    overlay.addEventListener("pointermove", (event) => {
      const drag = this._drag;
      if (drag && event.pointerId === drag.id && this.view.scale > 1) {
        const dx = event.clientX - drag.x;
        const dy = event.clientY - drag.y;
        if (!drag.moved && Math.hypot(dx, dy) >= DRAG_THRESHOLD) {
          drag.moved = true;
          overlay.classList.add("is-panning");
        }
        if (drag.moved) {
          drag.x = event.clientX;
          drag.y = event.clientY;
          this.view.panX += dx;
          this.view.panY += dy;
          this.apply();
          if (this.onChange) this.onChange();
        }
      }
      this._hover(event);
    });
    const end = (event) => {
      const drag = this._drag;
      if (!drag || event.pointerId !== drag.id) return;
      this._drag = null;
      overlay.classList.remove("is-panning");
      if (!drag.moved && this.onSelect) this.onSelect(this._cell(event));
    };
    overlay.addEventListener("pointerup", end);
    overlay.addEventListener("pointercancel", end);
    overlay.addEventListener("pointerleave", () => {
      if (this._drag) return;
      if (this.onHover) this.onHover(null);
    });
    overlay.addEventListener("dblclick", (event) => {
      event.preventDefault();
      this.reset();
    });
    overlay.addEventListener("wheel", (event) => {
      const rect = this.stack.getBoundingClientRect();
      if (!(rect.width > 0) || !(rect.height > 0)) return;
      const dpr = window.devicePixelRatio || 1;
      const limit = maxScale(this.fractal.width || 1, rect.width, rect.height, dpr);
      const next = zoomAt(
        this.view,
        rect.width,
        rect.height,
        limit,
        event.clientX - rect.left,
        event.clientY - rect.top,
        wheelFactor(event.deltaY, event.deltaMode),
      );
      if (sameView(next, this.view)) return;
      event.preventDefault();
      this.view = next;
      this.apply();
      if (this.onChange) this.onChange();
      this._hover(event);
    }, { passive: false });
  }
}
