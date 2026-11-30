import { PairBody, ThreeBody } from "./ensemble.js";

const BODY_FILL = ["#f2c478", "#7ec4c4", "#d67a94"];
const BODY_GLOW = ["#f2c47866", "#7ec4c466", "#d67a9466"];
const TRAIL_MAX = 1400;

/** Radians of view rotation per pixel of drag. A rightward drag increases the angle. */
export const PLANE_DRAG = 0.008;
export const ZOOM_MIN = 0.2;
export const ZOOM_MAX = 40;

/**
 * Rotate a planar offset into the view. Angle 0 leaves +x to the right and +y up.
 * A positive angle moves a body above the pivot toward the right.
 */
export function projectPlane(x, y, angle) {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return {
    x: x * c + y * s,
    y: -x * s + y * c,
  };
}

export function dragPlane(angle, dx) {
  return angle + dx * PLANE_DRAG;
}

/** Scrolling up (negative deltaY) enlarges. deltaMode 1 is lines, 2 is pages. */
export function wheelZoom(zoom, deltaY, deltaMode = 0) {
  const unit = deltaMode === 1 ? 16 : deltaMode === 2 ? 160 : 1;
  const next = zoom * Math.exp((-deltaY * unit) / 180);
  if (!(next > 0) || next < ZOOM_MIN) return ZOOM_MIN;
  if (next > ZOOM_MAX) return ZOOM_MAX;
  return next;
}

/** Screen pixels per world unit. userZoom multiplies the fit. */
export function viewScale(fitSpan, worldRadius, userZoom) {
  const radius = worldRadius > 1e-9 ? worldRadius : 1e-9;
  return (fitSpan / radius) * userZoom;
}

export class OrbitPreview {
  constructor(canvas, bodyCount = 3) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.bodyCount = bodyCount === 2 ? 2 : 3;
    this.system = this.bodyCount === 2 ? new PairBody() : new ThreeBody();
    this.trails = Array.from({ length: this.bodyCount }, () => []);
    this.scale = 4;
    this.targetScale = 4;
    this.followCm = false;
    this.origin = { x: 0, y: 0 };
    this.angle = 0;
    this.userZoom = 1;
    this.ready = false;
    this._drag = null;
    this._resize();
    this._bindInput();
    window.addEventListener("resize", () => this._resize());
  }

  _resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.dpr = dpr;
  }

  _bindInput() {
    const canvas = this.canvas;
    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || !this.ready) return;
      this._drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!this._drag || event.pointerId !== this._drag.id) return;
      const dx = event.clientX - this._drag.x;
      this._drag.x = event.clientX;
      this._drag.y = event.clientY;
      this.angle = dragPlane(this.angle, dx);
    });
    const end = (event) => {
      if (!this._drag || event.pointerId !== this._drag.id) return;
      this._drag = null;
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("dblclick", (event) => {
      event.preventDefault();
      this.resetView();
    });
    canvas.addEventListener("wheel", (event) => {
      if (!this.ready) return;
      event.preventDefault();
      this.userZoom = wheelZoom(this.userZoom, event.deltaY, event.deltaMode);
    }, { passive: false });
  }

  /** Angle and zoom only. The selected system and its trails stay. */
  resetView() {
    this.angle = 0;
    this.userZoom = 1;
  }

  load(params, theta, phi) {
    this.system.params = { ...this.system.params, ...params };
    this.system.setAngles(theta, phi);
    this._begin();
  }

  attach(ensemble, i, j) {
    this.system.copySystem(ensemble, i, j);
    this._begin();
  }

  attachState(snapshot, params) {
    this._apply(snapshot, params);
    this._begin();
  }

  /** Copy a newer state of the same cell. Keeps the angle, the zoom, and the trails. */
  syncState(snapshot, params) {
    if (!this.ready) {
      this.attachState(snapshot, params);
      return;
    }
    this._apply(snapshot, params);
    this._pushTrails();
  }

  _apply(snapshot, params) {
    const sys = this.system;
    sys.params = { ...sys.params, ...params };
    sys.theta = snapshot.theta;
    sys.phi = snapshot.phi;
    sys.time = snapshot.time;
    for (let b = 0; b < this.bodyCount; b++) {
      const body = snapshot.bodies[b];
      sys.px[b] = body.x;
      sys.py[b] = body.y;
      sys.vx[b] = body.vx;
      sys.vy[b] = body.vy;
    }
    sys._accelerations();
  }

  _begin() {
    this.trails = Array.from({ length: this.bodyCount }, () => []);
    this.scale = 4;
    this.targetScale = 4;
    this.resetView();
    this.ready = true;
    this._pushTrails();
  }

  step(dt, substeps, adaptive = false) {
    if (!this.ready) return;
    this.system.step(dt, substeps, adaptive);
    this._pushTrails();
  }

  _pushTrails() {
    const { px, py } = this.system;
    for (let b = 0; b < this.bodyCount; b++) {
      const trail = this.trails[b];
      trail.push(px[b], py[b]);
      if (trail.length > TRAIL_MAX * 2) {
        trail.splice(0, trail.length - TRAIL_MAX * 2);
      }
    }
  }

  _fit() {
    const cam = this.followCm ? this.system.cm() : this.origin;
    const { px, py } = this.system;
    let extent = 0.5;
    for (let b = 0; b < this.bodyCount; b++) {
      extent = Math.max(extent, Math.hypot(px[b] - cam.x, py[b] - cam.y));
    }
    this.targetScale = Math.max(3.2, extent * 1.25);
    this.scale += (this.targetScale - this.scale) * 0.08;
  }

  draw() {
    this._resize();
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#0a0b0e";
    ctx.fillRect(0, 0, w, h);

    if (this.ready) this._fit();
    const cam = this.followCm && this.ready ? this.system.cm() : this.origin;
    const s = viewScale(Math.min(w, h) * 0.46, this.scale, this.userZoom);
    const worldToPx = (x, y) => {
      const p = projectPlane(x - cam.x, y - cam.y, this.angle);
      return [w / 2 + p.x * s, h / 2 - p.y * s];
    };

    this._grid(ctx, w, h, worldToPx, cam);

    if (!this.ready) {
      this._empty(ctx, w, h);
      return;
    }

    for (let b = 0; b < this.bodyCount; b++) {
      this._trail(ctx, this.trails[b], worldToPx, BODY_FILL[b]);
    }

    const cm = this.system.cm();
    const mark = worldToPx(cm.x, cm.y);
    ctx.save();
    ctx.strokeStyle = "rgba(232, 168, 124, 0.7)";
    ctx.lineWidth = 1.2 * this.dpr;
    const tick = 6 * this.dpr;
    ctx.beginPath();
    ctx.moveTo(mark[0] - tick, mark[1]);
    ctx.lineTo(mark[0] + tick, mark[1]);
    ctx.moveTo(mark[0], mark[1] - tick);
    ctx.lineTo(mark[0], mark[1] + tick);
    ctx.stroke();
    ctx.restore();

    for (let b = 0; b < this.bodyCount; b++) {
      const at = worldToPx(this.system.px[b], this.system.py[b]);
      const r = 4.2 * this.dpr;
      const glow = ctx.createRadialGradient(at[0], at[1], 0, at[0], at[1], r * 4);
      glow.addColorStop(0, BODY_GLOW[b]);
      glow.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(at[0], at[1], r * 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = BODY_FILL[b];
      ctx.beginPath();
      ctx.arc(at[0], at[1], r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _grid(ctx, w, h, worldToPx, cam) {
    ctx.save();
    ctx.strokeStyle = "rgba(212, 208, 200, 0.06)";
    ctx.lineWidth = 1;
    const worldR = this.scale * 1.4;
    const step = niceStep(this.scale / 3);
    const x0 = cam.x - worldR;
    const x1 = cam.x + worldR;
    const y0 = cam.y - worldR;
    const y1 = cam.y + worldR;
    const startX = Math.floor(x0 / step) * step;
    const startY = Math.floor(y0 / step) * step;
    ctx.beginPath();
    for (let x = startX; x <= x1; x += step) {
      const a = worldToPx(x, y0);
      const b = worldToPx(x, y1);
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
    }
    for (let y = startY; y <= y1; y += step) {
      const a = worldToPx(x0, y);
      const b = worldToPx(x1, y);
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
    }
    ctx.stroke();

    ctx.strokeStyle = "rgba(212, 208, 200, 0.18)";
    ctx.beginPath();
    const ax0 = worldToPx(0, y0);
    const ax1 = worldToPx(0, y1);
    const ay0 = worldToPx(x0, 0);
    const ay1 = worldToPx(x1, 0);
    ctx.moveTo(ax0[0], ax0[1]);
    ctx.lineTo(ax1[0], ax1[1]);
    ctx.moveTo(ay0[0], ay0[1]);
    ctx.lineTo(ay1[0], ay1[1]);
    ctx.stroke();
    ctx.restore();
  }

  _trail(ctx, trail, worldToPx, color) {
    const n = trail.length / 2;
    if (n < 2) return;
    ctx.save();
    ctx.lineWidth = 1.15 * this.dpr;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    const rgb = hexToRgb(color);
    const segs = Math.min(n - 1, 80);
    const start = Math.max(1, n - 1 - segs);
    for (let i = start; i < n; i++) {
      const t = i / (n - 1);
      ctx.strokeStyle = `rgba(${rgb}, ${0.05 + 0.55 * t * t})`;
      ctx.beginPath();
      const a = worldToPx(trail[(i - 1) * 2], trail[(i - 1) * 2 + 1]);
      const b = worldToPx(trail[i * 2], trail[i * 2 + 1]);
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }
    ctx.restore();
  }

  _empty(ctx, w, h) {
    ctx.fillStyle = "rgba(212, 208, 200, 0.35)";
    ctx.font = `${12 * this.dpr}px "IBM Plex Sans", sans-serif`;
    ctx.textAlign = "center";
    ctx.fillText("Click the plane to inspect a system", w / 2, h / 2);
  }

  snapshot() {
    if (!this.ready) return null;
    const cm = this.system.cm();
    const energy = this.system.energy();
    return {
      theta: this.system.theta,
      phi: this.system.phi,
      time: this.system.time,
      cm,
      cmR: Math.hypot(cm.x, cm.y),
      energy,
    };
  }
}

function niceStep(raw) {
  const pow = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1e-6))));
  const n = raw / pow;
  if (n < 1.5) return pow;
  if (n < 3.5) return 2 * pow;
  if (n < 7.5) return 5 * pow;
  return 10 * pow;
}

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return `${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}`;
}
