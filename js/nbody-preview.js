/**
 * Orbit view of one selected N-body cloud.
 * World z is up. The camera looks at the origin, or at the center of mass
 * while Follow CM is on. Dragging moves the cloud with the pointer.
 */
import { bodyRadius, energyOf, massEntropy, massSpread, stepBodies } from "./nbody.js";

const TRAIL_MAX = 900;

/** Opening three-quarter view, in radians. z stays up. */
export const DEFAULT_YAW = -0.6;
export const DEFAULT_PITCH = 0.42;
/** Stops short of the poles so the view does not flip. */
export const PITCH_LIMIT = (80 * Math.PI) / 180;
/** Radians per pixel. A rightward drag decreases yaw. A downward drag increases pitch. */
export const ORBIT_DRAG = 0.008;
export const ZOOM_MIN = 0.2;
export const ZOOM_MAX = 40;

function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function unit(v) {
  const m = Math.hypot(v[0], v[1], v[2]);
  if (!(m > 0)) return [0, 0, 0];
  return [v[0] / m, v[1] / m, v[2] / m];
}

/**
 * Camera basis looking at the pivot. At yaw 0 and pitch 0 the camera sits on +x
 * and looks toward −x, so world +y is to the right and world +z is up.
 */
export function orbitBasis(yaw, pitch) {
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const forward = [-cp * cy, -cp * sy, -sp];
  const right = unit(cross(forward, [0, 0, 1]));
  const up = unit(cross(right, forward));
  return { right, up, forward };
}

/** Offset from the pivot, in view coordinates. +x is right, +y is up. */
export function projectOrbit(x, y, z, yaw, pitch) {
  const { right, up } = orbitBasis(yaw, pitch);
  return {
    x: x * right[0] + y * right[1] + z * right[2],
    y: x * up[0] + y * up[1] + z * up[2],
  };
}

export function dragOrbit(yaw, pitch, dx, dy) {
  let nextPitch = pitch + dy * ORBIT_DRAG;
  if (nextPitch > PITCH_LIMIT) nextPitch = PITCH_LIMIT;
  if (nextPitch < -PITCH_LIMIT) nextPitch = -PITCH_LIMIT;
  return { yaw: yaw - dx * ORBIT_DRAG, pitch: nextPitch };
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

function colorFor(index) {
  const hue = (index * 137.508) % 360;
  return `hsl(${hue} 62% 64%)`;
}

export class NBodyPreview {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.bodies = [];
    this.trails = [];
    this.softening = 0.05;
    this.time = 0;
    this.scale = 4;
    this.targetScale = 4;
    this.followCm = false;
    this.yaw = DEFAULT_YAW;
    this.pitch = DEFAULT_PITCH;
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
      const dy = event.clientY - this._drag.y;
      this._drag.x = event.clientX;
      this._drag.y = event.clientY;
      const next = dragOrbit(this.yaw, this.pitch, dx, dy);
      this.yaw = next.yaw;
      this.pitch = next.pitch;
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

  /** Yaw, pitch, and zoom only. The selected cloud and its trails stay. */
  resetView() {
    this.yaw = DEFAULT_YAW;
    this.pitch = DEFAULT_PITCH;
    this.userZoom = 1;
  }

  attachState(snapshot) {
    this._load(snapshot);
    this.trails = this.bodies.map(() => []);
    this._pushTrails();
    this.resetView();
    this.ready = true;
    this.scale = this.targetScale;
  }

  syncState(snapshot) {
    if (!this.ready) {
      this.attachState(snapshot);
      return;
    }
    this._load(snapshot);
    while (this.trails.length < this.bodies.length) this.trails.push([]);
    this._pushTrails();
  }

  _load(snapshot) {
    this.bodies = snapshot.bodies.map((body) => ({ ...body }));
    this.time = snapshot.time || 0;
    this.softening = snapshot.softening == null ? 0.05 : snapshot.softening;
  }

  step(dt, substeps, adaptive = false) {
    if (!this.ready) return;
    stepBodies(this.bodies, dt, substeps, this.softening, adaptive);
    this.time += dt * substeps;
    this._pushTrails();
  }

  _pushTrails() {
    for (let i = 0; i < this.bodies.length; i++) {
      const body = this.bodies[i];
      if (!this.trails[i]) this.trails[i] = [];
      if (!(body.m > 0)) continue;
      const trail = this.trails[i];
      trail.push(body.x, body.y, body.z);
      if (trail.length > TRAIL_MAX * 3) trail.splice(0, trail.length - TRAIL_MAX * 3);
    }
  }

  snapshot() {
    if (!this.ready) return null;
    return {
      time: this.time,
      spread: massSpread(this.bodies),
      entropy: massEntropy(this.bodies),
      energy: energyOf(this.bodies, this.softening),
      cm: this._cm(),
    };
  }

  _cm() {
    let m = 0;
    let x = 0;
    let y = 0;
    let z = 0;
    for (const body of this.bodies) {
      if (!(body.m > 0)) continue;
      m += body.m;
      x += body.m * body.x;
      y += body.m * body.y;
      z += body.m * body.z;
    }
    if (!(m > 0)) return { x: 0, y: 0, z: 0 };
    return { x: x / m, y: y / m, z: z / m };
  }

  _pivot() {
    return this.followCm ? this._cm() : { x: 0, y: 0, z: 0 };
  }

  draw() {
    this._resize();
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!this.ready || !this.bodies.some((body) => body.m > 0)) {
      ctx.fillStyle = "rgba(212, 208, 200, 0.35)";
      ctx.font = `${12 * this.dpr}px "IBM Plex Sans", sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText("Click the plane to inspect a system", w / 2, h / 2);
      return;
    }
    const pivot = this._pivot();
    let reach = 0.4;
    for (const body of this.bodies) {
      if (!(body.m > 0)) continue;
      const p = projectOrbit(
        body.x - pivot.x,
        body.y - pivot.y,
        body.z - pivot.z,
        this.yaw,
        this.pitch,
      );
      reach = Math.max(reach, Math.hypot(p.x, p.y) + bodyRadius(body.m));
    }
    this.targetScale = Math.max(0.4, reach * 1.35);
    this.scale += (this.targetScale - this.scale) * 0.12;
    const s = viewScale(Math.min(w, h) * 0.42, this.scale, this.userZoom);
    const toPixel = (x, y, z) => {
      const p = projectOrbit(x, y, z, this.yaw, this.pitch);
      return [w / 2 + p.x * s, h / 2 - p.y * s];
    };
    this._grid(ctx, toPixel);
    for (let i = 0; i < this.bodies.length; i++) {
      this._trail(ctx, this.trails[i], pivot, toPixel, colorFor(i));
    }
    for (let i = 0; i < this.bodies.length; i++) {
      const body = this.bodies[i];
      if (!(body.m > 0)) continue;
      const at = toPixel(body.x - pivot.x, body.y - pivot.y, body.z - pivot.z);
      const r = Math.max(1.7 * this.dpr, bodyRadius(body.m) * s);
      ctx.fillStyle = colorFor(i);
      ctx.beginPath();
      ctx.arc(at[0], at[1], r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _grid(ctx, toPixel) {
    ctx.save();
    ctx.strokeStyle = "rgba(212, 208, 200, 0.08)";
    ctx.lineWidth = 1;
    const step = niceStep(this.scale / 3);
    const reach = this.scale;
    ctx.beginPath();
    for (let i = -4; i <= 4; i++) {
      const y = i * step;
      let a = toPixel(-reach, y, 0);
      let b = toPixel(reach, y, 0);
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      const x = i * step;
      a = toPixel(x, -reach, 0);
      b = toPixel(x, reach, 0);
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
    }
    const origin = toPixel(0, 0, 0);
    const up = toPixel(0, 0, this.scale);
    ctx.moveTo(origin[0], origin[1]);
    ctx.lineTo(up[0], up[1]);
    ctx.stroke();
    ctx.restore();
  }

  _trail(ctx, trail, pivot, toPixel, color) {
    if (!trail || trail.length < 6) return;
    ctx.save();
    ctx.lineWidth = 1.1 * this.dpr;
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.55;
    ctx.beginPath();
    const n = trail.length / 3;
    const start = Math.max(0, n - 180);
    for (let i = start; i < n; i++) {
      const at = toPixel(
        trail[i * 3] - pivot.x,
        trail[i * 3 + 1] - pivot.y,
        trail[i * 3 + 2] - pivot.z,
      );
      if (i === start) ctx.moveTo(at[0], at[1]);
      else ctx.lineTo(at[0], at[1]);
    }
    ctx.stroke();
    ctx.restore();
  }
}

function niceStep(raw) {
  const pow = 10 ** Math.floor(Math.log10(Math.max(raw, 1e-6)));
  const n = raw / pow;
  if (n < 1.5) return pow;
  if (n < 3.5) return 2 * pow;
  if (n < 7.5) return 5 * pow;
  return 10 * pow;
}
