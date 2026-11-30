/**
 * Splits the fractal grid across module workers, one band of rows each.
 * Jobs are serialized so a recolor cannot paint over a step that has not
 * finished absorbing its buffers. Metric arrays are transferred back.
 */
import {
  MAX_N,
  MIN_N,
  cmDistance,
  defaultParams,
  normalizeParams,
  pairCmDistance,
  paramValue,
} from "./ensemble.js";

function clampN(n) {
  n = n | 0;
  if (n < MIN_N) return MIN_N;
  if (n > MAX_N) return MAX_N;
  return n;
}

function splitRows(n, workers) {
  const k = Math.max(1, Math.min(workers, n));
  const bands = [];
  for (let w = 0; w < k; w++) {
    bands.push({
      j0: Math.floor((w * n) / k),
      j1: Math.floor(((w + 1) * n) / k),
    });
  }
  return bands;
}

export class EnsemblePool {
  constructor() {
    this.workers = [];
    this.bands = [];
    this.params = null;
    this.time = 0;
    this.count = 0;
    this.metric = new Float32Array(0);
    this.basin = new Uint8Array(0);
    this.ready = false;
    this.onPaint = () => {};
    this._seq = 0;
    this._tail = Promise.resolve();
  }

  _enqueue(fn) {
    const run = this._tail.then(fn, fn);
    this._tail = run.then(
      () => {},
      () => {},
    );
    return run;
  }

  _ensureWorkers(count) {
    if (this.workers.length === count) return;
    for (const worker of this.workers) worker.terminate();
    this.workers = Array.from(
      { length: count },
      () => new Worker(new URL("./ensemble-worker.js", import.meta.url), { type: "module" }),
    );
    this.ready = false;
  }

  _call(index, message) {
    const id = ++this._seq;
    const worker = this.workers[index];
    return new Promise((resolve, reject) => {
      const cleanup = () => {
        worker.removeEventListener("message", onMessage);
        worker.removeEventListener("error", onError);
      };
      const onMessage = (event) => {
        const data = event.data;
        if (!data || data.id !== id) return;
        cleanup();
        if (data.type === "error") reject(new Error(data.message));
        else resolve(data);
      };
      const onError = (event) => {
        cleanup();
        reject(new Error(event.message || "ensemble worker failed"));
      };
      worker.addEventListener("message", onMessage);
      worker.addEventListener("error", onError);
      worker.postMessage({ ...message, id });
    });
  }

  _absorb(replies) {
    const n = this.params.n;
    let min = Infinity;
    let max = -Infinity;
    for (const reply of replies) {
      if (reply.min < min) min = reply.min;
      if (reply.max > max) max = reply.max;
      this.metric.set(reply.metric, reply.j0 * n);
      if (reply.basin) this.basin.set(reply.basin, reply.j0 * n);
    }
    if (!Number.isFinite(min)) min = 0;
    if (!Number.isFinite(max)) max = min;
    return { min, max };
  }

  restart(params, metric) {
    return this._enqueue(() => this._restart(params, metric));
  }

  async _restart(params, metric) {
    const n = clampN(params.n);
    const cores = Math.max(1, Math.min(8, navigator.hardwareConcurrency || 4));
    const bands = splitRows(n, cores);
    this._ensureWorkers(bands.length);
    this.bands = bands;
    this.params = normalizeParams(null, { ...params, n, j0: 0, j1: n });
    this.count = n * n;
    this.metric = new Float32Array(this.count);
    this.basin = new Uint8Array(this.count);
    this.time = 0;
    await Promise.all(
      bands.map((band, index) =>
        this._call(index, {
          type: "init",
          params: { ...this.params, j0: band.j0, j1: band.j1 },
        }),
      ),
    );
    this.ready = true;
    return this._recolor(metric);
  }

  recolor(metric) {
    return this._enqueue(() => this._recolor(metric));
  }

  async _recolor(metric) {
    const replies = await Promise.all(
      this.bands.map((_, index) => this._call(index, { type: "metric", metric })),
    );
    const range = this._absorb(replies);
    this.onPaint({ ...range, kind: metric });
    return range;
  }

  step(dt, substeps, metric, adaptive = false) {
    return this._enqueue(() => this._step(dt, substeps, metric, adaptive));
  }

  async _step(dt, substeps, metric, adaptive = false) {
    const replies = await Promise.all(
      this.bands.map((_, index) =>
        this._call(index, { type: "step", dt, substeps, metric, adaptive: !!adaptive }),
      ),
    );
    const range = this._absorb(replies);
    this.time = replies[0].time;
    this.onPaint({ ...range, kind: metric });
    return range;
  }

  sample(i, j) {
    return this._enqueue(() => this._sample(i, j));
  }

  async _sample(i, j) {
    if (!this.ready) return null;
    const index = this.bands.findIndex((band) => j >= band.j0 && j < band.j1);
    if (index < 0) return null;
    const reply = await this._call(index, { type: "sample", i, j });
    return reply.state;
  }

  valueAt(id, i, j) {
    return paramValue(this.params || defaultParams(), id, i, j);
  }

  anglesAt(i, j) {
    if (this.params && this.params.bodies === 2) {
      return {
        theta: this.valueAt("a1", i, j),
        phi: this.valueAt("a2", i, j),
      };
    }
    return {
      theta: this.valueAt("a2", i, j),
      phi: this.valueAt("a3", i, j),
    };
  }

  analyticCmDistance(i, j, time = this.time) {
    const params = this.params || defaultParams();
    if (params.bodies === 2) return pairCmDistance(params, i, j, time);
    return cmDistance(params, i, j, time);
  }
}
