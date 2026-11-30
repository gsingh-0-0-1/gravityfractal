/**
 * One band of rows of the ensemble. The main thread owns painting and the
 * single-system preview; this worker owns the positions for its rows.
 */
import { Ensemble } from "./ensemble.js";

let ensemble = null;

self.onmessage = (event) => {
  const msg = event.data;
  try {
    if (msg.type === "init") {
      ensemble = new Ensemble(msg.params);
      self.postMessage({ id: msg.id, type: "ready", time: ensemble.time });
      return;
    }
    if (!ensemble) throw new Error("worker is not initialized");
    if (msg.type === "metric") {
      postFrame(msg.id, msg.metric);
      return;
    }
    if (msg.type === "step") {
      ensemble.step(+msg.dt, msg.substeps | 0, !!msg.adaptive);
      postFrame(msg.id, msg.metric);
      return;
    }
    if (msg.type === "sample") {
      self.postMessage({
        id: msg.id,
        type: "sample",
        state: ensemble.systemState(msg.i, msg.j),
      });
    }
  } catch (error) {
    self.postMessage({
      id: msg.id,
      type: "error",
      message: error && error.message ? error.message : String(error),
    });
  }
};

function postFrame(id, kind) {
  const range = ensemble.computeMetric(kind);
  const metric = ensemble.metric;
  ensemble.metric = new Float32Array(metric.length);
  const transfers = [metric.buffer];
  let basin = null;
  if (kind === "basin" || kind === "basinCm") {
    basin = ensemble.basin;
    ensemble.basin = new Uint8Array(basin.length);
    transfers.push(basin.buffer);
  }
  self.postMessage(
    {
      id,
      type: "frame",
      j0: ensemble.params.j0,
      j1: ensemble.params.j1,
      time: ensemble.time,
      min: range.min,
      max: range.max,
      metric,
      basin,
    },
    transfers,
  );
}
