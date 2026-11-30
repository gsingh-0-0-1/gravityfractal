/**
 * One band of rows of the N-body ensemble. The main thread paints and
 * previews; this worker owns the bodies for its rows.
 */
import { NBodyEnsemble } from "./nbody.js";

let ensemble = null;

self.onmessage = (event) => {
  const msg = event.data;
  try {
    if (msg.type === "init") {
      ensemble = new NBodyEnsemble(msg.params);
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
    },
    [metric.buffer],
  );
}
