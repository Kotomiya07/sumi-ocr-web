import assert from "node:assert/strict";
import {
  backendModeFromParams,
  blockedStages,
  clearStageMarker,
  markStageAttempt,
  stageBackendPlan,
  stageMarkerKey,
} from "./backend.js";

assert.equal(backendModeFromParams(new URLSearchParams()), "auto");
assert.equal(backendModeFromParams(new URLSearchParams("webgpu=1")), "webgpu");
assert.equal(backendModeFromParams(new URLSearchParams("webgpu=0")), "wasm");
assert.equal(
  backendModeFromParams(new URLSearchParams("wasm=1&webgpu=1")),
  "wasm",
);
assert.deepEqual(
  stageBackendPlan({ mode: "auto", webgpuAvailable: true, blocked: false }),
  ["webgpu", "wasm"],
);
assert.deepEqual(
  stageBackendPlan({ mode: "webgpu", webgpuAvailable: false, blocked: false }),
  ["wasm"],
);
assert.deepEqual(
  stageBackendPlan({ mode: "auto", webgpuAvailable: true, blocked: true }),
  ["wasm"],
);

const data = new Map();
const storage = {
  getItem: (key) => data.get(key) ?? null,
  setItem: (key, value) => data.set(key, value),
  removeItem: (key) => data.delete(key),
};
markStageAttempt(storage, "ctc");
assert.deepEqual(blockedStages(storage, ["det-ndl", "ctc"]), ["ctc"]);
assert.equal(data.get(stageMarkerKey("ctc")), "1");
clearStageMarker(storage, "ctc");
assert.deepEqual(blockedStages(storage, ["det-ndl", "ctc"]), []);

console.log("backend tests passed");
