import assert from "node:assert/strict";
import {
  backendModeFromParams,
  blockedStages,
  clearStageMarker,
  markStageAttempt,
  stageBackendPlan,
  stageMarkerKey,
  stageWasmPolicy,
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
for (const mode of ["auto", "webgpu", "wasm"]) {
  assert.deepEqual(
    stageBackendPlan({
      mode,
      webgpuAvailable: true,
      forceWasm: true,
    }),
    ["wasm"],
  );
}
assert.deepEqual(stageWasmPolicy({ stage: "det-gnn", ios: true }), {
  forceWasm: true,
  reason: "iPhone実機でdet-gnn検出がクラッシュ確認されたためWASM固定",
});
assert.equal(
  stageWasmPolicy({
    stage: "det-gnn",
    mobile: true,
    memory: 4,
  }).forceWasm,
  true,
);
assert.equal(
  stageWasmPolicy({
    stage: "det-gnn",
    mobile: true,
    memory: 8,
  }).forceWasm,
  false,
);
assert.deepEqual(stageWasmPolicy({ stage: "det-gnn-char", ios: true }), {
  forceWasm: false,
  reason: "",
});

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
markStageAttempt(storage, "det-gnn");
assert.deepEqual(blockedStages(storage, ["det-gnn"]), ["det-gnn"]);
clearStageMarker(storage, "det-gnn");
assert.deepEqual(blockedStages(storage, ["det-gnn"]), []);

console.log("backend tests passed");
