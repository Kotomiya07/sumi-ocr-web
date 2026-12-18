import assert from "node:assert/strict";
import {
  backendModeFromParams,
  blockedStages,
  clearStageMarker,
  gpuRequiredLimits,
  markStageAttempt,
  stageBackendPlan,
  stageMarkerKey,
  stageWebGpuAttemptOptions,
  stageWebGpuOptions,
  summarizeError,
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
for (const mode of ["auto", "webgpu"]) {
  assert.deepEqual(
    stageBackendPlan({
      mode,
      webgpuAvailable: true,
    }),
    ["webgpu", "wasm"],
  );
}
assert.deepEqual(
  stageBackendPlan({
    mode: "wasm",
    webgpuAvailable: true,
  }),
  ["wasm"],
);
assert.deepEqual(stageWebGpuOptions({ stage: "det-gnn", mobile: true }), {
  storageBufferCacheMode: "lazyRelease",
  preferredLayout: "NHWC",
});
assert.deepEqual(
  stageWebGpuAttemptOptions({ stage: "det-gnn", mobile: true }),
  [
    {
      storageBufferCacheMode: "lazyRelease",
      preferredLayout: "NHWC",
    },
    {},
  ],
);
assert.deepEqual(stageWebGpuAttemptOptions({ stage: "ctc", mobile: true }), [
  {},
]);
assert.deepEqual(
  stageWebGpuOptions({ stage: "det-gnn-char", mobile: true }),
  {},
);
assert.deepEqual(stageWebGpuOptions({ stage: "det-gnn", mobile: false }), {});
assert.deepEqual(
  gpuRequiredLimits({
    maxBufferSize: 1024 * 1024 * 1024,
    maxStorageBufferBindingSize: 256 * 1024 * 1024,
  }),
  {
    maxBufferSize: 512 * 1024 * 1024,
    maxStorageBufferBindingSize: 256 * 1024 * 1024,
  },
);
assert.deepEqual(
  gpuRequiredLimits({
    maxBufferSize: 512 * 1024 * 1024,
    maxStorageBufferBindingSize: 512 * 1024 * 1024,
    adapterLimits: {
      maxBufferSize: 128 * 1024 * 1024,
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
    },
  }),
  {
    maxBufferSize: 128 * 1024 * 1024,
    maxStorageBufferBindingSize: 64 * 1024 * 1024,
  },
);
assert.equal(
  summarizeError(new TypeError("Importing a module script failed.")),
  "TypeError: Importing a module script failed.",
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
markStageAttempt(storage, "det-gnn");
assert.deepEqual(blockedStages(storage, ["det-gnn"]), ["det-gnn"]);
clearStageMarker(storage, "det-gnn");
assert.deepEqual(blockedStages(storage, ["det-gnn"]), []);

console.log("backend tests passed");
