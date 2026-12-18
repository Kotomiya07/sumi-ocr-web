export const BACKEND_MODES = ["auto", "webgpu", "wasm"];
export const MAX_GPU_BUFFER_BYTES = 512 * 1024 * 1024;

export function backendModeFromParams(params) {
  if (params.get("wasm") === "1" || params.get("webgpu") === "0") return "wasm";
  if (params.get("webgpu") === "1") return "webgpu";
  return "auto";
}

export function stageMarkerKey(stage) {
  return `sumi-ocr-web:webgpu-stage:${encodeURIComponent(stage)}`;
}

function storageCall(storage, fn, fallback) {
  try {
    return fn(storage);
  } catch {
    return fallback;
  }
}

export function blockedStages(storage, stages) {
  return stages.filter((stage) =>
    storageCall(
      storage,
      (s) => s?.getItem(stageMarkerKey(stage)) === "1",
      false,
    ),
  );
}

export function markStageAttempt(storage, stage) {
  return storageCall(
    storage,
    (s) => {
      s?.setItem(stageMarkerKey(stage), "1");
      return true;
    },
    false,
  );
}

export function clearStageMarker(storage, stage) {
  return storageCall(
    storage,
    (s) => {
      s?.removeItem(stageMarkerKey(stage));
      return true;
    },
    false,
  );
}

export function clearStageMarkers(storage, stages) {
  return stages.every((stage) => clearStageMarker(storage, stage));
}

export function stageBackendPlan({
  mode = "auto",
  webgpuAvailable = false,
  blocked = false,
  forceWasm = false,
} = {}) {
  if (mode === "wasm" || blocked || forceWasm || !webgpuAvailable)
    return ["wasm"];
  return ["webgpu", "wasm"];
}

export function stageWebGpuOptions({ stage, mobile = false } = {}) {
  if (!mobile) return {};
  const options = { storageBufferCacheMode: "lazyRelease" };
  if (stage === "det-gnn") options.preferredLayout = "NHWC";
  return options;
}

export function gpuRequiredLimits({
  maxBufferSize = 0,
  maxStorageBufferBindingSize = 0,
} = {}) {
  return Object.fromEntries(
    Object.entries({ maxBufferSize, maxStorageBufferBindingSize })
      .map(([name, value]) => [
        name,
        Math.min(Number(value) || 0, MAX_GPU_BUFFER_BYTES),
      ])
      .filter(([, value]) => value > 0),
  );
}

export function fallbackBackend(backend) {
  return backend === "webgpu" ? "wasm" : backend;
}
