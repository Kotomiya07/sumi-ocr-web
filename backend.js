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
  if (!mobile || stage !== "det-gnn") return {};
  return { storageBufferCacheMode: "lazyRelease", preferredLayout: "NHWC" };
}

export function stageWebGpuAttemptOptions({ stage, mobile = false } = {}) {
  const adjusted = stageWebGpuOptions({ stage, mobile });
  return Object.keys(adjusted).length ? [adjusted, {}] : [{}];
}

export function gpuRequiredLimits({
  maxBufferSize = 0,
  maxStorageBufferBindingSize = 0,
  adapterLimits = {},
} = {}) {
  const clamp = (name, value) =>
    Math.min(
      Number(value) || 0,
      Number(adapterLimits[name]) || Number.POSITIVE_INFINITY,
      MAX_GPU_BUFFER_BYTES,
    );
  return Object.fromEntries(
    Object.entries({ maxBufferSize, maxStorageBufferBindingSize })
      .map(([name, value]) => [name, clamp(name, value)])
      .filter(([, value]) => value > 0),
  );
}

export function summarizeError(error, maxLength = 240) {
  const text =
    error instanceof Error ? `${error.name}: ${error.message}` : String(error);
  const compact = text.replace(/\s+/g, " ").trim();
  return compact.length > maxLength
    ? `${compact.slice(0, maxLength - 1)}…`
    : compact;
}

export function fallbackBackend(backend) {
  return backend === "webgpu" ? "wasm" : backend;
}
