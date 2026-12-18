export const BACKEND_MODES = ["auto", "webgpu", "wasm"];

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

export function stageWasmPolicy({
  stage,
  ios = false,
  mobile = false,
  memory,
} = {}) {
  if (stage !== "det-gnn") return { forceWasm: false, reason: "" };
  if (ios) {
    return {
      forceWasm: true,
      reason: "iPhone実機でdet-gnn検出がクラッシュ確認されたためWASM固定",
    };
  }
  if (mobile && !(memory >= 6)) {
    return {
      forceWasm: true,
      reason: "小型モバイル端末のdet-gnn検出はWASM固定",
    };
  }
  return { forceWasm: false, reason: "" };
}

export function fallbackBackend(backend) {
  return backend === "webgpu" ? "wasm" : backend;
}
