import { threadPlan } from "./threads.js";
import * as ort from "./ort.webgpu.v1.31.1.mjs";
import { config } from "./config.js?v=b3833871";
import { detector, boxes, line, decode } from "./pixels.js";
import {
  gpuRequiredLimits,
  stageBackendPlan,
  stageWebGpuOptions,
} from "./backend.js";
const status = (message) => postMessage({ message });
const pendingStageAcks = new Map();
let nextStageAck = 0;
async function hash(data) {
  return Array.from(
    new Uint8Array(await crypto.subtle.digest("SHA-256", data)),
    (v) => v.toString(16).padStart(2, "0"),
  ).join("");
}
async function asset(name) {
  const url = config.base + name,
    meta = config.assets[name];
  let cache;
  try {
    cache = await self.caches.open("sumi-ocr-web-v1");
  } catch {}
  for (let i = 0; i < 2; i++) {
    const cached = await cache?.match(url);
    const response =
      cached || (await fetch(url, { credentials: "omit", cache: "no-store" }));
    if (response.status === 429 && !i) {
      await new Promise((r) => setTimeout(r, 5000));
      continue;
    }
    if (!response.ok) throw Error(`${name} HTTP ${response.status}`);
    const bytes = await response.arrayBuffer();
    if (
      bytes.byteLength === meta.bytes &&
      (await hash(bytes)) === meta.sha256
    ) {
      if (!cached) await cache?.put(url, new Response(bytes)).catch(() => {});
      return new Uint8Array(bytes);
    }
    await cache?.delete(url);
    await new Promise((r) => setTimeout(r, 1000));
  }
  throw Error(`${name} を確認できません。時間をおいて再試行してください。`);
}
async function gpuCapability() {
  if (!navigator.gpu?.requestAdapter)
    return {
      device: null,
      info: { available: false, reason: "WorkerでWebGPU APIが利用できません" },
    };
  try {
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) {
      return {
        device: null,
        info: {
          available: false,
          reason: "利用可能なWebGPU adapterがありません",
        },
      };
    }
    const adapterLimits = {
      maxBufferSize: adapter.limits?.maxBufferSize ?? 0,
      maxStorageBufferBindingSize:
        adapter.limits?.maxStorageBufferBindingSize ?? 0,
    };
    const requiredLimits = gpuRequiredLimits(adapterLimits);
    let device;
    let limitReason = "adapter上限でWebGPU deviceを取得しました";
    try {
      device = await adapter.requestDevice({ requiredLimits });
    } catch (e) {
      limitReason = `adapter上限要求に失敗し既定limitsで再試行しました: ${String(e)}`;
      device = await adapter.requestDevice();
    }
    const deviceLimits = {
      maxBufferSize: device.limits?.maxBufferSize ?? 0,
      maxStorageBufferBindingSize:
        device.limits?.maxStorageBufferBindingSize ?? 0,
    };
    device.lost.then((info) => {
      postMessage({
        gpuDeviceLost: info?.message || "WebGPU device lost",
      });
    });
    return {
      device,
      info: {
        available: true,
        reason: limitReason,
        adapterLimits,
        deviceLimits,
        maxRequestedBufferSize: requiredLimits.maxBufferSize ?? 0,
        maxRequestedStorageBufferBindingSize:
          requiredLimits.maxStorageBufferBindingSize ?? 0,
      },
    };
  } catch (e) {
    return {
      device: null,
      info: { available: false, reason: `adapter取得失敗 ${String(e)}` },
    };
  }
}
function stageReady(stage, id) {
  return new Promise((resolve) => {
    pendingStageAcks.set(id, resolve);
    postMessage({ stageStarting: stage, id });
  });
}
async function session(
  name,
  wantGpu,
  stage,
  blockedStages,
  gpuContext,
  report = true,
) {
  status(`${name} を読み込み中`);
  const bytes = await asset(name),
    blocked = blockedStages.includes(stage),
    plans = stageBackendPlan({
      mode: wantGpu ? "auto" : "wasm",
      webgpuAvailable: Boolean(gpuContext?.available),
      blocked,
    });
  let backend = plans[0],
    engine,
    attempted = false,
    reported = false,
    totalMs = 0;
  const webgpuOptions = stageWebGpuOptions({
    stage,
    mobile: Boolean(gpuContext?.mobile),
  });
  if (plans[0] === "webgpu" && Object.keys(webgpuOptions).length) {
    postMessage({
      stageConfig: {
        stage,
        reason: `WebGPU設定 ${Object.entries(webgpuOptions)
          .map(([key, value]) => `${key}=${value}`)
          .join(", ")}`,
      },
    });
  }
  async function createEngine(kind) {
    if (kind === "webgpu") {
      return ort.InferenceSession.create(bytes, {
        executionProviders: [
          {
            name: "webgpu",
            device: gpuContext.device,
            ...webgpuOptions,
          },
        ],
      });
    }
    return ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      ...(gpuContext.mobile
        ? {
            enableCpuMemArena: false,
            enableMemPattern: false,
            executionMode: "sequential",
          }
        : {}),
    });
  }
  async function run(makeInputs) {
    if (backend === "webgpu" && !attempted) {
      attempted = true;
      await stageReady(stage, `${stage}-${++nextStageAck}`);
    }
    const inputs = makeInputs(),
      started = performance.now();
    try {
      engine ??= await createEngine(backend);
      if (!reported && backend === "wasm" && blocked) {
        postMessage({
          stageBlocked: stage,
          reason: "前回のWebGPU試行後に再読み込みされたためWASM固定",
        });
        reported = true;
      }
      const out = await engine.run(inputs),
        elapsed = performance.now() - started;
      totalMs += elapsed;
      if (backend === "webgpu" && !reported) {
        postMessage({ stageSuccess: stage });
        reported = true;
      }
      if (report) postMessage({ metric: { stage, backend, elapsed: totalMs } });
      return out;
    } catch (e) {
      if (backend !== "webgpu") throw e;
      postMessage({
        stageFailure: stage,
        reason: String(e),
      });
      await Promise.resolve(engine?.release?.()).catch(() => {});
      engine = null;
      backend = "wasm";
      reported = false;
      status(`${name} のWebGPUに失敗したためWASMで再実行中`);
      const fallbackInputs = makeInputs(),
        fallbackStarted = performance.now();
      try {
        engine = await createEngine("wasm");
        const out = await engine.run(fallbackInputs),
          elapsed = performance.now() - fallbackStarted;
        totalMs += elapsed;
        if (report)
          postMessage({
            metric: {
              stage,
              backend: "wasm",
              elapsed: totalMs,
              fallback: true,
            },
          });
        return out;
      } catch (fallbackError) {
        throw fallbackError;
      }
    }
  }
  return {
    run,
    release: async () => {
      await Promise.resolve(engine?.release?.()).catch(() => {});
      engine = null;
    },
  };
}
async function main({
  page,
  ios,
  single,
  debug,
  method,
  tagged,
  trialFour,
  backendMode = "auto",
  blockedStages = [],
}) {
  const mobile = ios || /Android|Mobile/.test(navigator.userAgent),
    cores = navigator.hardwareConcurrency || 1;
  const memory = navigator.deviceMemory;
  const isolated = self.crossOriginIsolated === true,
    shared = typeof SharedArrayBuffer !== "undefined";
  const [threads, reason] = threadPlan({
    ios,
    mobile,
    single,
    isolated,
    shared,
    cores,
    memory: navigator.deviceMemory,
    nested: typeof Worker === "function",
    trialFour,
  });
  postMessage({ plan: { threads, reason, isolated, shared, cores, ios } });
  if (threads > 1) ort.env.wasm.initTimeout = 20000;
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.wasmPaths = {
    mjs: new URL("./ort-wasm-simd-threaded.jsep.v1.31.1.mjs", location.href)
      .href,
    wasm: new URL("./ort-wasm-simd-threaded.jsep.v1.31.1.wasm", location.href)
      .href,
  };
  postMessage({ effective: ort.env.wasm.numThreads });
  const gpuProbe =
    backendMode === "wasm"
      ? {
          device: null,
          info: { available: false, reason: "WASM固定" },
        }
      : await gpuCapability();
  postMessage({ gpuCapability: gpuProbe.info, backendMode });
  const gpu =
    !single && backendMode !== "wasm" && gpuProbe.info.available === true;
  const gpuContext = {
    ...gpuProbe.info,
    device: gpuProbe.device,
    available: gpu,
    mobile,
  };
  let regions;
  if (method === "gnn") {
    const { gnn } = await import("./gnn.js?v=webgpu6-ort1311");
    regions = await gnn(
      page,
      mobile || ios,
      session,
      gpuContext,
      blockedStages,
    );
  } else {
    const det = await session(
      "ndl.onnx",
      gpu,
      "det-ndl",
      blockedStages,
      gpuContext,
    );
    status("行を検出中");
    const { dets } = await det.run(() => ({
      input: new ort.Tensor("float32", detector(page), [1, 3, 1024, 1024]),
    }));
    regions = boxes(dets.data, page.width, page.height);
    await det.release();
  }
  postMessage({ regions });
  if (regions.length) {
    const vocab = JSON.parse(
        new TextDecoder().decode(await asset("vocab.json")),
      ),
      rec = await session("sumi.onnx", gpu, "ctc", blockedStages, gpuContext);
    let generate, arError;
    for (const [index, box] of regions.entries()) {
      status(`認識中　${index + 1} / ${regions.length}`);
      const crop = line(page, box);
      if (!crop) {
        postMessage({
          index,
          skipped: true,
          text: "幅が上限を超えました。行を分割してください。",
        });
        continue;
      }
      const { W, image, pixels } = crop;
      const out = await rec.run(() => ({
        images: new ort.Tensor("float32", image, [1, 1, 96, W]),
        widths: new ort.Tensor("int64", BigInt64Array.of(BigInt(W)), [1]),
      }));
      const ids = Array.from(out.ids.data.slice(0, out.lengths.data[0]));
      postMessage({
        index,
        text: decode(ids, vocab),
        ...(debug ? { ids, width: W, pixels: await hash(pixels) } : {}),
      });
      if (tagged && !arError) {
        try {
          generate ??= await (
            await import("./ar.js?v=webgpu6-ort1311")
          ).decoder(asset, session, status);
          status(`タグ付き認識中　${index + 1} / ${regions.length}`);
          const taggedResult = await generate(out.memory, debug);
          postMessage({ index, ...taggedResult });
          postMessage({
            metric: {
              stage: "ar",
              backend: "wasm",
              elapsed: taggedResult.elapsedMs,
            },
          });
        } catch (e) {
          arError = String(e);
          postMessage({ arError });
        }
      }
      out.memory.dispose();
    }
    await rec.release();
  }
  postMessage({ done: true, count: regions.length });
}
onmessage = (e) => {
  const data = e.data;
  if (data.stageReady) {
    pendingStageAcks.get(data.stageReady)?.();
    pendingStageAcks.delete(data.stageReady);
    return;
  }
  main(data).catch((e) => postMessage({ error: String(e) }));
};
