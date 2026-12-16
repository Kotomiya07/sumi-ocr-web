import { threadPlan } from "./threads.js";
import * as ort from "./ort.webgpu.min.mjs";
import { config } from "./config.js?v=b3833871";
import { detector, boxes, line, decode } from "./pixels.js";
const status = (message) => postMessage({ message });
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
async function session(name, gpu) {
  status(`${name} を読み込み中`);
  const bytes = await asset(name);
  let engine,
    reported = false;
  async function run(inputs) {
    try {
      engine ??= await ort.InferenceSession.create(
        gpu ? bytes.slice() : bytes,
        {
          executionProviders: gpu ? ["webgpu", "wasm"] : ["wasm"],
        },
      );
      if (!reported) postMessage({ effective: ort.env.wasm.numThreads });
      const out = await engine.run(inputs);
      if (!reported) {
        postMessage({ name, backend: gpu ? "WebGPU 優先" : "WASM" });
        reported = true;
      }
      return out;
    } catch (e) {
      if (!gpu) throw e;
      console.warn("WebGPU → WASM", e);
      await engine?.release().catch(() => {});
      engine = null;
      gpu = false;
      reported = false;
      return run(inputs);
    }
  }
  return { run, release: () => engine.release() };
}
async function main({ page, ios, force, single, debug, method, tagged, trialFour }) {
  const mobile = /Android|Mobile/.test(navigator.userAgent),
    cores = navigator.hardwareConcurrency || 1;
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
  // ORT also tests SAB messaging and WASM atomic instructions at initialization.
  if (threads > 1) ort.env.wasm.initTimeout = 20000;
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.wasmPaths = new URL("./", location.href).href;
  const gpu = !ios && !force && !!navigator.gpu;
  let regions;
  if (method === "gnn") {
    const { gnn } = await import("./gnn.js?v=pad1");
    regions = await gnn(page, mobile || ios, session, gpu);
  } else {
    const det = await session("ndl.onnx", gpu);
    status("行を検出中");
    const { dets } = await det.run({
      input: new ort.Tensor("float32", detector(page), [1, 3, 1024, 1024]),
    });
    regions = boxes(dets.data, page.width, page.height);
    await det.release();
  }
  postMessage({ regions });
  if (regions.length) {
    const vocab = JSON.parse(
        new TextDecoder().decode(await asset("vocab.json")),
      ),
      rec = await session("sumi.onnx", gpu);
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
      const out = await rec.run({
        images: new ort.Tensor("float32", image, [1, 1, 96, W]),
        widths: new ort.Tensor("int64", BigInt64Array.of(BigInt(W)), [1]),
      });
      const ids = Array.from(out.ids.data.slice(0, out.lengths.data[0]));
      postMessage({
        index,
        text: decode(ids, vocab),
        ...(debug ? { ids, width: W, pixels: await hash(pixels) } : {}),
      });
      if (tagged && !arError) {
        try {
          generate ??= await (
            await import("./ar.js")
          ).decoder(asset, session, status);
          status(`タグ付き認識中　${index + 1} / ${regions.length}`);
          postMessage({ index, ...(await generate(out.memory, debug)) });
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
onmessage = (e) => main(e.data).catch((e) => postMessage({ error: String(e) }));
