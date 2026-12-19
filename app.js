import {
  backendModeFromParams,
  blockedStages,
  clearStageMarker,
  clearStageMarkers,
  markStageAttempt,
} from "./backend.js";
const $ = (id) => document.getElementById(id),
  canvas = $("page"),
  ctx = canvas.getContext("2d"),
  params = new URLSearchParams(location.search);
const ios =
  /iPad|iPhone|iPod/.test(navigator.userAgent) ||
  (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
const debug = params.has("debug"),
  stageNames = ["det-ndl", "det-gnn", "det-gnn-char", "det-gnn-column", "ctc"],
  backendMode = backendModeFromParams(params),
  markerStorage = (() => {
    try {
      const probe = "sumi-ocr-web:marker-storage-probe";
      localStorage.setItem(probe, "1");
      localStorage.removeItem(probe);
      return localStorage;
    } catch {
      try {
        return sessionStorage;
      } catch {
        return null;
      }
    }
  })();
const threadMode = $("threadMode"),
  backendSelect = $("backendMode");
backendSelect.value = backendMode;
if (params.get("wasmThreads") === "4") threadMode.value = "4";
const pageCOI = window.crossOriginIsolated === true;
function diagnostics(plan, effective, retry, capability, stageFailures = {}) {
  const sw = navigator.serviceWorker;
  const limitText = capability?.deviceLimits
    ? ` / maxBuffer ${Math.round(capability.deviceLimits.maxBufferSize / 1048576)} MiB / maxStorage ${Math.round(capability.deviceLimits.maxStorageBufferBindingSize / 1048576)} MiB`
    : "";
  const reason =
    effective === 1 && plan?.threads > 1
      ? "ORT が共有メモリ・WASM スレッド検査で縮退"
      : plan?.reason;
  $("diagnostics").textContent = [
    `crossOriginIsolated　ページ ${pageCOI} / Worker ${plan?.isolated ?? "未実行"}`,
    `Service Worker　${sw?.controller ? "制御中" : sw ? "未制御" : "利用不可"}　初回自動再読込 ${window.coiReloaded ? "あり" : "なし"}`,
    plan &&
      `iOS ${plan.ios} / 論理コア ${plan.cores} / SharedArrayBuffer ${plan.shared}`,
    plan && `WASM 要求 ${plan.threads} / ORT 初期化後 ${effective ?? "待機中"}`,
    `WebGPU設定 ${backendSelect.value} / 能力 ${capability?.available ?? "待機中"}${capability?.reason ? `（${capability.reason}）` : ""}${limitText}`,
    Object.keys(stageFailures).length &&
      `WebGPU段別エラー　${Object.entries(stageFailures)
        .map(([stage, reason]) => `${stage}: ${reason}`)
        .join(" / ")}`,
    reason,
    retry && `再試行前のエラー　${retry}`,
  ]
    .filter(Boolean)
    .join("\n");
  return `COI ${pageCOI}/${plan?.isolated ?? "…"}　WASM ${effective ?? "…"} スレッド${reason ? "（" + reason + "）" : ""}`;
}
function readBlockedStages() {
  return blockedStages(markerStorage, stageNames);
}
let current;
function updateGpuRetry() {
  const blocked = readBlockedStages();
  $("gpuRetry").disabled = !blocked.length || !!current;
  $("gpuRetry").title = blocked.length
    ? `WASM固定中　${blocked.join(", ")}`
    : "残っているWebGPUクラッシュ目印はありません";
  return blocked;
}
$("runtime").textContent = diagnostics();
updateGpuRetry();
let selected;
const sizes = () => {
  const mb =
    ($("method").value === "gnn" ? 160 : 131) + ($("tagged").checked ? 217 : 0);
  $("status").textContent =
    `初回のモデル取得は約${mb} MBです。${selected ? "設定変更後は「再実行」を押してください。" : ""}`;
};
$("method").onchange = $("tagged").onchange = sizes;
backendSelect.onchange = () => {
  const url = new URL(location.href);
  url.searchParams.delete("wasm");
  url.searchParams.delete("webgpu");
  if (backendSelect.value === "wasm") url.searchParams.set("wasm", "1");
  if (backendSelect.value === "webgpu") url.searchParams.set("webgpu", "1");
  history.replaceState(null, "", url);
  $("status").textContent =
    `WebGPU設定を変更しました。${selected ? "「再実行」で適用します。" : ""}`;
};
$("gpuRetry").onclick = () => {
  clearStageMarkers(markerStorage, stageNames);
  updateGpuRetry();
  $("problem").textContent = "";
  $("status").textContent = selected
    ? "WebGPUの再試行を許可しました。「再実行」で確認できます。"
    : "WebGPUの再試行を許可しました。";
};
threadMode.onchange = () => {
  const url = new URL(location.href);
  if (threadMode.value === "4") url.searchParams.set("wasmThreads", "4");
  else url.searchParams.delete("wasmThreads");
  history.replaceState(null, "", url);
  $("status").textContent =
    `WASM設定を変更しました。${selected ? "「再実行」で適用します。" : ""}`;
};
for (const [id, key] of [
  ["plainCopy", "plain"],
  ["tagCopy", "tag"],
])
  $(id).onclick = async () => {
    const text = Array.from(
      $("rows").children,
      (li) => li.dataset[key] ?? "",
    ).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      $("copied").textContent = "コピーしました";
    } catch {
      $("copied").textContent =
        "コピーできません。ブラウザの権限を確認してください。";
    }
  };
function busy(value) {
  $("method").disabled = $("tagged").disabled = value;
  $("again").disabled = value || !selected;
}
let serial = 0;
function finish(message) {
  current?.terminate();
  current = null;
  busy(false);
  $("status").textContent = message;
  $("stop").disabled = true;
  $("clear").disabled = false;
  updateGpuRetry();
}
$("stop").onclick = () => {
  serial++;
  finish("中止しました");
};
$("clear").onclick = async () => {
  try {
    await caches.delete("sumi-ocr-web-v1");
    if (!current) $("status").textContent = "保存済みモデルを削除しました";
  } catch {
    if (!current) $("status").textContent = "キャッシュを利用できません";
  }
};
$("again").onclick = () => recognize(selected);
$("file").onchange = (e) => {
  const file = e.target.files[0];
  if (!file) return;
  e.target.value = "";
  selected = file;
  recognize(file);
};
async function recognize(file) {
  const method = $("method").value,
    tagged = $("tagged").checked;
  const id = ++serial;
  finish("画像を開いています");
  busy(true);
  $("problem").textContent = $("copied").textContent = "";
  $("tagCopy").disabled = $("plainCopy").disabled = true;
  $("rows").replaceChildren();
  $("runtime").textContent = diagnostics();
  canvas.height = 0;
  $("stop").disabled = false;
  $("clear").disabled = true;
  try {
    const bitmap = await createImageBitmap(file, {
      imageOrientation: "from-image",
    });
    if (id !== serial) {
      bitmap.close();
      return;
    }
    const { width: w, height: h } = bitmap;
    if (Math.max(w, h) > 10000 || w * h > 32000000)
      throw Error("画像を縮小してください");
    canvas.width = w;
    canvas.height = h;
    canvas.parentElement.style.setProperty("--page-ratio", String(w / h));
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    const page = ctx.getImageData(0, 0, w, h);
    function start(single, retry) {
      let plan, effective;
      const worker = (current = new Worker("./worker.js?v=webgpu8-ort1311", {
          type: "module",
        })),
        metrics = {},
        stageReasons = {},
        stageFailures = {};
      let capability;
      $("rows").replaceChildren();
      ctx.putImageData(page, 0, 0);
      if (debug) window.check = [];
      function fail(message) {
        if (worker !== current) return;
        worker.terminate();
        if (!single && !/HTTP|fetch/.test(message)) start(true, message);
        else finish(message);
      }
      worker.onerror = (e) => fail(e.message || "Worker エラー");
      worker.onmessage = ({ data: d }) => {
        if (worker !== current) return;
        if (d.error) return fail(d.error);
        if (d.stageStarting) {
          markStageAttempt(markerStorage, d.stageStarting);
          worker.postMessage({ stageReady: d.id });
          updateGpuRetry();
        }
        if (d.stageSuccess || d.stageFallbackSuccess) {
          const stage = d.stageSuccess || d.stageFallbackSuccess;
          clearStageMarker(markerStorage, stage);
          updateGpuRetry();
        }
        if (d.stageFailure) {
          const previous = stageFailures[d.stageFailure];
          stageFailures[d.stageFailure] = previous
            ? `${previous} → ${d.reason}`
            : d.reason;
          stageReasons[d.stageFailure] = stageFailures[d.stageFailure];
        }
        if (d.stageRetry) {
          stageReasons[d.stageRetry] = `${
            stageFailures[d.stageRetry] ?? ""
          }${stageFailures[d.stageRetry] ? " / " : ""}${d.reason}（試行${
            (d.attempt ?? 0) + 1
          }）`;
        }
        if (d.stageBlocked) {
          stageReasons[d.stageBlocked] = d.reason;
          $("problem").textContent =
            `${d.stageBlocked} は${d.reason}。診断から再試行を許可できます。`;
        }
        if (d.stageConfig)
          stageReasons[d.stageConfig.stage] = d.stageConfig.reason;
        if (d.metric) metrics[d.metric.stage] = d.metric;
        if (d.gpuCapability) capability = d.gpuCapability;
        if (d.gpuDeviceLost)
          $("problem").textContent = `WebGPU device lost: ${d.gpuDeviceLost}`;
        if (d.arError)
          $("problem").textContent =
            `タグ付き認識を停止し、平文のみ続行します。${d.arError}`;
        if (d.message) $("status").textContent = d.message;
        if (d.plan) plan = d.plan;
        if (d.effective) effective = d.effective;
        const fmt = (stage, label) => {
          const m = metrics[stage];
          return m
            ? `${label} ${m.backend}${m.fallback ? "（GPU失敗後）" : ""} ${m.elapsed.toFixed(0)}ms${stageReasons[stage] ? `（${stageReasons[stage]}）` : ""}`
            : `${label} …`;
        };
        $("runtime").textContent = [
          fmt(method === "gnn" ? "det-gnn" : "det-ndl", "検出"),
          method === "gnn" && metrics["det-gnn-char"]
            ? fmt("det-gnn-char", "文字GNN")
            : "",
          method === "gnn" && metrics["det-gnn-column"]
            ? fmt("det-gnn-column", "列順GNN")
            : "",
          fmt("ctc", "認識"),
          tagged ? fmt("ar", "AR") : "",
          diagnostics(plan, effective, retry, capability, stageFailures),
        ]
          .filter(Boolean)
          .join("　");
        if (d.regions) {
          function draw(active) {
            ctx.putImageData(page, 0, 0);
            const size = Math.max(14, w / 55);
            ctx.font = `bold ${size * 0.7}px sans-serif`;
            d.regions.forEach(([x, y, r, b], i) => {
              ctx.lineWidth = Math.max(2, w / 800);
              ctx.strokeStyle = ctx.fillStyle =
                i === active ? "#e4511c" : "#00776c";
              ctx.strokeRect(x, y, r - x, b - y);
              ctx.fillRect(x, y, size, size);
              ctx.fillStyle = "white";
              ctx.fillText(i + 1, x + size * 0.06, y + size * 0.76);
            });
          }
          draw();
          for (const [i, box] of d.regions.entries()) {
            const li = document.createElement("li");
            li.tabIndex = 0;
            li.textContent = "…";
            li.onmouseenter = li.onfocus = () => draw(i);
            $("rows").append(li);
            if (debug) window.check.push({ box, result: null });
          }
        }
        if (d.tagged !== undefined) {
          const li = $("rows").children[d.index];
          li.dataset.tag = d.tagged;
          const span = document.createElement("span");
          span.className = "result tag";
          span.textContent = "タグ付き　" + (d.tagged || "（空行）");
          li.append(span);
          if (!d.eos || !d.balanced) {
            const warn = document.createElement("small");
            warn.className = "warning";
            warn.textContent = [
              !d.eos ? "512トークンで中断" : "",
              !d.balanced ? "タグの対応に誤りがあります" : "",
            ].join(" ");
            li.append(warn);
          }
          if (debug) Object.assign(window.check[d.index].result, d);
        } else if (d.index !== undefined) {
          const li = $("rows").children[d.index];
          li.replaceChildren();
          const plain = document.createElement("span");
          plain.className = "result";
          plain.textContent = (tagged ? "平文　" : "") + (d.text || "（空行）");
          li.append(plain);
          if (!d.skipped) li.dataset.plain = d.text;

          if (debug && d.ids) {
            const { index, ...result } = d;
            window.check[index].result = result;
          }
        }
        if (d.done) {
          const warnings = $("rows").querySelectorAll(".warning").length;
          if (warnings)
            $("problem").textContent +=
              ` タグ付き出力の${warnings}行に中断またはタグの不整合があります。コピーには途中の出力も含まれます。`;

          $("plainCopy").disabled = !$("rows").querySelector("[data-plain]");
          $("tagCopy").disabled = !$("rows").querySelector("[data-tag]");
        }
        if (d.done)
          finish(
            d.count
              ? `${d.count} 行の処理が完了しました`
              : "行が見つかりませんでした",
          );
      };
      worker.postMessage({
        method,
        tagged,
        page,
        ios,
        single,
        debug,
        backendMode: single ? "wasm" : backendSelect.value,
        blockedStages: readBlockedStages(),
        trialFour: threadMode.value === "4",
      });
    }
    start(false);
  } catch (e) {
    if (id === serial) finish(String(e));
  }
}

$("about").onclick = () => $("details").showModal();
