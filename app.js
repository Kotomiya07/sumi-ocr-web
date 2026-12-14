const $ = (id) => document.getElementById(id),
  canvas = $("page"),
  ctx = canvas.getContext("2d"),
  params = new URLSearchParams(location.search);
const ios =
  /iPad|iPhone|iPod/.test(navigator.userAgent) ||
  (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
const force = params.get("wasm") === "1" || params.get("webgpu") === "0",
  debug = params.has("debug");
let selected;
const sizes = () => {
  const mb =
    ($("method").value === "gnn" ? 160 : 131) + ($("tagged").checked ? 217 : 0);
  $("status").textContent =
    `初回のモデル取得は約${mb} MBです。${selected ? "設定変更後は「同じ画像で再実行」を押してください。" : ""}`;
};
$("method").onchange = $("tagged").onchange = sizes;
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
let current,
  serial = 0;
function finish(message) {
  current?.terminate();
  current = null;
  busy(false);
  $("status").textContent = message;
  $("stop").disabled = true;
  $("clear").disabled = false;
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
  $("runtime").textContent = "";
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
    if (canvas.getBoundingClientRect().bottom > window.innerHeight)
      canvas.scrollIntoView({ block: "start" });
    const page = ctx.getImageData(0, 0, w, h);
    function start(single) {
      const worker = (current = new Worker("./worker.js?v=b3833871", {
          type: "module",
        })),
        backends = {};
      $("rows").replaceChildren();
      ctx.putImageData(page, 0, 0);
      if (debug) window.check = [];
      function fail(message) {
        if (worker !== current) return;
        worker.terminate();
        if (!single && !ios && !/HTTP|fetch/.test(message)) start(true);
        else finish(message);
      }
      worker.onerror = (e) => fail(e.message || "Worker エラー");
      worker.onmessage = ({ data: d }) => {
        if (worker !== current) return;
        if (d.error) return fail(d.error);
        if (d.arError)
          $("problem").textContent =
            `タグ付き認識を停止し、平文のみ続行します。${d.arError}`;
        if (d.message) $("status").textContent = d.message;
        if (d.name) backends[d.name] = d.backend;
        if (d.threads) backends.threads = d.threads;
        $("runtime").textContent =
          `検出 ${backends[method === "gnn" ? "kuzushiji_det_w8_dq.onnx" : "ndl.onnx"] || "…"}　認識 ${backends["sumi.onnx"] || "…"}${tagged ? `　AR ${backends["ar_step.onnx"] || "…"}` : ""}　WASM ${backends.threads || "…"} スレッド`;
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
        force: force || single,
        single,
        debug,
      });
    }
    start(false);
  } catch (e) {
    if (id === serial) finish(String(e));
  }
}
