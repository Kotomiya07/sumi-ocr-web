const $ = (id) => document.getElementById(id),
  canvas = $("page"),
  ctx = canvas.getContext("2d"),
  params = new URLSearchParams(location.search);
const ios =
  /iPad|iPhone|iPod/.test(navigator.userAgent) ||
  (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
const force = params.get("wasm") === "1" || params.get("webgpu") === "0",
  debug = params.has("debug");
let current,
  serial = 0;
function finish(message) {
  current?.terminate();
  current = null;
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
$("file").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  e.target.value = "";
  const id = ++serial;
  finish("画像を開いています");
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
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    const page = ctx.getImageData(0, 0, w, h);
    function start(single) {
      const worker = (current = new Worker("./worker.js", { type: "module" })),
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
        if (d.message) $("status").textContent = d.message;
        if (d.name) backends[d.name] = d.backend;
        if (d.threads) backends.threads = d.threads;
        $("runtime").textContent =
          `検出 ${backends["ndl.onnx"] || "…"}　認識 ${backends["sumi.onnx"] || "…"}　WASM ${backends.threads || "…"} スレッド`;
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
        if (d.index !== undefined) {
          $("rows").children[d.index].textContent = d.text || "（空行）";
          if (debug && d.ids) {
            const { index, ...result } = d;
            window.check[index].result = result;
          }
        }
        if (d.done)
          finish(
            d.count
              ? `${d.count} 行の処理が完了しました`
              : "行が見つかりませんでした",
          );
      };
      worker.postMessage({ page, ios, force: force || single, single, debug });
    }
    start(false);
  } catch (e) {
    if (id === serial) finish(String(e));
  }
};
