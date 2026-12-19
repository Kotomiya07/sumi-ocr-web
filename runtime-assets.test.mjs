import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";

const worker = readFileSync("worker.js", "utf8");
const ortWebGpu = "ort.webgpu.v1.31.1.mjs";
const wasmMjs = "ort-wasm-simd-threaded.asyncify.v1.31.1.mjs";
const wasmBinary = "ort-wasm-simd-threaded.asyncify.v1.31.1.wasm";

const extractWasmPath = (key) => {
  const match = worker.match(
    new RegExp(`${key}:\\s*new URL\\(\\s*"\\.\\/([^"]+)"`),
  );
  assert.ok(match, `worker.js must define wasmPaths.${key}`);
  return match[1];
};

assert.equal(extractWasmPath("mjs"), wasmMjs);
assert.equal(extractWasmPath("wasm"), wasmBinary);
assert.equal(existsSync(ortWebGpu), true);
assert.equal(existsSync(wasmMjs), true);
assert.equal(existsSync(wasmBinary), true);
assert.equal(worker.includes(".jsep."), false);

for (const file of [
  "ort-wasm-simd-threaded.jsep.v1.31.1.mjs",
  "ort-wasm-simd-threaded.jsep.v1.31.1.wasm",
]) {
  assert.equal(existsSync(file), false, `${file} must stay removed`);
}

assert.match(readFileSync(ortWebGpu, "utf8"), /webgpuInit/);
assert.match(readFileSync(wasmMjs, "utf8"), /webgpuInit/);

const expectedSha256 = new Map([
  [
    ortWebGpu,
    "329cd956772397a1aedd668e911195d39afefb182f6fc14aafa4f08ac8d8f379",
  ],
  [wasmMjs, "59cf781530e1a16df2a291d78798e3ec1152467edaec402d6f9599d85047c302"],
  [
    wasmBinary,
    "ca319e9539cd0f1e291cf56074760121eaf39650f5dbf84b6e52c07f4b2944ec",
  ],
]);

for (const [file, expected] of expectedSha256) {
  const actual = createHash("sha256").update(readFileSync(file)).digest("hex");
  assert.equal(
    actual,
    expected,
    `${file} must match npm onnxruntime-web@1.31.1`,
  );
}

console.log("runtime asset tests passed");
