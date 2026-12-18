import { Tensor } from "./ort.webgpu.v1.31.1.mjs";
const mask = (1n << 63n) - 1n;
function slot(key, layer, order, head, count) {
  let z =
    (key + BigInt(layer * 16 + order * 4 + head + 1) * 0x517cc1b727220a95n) &
    mask;
  z = ((z ^ (z >> 30n)) * 0x3f58476d1ce4e5b9n) & mask;
  z = ((z ^ (z >> 27n)) * 0x14d049bb133111ebn) & mask;
  return Number((z ^ (z >> 31n)) % BigInt(count));
}
function lookup(tables, slots, cur, p1, p2, trace) {
  const key2 = BigInt(cur) | (BigInt(p1) << 20n),
    keys = [key2, key2 | (BigInt(p2) << 40n)];
  const data = new Float32Array(256),
    indices = [];
  for (let i = 0; i < 4; i++) {
    let offset = 0;
    for (let j = 0; j < 4; j++) {
      const k = j >> 1,
        id = slot(keys[k], i, k + 2, j % 2, slots[k]);
      indices.push(id);
      const start = (offset + id) * 16;
      data.set(tables[i].subarray(start, start + 16), i * 64 + j * 16);
      offset += slots[k];
    }
  }
  trace?.push(indices);
  return new Tensor("float32", data, [4, 1, 1, 64]);
}
function balanced(tokens) {
  const stack = [];
  for (const t of tokens) {
    if (t.length < 3) continue;
    if (t === "<WARI_SEP>") {
      if (stack.at(-1) !== "WARI") return false;
    } else if (t.startsWith("</")) {
      if (stack.pop() !== t.slice(2, -1)) return false;
    } else if (t.startsWith("<")) stack.push(t.slice(1, -1));
  }
  return !stack.length;
}
export async function decoder(asset, session, status) {
  const meta = JSON.parse(new TextDecoder().decode(await asset("tagged.json")));
  const tables = [];
  for (let i = 0; i < 4; i++) {
    status(`タグ用の埋め込み表を読み込み中 ${i + 1} / 4`);
    tables.push(new Float32Array((await asset(`ple${i}.bin`)).buffer));
  }
  const init = await session("ar_init.onnx", false, "ar", [], false, false),
    step = await session("ar_step.onnx", false, "ar", [], false, false);
  return async function generate(memory, debug) {
    const started = performance.now();
    const { cross } = await init.run(() => ({ memory }));
    let past = new Tensor(
      "float32",
      new Float32Array(8 * 6 * 64),
      [8, 1, 6, 1, 64],
    );
    let cur = meta.bos,
      p1 = 0,
      p2 = 0,
      eos = false;
    const ids = [],
      trace = debug ? [] : null;
    for (let pos = 0; pos < 512; pos++) {
      const out = await step.run(() => ({
        cur: new Tensor("int32", Int32Array.of(cur), [1, 1]),
        pos: new Tensor("int32", Int32Array.of(pos), [1]),
        cross,
        past,
        tau: lookup(tables, meta.slots, cur, p1, p2, trace),
      }));
      past.dispose();
      past = out.present;
      p2 = p1;
      p1 = cur;
      cur = out.next.data[0];
      if (cur === meta.eos) {
        eos = true;
        break;
      }
      ids.push(cur);
    }
    past.dispose();
    cross.dispose();
    const tokens = ids.map((i) => meta.tokens[i]);
    return {
      tagged: tokens.join(""),
      eos,
      balanced: balanced(tokens),
      elapsedMs: performance.now() - started,
      ...(debug ? { arIds: ids, indices: trace } : {}),
    };
  };
}
