// Pillow resamples each axis separately, rounding to uint8 between passes.
function weights(n, m, mode) {
  const ratio = n / m,
    scale = Math.max(1, ratio),
    radius = scale * { box: 0.5, linear: 1, cubic: 2 }[mode];
  return Array.from({ length: m }, (_, i) => {
    const center = (i + 0.5) * ratio,
      start = Math.max(0, Math.floor(center - radius + 0.5)),
      end = Math.min(n, Math.floor(center + radius + 0.5));
    let sum = 0,
      values = [];
    for (let j = start; j < end; j++) {
      const x = (j + 0.5 - center) / scale,
        t = Math.abs(x);
      const v =
        mode === "box"
          ? +(x > -0.5 && x <= 0.5)
          : mode === "linear"
            ? Math.max(0, 1 - t)
            : t < 1
              ? (1.5 * t - 2.5) * t * t + 1
              : t < 2
                ? -0.5 * (((t - 5) * t + 8) * t - 4)
                : 0;
      values.push(v);
      sum += v;
    }
    return { start, coeff: values.map((v) => Math.round((v / sum) * 4194304)) };
  });
}
function resize(data, w, h, W, H, mode) {
  function pass(input, n, m, rows) {
    const output = new Uint8Array(m * rows),
      table = weights(n, m, mode);
    for (let r = 0; r < rows; r++)
      for (let i = 0; i < m; i++) {
        const { start, coeff } = table[i];
        let value = 2097152;
        for (let j = 0; j < coeff.length; j++)
          value += coeff[j] * input[r * n + start + j];
        output[i * rows + r] = Math.min(255, Math.max(0, value >> 22));
      }
    return output;
  }
  return pass(pass(data, w, W, h), h, H, W);
}
export function detector({ data, width, height }) {
  const side = Math.max(width, height),
    square = new Uint8Array(side * side),
    out = new Float32Array(3 * 1024 ** 2);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++)
        square[y * side + x] = data[4 * (y * width + x) + 2 - c];
    const p = resize(square, side, side, 1024, 1024, "cubic"),
      mean = Math.fround([103.53, 116.28, 123.675][c]),
      sd = Math.fround([57.375, 57.12, 58.395][c]);
    for (let i = 0; i < p.length; i++)
      out[c * p.length + i] = Math.fround(p[i] - mean) / sd;
  }
  return out;
}
export function boxes(dets, w, h) {
  const result = [],
    scale = Math.max(w, h) / 1024;
  for (let i = 0; i < dets.length; i += 5) {
    if (dets[i + 4] <= Math.fround(0.3)) continue;
    const [a, b, c, d] = dets.slice(i, i + 4).map((v) => v * scale),
      pad = (d - b) * 0.02;
    const box = [
      Math.max(0, Math.trunc(a)),
      Math.max(0, Math.trunc(b - pad)),
      Math.min(w, Math.trunc(c)),
      Math.min(h, Math.trunc(d + pad)),
    ];
    if (box[2] - box[0] >= 5 && box[3] - box[1] >= 5) result.push(box);
  }
  return result.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
}
export function line({ data, width }, [a, b, c, d]) {
  const vertical = d - b > c - a,
    w = vertical ? d - b : c - a,
    h = vertical ? c - a : d - b;
  let n = Math.floor((96 * w) / h),
    rem = (96 * w) % h;
  if (2 * rem > h || (2 * rem === h && n % 2)) n++;
  n = Math.max(8, n);
  const W = Math.ceil(n / 8) * 8;
  if (W > 4576) return null;
  const gray = new Uint8Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i =
        4 *
        ((vertical ? b + x : b + y) * width + (vertical ? c - 1 - y : a + x));
      gray[y * w + x] =
        (19595 * data[i] + 38470 * data[i + 1] + 7471 * data[i + 2] + 32768) >>
        16;
    }
  const pixels = resize(gray, w, h, n, 96, h > 96 ? "box" : "linear"),
    image = new Float32Array(W * 96);
  for (let y = 0; y < 96; y++)
    for (let x = 0; x < n; x++)
      image[y * W + x] = 1 - Math.fround(pixels[y * n + x] / 255);
  return { W, image, pixels };
}
export function decode(ids, vocab) {
  return ids.map((v, i) => (v && v !== ids[i - 1] ? vocab[v] : "")).join("");
}
