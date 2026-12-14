// Preserve the GNN column order. Move a disconnected leading character only
// when it aligns with the preceding vertical column and lies above that column.
export function alignLeaders(chains, boxes) {
  const result = chains.map((chain) => chain.slice());
  const center = (b) => b.x + b.w / 2;
  for (let i = 1; i < result.length; i++) {
    const right = result[i - 1],
      left = result[i];
    if (right.length < 3 || left.length < 4) continue;
    const head = boxes[left[0]],
      first = boxes[right[0]];
    const body = left.slice(1).map((j) => boxes[j]);
    if (
      head.y + head.h > first.y ||
      head.y + head.h > body[0].y ||
      first.y - head.y > 8 * head.h
    )
      continue;
    if (!body.every((b) => b.x + b.w < head.x && b.y >= head.y)) continue;
    if (
      !right.every(
        (j) => Math.abs(center(boxes[j]) - center(head)) < 0.45 * head.w,
      )
    )
      continue;
    if (
      body.at(-1).y - body[0].y < head.h ||
      boxes[right.at(-1)].y - first.y < head.h
    )
      continue;
    right.unshift(left.shift());
  }
  return result;
}

// Split narrow gaps proportionally between the two requested margins.
// If two raw envelopes overlap already, do not increase their intersection.
export function expandLines(boxes, width, height) {
  const margins = boxes.map(([x, y, r, b]) => {
    const w = r - x,
      h = b - y;
    return [
      Math.ceil(0.05 * w),
      Math.ceil(0.03 * h),
      Math.ceil(0.4 * w),
      Math.ceil(0.03 * h),
    ];
  });
  const out = boxes.map(([x, y, r, b], i) => {
    const [l, t, u, v] = margins[i];
    return [
      Math.max(0, x - l),
      Math.max(0, y - t),
      Math.min(width, r + u),
      Math.min(height, b + v),
    ];
  });
  for (let i = 0; i < boxes.length; i++)
    for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i],
        b = boxes[j];
      if (
        [0, 1].some(
          (k) => out[i][k + 2] <= out[j][k] || out[j][k + 2] <= out[i][k],
        )
      )
        continue;
      const axis = [0, 1].find((k) => a[k + 2] <= b[k] || b[k + 2] <= a[k]);
      if (axis === undefined) {
        for (const k of [0, 1]) {
          if (a[k] <= b[k]) out[j][k] = b[k];
          if (b[k] <= a[k]) out[i][k] = a[k];
          if (a[k + 2] >= b[k + 2]) out[j][k + 2] = b[k + 2];
          if (b[k + 2] >= a[k + 2]) out[i][k + 2] = a[k + 2];
        }
        continue;
      }
      const [first, last] = a[axis] < b[axis] ? [i, j] : [j, i];
      const end = boxes[first][axis + 2],
        gap = boxes[last][axis] - end;
      const share = margins[first][axis + 2];
      const boundary =
        end + Math.round((gap * share) / (share + margins[last][axis]));
      out[first][axis + 2] = Math.min(out[first][axis + 2], boundary);
      out[last][axis] = Math.max(out[last][axis], boundary);
    }
  return out;
}
