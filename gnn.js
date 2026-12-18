// Adapted from Kotomiya07/kuzushiji-det-gnn docs/app.js at a1bae0dc98ad4c8d2f8616fba10621fa317447ad
import "./reading_order.js";
import { alignLeaders, expandLines } from "./margins.js";
import { Tensor } from "./ort.webgpu.min.mjs";
const RO = self.KuzushijiReadingOrder;
const PAD_DIVISOR = 32;
const DET_STRIDE = 4;
const DET_MAX_OBJS = 1280;
const DET_NMS_IOU = 0.45;
const KNN_K = 12;
const MIN_LINK_PROB = 0.25;
const BEAM_WIDTH = 8;
const PAIR_WEIGHT = 0.25;
const ROI_DIM = 256 * 3 * 3;
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
function ceilToMultiple(x, m) {
  return Math.max(m, Math.ceil(x / m) * m);
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function preprocessImage(img, ENV) {
  const origW = img.width;
  const origH = img.height;
  const longSideScale = ENV.detLongSide / Math.max(origW, origH);
  const areaScale = ENV.isMobile
    ? Math.sqrt(ENV.maxMobilePixels / Math.max(1, origW * origH))
    : Infinity;
  const scale = Math.min(longSideScale, areaScale);
  const roundDimension = areaScale < longSideScale ? Math.floor : Math.round;
  const newW = Math.max(1, roundDimension(origW * scale));
  const newH = Math.max(1, roundDimension(origH * scale));
  const padW = ceilToMultiple(newW, PAD_DIVISOR);
  const padH = ceilToMultiple(newH, PAD_DIVISOR);

  const offscreen = new OffscreenCanvas(newW, newH);
  let rgba;
  try {
    offscreen.width = newW;
    offscreen.height = newH;
    const octx = offscreen.getContext("2d", { willReadFrequently: true });
    octx.imageSmoothingEnabled = true;
    octx.imageSmoothingQuality = "high";
    octx.drawImage(img, 0, 0, newW, newH);
    rgba = octx.getImageData(0, 0, newW, newH).data;
  } finally {
    offscreen.width = 0;
    offscreen.height = 0;
  }

  const planeSize = padH * padW;
  const data = new Float32Array(3 * planeSize); // zero-padded bottom & right

  const inv255 = 1.0 / 255.0;
  const m0 = IMAGENET_MEAN[0],
    m1 = IMAGENET_MEAN[1],
    m2 = IMAGENET_MEAN[2];
  const s0 = 1.0 / IMAGENET_STD[0],
    s1 = 1.0 / IMAGENET_STD[1],
    s2 = 1.0 / IMAGENET_STD[2];

  for (let y = 0; y < newH; y++) {
    const rowSrc = y * newW * 4;
    const rowDst = y * padW;
    for (let x = 0; x < newW; x++) {
      const si = rowSrc + x * 4;
      const di = rowDst + x;
      data[di] = (rgba[si] * inv255 - m0) * s0;
      data[planeSize + di] = (rgba[si + 1] * inv255 - m1) * s1;
      data[2 * planeSize + di] = (rgba[si + 2] * inv255 - m2) * s2;
    }
  }

  /** @type {CpuInput} */
  const input = { type: "float32", data, dims: [1, 3, padH, padW] };
  return { input, origW, origH, newW, newH, padW, padH, scale };
}

function decodeCenterNetPeaks(
  hmLogits,
  wh,
  off,
  fh,
  fw,
  newW,
  newH,
  scale,
  scoreThresh,
  origW = newW / scale,
  origH = newH / scale,
) {
  const hw = fh * fw;
  const preThresh = Math.min(scoreThresh, 0.05);
  const logitPreThresh = Math.log(preThresh / (1.0 - preThresh));

  // Step 1: 3x3 max-pool local peak extraction
  const peaks = [];
  for (let y = 0; y < fh; y++) {
    const y0 = y > 0 ? y - 1 : 0;
    const y1 = y + 1 < fh ? y + 1 : fh - 1;
    const rowOff = y * fw;
    for (let x = 0; x < fw; x++) {
      const idx = rowOff + x;
      const v = hmLogits[idx];
      if (v < logitPreThresh) continue;

      const x0 = x > 0 ? x - 1 : 0;
      const x1 = x + 1 < fw ? x + 1 : fw - 1;
      let isPeak = true;
      for (let ny = y0; ny <= y1 && isPeak; ny++) {
        const nRow = ny * fw;
        for (let nx = x0; nx <= x1; nx++) {
          if (hmLogits[nRow + nx] > v) {
            isPeak = false;
            break;
          }
        }
      }
      if (isPeak) {
        const prob = 1.0 / (1.0 + Math.exp(-v));
        peaks.push({ idx, x, y, score: prob });
      }
    }
  }

  // Step 2: Top-K (DET_MAX_OBJS = 1280) descending by score with deterministic tie-break
  peaks.sort((a, b) => b.score - a.score || a.idx - b.idx);
  const limit = Math.min(DET_MAX_OBJS, peaks.length);

  // Step 3: Filter by scoreThresh and reconstruct boxes in resized space
  const candidates = [];
  for (let i = 0; i < limit; i++) {
    const p = peaks[i];
    if (p.score < scoreThresh) break;

    const idx = p.idx;
    const predW = wh[idx] * DET_STRIDE;
    const predH = wh[hw + idx] * DET_STRIDE;
    const offX = off[idx];
    const offY = off[hw + idx];

    const cx = (p.x + offX) * DET_STRIDE;
    const cy = (p.y + offY) * DET_STRIDE;
    const bw = Math.max(2.0, predW);
    const bh = Math.max(2.0, predH);

    const x1 = clamp(cx - bw * 0.5, 0.0, newW - 1.0);
    const y1 = clamp(cy - bh * 0.5, 0.0, newH - 1.0);
    const x2 = clamp(cx + bw * 0.5, 0.0, newW);
    const y2 = clamp(cy + bh * 0.5, 0.0, newH);
    const area = Math.max(0.0, x2 - x1) * Math.max(0.0, y2 - y1);

    candidates.push({ x1, y1, x2, y2, area, score: p.score });
  }

  // Step 4: Greedy NMS (nms_iou = 0.45, matching torchvision.ops.nms)
  const suppressed = new Uint8Array(candidates.length);
  const invScaleX = origW / Math.max(1, newW);
  const invScaleY = origH / Math.max(1, newH);
  const detections = [];

  for (let i = 0; i < candidates.length; i++) {
    if (suppressed[i]) continue;
    const a = candidates[i];

    const rw = Math.max(1.0, a.x2 - a.x1);
    const rh = Math.max(1.0, a.y2 - a.y1);
    detections.push({
      // Original image space (for Canvas display)
      x: a.x1 * invScaleX,
      y: a.y1 * invScaleY,
      w: rw * invScaleX,
      h: rh * invScaleY,
      // Resized pre-padding space (for RoIAlign & GNN)
      rx: a.x1,
      ry: a.y1,
      rw,
      rh,
      score: a.score,
      order: null,
      col: null,
      posInCol: null,
      colSize: null,
    });

    if (DET_NMS_IOU < 1.0) {
      for (let j = i + 1; j < candidates.length; j++) {
        if (suppressed[j]) continue;
        const b = candidates[j];
        const ix1 = a.x1 > b.x1 ? a.x1 : b.x1;
        const iy1 = a.y1 > b.y1 ? a.y1 : b.y1;
        const ix2 = a.x2 < b.x2 ? a.x2 : b.x2;
        const iy2 = a.y2 < b.y2 ? a.y2 : b.y2;
        const iw = ix2 - ix1;
        if (iw <= 0) continue;
        const ih = iy2 - iy1;
        if (ih <= 0) continue;
        const inter = iw * ih;
        const union = a.area + b.area - inter;
        if (union > 0 && inter / union > DET_NMS_IOU) {
          suppressed[j] = 1;
        }
      }
    }
  }

  return detections;
}
async function detect(page, mobile, run) {
  const bitmap = await createImageBitmap(page);
  const { input, origW, origH, newW, newH, scale } = preprocessImage(bitmap, {
    isMobile: mobile,
    maxMobilePixels: 1280 * 960,
    detLongSide: 1536,
  });
  bitmap.close();
  const { hm_logits, wh, off, feat } = await run("kuzushiji_det_w8_dq.onnx", {
    images: input,
  });
  const [, , fh, fw] = hm_logits.dims;
  const boxes = decodeCenterNetPeaks(
    hm_logits.data,
    wh.data,
    off.data,
    fh,
    fw,
    newW,
    newH,
    scale,
    0.1,
    origW,
    origH,
  ).filter((b) => b.score >= 0.5);
  const roi = RO.roiAlign(feat.data, 256, fh, fw, boxes, 3, 0.25);
  feat.dispose();
  return { boxes, roi, newW, newH };
}
export async function gnn(
  page,
  mobile,
  session,
  gpu,
  blockedStages,
  detGnnPolicy,
) {
  async function run(name, feeds, stage) {
    const engine = await session(
      name,
      gpu,
      stage,
      blockedStages,
      gpu,
      stage === "det-gnn" ? detGnnPolicy : undefined,
    );
    const result = await engine.run(() =>
      Object.fromEntries(
        Object.entries(feeds).map(([key, { type, data, dims }]) => [
          key,
          new Tensor(type, data, dims),
        ]),
      ),
    );
    await engine.release();
    return result;
  }
  const {
    boxes: activeBoxes,
    roi: activeRoiSlice,
    newW,
    newH,
  } = await detect(page, mobile, (name, feeds) => run(name, feeds, "det-gnn"));
  const n = activeBoxes.length;
  function region(chain) {
    const chars = chain.map((i) => activeBoxes[i]);
    return [
      Math.max(0, Math.floor(Math.min(...chars.map((b) => b.x)))),
      Math.max(0, Math.floor(Math.min(...chars.map((b) => b.y)))),
      Math.min(page.width, Math.ceil(Math.max(...chars.map((b) => b.x + b.w)))),
      Math.min(
        page.height,
        Math.ceil(Math.max(...chars.map((b) => b.y + b.h))),
      ),
    ];
  }
  function regions(ordered) {
    const raw = alignLeaders(ordered, activeBoxes)
      .map(region)
      .filter(([x, y, r, b]) => r > x && b > y);
    return expandLines(raw, page.width, page.height);
  }
  if (n < 2) return regions(n ? [[0]] : []);
  const graph = RO.buildCharGraphAndGeo(activeBoxes, newW, newH, KNN_K);
  const charFeeds = {
    roi_pooled: {
      type: "float32",
      data: new Float32Array(activeRoiSlice),
      dims: [n, ROI_DIM],
    },
    node_geo: { type: "float32", data: graph.nodeGeo, dims: [n, 67] },
    knn_idx: { type: "int32", data: graph.knnIdx, dims: [n, KNN_K] },
    knn_valid_f: { type: "float32", data: graph.knnValidF, dims: [n, KNN_K] },
    edge_attr: { type: "float32", data: graph.edgeAttr, dims: [n, KNN_K, 10] },
  };
  const chars = await run("kuzushiji_char_gnn.onnx", charFeeds, "det-gnn-char");
  const charHData = chars.char_h.data;
  const chains = RO.decodeCharChains(
    chars.next_logits.data,
    graph.knnIdx,
    graph.knnValidF,
    n,
    KNN_K,
    MIN_LINK_PROB,
  );
  const m = chains.length;
  if (m < 2) return regions(chains);
  const ci = RO.buildColumnInputs(chains, activeBoxes, newW, newH);
  const colFeeds = {
    char_h: { type: "float32", data: charHData, dims: [n, 256] },
    member_mask_f: { type: "float32", data: ci.memberMaskF, dims: [m, n] },
    col_start_idx: { type: "int32", data: ci.colStartIdx, dims: [m] },
    col_end_idx: { type: "int32", data: ci.colEndIdx, dims: [m] },
    col_geo: { type: "float32", data: ci.colGeo, dims: [m, 67] },
    pair_feat: { type: "float32", data: ci.pairFeat, dims: [m, m, 8] },
    trans_keep_mask: {
      type: "float32",
      data: ci.transKeepMask,
      dims: [m + 1, m + 1],
    },
  };
  const columns = await run(
    "kuzushiji_col_tf.onnx",
    colFeeds,
    "det-gnn-column",
  );
  const order = RO.decodeColumnOrderBeam(
    columns.col_trans_logits.data,
    columns.col_order_a.data,
    m,
    BEAM_WIDTH,
    PAIR_WEIGHT,
  );
  return regions(order.map((i) => chains[i]));
}
