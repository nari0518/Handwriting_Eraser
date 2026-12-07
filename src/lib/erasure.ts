/**
 * Handwriting erasure engine.
 *
 * Given an image and bounding boxes (0-1000 normalized) that enclose
 * handwriting, removes the handwriting while preserving:
 *  - printed lines (rules, dotted lines, answer-box borders) that cross the box
 *  - paper texture, shading and lighting gradients
 *
 * Pipeline per box:
 *  1. Estimate a spatially-varying background with grayscale morphological
 *     closing (thin dark strokes are removed from the estimate, broad shading
 *     is kept) and a robust paper-plane fit anchored on the ring's brightest
 *     cluster (paper gaps inside ink-dominated rings still anchor the fit;
 *     IRLS rejects adjacent handwriting).
 *  2. Classify ink pixels with noise-adaptive, bias-corrected thresholds
 *     (statistics from the ring around the box), then flood from confident
 *     seeds through faint pixels (hysteresis) so faint pencil strokes are
 *     captured while light printed shading is not.
 *  3. Handle wide dark masses (marker fills, solid scribbles, dense hatching
 *     the closing cannot remove) with a connectivity pass: components of
 *     "darker than the broad background" pixels that contain a sharp-rim
 *     seed (rim detection runs on a stroke-cleaned image, so handwriting on
 *     a soft shadow never drags the shadow into the mask). Enclosed holes
 *     (the invisible interiors of very thick strokes) are erased as well;
 *     light areas enclosed by marks are only re-rendered with their local
 *     background.
 *  4. Detect printed lines crossing the box and protect exactly the pixels
 *     belonging to those lines (width-aware: extra ink stacked on a line,
 *     e.g. handwriting written on a rule, is still erased; lines that sit in
 *     an ink-packed band — hatching that merely continues across the margins
 *     — are not treated as printed lines).
 *  5. Fill the erased pixels with diffusion inpainting seeded with the local
 *     background, then re-apply the surrounding paper texture statistics.
 */

export type BoundingBox = {
  ymin: number;
  xmin: number;
  ymax: number;
  xmax: number;
};

export type RasterImage = {
  data: Uint8ClampedArray;
  width: number;
  height: number;
};

export type EraseOptions = {
  /** 0-100. Higher detects fainter marks. */
  sensitivity?: number;
};

export type EraseStats = {
  boxesProcessed: number;
  pixelsErased: number;
  pixelsProtected: number;
};

const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

const luma = (r: number, g: number, b: number) => 0.299 * r + 0.587 * g + 0.114 * b;

/**
 * Normalize / clean model output: sort corners, clamp to 0-1000,
 * drop degenerate boxes and near-duplicates.
 */
export function sanitizeBoxes(boxes: BoundingBox[]): BoundingBox[] {
  const out: BoundingBox[] = [];
  for (const b of boxes || []) {
    if (!b || ![b.ymin, b.xmin, b.ymax, b.xmax].every((v) => typeof v === 'number' && isFinite(v))) continue;
    const xmin = clamp(Math.round(Math.min(b.xmin, b.xmax)), 0, 1000);
    const xmax = clamp(Math.round(Math.max(b.xmin, b.xmax)), 0, 1000);
    const ymin = clamp(Math.round(Math.min(b.ymin, b.ymax)), 0, 1000);
    const ymax = clamp(Math.round(Math.max(b.ymin, b.ymax)), 0, 1000);
    if (xmax - xmin < 2 || ymax - ymin < 2) continue;
    // Skip near-duplicates (IoU > 0.85 with an existing box).
    let dup = false;
    for (const o of out) {
      const ix = Math.min(o.xmax, xmax) - Math.max(o.xmin, xmin);
      const iy = Math.min(o.ymax, ymax) - Math.max(o.ymin, ymin);
      if (ix <= 0 || iy <= 0) continue;
      const inter = ix * iy;
      const a1 = (o.xmax - o.xmin) * (o.ymax - o.ymin);
      const a2 = (xmax - xmin) * (ymax - ymin);
      if (inter / Math.min(a1, a2) > 0.85) {
        dup = true;
        break;
      }
    }
    if (!dup) out.push({ ymin, xmin, ymax, xmax });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Morphology (separable min / max filters)
// ---------------------------------------------------------------------------

function morph1D(
  src: Float32Array,
  dst: Float32Array,
  w: number,
  h: number,
  r: number,
  horizontal: boolean,
  isMax: boolean,
): void {
  const len = horizontal ? w : h;
  const outer = horizontal ? h : w;
  const strideSrc = horizontal ? 1 : w;
  const strideOuter = horizontal ? w : 1;
  for (let o = 0; o < outer; o++) {
    const base = o * strideOuter;
    for (let i = 0; i < len; i++) {
      let v = src[base + i * strideSrc];
      const i0 = Math.max(0, i - r);
      const i1 = Math.min(len - 1, i + r);
      for (let j = i0; j <= i1; j++) {
        const s = src[base + j * strideSrc];
        if (isMax ? s > v : s < v) v = s;
      }
      dst[base + i * strideSrc] = v;
    }
  }
}

/** Grayscale dilation (= local max over a window). */
function morphDilate(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  morph1D(src, tmp, w, h, r, true, true);
  morph1D(tmp, out, w, h, r, false, true);
  return out;
}

/** Grayscale erosion (= local min over a window). */
function morphErode(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  morph1D(src, tmp, w, h, r, true, false);
  morph1D(tmp, out, w, h, r, false, false);
  return out;
}

/** Grayscale closing (= erosion of dilation): removes thin dark structures. */
function morphClosing(src: Float32Array, w: number, h: number, r: number): Float32Array {
  return morphErode(morphDilate(src, w, h, r), w, h, r);
}

// ---------------------------------------------------------------------------
// Robust plane fit (paper level used to catch very thick strokes)
// ---------------------------------------------------------------------------

type Plane = { a: number; b: number; c: number };

function evalPlane(p: Plane, x: number, y: number): number {
  return p.a * x + p.b * y + p.c;
}

/** Least squares fit z ≈ a*x + b*y + c on the given samples. */
function fitPlane(xs: number[], ys: number[], zs: number[], idx: number[]): Plane {
  let sxx = 0, sxy = 0, sx = 0, syy = 0, sy = 0, sz = 0, sxz = 0, syz = 0;
  const n = idx.length;
  for (const i of idx) {
    const x = xs[i], y = ys[i], z = zs[i];
    sxx += x * x; sxy += x * y; sx += x; syy += y * y; sy += y;
    sz += z; sxz += x * z; syz += y * z;
  }
  // Solve the 3x3 normal equation via Cramer's rule.
  const det =
    sxx * (syy * n - sy * sy) -
    sxy * (sxy * n - sy * sx) +
    sx * (sxy * sy - syy * sx);
  if (Math.abs(det) < 1e-6 || n < 3) return { a: 0, b: 0, c: sz / Math.max(1, n) };
  const a = (sxz * (syy * n - sy * sy) - sxy * (syz * n - sy * sz) + sx * (syz * sy - syy * sz)) / det;
  const b = (sxx * (syz * n - sz * sy) - sxz * (sxy * n - sy * sx) + sx * (sxy * sz - syz * sx)) / det;
  const c = (sxx * (syy * sz - sy * syz) - sxy * (sxy * sz - sy * sxz) + sx * (sxy * syz - syy * sxz)) / det;
  return { a, b, c };
}

/**
 * Fit planes to ring samples around the box with outlier rejection.
 * The fit is anchored on the BRIGHT cluster (paper + light shading): when the
 * ring is dominated by dense ink (hatching, scribbles), a naive robust fit
 * would lock onto the ink cluster and treat the paper as outliers, which
 * silently disables every paper-referenced criterion downstream. Samples more
 * than 25 luma below the ring's near-max are excluded before fitting; the
 * IRLS then handles remaining contamination (adjacent handwriting).
 */
function fitPaperPlanes(
  ringX: number[],
  ringY: number[],
  ringR: number[],
  ringG: number[],
  ringB: number[],
): { r: Plane; g: Plane; b: Plane; luma: Plane } {
  const n = ringX.length;
  const ringL = ringR.map((r, i) => luma(r, ringG[i], ringB[i]));
  const fallback = (zs: number[]): Plane => {
    let s = 0;
    for (const z of zs) s += z;
    return { a: 0, b: 0, c: zs.length ? s / zs.length : 255 };
  };
  if (n < 12) {
    return { r: fallback(ringR), g: fallback(ringG), b: fallback(ringB), luma: fallback(ringL) };
  }
  // Bright-cluster anchor: samples within 25 luma of the ring's near-max.
  // The near-max is taken at the 99.5th percentile so that even a handful of
  // paper-gap pixels inside ink-dominated rings (dense hatching) anchor the
  // fit on paper, while single noise spikes cannot drag the anchor up.
  const lSorted = [...ringL].sort((a, b) => b - a);
  const nearMax = lSorted[Math.floor(n * 0.005)] ?? lSorted[0];
  let idx: number[] = [];
  for (let i = 0; i < n; i++) if (ringL[i] >= nearMax - 25) idx.push(i);
  if (idx.length < 12) idx = Array.from({ length: n }, (_, i) => i);

  let lumaPlane = fitPlane(ringX, ringY, ringL, idx);
  for (let round = 0; round < 2; round++) {
    const res = idx.map((i) => Math.abs(ringL[i] - evalPlane(lumaPlane, ringX[i], ringY[i])));
    const sorted = [...res].sort((p, q) => p - q);
    const mad = sorted[Math.floor(sorted.length / 2)] || 1;
    const sigma = Math.max(1.5, 1.4826 * mad);
    idx = idx.filter((i, k) => res[k] < 2.8 * sigma);
    if (idx.length < 8) break;
    lumaPlane = fitPlane(ringX, ringY, ringL, idx);
  }
  return {
    r: fitPlane(ringX, ringY, ringR, idx),
    g: fitPlane(ringX, ringY, ringG, idx),
    b: fitPlane(ringX, ringY, ringB, idx),
    luma: lumaPlane,
  };
}

// ---------------------------------------------------------------------------
// Crossing printed-line detection & protection
// ---------------------------------------------------------------------------

type CrossingLine = {
  horizontal: boolean;
  /** Intercept and slope of the path (y = p0 + slope*(x - p1), or transposed). */
  p0: number;
  p1: number;
  slope: number;
  thickness: number;
  solid: boolean;
  /** Average color of the line sampled at the margins. */
  r: number;
  g: number;
  b: number;
};

/**
 * Detect printed lines that enter the box through one side and leave through
 * the opposite side (rules, dotted lines, borders). Handwriting rarely
 * continues across both margins with a straight, consistent path.
 */
function detectCrossingLines(
  cand: Uint8Array,
  core: Uint8Array,
  rArr: Float32Array,
  gArr: Float32Array,
  bArr: Float32Array,
  rw: number,
  rh: number,
  bx0: number,
  by0: number,
  bx1: number,
  by1: number,
): CrossingLine[] {
  const lines: CrossingLine[] = [];
  const M = 6; // margin depth

  const inkRow = (y: number, x0: number, x1: number): number => {
    for (let x = x0; x <= x1; x++) if (cand[y * rw + x]) return 1;
    return 0;
  };
  const inkCol = (x: number, y0: number, y1: number): number => {
    for (let y = y0; y <= y1; y++) if (cand[y * rw + x]) return 1;
    return 0;
  };

  // --- Horizontal lines: rows with ink on BOTH left and right margins ---
  const l0 = bx0 - M, l1 = bx0 - 1, r0 = bx1 + 1, r1 = bx1 + M;
  const candRows: number[] = [];
  if (l0 >= 0 && r1 < rw) {
    for (let y = Math.max(0, by0 - 3); y <= Math.min(rh - 1, by1 + 3); y++) {
      if (inkRow(y, l0, l1) && inkRow(y, r0, r1)) candRows.push(y);
    }
  }
  // Cluster consecutive rows (allowing small gaps from a dotted pattern).
  const rowClusters: number[][] = [];
  for (const y of candRows) {
    const last = rowClusters[rowClusters.length - 1];
    if (last && y - last[last.length - 1] <= 2) last.push(y);
    else rowClusters.push([y]);
  }

  for (const cluster of rowClusters) {
    if (cluster.length > 14) continue; // too thick to be a printed line
    const yMid = cluster[0] + (cluster[cluster.length - 1] - cluster[0]) / 2;
    // Centroids of ink in each margin strip, and coverage along the path.
    let ly = 0, ln = 0, ry = 0, rn = 0, lc = 0, rc = 0, ln0 = 0;
    let lR = 0, lG = 0, lB = 0, rR = 0, rG = 0, rB = 0;
    for (let x = l0; x <= l1; x++) {
      for (const y of cluster) {
        if (cand[y * rw + x]) {
          ly += y; ln++; lR += rArr[y * rw + x]; lG += gArr[y * rw + x]; lB += bArr[y * rw + x];
        }
      }
      if (inkRow(Math.round(yMid), x, x)) lc++;
      ln0++;
    }
    for (let x = r0; x <= r1; x++) {
      for (const y of cluster) {
        if (cand[y * rw + x]) {
          ry += y; rn++; rR += rArr[y * rw + x]; rG += gArr[y * rw + x]; rB += bArr[y * rw + x];
        }
      }
      if (inkRow(Math.round(yMid), x, x)) rc++;
    }
    // Require a real structure in both margins (not stray noise).
    if (ln < 2 || rn < 2) continue;
    // Require some confident ink as well, so pure-noise rows are rejected.
    let coreIn = 0;
    for (let x = l0; x <= r1; x++) {
      for (const y of cluster) if (core[y * rw + x]) coreIn++;
    }
    if (coreIn < 2) continue;
    const yL = ly / ln;
    const yR = ry / rn;
    const xL = (l0 + l1) / 2;
    const xR = (r0 + r1) / 2;
    const span = xR - xL;
    // Reject wild slopes (scan skew is a few degrees, not 30).
    if (Math.abs(yR - yL) > 0.14 * span + 4) continue;
    const coverage = (lc / ln0 + rc / ln0) / 2;
    // Dotted lines only cover part of the path; require at least 30%.
    if (coverage < 0.3) continue;

    // Thickness: widest vertical ink run through the path in the margins.
    let t = 1;
    for (const x of [l0, l0 + 1, r1 - 1, r1]) {
      const yc = Math.round(yL + ((yR - yL) * (x - xL)) / span);
      let up = yc, dn = yc;
      while (up - 1 >= 0 && cand[(up - 1) * rw + x] && yc - up < 10) up--;
      while (dn + 1 < rh && cand[(dn + 1) * rw + x] && dn - yc < 10) dn++;
      t = Math.max(t, dn - up + 1);
    }
    t = clamp(t, 1, 10);
    // Isolation check: a real printed line sits in a mostly-empty band.
    // When the band around the path is packed with ink (hatching, dense
    // scribbles that merely happen to continue across both margins), this is
    // not a printed line — protecting it would preserve handwriting.
    let band = 0, bandInk = 0;
    for (const x of [l0, l0 + 1, r1 - 1, r1]) {
      const yc = Math.round(yL + ((yR - yL) * (x - xL)) / span);
      for (let y = Math.max(0, yc - t - 4); y <= Math.min(rh - 1, yc + t + 4); y++) {
        band++;
        if (cand[y * rw + x]) bandInk++;
      }
    }
    if (band === 0 || bandInk / band > 0.45) continue;
    lines.push({
      horizontal: true,
      p0: yL,
      p1: xL,
      slope: (yR - yL) / span,
      thickness: t,
      solid: coverage >= 0.78,
      r: (lR + rR) / Math.max(1, ln + rn),
      g: (lG + rG) / Math.max(1, ln + rn),
      b: (lB + rB) / Math.max(1, ln + rn),
    });
  }

  // --- Vertical lines: columns with ink on BOTH top and bottom margins ---
  const t0 = by0 - M, t1 = by0 - 1, b0 = by1 + 1, b1 = by1 + M;
  const candCols: number[] = [];
  if (t0 >= 0 && b1 < rh) {
    for (let x = Math.max(0, bx0 - 3); x <= Math.min(rw - 1, bx1 + 3); x++) {
      if (inkCol(x, t0, t1) && inkCol(x, b0, b1)) candCols.push(x);
    }
  }
  const colClusters: number[][] = [];
  for (const x of candCols) {
    const last = colClusters[colClusters.length - 1];
    if (last && x - last[last.length - 1] <= 2) last.push(x);
    else colClusters.push([x]);
  }

  for (const cluster of colClusters) {
    if (cluster.length > 14) continue;
    const xMid = cluster[0] + (cluster[cluster.length - 1] - cluster[0]) / 2;
    let tsum = 0, tn = 0, bsum = 0, bn = 0, tc = 0, bc = 0, tn0 = 0;
    let tR = 0, tG = 0, tB = 0, bR = 0, bG = 0, bB = 0;
    for (let y = t0; y <= t1; y++) {
      for (const x of cluster) {
        if (cand[y * rw + x]) {
          tsum += x; tn++; tR += rArr[y * rw + x]; tG += gArr[y * rw + x]; tB += bArr[y * rw + x];
        }
      }
      if (inkCol(Math.round(xMid), y, y)) tc++;
      tn0++;
    }
    for (let y = b0; y <= b1; y++) {
      for (const x of cluster) {
        if (cand[y * rw + x]) {
          bsum += x; bn++; bR += rArr[y * rw + x]; bG += gArr[y * rw + x]; bB += bArr[y * rw + x];
        }
      }
      if (inkCol(Math.round(xMid), y, y)) bc++;
    }
    if (tn < 2 || bn < 2) continue;
    let coreIn = 0;
    for (let y = t0; y <= b1; y++) {
      for (const x of cluster) if (core[y * rw + x]) coreIn++;
    }
    if (coreIn < 2) continue;
    const xT = tsum / tn;
    const xB = bsum / bn;
    const yT = (t0 + t1) / 2;
    const yB = (b0 + b1) / 2;
    const span = yB - yT;
    if (Math.abs(xB - xT) > 0.14 * span + 4) continue;
    const coverage = (tc / tn0 + bc / tn0) / 2;
    if (coverage < 0.3) continue;

    let t = 1;
    for (const y of [t0, t0 + 1, b1 - 1, b1]) {
      const xc = Math.round(xT + ((xB - xT) * (y - yT)) / span);
      let lf = xc, rt = xc;
      while (lf - 1 >= 0 && cand[y * rw + lf - 1] && xc - lf < 10) lf--;
      while (rt + 1 < rw && cand[y * rw + rt + 1] && rt - xc < 10) rt++;
      t = Math.max(t, rt - lf + 1);
    }
    t = clamp(t, 1, 10);
    // Same isolation check as for horizontal lines.
    let band = 0, bandInk = 0;
    for (const y of [t0, t0 + 1, b1 - 1, b1]) {
      const xc = Math.round(xT + ((xB - xT) * (y - yT)) / span);
      for (let x = Math.max(0, xc - t - 4); x <= Math.min(rw - 1, xc + t + 4); x++) {
        band++;
        if (cand[y * rw + x]) bandInk++;
      }
    }
    if (band === 0 || bandInk / band > 0.45) continue;
    lines.push({
      horizontal: false,
      p0: xT,
      p1: yT,
      slope: (xB - xT) / span,
      thickness: t,
      solid: coverage >= 0.78,
      r: (tR + bR) / Math.max(1, tn + bn),
      g: (tG + bG) / Math.max(1, tn + bn),
      b: (tB + bB) / Math.max(1, tn + bn),
    });
  }

  return lines;
}

// ---------------------------------------------------------------------------
// Main per-box erasure
// ---------------------------------------------------------------------------

export function eraseHandwriting(
  img: RasterImage,
  boxes: BoundingBox[],
  options: EraseOptions = {},
): EraseStats {
  const stats: EraseStats = { boxesProcessed: 0, pixelsErased: 0, pixelsProtected: 0 };
  const sens = clamp(options.sensitivity ?? 50, 0, 100);
  // Higher sensitivity -> lower thresholds (catch fainter marks).
  // Wide range so the slider really means something: at 0 only obvious marks
  // are erased (~2x thresholds), at 100 even barely-visible traces go (~0.5x).
  const thrMul = 2.0 - 1.5 * (sens / 100);

  for (const box of sanitizeBoxes(boxes)) {
    const r = eraseBox(img, box, thrMul);
    stats.boxesProcessed++;
    stats.pixelsErased += r.erased;
    stats.pixelsProtected += r.protected;
  }
  return stats;
}

function eraseBox(
  img: RasterImage,
  box: BoundingBox,
  thrMul: number,
): { erased: number; protected: number } {
  const W = img.width;
  const H = img.height;
  const data = img.data;

  // Box in pixel coordinates.
  const ix0 = clamp(Math.floor((box.xmin / 1000) * W), 0, W - 1);
  const ix1 = clamp(Math.ceil((box.xmax / 1000) * W), 0, W);
  const iy0 = clamp(Math.floor((box.ymin / 1000) * H), 0, H - 1);
  const iy1 = clamp(Math.ceil((box.ymax / 1000) * H), 0, H);
  const bw = ix1 - ix0;
  const bh = iy1 - iy0;
  if (bw < 2 || bh < 2) return { erased: 0, protected: 0 };

  // Detection region = box + padding (context for background & line margins).
  const P = 24;
  const rx0 = Math.max(0, ix0 - P);
  const ry0 = Math.max(0, iy0 - P);
  const rx1 = Math.min(W, ix1 + P);
  const ry1 = Math.min(H, iy1 + P);
  const rw = rx1 - rx0;
  const rh = ry1 - ry0;

  // Box coords inside the region.
  const bx0 = ix0 - rx0;
  const by0 = iy0 - ry0;
  const bx1 = ix1 - rx0; // exclusive
  const by1 = iy1 - ry0;

  // --- Extract region ---
  const rArr = new Float32Array(rw * rh);
  const gArr = new Float32Array(rw * rh);
  const bArr = new Float32Array(rw * rh);
  const lum = new Float32Array(rw * rh);
  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      const src = ((y + ry0) * W + (x + rx0)) * 4;
      const i = y * rw + x;
      rArr[i] = data[src];
      gArr[i] = data[src + 1];
      bArr[i] = data[src + 2];
      lum[i] = luma(rArr[i], gArr[i], bArr[i]);
    }
  }

  // --- Background estimate: per-channel morphological closing ---
  // Removes thin dark strokes from the estimate while keeping paper shading.
  const bgRad = clamp(Math.round(Math.min(bw, bh) / 4), 4, 14);
  const bgR = morphClosing(rArr, rw, rh, bgRad);
  const bgG = morphClosing(gArr, rw, rh, bgRad);
  const bgB = morphClosing(bArr, rw, rh, bgRad);
  const bgLum = new Float32Array(rw * rh);
  for (let i = 0; i < rw * rh; i++) bgLum[i] = luma(bgR[i], bgG[i], bgB[i]);

  // --- Paper planes from the ring outside the box (thick-stroke reference) ---
  const ringX: number[] = [];
  const ringY: number[] = [];
  const ringR: number[] = [];
  const ringG: number[] = [];
  const ringB: number[] = [];
  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      const inside = x >= bx0 && x < bx1 && y >= by0 && y < by1;
      if (!inside && ((x + y) & 1) === 0) {
        ringX.push(x);
        ringY.push(y);
        ringR.push(rArr[y * rw + x]);
        ringG.push(gArr[y * rw + x]);
        ringB.push(bArr[y * rw + x]);
      }
    }
  }
  const planes = fitPaperPlanes(ringX, ringY, ringR, ringG, ringB);

  // --- Noise-adaptive thresholds ---
  // The closing operator has a systematic positive bias on noisy paper
  // (it always returns >= the input), so center the residual by its median
  // before deriving thresholds from the noise level. All statistics are
  // estimated on the ring outside the box: when a box is packed with dense
  // ink (hatching, filled-in answers — easily >50% coverage), region-wide
  // statistics would be dominated by the ink itself and faint strokes would
  // silently stop being detected.
  const useRing = ringX.length >= 24;
  const resVals: number[] = [];
  const cdistRaw: number[] = [];
  const cdistAt = (i: number) =>
    Math.abs(rArr[i] - bgR[i]) + Math.abs(gArr[i] - bgG[i]) + Math.abs(bArr[i] - bgB[i]);
  if (useRing) {
    for (let k = 0; k < ringX.length; k++) {
      const i = ringY[k] * rw + ringX[k];
      resVals.push(bgLum[i] - lum[i]);
      cdistRaw.push(cdistAt(i));
    }
  } else {
    for (let i = 0; i < rw * rh; i++) {
      resVals.push(bgLum[i] - lum[i]);
      cdistRaw.push(cdistAt(i));
    }
  }
  const sorted = [...resVals].sort((a, b) => a - b);
  // Quantile-based estimates. The lower quantiles belong to the paper cluster
  // even when ink covers much of the sampling area (dense hatching extends
  // into the ring as well). For the paper cluster ~ N(bias, sigma):
  //   p10 = bias - 1.28*sigma, p25 = bias - 0.67*sigma
  // which gives sigma = (p25 - p10) / 0.607 and bias = p10 + 2.47*(p25 - p10).
  const n0 = sorted.length || 1;
  const p10 = sorted[Math.floor(n0 * 0.1)] ?? 0;
  const p25 = sorted[Math.floor(n0 * 0.25)] ?? 0;
  const sigma = clamp((p25 - p10) / 0.607, 0.8, 20);
  const bias = p10 + 2.47 * (p25 - p10);

  // Same bias correction for the color distance to the closing background.
  const cSorted = [...cdistRaw].sort((a, b) => a - b);
  const cn = cSorted.length || 1;
  const cP10 = cSorted[Math.floor(cn * 0.1)] ?? 0;
  const cP25 = cSorted[Math.floor(cn * 0.25)] ?? 0;
  const cBias = cP10 + 2.47 * (cP25 - cP10);

  const coreT = Math.max(5, 2.8 * sigma) * thrMul;
  const looseT = Math.max(3, 2.0 * sigma) * thrMul;
  const colorCoreT = coreT * 2.6;
  const colorLooseT = looseT * 2.6;

  // --- Ink classification ---
  const n = rw * rh;
  const core = new Uint8Array(n);
  const cand = new Uint8Array(n); // flood candidates (loose | blob)
  const isBlob = new Uint8Array(n);
  const darkA = new Float32Array(n); // bias-corrected darkness, reused later
  for (let i = 0; i < n; i++) {
    const dark = bgLum[i] - lum[i] - bias;
    darkA[i] = dark;
    const cdist = Math.max(0, cdistAt(i) - cBias);
    const isCore = dark > coreT || cdist > colorCoreT;
    const isLoose = dark > looseT || cdist > colorLooseT;
    if (isCore) core[i] = 1;
    if (isLoose) cand[i] = 1;
  }

  // Thick dark masses (marker fills, solid scribbles, dense hatching that the
  // closing cannot remove): sharp-rim detection on a stroke-cleaned image --
  // core pixels are replaced by the background first, so thin strokes and
  // handwriting sitting on a soft shadow never qualify as a rim (they would
  // otherwise drag the surrounding shadow into the mask). The range window
  // responds only to the mass's own boundary.
  const lumClean = new Float32Array(n);
  for (let i = 0; i < n; i++) lumClean[i] = core[i] ? bgLum[i] : lum[i];
  const lumMax = morphDilate(lumClean, rw, rh, 10);
  const lumMin = morphErode(lumClean, rw, rh, 10);
  for (let i = 0; i < n; i++) {
    const x = i % rw;
    const y = (i / rw) | 0;
    const blob =
      lumMax[i] - lumMin[i] > 24 && evalPlane(planes.luma, x, y) - lum[i] > 30;
    if (blob) {
      isBlob[i] = 1;
      cand[i] = 1;
    }
  }

  // --- Crossing printed lines (from pristine data) ---
  const lines = detectCrossingLines(cand, core, rArr, gArr, bArr, rw, rh, bx0, by0, bx1, by1);
  const protect = new Uint8Array(n);
  const lineColorR = new Float32Array(n);
  const lineColorG = new Float32Array(n);
  const lineColorB = new Float32Array(n);

  for (const line of lines) {
    const halfT = (line.thickness - 1) / 2;
    const along0 = line.horizontal ? bx0 : by0;
    const along1 = line.horizontal ? bx1 : by1;
    const crossLen = line.horizontal ? rh : rw;
    for (let a = along0; a < along1; a++) {
      // Path position across the box.
      const pos = line.p0 + line.slope * (a - line.p1);
      const searchR = Math.ceil(halfT) + 3;
      // Find the ink run nearest the predicted path.
      let found = -1;
      for (let d = 0; d <= searchR; d++) {
        for (const s of d === 0 ? [0] : [-d, d]) {
          const y = Math.round(pos) + s;
          if (y < 0 || y >= crossLen) continue;
          const idx = line.horizontal ? y * rw + a : a * rw + y;
          if (cand[idx]) {
            found = y;
            break;
          }
        }
        if (found >= 0) break;
      }
      if (found < 0) continue;

      // Expand the run along the crossing axis.
      let up = found, dn = found;
      for (;;) {
        const y = up - 1;
        if (y < 0) break;
        const idx = line.horizontal ? y * rw + a : a * rw + y;
        if (!cand[idx] || found - y > 24) break;
        up = y;
      }
      for (;;) {
        const y = dn + 1;
        if (y >= crossLen) break;
        const idx = line.horizontal ? y * rw + a : a * rw + y;
        if (!cand[idx] || y - found > 24) break;
        dn = y;
      }
      const runH = dn - up + 1;

      let keepLo: number, keepHi: number;
      if (runH <= line.thickness + 4) {
        // Column is just the line (solid segment or dash): keep all of it.
        keepLo = up;
        keepHi = dn;
      } else if (line.solid) {
        // Extra ink stacked on the line (e.g. a descender crossing a rule):
        // keep only the line-thickness slice, erase the rest.
        keepLo = Math.max(up, Math.round(pos - halfT));
        keepHi = Math.min(dn, Math.round(pos + halfT));
      } else {
        // Dashed line with handwriting on top: sacrifice the dash, erase all.
        continue;
      }

      for (let y = keepLo; y <= keepHi; y++) {
        const idx = line.horizontal ? y * rw + a : a * rw + y;
        protect[idx] = 1;
        lineColorR[idx] = line.r;
        lineColorG[idx] = line.g;
        lineColorB[idx] = line.b;
      }
    }
  }

  // --- Flood-fill the ink mask: seeds (core|blob) grow through loose pixels ---
  const mask = new Uint8Array(n);
  const stack: number[] = [];
  for (let i = 0; i < n; i++) {
    // Only classify inside the actual box; margins are context only.
    const x = i % rw;
    const y = (i / rw) | 0;
    const inside = x >= bx0 && x < bx1 && y >= by0 && y < by1;
    if (!inside) continue;
    if (protect[i]) continue;
    if (core[i] || isBlob[i]) {
      mask[i] = 1;
      stack.push(i);
    }
  }
  while (stack.length > 0) {
    const i = stack.pop()!;
    const x = i % rw;
    const y = (i / rw) | 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = x + dx;
        const ny = y + dy;
        if (nx < bx0 || nx >= bx1 || ny < by0 || ny >= by1) continue;
        const j = ny * rw + nx;
        if (mask[j] || protect[j] || !cand[j]) continue;
        mask[j] = 1;
        stack.push(j);
      }
    }
  }

  // Standalone faint marks (all-loose components, e.g. light pencil that never
  // reaches the core threshold) are erased when large enough to be a stroke
  // rather than noise.
  for (let y = by0; y < by1; y++) {
    for (let x = bx0; x < bx1; x++) {
      const i = y * rw + x;
      if (mask[i] || protect[i] || !cand[i]) continue;
      // BFS the component.
      const comp: number[] = [i];
      mask[i] = 2; // temporary mark
      for (let k = 0; k < comp.length; k++) {
        const ci = comp[k];
        const cx = ci % rw;
        const cy = (ci / rw) | 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = cx + dx;
            const ny = cy + dy;
            if (nx < bx0 || nx >= bx1 || ny < by0 || ny >= by1) continue;
            const j = ny * rw + nx;
            if (mask[j] || protect[j] || !cand[j]) continue;
            mask[j] = 2;
            comp.push(j);
          }
        }
      }
      // Too small to be a stroke, or too faint for the current sensitivity
      // level (paper noise / barely-visible marks at low sensitivity):
      // treat as paper and unmark.
      let dsum = 0;
      for (const ci of comp) dsum += darkA[ci];
      if (comp.length < 12 || dsum / comp.length < 0.85 * coreT) {
        for (const ci of comp) mask[ci] = 0;
      }
    }
  }

  const masked: number[] = [];

  // --- Wide dark masses: connectivity pass ---
  // Components of "darker than the broad background by >30" pixels that
  // contain a sharp-rim seed (isBlob) become mask, including their interiors
  // even when they cross the box border or are invisible to the closing.
  // Smooth dark areas (soft shadows) have no sharp-rim seed and never enter
  // the mask through this pass.
  const mass = new Uint8Array(n);
  const q: number[] = [];
  for (let i = 0; i < n; i++) {
    if (isBlob[i] && !core[i] && !protect[i]) {
      mass[i] = 1;
      q.push(i);
    }
  }
  while (q.length) {
    const i = q.pop() as number;
    const x = i % rw;
    const y = (i / rw) | 0;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = y + dy;
      if (ny < 0 || ny >= rh) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx;
        if (nx < 0 || nx >= rw) continue;
        const j = ny * rw + nx;
        if (mass[j] || core[j] || protect[j]) continue;
        if (evalPlane(planes.luma, nx, ny) - lum[j] > 30) {
          mass[j] = 1;
          q.push(j);
        }
      }
    }
  }
  for (let i = 0; i < n; i++) {
    if (mass[i] && !mask[i]) {
      mask[i] = 3;
      masked.push(i);
    }
  }

  // --- Fill enclosed holes ---
  // Very thick strokes escape the classification above: the closing-based
  // background follows their interior (too wide to be removed), so only their
  // boundary is detected. Any non-masked area fully enclosed by erased ink is
  // therefore erased as well. The fill reconstructs the local background
  // there, so paper or printed shading enclosed by a circled mark is simply
  // re-rendered — only genuine stroke interiors disappear. Protected
  // (printed-line) pixels act as barriers, so a rule passing through such a
  // region survives.
  const reach = new Uint8Array(n);
  const queue: number[] = [];
  const trySeed = (x: number, y: number) => {
    const i = y * rw + x;
    if (!mask[i] && !protect[i] && !reach[i]) {
      reach[i] = 1;
      queue.push(i);
    }
  };
  for (let x = bx0; x < bx1; x++) {
    trySeed(x, by0);
    trySeed(x, by1 - 1);
  }
  for (let y = by0; y < by1; y++) {
    trySeed(bx0, y);
    trySeed(bx1 - 1, y);
  }
  for (let q = 0; q < queue.length; q++) {
    const i = queue[q];
    const x = i % rw;
    const y = (i / rw) | 0;
    const nbrs = [x > bx0 ? i - 1 : -1, x < bx1 - 1 ? i + 1 : -1, y > by0 ? i - rw : -1, y < by1 - 1 ? i + rw : -1];
    for (const j of nbrs) {
      if (j < 0 || mask[j] || protect[j] || reach[j]) continue;
      reach[j] = 1;
      queue.push(j);
    }
  }
  const hole = new Uint8Array(n);
  for (let y = by0; y < by1; y++) {
    for (let x = bx0; x < bx1; x++) {
      const i = y * rw + x;
      if (!mask[i] && !protect[i] && !reach[i]) {
        mask[i] = 3;
        hole[i] = 1;
      }
    }
  }

  // --- Repair protected pixels whose color deviates from the line color ---
  // (e.g. red pen drawn over a black rule: keep the rule, remove the red).
  for (let y = by0; y < by1; y++) {
    for (let x = bx0; x < bx1; x++) {
      const i = y * rw + x;
      if (!protect[i]) continue;
      const cdist =
        Math.abs(rArr[i] - lineColorR[i]) +
        Math.abs(gArr[i] - lineColorG[i]) +
        Math.abs(bArr[i] - lineColorB[i]);
      if (cdist > 48) {
        rArr[i] = lineColorR[i];
        gArr[i] = lineColorG[i];
        bArr[i] = lineColorB[i];
      }
    }
  }

  // --- Count work done ---
  let erased = 0;
  let protectedCount = 0;
  for (let y = by0; y < by1; y++) {
    for (let x = bx0; x < bx1; x++) {
      const i = y * rw + x;
      if (mask[i]) erased++;
      else if (protect[i]) protectedCount++;
    }
  }
  if (erased === 0 && protectedCount === 0) return { erased: 0, protected: 0 };

  // --- Texture-matched diffusion inpainting ---
  for (let y = by0; y < by1; y++) {
    for (let x = bx0; x < bx1; x++) {
      const i = y * rw + x;
      if (!mask[i]) continue;
      masked.push(i);
      if ((isBlob[i] || mass[i] || hole[i]) && evalPlane(planes.luma, x, y) - lum[i] > 30) {
        // Dark thick marks (and their enclosed interiors): the closing
        // background is contaminated by the mark itself, so seed from the
        // paper plane instead.
        rArr[i] = evalPlane(planes.r, x, y);
        gArr[i] = evalPlane(planes.g, x, y);
        bArr[i] = evalPlane(planes.b, x, y);
      } else {
        // Thin marks (and enclosed light areas): the closing background is
        // locally accurate (keeps shading and gradients).
        rArr[i] = bgR[i];
        gArr[i] = bgG[i];
        bArr[i] = bgB[i];
      }
    }
  }

  // Gauss-Seidel diffusion: fill holes by averaging neighbors. Protected
  // (printed-line) pixels are excluded so their dark color cannot bleed into
  // the erased area as a gray halo — the line itself is never erased, so the
  // fill should reconstruct pure paper next to it.
  const iters = clamp(Math.round((bw + bh) / 2), 24, 70);
  for (let it = 0; it < iters; it++) {
    for (const i of masked) {
      const x = i % rw;
      const y = (i / rw) | 0;
      let sr = 0, sg = 0, sb = 0, cnt = 0;
      if (x > 0 && !protect[i - 1]) { const j = i - 1; sr += rArr[j]; sg += gArr[j]; sb += bArr[j]; cnt++; }
      if (x < rw - 1 && !protect[i + 1]) { const j = i + 1; sr += rArr[j]; sg += gArr[j]; sb += bArr[j]; cnt++; }
      if (y > 0 && !protect[i - rw]) { const j = i - rw; sr += rArr[j]; sg += gArr[j]; sb += bArr[j]; cnt++; }
      if (y < rh - 1 && !protect[i + rw]) { const j = i + rw; sr += rArr[j]; sg += gArr[j]; sb += bArr[j]; cnt++; }
      if (cnt === 0) continue;
      // Blend toward neighbor average; slight damping keeps it stable.
      rArr[i] = (rArr[i] + sr / cnt) * 0.5;
      gArr[i] = (gArr[i] + sg / cnt) * 0.5;
      bArr[i] = (bArr[i] + sb / cnt) * 0.5;
    }
  }

  // Re-apply paper texture: sample high-frequency residuals from unmasked
  // pixels around the fill so the patch matches the surrounding grain.
  const resR: number[] = [];
  const resG: number[] = [];
  const resB: number[] = [];
  for (let y = by0 - P; y < by1 + P; y++) {
    if (y < 0 || y >= rh) continue;
    for (let x = bx0 - P; x < bx1 + P; x++) {
      if (x < 0 || x >= rw) continue;
      const i = y * rw + x;
      if (mask[i] || protect[i]) continue;
      const dr = rArr[i] - bgR[i];
      const dg = gArr[i] - bgG[i];
      const db = bArr[i] - bgB[i];
      if (Math.abs(dr) + Math.abs(dg) + Math.abs(db) < 24) {
        resR.push(dr);
        resG.push(dg);
        resB.push(db);
      }
    }
  }
  if (resR.length > 8) {
    for (const i of masked) {
      const k = (Math.random() * resR.length) | 0;
      rArr[i] += resR[k] * 0.75;
      gArr[i] += resG[k] * 0.75;
      bArr[i] += resB[k] * 0.75;
    }
  }

  // --- Write back ---
  for (let y = by0; y < by1; y++) {
    for (let x = bx0; x < bx1; x++) {
      const i = y * rw + x;
      if (!mask[i] && !protect[i]) continue;
      const dst = ((y + ry0) * W + (x + rx0)) * 4;
      data[dst] = clamp(rArr[i], 0, 255);
      data[dst + 1] = clamp(gArr[i], 0, 255);
      data[dst + 2] = clamp(bArr[i], 0, 255);
    }
  }

  return { erased, protected: protectedCount };
}
