// Automatic outlining of the one main object in an image (a specimen, a wing, a leaf), with a
// decision about whether the result can be trusted or needs a person to look at it.
//
// A port of the hybrid method validated on waspID (3,473 forewing photos; reference implementation
// `segment()` in the specimen-masking skill's masklib.py), kept free of any model code so the same
// logic runs in the browser worker and in the Node validation harness:
//
//   1. classical mask: a smooth background fitted to the picture's border, colour difference
//      thresholded, largest region (penalised for touching the frame)            -> box C
//   2. optional OWLv2 text-prompted detection                                    -> box O (+ others)
//   3. C and O agree (box IoU >= agreeIou): SAM on their union -> "agree"; otherwise SAM on each
//      and keep the higher SAM score. Without OWLv2: SAM on C -> "classical"
//   4. a mask covering >= 2 corners selected the background: take its complement
//   5. largest region, holes filled
//   6. the object touches the frame and another object is visible: take the most complete one
//      nearest the centre
//   7. background prompt: SAM with points in the 4 corners (+) and the centre (-) returns the
//      background; its complement is an independent outline. The hybrid outline is a small piece
//      of it -> replace it; the two agree (IoU >= bgConfirmIou) -> "confirmed"
//   8. flags and the needs-review rule. An outline also counts as agreed when it matches the
//      background outline of step 7 (mask IoU >= bgAgreeIou): not in masklib.py, but the only
//      second opinion there is without OWLv2. Chosen on waspID (README, validation section).
//
// All masks here are Uint8Array (0/1) on the picture's own pixel grid, row-major.

export type Box = [number, number, number, number]; // x0, y0, x1, y1 (x1, y1 exclusive)

export interface AutoMaskConfig {
  /** Classical and OWLv2 boxes agree at this box IoU -> the automatic path. */
  agreeIou: number;
  /** SAM's own quality score below this -> low_score. */
  minScore: number;
  /** Largest region holds less than this share of the mask -> fragmented. */
  mainFrac: number;
  /** Mask within this many pixels (of the original image) of the frame -> edge. */
  edgePx: number;
  /** Mask area as a share of the picture outside this range -> size. */
  sizeRange: [number, number];
  /** The background-prompt outline is only used when SAM is at least this confident in it. */
  bgMinScore: number;
  /** Hybrid outline smaller than this share of the background complement -> it is only a piece. */
  bgPartRatio: number;
  /** Hybrid outline and background complement agree at this mask IoU -> confirmed. */
  bgConfirmIou: number;
  /**
   * The outline is trusted (when nothing is flagged) at this mask IoU with the background outline,
   * as well as when the classical and OWLv2 boxes agree. Without OWLv2 it is the only second opinion.
   */
  bgAgreeIou: number;
  /** Flags that always send an image to review, even when confirmed. */
  hardFlags: string[];
  /** Fill holes in outlines (off for objects with real holes). */
  fillHoles: boolean;
  /** Another detection counts as a second object at this share of the best score... */
  otherMinScore: number;
  /** ...and this share of the best box's area. */
  otherMinArea: number;
}

/** The waspID values (validated against 3,435 hand outlines). */
export const AUTO_MASK_DEFAULTS: AutoMaskConfig = {
  agreeIou: 0.85,
  minScore: 0.85,
  mainFrac: 0.95,
  edgePx: 2,
  sizeRange: [0.02, 0.85],
  bgMinScore: 0.9,
  bgPartRatio: 0.3,
  bgConfirmIou: 0.95,
  bgAgreeIou: 0.88,
  hardFlags: ['multi_object', 'size', 'no_box'],
  fillHoles: true,
  otherMinScore: 0.5,
  otherMinArea: 0.3,
};

/** An RGB(A) picture, row-major, 8 bits per channel. */
export interface Picture {
  data: ArrayLike<number>;
  width: number;
  height: number;
  /** 3 (RGB) or 4 (RGBA). */
  channels: number;
}

export interface SamMask {
  mask: Uint8Array;
  score: number;
}

/** Asks SAM about the picture being outlined (already encoded). Masks are on the picture's grid. */
export interface SamRunner {
  box(box: Box): Promise<SamMask>;
  /** Positive points in the four corners, a negative one at the centre: the background. */
  background(): Promise<SamMask>;
}

/** Text-prompted detections, best first, in picture pixels. */
export interface Detections {
  boxes: Box[];
  scores: number[];
}

export type AutoStatus = 'agree' | 'review_classical' | 'review_owl' | 'classical' | 'failed';

export interface AutoMaskResult {
  /** The outline (null if nothing usable was found). */
  mask: Uint8Array | null;
  box: Box | null;
  status: AutoStatus;
  needsReview: boolean;
  /** e.g. ["edge:LT", "low_score"]. */
  flags: string[];
  confirmed: boolean;
  /** The two ways of finding (with OWLv2) or outlining (without) the object agreed. */
  agreed: boolean;
  /** SAM's score for the outline that was kept. */
  score: number;
  /** Mask IoU of the outline with the background-prompt complement. */
  bgAgree: number;
  bgScore: number;
  goodBg: boolean;
  /** Box IoU of the classical and OWLv2 boxes (0 without OWLv2). */
  agreement: number;
  areaFrac: number;
  mainFrac: number;
  classicalBox: Box | null;
  owlBox: Box | null;
  owlScore: number | null;
  objects: number;
}

// ------------------------------------------------------------------------------------- metrics

export function boxOf(mask: Uint8Array, width: number, height: number): Box | null {
  let x0 = width, y0 = height, x1 = -1, y1 = -1;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (!mask[row + x]) continue;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      y1 = y;
    }
  }
  return x1 < 0 ? null : [x0, y0, x1 + 1, y1 + 1];
}

export function boxIou(a: Box | null, b: Box | null): number {
  if (!a || !b) return 0;
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

export function maskIou(a: Uint8Array, b: Uint8Array): number {
  let inter = 0, union = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] && b[i]) inter++;
    if (a[i] || b[i]) union++;
  }
  return union ? inter / union : 0;
}

const boxArea = (b: Box) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
const countOn = (m: Uint8Array) => {
  let n = 0;
  for (let i = 0; i < m.length; i++) n += m[i];
  return n;
};

/** Fill polygons (even-odd, pixel centres) into a width×height mask, coordinates scaled by `scale`. */
export function rasterisePolygons(polygons: Array<Array<[number, number]>>, width: number, height: number, scale = 1): Uint8Array {
  const mask = new Uint8Array(width * height);
  for (const poly of polygons) {
    if (poly.length < 3) continue;
    const one = new Uint8Array(width * height);
    const pts = poly.map(([x, y]) => [x * scale, y * scale]);
    let minY = Infinity, maxY = -Infinity;
    for (const [, y] of pts) {
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
    const crossings: number[] = [];
    for (let row = Math.max(0, Math.floor(minY)); row <= Math.min(height - 1, Math.ceil(maxY)); row++) {
      const cy = row + 0.5;
      crossings.length = 0;
      for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
        const [xi, yi] = pts[i];
        const [xj, yj] = pts[j];
        if (yi > cy !== yj > cy) crossings.push(xi + ((cy - yi) / (yj - yi)) * (xj - xi));
      }
      crossings.sort((a, b) => a - b);
      for (let k = 0; k + 1 < crossings.length; k += 2) {
        const from = Math.max(0, Math.ceil(crossings[k] - 0.5));
        const to = Math.min(width - 1, Math.floor(crossings[k + 1] - 0.5));
        for (let x = from; x <= to; x++) one[row * width + x] ^= 1;
      }
    }
    for (let i = 0; i < mask.length; i++) mask[i] |= one[i];
  }
  return mask;
}

// ------------------------------------------------------------------------------ image helpers

/**
 * Resample one channel-interleaved 8-bit picture to outW×outH by averaging the source area each
 * output pixel covers (OpenCV's INTER_AREA when shrinking). Returns RGB, rounded to 8 bits.
 */
export function resizeArea(pic: Picture, outW: number, outH: number): Uint8Array {
  const { data, width: W, height: H, channels: C } = pic;
  const out = new Uint8Array(outW * outH * 3);
  const sx = W / outW;
  const sy = H / outH;
  // Per output column: the source columns it covers and their weights.
  const colSpans: Array<{ start: number; weights: number[] }> = [];
  for (let x = 0; x < outW; x++) {
    const a = x * sx;
    const b = Math.min(W, a + sx);
    const start = Math.floor(a);
    const weights: number[] = [];
    for (let s = start; s < b; s++) weights.push(Math.min(s + 1, b) - Math.max(s, a));
    colSpans.push({ start, weights });
  }
  const acc = new Float64Array(outW * 3);
  for (let y = 0; y < outH; y++) {
    const a = y * sy;
    const b = Math.min(H, a + sy);
    acc.fill(0);
    let total = 0;
    for (let r = Math.floor(a); r < b; r++) {
      const wy = Math.min(r + 1, b) - Math.max(r, a);
      total += wy;
      const row = r * W;
      for (let x = 0; x < outW; x++) {
        const { start, weights } = colSpans[x];
        let s0 = 0, s1 = 0, s2 = 0;
        for (let k = 0; k < weights.length; k++) {
          const p = (row + start + k) * C;
          const w = weights[k];
          s0 += data[p] * w;
          s1 += data[p + 1] * w;
          s2 += data[p + 2] * w;
        }
        acc[x * 3] += s0 * wy;
        acc[x * 3 + 1] += s1 * wy;
        acc[x * 3 + 2] += s2 * wy;
      }
    }
    const norm = 1 / (total * sx);
    const o = y * outW * 3;
    for (let i = 0; i < outW * 3; i++) out[o + i] = Math.min(255, Math.max(0, Math.round(acc[i] * norm)));
  }
  return out;
}

const SRGB_LINEAR = (() => {
  const t = new Float64Array(256);
  for (let i = 0; i < 256; i++) {
    const v = i / 255;
    t[i] = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  }
  return t;
})();

/** RGB → CIE Lab as OpenCV's 8-bit COLOR_RGB2LAB encodes it (L·255/100, a+128, b+128), as floats. */
function rgbToLab8(rgb: Uint8Array, n: number): Float32Array {
  const lab = new Float32Array(n * 3);
  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  for (let i = 0; i < n; i++) {
    const r = SRGB_LINEAR[rgb[i * 3]];
    const g = SRGB_LINEAR[rgb[i * 3 + 1]];
    const b = SRGB_LINEAR[rgb[i * 3 + 2]];
    const X = (0.412453 * r + 0.35758 * g + 0.180423 * b) / 0.950456;
    const Y = 0.212671 * r + 0.71516 * g + 0.072169 * b;
    const Z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754;
    const fy = f(Y);
    const L = Y > 0.008856 ? 116 * Math.cbrt(Y) - 16 : 903.3 * Y;
    const clamp = (v: number) => Math.min(255, Math.max(0, Math.round(v)));
    lab[i * 3] = clamp((L * 255) / 100);
    lab[i * 3 + 1] = clamp(500 * (f(X) - fy) + 128);
    lab[i * 3 + 2] = clamp(200 * (fy - f(Z)) + 128);
  }
  return lab;
}

/** numpy.percentile with linear interpolation. Sorts `values` in place. */
function percentile(values: Float64Array, p: number): number {
  if (values.length === 0) return 0;
  values.sort();
  const pos = (p / 100) * (values.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(values.length - 1, lo + 1);
  return values[lo] + (values[hi] - values[lo]) * (pos - lo);
}

/** Solve the normal equations of a small least-squares problem (Gaussian elimination, pivoting). */
function solve(m: number[][], v: number[]): number[] {
  const n = v.length;
  const a = m.map((row, i) => [...row, v[i]]);
  for (let c = 0; c < n; c++) {
    let pivot = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[pivot][c])) pivot = r;
    [a[c], a[pivot]] = [a[pivot], a[c]];
    if (Math.abs(a[c][c]) < 1e-12) continue;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const k = a[r][c] / a[c][c];
      for (let j = c; j <= n; j++) a[r][j] -= k * a[c][j];
    }
  }
  return a.map((row, i) => (Math.abs(row[i]) < 1e-12 ? 0 : row[n] / row[i]));
}

/** OpenCV GaussianBlur for float images: kernel size from sigma, BORDER_REFLECT_101. */
function gaussianBlur(src: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const size = Math.round(sigma * 4 * 2 + 1) | 1;
  const half = size >> 1;
  const kernel = new Float64Array(size);
  let sum = 0;
  for (let i = 0; i < size; i++) sum += kernel[i] = Math.exp(-((i - half) ** 2) / (2 * sigma * sigma));
  for (let i = 0; i < size; i++) kernel[i] /= sum;
  const reflect = (i: number, n: number) => {
    if (n === 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
  };
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let k = 0; k < size; k++) s += src[row + reflect(x + k - half, w)] * kernel[k];
      tmp[row + x] = s;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let k = 0; k < size; k++) s += tmp[reflect(y + k - half, h) * w + x] * kernel[k];
      out[y * w + x] = s;
    }
  }
  return out;
}

/** OpenCV's Otsu threshold on an 8-bit image. */
function otsu(values: Uint8Array): number {
  const hist = new Float64Array(256);
  for (let i = 0; i < values.length; i++) hist[values[i]]++;
  const n = values.length;
  let mu = 0;
  for (let i = 0; i < 256; i++) mu += i * hist[i];
  mu /= n;
  let q1 = 0, mu1 = 0, maxSigma = 0, maxVal = 0;
  const eps = 1.1920929e-7;
  for (let i = 0; i < 256; i++) {
    const p = hist[i] / n;
    mu1 *= q1;
    q1 += p;
    const q2 = 1 - q1;
    if (Math.min(q1, q2) < eps || Math.max(q1, q2) > 1 - eps) continue;
    mu1 = (mu1 + i * p) / q1;
    const mu2 = (mu - q1 * mu1) / q2;
    const sigma = q1 * q2 * (mu1 - mu2) ** 2;
    if (sigma > maxSigma) {
      maxSigma = sigma;
      maxVal = i;
    }
  }
  return maxVal;
}

/** Half-widths of each row of OpenCV's elliptical structuring element of radius r. */
function ellipseRows(r: number): number[] {
  const rows: number[] = [];
  for (let dy = -r; dy <= r; dy++) rows.push(r === 0 ? 0 : Math.round(r * Math.sqrt(Math.max(0, 1 - (dy * dy) / (r * r)))));
  return rows;
}

/** Binary dilation (erode = false) or erosion with an elliptical kernel; pixels outside count as neutral. */
function morph(src: Uint8Array, w: number, h: number, r: number, erode: boolean): Uint8Array {
  const prefix = new Int32Array(h * (w + 1));
  for (let y = 0; y < h; y++) {
    const p = y * (w + 1);
    for (let x = 0; x < w; x++) prefix[p + x + 1] = prefix[p + x] + src[y * w + x];
  }
  const rows = ellipseRows(r);
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let hit = erode ? 1 : 0;
      for (let k = 0; k < rows.length; k++) {
        const yy = y + k - r;
        if (yy < 0 || yy >= h) continue;
        const a = Math.max(0, x - rows[k]);
        const b = Math.min(w, x + rows[k] + 1);
        const ones = prefix[yy * (w + 1) + b] - prefix[yy * (w + 1) + a];
        if (erode ? ones < b - a : ones > 0) {
          hit = erode ? 0 : 1;
          break;
        }
      }
      out[y * w + x] = hit;
    }
  }
  return out;
}

interface Component {
  label: number;
  area: number;
  box: Box;
}

/** 8-connected components of a binary mask. */
function components(mask: Uint8Array, w: number, h: number): { labels: Int32Array; parts: Component[] } {
  const labels = new Int32Array(mask.length).fill(-1);
  const stack = new Int32Array(mask.length);
  const parts: Component[] = [];
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || labels[start] >= 0) continue;
    const label = parts.length;
    let area = 0, top = 0;
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    stack[top++] = start;
    labels[start] = label;
    while (top > 0) {
      const p = stack[--top];
      area++;
      const x = p % w;
      const y = (p / w) | 0;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= w || (dx === 0 && dy === 0)) continue;
          const q = yy * w + xx;
          if (mask[q] && labels[q] < 0) {
            labels[q] = label;
            stack[top++] = q;
          }
        }
      }
    }
    parts.push({ label, area, box: [x0, y0, x1 + 1, y1 + 1] });
  }
  return { labels, parts };
}

/** Fill whatever background can't be reached from the top-left pixel (as cv2.floodFill from (0,0) does). */
function fillFromCorner(mask: Uint8Array, w: number, h: number) {
  if (mask[0]) {
    mask.fill(1);
    return;
  }
  const outside = new Uint8Array(mask.length);
  const stack = [0];
  outside[0] = 1;
  while (stack.length) {
    const p = stack.pop()!;
    const x = p % w;
    const y = (p / w) | 0;
    const visit = (q: number) => {
      if (!mask[q] && !outside[q]) {
        outside[q] = 1;
        stack.push(q);
      }
    };
    if (x > 0) visit(p - 1);
    if (x < w - 1) visit(p + 1);
    if (y > 0) visit(p - w);
    if (y < h - 1) visit(p + w);
  }
  for (let i = 0; i < mask.length; i++) if (!outside[i]) mask[i] = 1;
}

/** Fill holes: anything not reachable from the picture's border (4-connected). */
export function fillMaskHoles(mask: Uint8Array, w: number, h: number) {
  const outside = new Uint8Array(mask.length);
  const stack: number[] = [];
  const open = (p: number) => {
    if (mask[p] || outside[p]) return;
    outside[p] = 1;
    stack.push(p);
  };
  for (let x = 0; x < w; x++) {
    open(x);
    open((h - 1) * w + x);
  }
  for (let y = 0; y < h; y++) {
    open(y * w);
    open(y * w + w - 1);
  }
  while (stack.length) {
    const p = stack.pop()!;
    const x = p % w;
    const y = (p / w) | 0;
    if (x > 0) open(p - 1);
    if (x < w - 1) open(p + 1);
    if (y > 0) open(p - w);
    if (y < h - 1) open(p + w);
  }
  for (let i = 0; i < mask.length; i++) if (!mask[i] && !outside[i]) mask[i] = 1;
}

// ---------------------------------------------------------------------------------- classical

export interface ClassicalResult {
  /** Box of the chosen region, in picture pixels. */
  box: Box | null;
  /** Every region found, chosen one included, in picture pixels: for spotting a second object. */
  regions: Array<{ box: Box; area: number; chosen: boolean }>;
}

/** The object as "whatever differs from a smooth background fitted to the picture's border". */
export function classicalMask(pic: Picture, fillHoles = true, workW = 800): ClassicalResult {
  const { width: W, height: H } = pic;
  const w = workW;
  const h = Math.max(1, Math.round(H * (workW / W)));
  const n = w * h;
  const lab = rgbToLab8(resizeArea(pic, w, h), n);
  const bw = Math.max(4, Math.floor(0.04 * Math.min(h, w)));
  const frame = new Uint8Array(n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (y < bw || y >= h - bw || x < bw || x >= w - bw) frame[y * w + x] = 1;
  const terms = (x: number, y: number) => {
    const xx = x / w - 0.5;
    const yy = y / h - 0.5;
    return [1, xx, yy, xx * xx, yy * yy, xx * yy];
  };
  const framePixels: number[] = [];
  for (let i = 0; i < n; i++) if (frame[i]) framePixels.push(i);

  const diff2 = new Float32Array(n);
  for (let c = 0; c < 3; c++) {
    const v = new Float64Array(framePixels.length);
    framePixels.forEach((p, i) => (v[i] = lab[p * 3 + c]));
    const sorted = Float64Array.from(v);
    const lo = percentile(sorted, 10);
    const hi = percentile(sorted, 90);
    const ata = Array.from({ length: 6 }, () => new Array(6).fill(0));
    const atb = new Array(6).fill(0);
    framePixels.forEach((p, i) => {
      if (v[i] < lo || v[i] > hi) return;
      const t = terms(p % w, (p / w) | 0);
      for (let a = 0; a < 6; a++) {
        atb[a] += t[a] * v[i];
        for (let b = 0; b < 6; b++) ata[a][b] += t[a] * t[b];
      }
    });
    const coef = solve(ata, atb);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const t = terms(x, y);
        let bg = 0;
        for (let a = 0; a < 6; a++) bg += t[a] * coef[a];
        const d = lab[(y * w + x) * 3 + c] - bg;
        diff2[y * w + x] += d * d;
      }
    }
  }
  for (let i = 0; i < n; i++) diff2[i] = Math.sqrt(diff2[i]);
  const diff = gaussianBlur(diff2, w, h, 1.5);

  const borderDiff = new Float64Array(framePixels.length);
  framePixels.forEach((p, i) => (borderDiff[i] = diff[p]));
  const borderNoise = percentile(borderDiff, 99);
  const scaled = new Uint8Array(n);
  for (let i = 0; i < n; i++) scaled[i] = Math.min(255, Math.max(0, diff[i] * 4)) | 0;
  const threshold = Math.max(borderNoise * 1.2, otsu(scaled) / 4, 4);
  let fg: Uint8Array = new Uint8Array(n);
  for (let i = 0; i < n; i++) fg[i] = diff[i] > threshold ? 1 : 0;
  fg = morph(morph(fg, w, h, 7, false), w, h, 7, true); // close
  if (fillHoles) fillFromCorner(fg, w, h);
  fg = morph(morph(fg, w, h, 5, true), w, h, 5, false); // open

  const { parts } = components(fg, w, h);
  if (!parts.length) return { box: null, regions: [] };
  let best = 0, bestScore = -1;
  parts.forEach((part, i) => {
    const [x0, y0, x1, y1] = part.box;
    const touches = (x0 === 0 ? 1 : 0) + (y0 === 0 ? 1 : 0) + (x1 >= w ? 1 : 0) + (y1 >= h ? 1 : 0);
    const score = part.area * 0.3 ** touches;
    if (score > bestScore) {
      best = i;
      bestScore = score;
    }
  });
  const sx = W / w;
  const sy = H / h;
  const toPicture = (b: Box): Box => [b[0] * sx, b[1] * sy, Math.min(W, b[2] * sx), Math.min(H, b[3] * sy)];
  return {
    box: toPicture(parts[best].box),
    regions: parts.map((p, i) => ({ box: toPicture(p.box), area: p.area * sx * sy, chosen: i === best })),
  };
}

// ------------------------------------------------------------------------------- mask helpers

/** Largest 8-connected region, holes optionally filled. Returns the share of the mask it held. */
export function cleanMask(m: Uint8Array, w: number, h: number, fillHoles: boolean): { mask: Uint8Array; mainFrac: number } {
  const total = countOn(m);
  if (total === 0) return { mask: m, mainFrac: 0 };
  const { labels, parts } = components(m, w, h);
  let best = parts[0];
  for (const p of parts) if (p.area > best.area) best = p;
  const main = new Uint8Array(m.length);
  for (let i = 0; i < m.length; i++) if (labels[i] === best.label) main[i] = 1;
  if (fillHoles) fillMaskHoles(main, w, h);
  return { mask: main, mainFrac: best.area / total };
}

/** How many corner patches are mostly inside the mask (an object almost never covers two). */
export function cornersCovered(m: Uint8Array, w: number, h: number, frac = 0.03): number {
  const ph = Math.max(2, Math.floor(h * frac));
  const pw = Math.max(2, Math.floor(w * frac));
  const mean = (x0: number, y0: number) => {
    let s = 0;
    for (let y = y0; y < y0 + ph; y++) for (let x = x0; x < x0 + pw; x++) s += m[y * w + x];
    return s / (ph * pw);
  };
  return [mean(0, 0), mean(w - pw, 0), mean(0, h - ph), mean(w - pw, h - ph)].filter((v) => v > 0.5).length;
}

/** Which sides of the frame the mask comes within `px` pixels of, e.g. "LT". */
export function edgesTouched(m: Uint8Array, w: number, h: number, px: number): string {
  let L = false, T = false, R = false, B = false;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!m[y * w + x]) continue;
      if (x < px) L = true;
      if (x >= w - px) R = true;
      if (y < px) T = true;
      if (y >= h - px) B = true;
    }
  }
  return (L ? 'L' : '') + (T ? 'T' : '') + (R ? 'R' : '') + (B ? 'B' : '');
}

const centreDist = (b: Box, w: number, h: number) => Math.hypot((b[0] + b[2]) / 2 / w - 0.5, (b[1] + b[3]) / 2 / h - 0.5);
const invert = (m: Uint8Array) => m.map((v) => 1 - v);

// ---------------------------------------------------------------------------------- one image

/**
 * Outline the main object in `pic` and decide whether it needs review.
 * `pixelScale` is picture pixels per original-image pixel (edgePx is in original pixels).
 * `owl` = null runs the lighter method without text detection.
 */
export async function autoSegment(pic: Picture, sam: SamRunner, owl: Detections | null, cfg: AutoMaskConfig = AUTO_MASK_DEFAULTS, pixelScale = 1): Promise<AutoMaskResult> {
  const { width: W, height: H } = pic;
  const fh = cfg.fillHoles;
  const edgePx = Math.max(1, Math.round(cfg.edgePx * pixelScale));

  const finish = (m: Uint8Array) => {
    const inverted = cornersCovered(m, W, H) >= 2;
    const { mask, mainFrac } = cleanMask(inverted ? invert(m) : m, W, H, fh);
    return { mask, box: boxOf(mask, W, H), mainFrac, inverted };
  };

  const classical = classicalMask(pic, fh);
  const cb = classical.box;
  const oboxes = owl?.boxes ?? [];
  const oscores = owl?.scores ?? [];
  const ob = oboxes[0] ?? null;
  const agree = boxIou(cb, ob);

  let m: Uint8Array | null = null;
  let score = 0;
  let status: AutoStatus;
  if (owl && cb && ob && agree >= cfg.agreeIou) {
    ({ mask: m, score } = await sam.box([Math.min(cb[0], ob[0]), Math.min(cb[1], ob[1]), Math.max(cb[2], ob[2]), Math.max(cb[3], ob[3])]));
    status = 'agree';
  } else if (!cb && !ob) {
    status = 'failed';
  } else if (!owl) {
    ({ mask: m, score } = await sam.box(cb!));
    status = 'classical';
  } else {
    const r1 = cb ? await sam.box(cb) : null;
    const r2 = ob ? await sam.box(ob) : null;
    const s1 = r1?.score ?? -1;
    const s2 = r2?.score ?? -1;
    if (s1 >= s2) {
      ({ mask: m, score } = r1!);
      status = 'review_classical';
    } else {
      ({ mask: m, score } = r2!);
      status = 'review_owl';
    }
  }

  let flags: string[] = [];
  let others: Box[] = [];
  let box: Box | null = null;
  let mainFrac = 0;
  if (!m || !countOn(m)) {
    m = new Uint8Array(W * H);
    flags.push('no_box');
  } else {
    let inverted: boolean;
    ({ mask: m, box, mainFrac, inverted } = finish(m));
    if (owl) {
      if (oboxes.length) {
        others = oboxes.slice(1).filter((b, i) => oscores[i + 1] >= cfg.otherMinScore * oscores[0] && boxArea(b) >= cfg.otherMinArea * boxArea(oboxes[0]) && (!box || boxIou(b, box) <= 0.1));
      }
    } else {
      // Without detections, a second sizeable region of the classical mask is the other object.
      const chosen = classical.regions.find((r) => r.chosen);
      if (chosen) others = classical.regions.filter((r) => !r.chosen && boxArea(r.box) >= cfg.otherMinArea * boxArea(chosen.box) && (!box || boxIou(r.box, box) <= 0.1)).map((r) => r.box);
    }
    if (box && others.length && edgesTouched(m, W, H, edgePx)) {
      let best: (ReturnType<typeof finish> & { score: number }) | null = null;
      for (const b2 of others) {
        const r = await sam.box(b2);
        if (!countOn(r.mask)) continue;
        const f = finish(r.mask);
        if (!f.box || edgesTouched(f.mask, W, H, edgePx)) continue;
        if (!best || centreDist(f.box, W, H) < centreDist(best.box!, W, H)) best = { ...f, score: r.score };
      }
      if (best) {
        ({ mask: m, box, mainFrac, inverted, score } = best);
        flags.push('reselected');
      }
    }
    if (inverted) flags.push('inverted');
  }

  const bg = await sam.background();
  const { mask: objBg, mainFrac: bgMain } = cleanMask(invert(bg.mask), W, H, fh);
  const objBgArea = countOn(objBg);
  const goodBg = cornersCovered(bg.mask, W, H) === 4 && bg.score >= cfg.bgMinScore && objBgArea / (W * H) <= cfg.sizeRange[1] && bgMain >= cfg.mainFrac;
  const bgAgree = box ? maskIou(m, objBg) : 0;
  let replaced = false;
  let confirmed = false;
  if (goodBg && box) {
    const area = countOn(m);
    let inside = 0;
    for (let i = 0; i < m.length; i++) if (m[i] && objBg[i]) inside++;
    if (inside / Math.max(1, area) > 0.9 && area < cfg.bgPartRatio * objBgArea) {
      m = objBg;
      mainFrac = bgMain;
      box = boxOf(objBg, W, H);
      score = bg.score;
      flags = [...flags.filter((f) => f !== 'inverted' && f !== 'reselected'), 'bg_prompt'];
      replaced = true;
    } else if (bgAgree >= cfg.bgConfirmIou) {
      confirmed = true;
    }
  } else if (goodBg && !box && objBgArea) {
    // Nothing else found anything, but the background outline is clean: offer it for review
    // rather than leaving the reviewer an empty image (masklib.py leaves it empty).
    m = objBg;
    mainFrac = bgMain;
    box = boxOf(objBg, W, H);
    score = bg.score;
    flags = ['bg_prompt'];
    replaced = true;
  }

  const areaFrac = countOn(m) / (W * H);
  if (box) {
    const e = edgesTouched(m, W, H, edgePx);
    if (e) flags.push(`edge:${e}`);
    if (others.length) flags.push('multi_object');
    if (mainFrac < cfg.mainFrac) flags.push('fragmented');
    if (score < cfg.minScore) flags.push('low_score');
    if (areaFrac < cfg.sizeRange[0] || areaFrac > cfg.sizeRange[1]) flags.push('size');
  }
  const hard = flags.some((f) => cfg.hardFlags.includes(f.split(':')[0]));
  // The boxes agreed (with OWLv2), or the outline matches the independent background outline. The
  // second path is not in masklib.py; on waspID it added no bad outlines and halved the review
  // share without OWLv2 (see the README's validation section).
  const agreed = (owl !== null && status === 'agree') || (box !== null && bgAgree >= cfg.bgAgreeIou);
  const needsReview = replaced || hard || (!confirmed && (!agreed || flags.length > 0));
  return {
    mask: box ? m : null,
    box,
    status,
    needsReview,
    flags,
    confirmed,
    agreed,
    score,
    bgAgree,
    bgScore: bg.score,
    goodBg,
    agreement: agree,
    areaFrac,
    mainFrac,
    classicalBox: cb,
    owlBox: ob,
    owlScore: oscores[0] ?? null,
    objects: box ? 1 + others.length : 0,
  };
}

// ------------------------------------------------------------------------------ plain language

const FLAG_REASONS: Record<string, string> = {
  no_box: 'No object was found',
  size: 'The outline is unusually large or small',
  multi_object: 'There may be more than one object',
  bg_prompt: 'The first outline covered only part of the object, so a second method replaced it',
  edge: 'The object touches the edge of the picture',
  fragmented: 'The outline came out in pieces',
  low_score: 'The model was unsure of this outline',
  inverted: 'The model outlined the background at first',
  reselected: 'Another object was chosen instead of one at the edge',
};

/** Why an image needs review, in words a non-specialist can act on. */
export function reviewReason(result: Pick<AutoMaskResult, 'flags' | 'status' | 'needsReview' | 'confirmed' | 'agreed'>): string {
  if (!result.needsReview) return '';
  const reasons = [...new Set(result.flags.map((f) => FLAG_REASONS[f.split(':')[0]]).filter(Boolean))];
  const disagreed = !result.confirmed && !result.agreed;
  if (disagreed && (result.status === 'review_classical' || result.status === 'review_owl')) reasons.push('The two ways of finding the object disagreed');
  if (disagreed && result.status === 'classical') reasons.push('The two ways of outlining the object disagreed');
  if (result.status === 'failed' && !reasons.length) reasons.push(FLAG_REASONS.no_box);
  return reasons.length ? `${reasons.slice(0, 2).join('. ')}.` : 'Check this outline.';
}
