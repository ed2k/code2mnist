/**
 * Pure TypeScript classical-CV OCR engine modeled after:
 *   https://github.com/YesianRohn/ocr-without-neural-nets
 *
 * Pipeline stages:
 *   1. Grayscale + Otsu binarization + polarity check (detect.py / crop.py)
 *   2. Connected components & horizontal line grouping (detect.py)
 *   3. Projection profile, bridge/valley cuts, & segmentation graph (read.py)
 *   4. Aspect-preserving 30x30 tile, 8-dir Sobel gradients + 10x10 density (glyph.py)
 *   5. Regularized ridge regression + multi-font prototypes (train.py)
 *   6. Dynamic programming max-score path decoding + space estimation (read.py)
 */

export const OCR_ALPHABET =
  "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:/-+()$%&@#'!?";

export const GLYPH_GRID = 6; // 6x6x8 = 288 edge dims + 10x10 = 100 density dims => 388 total
export const TILE_SIZE = GLYPH_GRID * 5; // 30x30
export const EDGE_DIM = GLYPH_GRID * GLYPH_GRID * 8; // 288
export const DENSITY_GRID = GLYPH_GRID + 4; // 10
export const DENSITY_DIM = DENSITY_GRID * DENSITY_GRID; // 100
export const FEAT_DIM = EDGE_DIM + DENSITY_DIM; // 388

export interface GlyphFeatureResult {
  vector: Float32Array; // length 388
  tile: Float32Array; // 30x30 padded glyph
  edgeMaps: Float32Array[]; // 8 maps, each 6x6
  densityMap: Float32Array; // 10x10
}

export interface CharCandidate {
  char: string;
  score: number;
  sim: number;
  linear: number;
  geomPenalty: number;
}

export interface DecodedChar {
  char: string;
  x0: number; // relative to cropped line mask
  x1: number;
  y0: number;
  y1: number;
  score: number;
  sim: number;
  isSpaceBefore: boolean;
  top5: CharCandidate[];
  feature: GlyphFeatureResult;
}

export interface OcrLine {
  id: number;
  box: [number, number, number, number]; // [left, top, right, bottom] exclusive
  text: string;
  similarity: number; // 0..1 calibrated ranking score
  polarity: 'dark-on-light' | 'light-on-dark';
  maskWidth: number;
  maskHeight: number;
  mask: Uint8Array; // cropped binary mask
  projection: Int32Array; // column foreground sum
  valley: Float32Array; // bridges + 0.18 * (p[x] + p[x+1])
  candidateCuts: number[]; // x positions of candidate split boundaries
  chars: DecodedChar[];
}

export interface OcrResult {
  width: number;
  height: number;
  threshold: number;
  polarity: 'dark-on-light' | 'light-on-dark';
  lines: OcrLine[];
  trainMs: number;
  inferMs: number;
  numPrototypes: number;
  alphabetSize: number;
}

export interface LatinModel {
  alphabet: string;
  numClasses: number;
  numFonts: number;
  /** Row-major [numFonts * numClasses][FEAT_DIM] unit-normalized prototypes */
  basis: Float32Array;
  /** Row-major [FEAT_DIM][numClasses] ridge regression weights */
  linear: Float32Array;
  /** Median [w/h, h/cap, bottom/cap] per class (length numClasses * 3) */
  geom: Float32Array;
  /** 0=punct, 1=digit, 2=upper, 3=lower */
  types: Uint8Array;
  fontNames: string[];
  trainMs: number;
}

function unitVecInPlace(arr: Float32Array, offset = 0, len = arr.length): void {
  let sumSq = 0;
  for (let i = 0; i < len; i++) sumSq += arr[offset + i] * arr[offset + i];
  const inv = 1 / Math.max(1e-7, Math.sqrt(sumSq));
  for (let i = 0; i < len; i++) arr[offset + i] *= inv;
}

/** Exact bilinear/area downsampling for float grayscale grids */
function resizeArea(
  src: Float32Array,
  sw: number,
  sh: number,
  dw: number,
  dh: number
): Float32Array {
  const out = new Float32Array(dw * dh);
  const scaleX = sw / dw;
  const scaleY = sh / dh;
  for (let dy = 0; dy < dh; dy++) {
    const sy0 = dy * scaleY;
    const sy1 = (dy + 1) * scaleY;
    const iy0 = Math.floor(sy0);
    const iy1 = Math.min(sh - 1, Math.floor(sy1 - 1e-6));
    for (let dx = 0; dx < dw; dx++) {
      const sx0 = dx * scaleX;
      const sx1 = (dx + 1) * scaleX;
      const ix0 = Math.floor(sx0);
      const ix1 = Math.min(sw - 1, Math.floor(sx1 - 1e-6));
      let acc = 0;
      let wSum = 0;
      for (let sy = iy0; sy <= iy1; sy++) {
        const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
        const rowOff = sy * sw;
        for (let sx = ix0; sx <= ix1; sx++) {
          const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
          const w = wx * wy;
          acc += src[rowOff + sx] * w;
          wSum += w;
        }
      }
      out[dy * dw + dx] = wSum > 0 ? acc / wSum : 0;
    }
  }
  return out;
}

/** Separable 5x5 Gaussian blur matching cv2.GaussianBlur(tile, (5,5), 0.82) */
const GAUSS_K = (() => {
  const sigma = 0.82;
  const k = new Float32Array(5);
  let sum = 0;
  for (let i = -2; i <= 2; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    k[i + 2] = v;
    sum += v;
  }
  for (let i = 0; i < 5; i++) k[i] /= sum;
  return k;
})();

function gaussianBlur5(src: Float32Array, w: number, h: number): Float32Array {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const r = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let d = -2; d <= 2; d++) {
        const xx = Math.max(0, Math.min(w - 1, x + d));
        s += src[r + xx] * GAUSS_K[d + 2];
      }
      tmp[r + x] = s;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let d = -2; d <= 2; d++) {
        const yy = Math.max(0, Math.min(h - 1, y + d));
        s += tmp[yy * w + x] * GAUSS_K[d + 2];
      }
      out[y * w + x] = s;
    }
  }
  return out;
}

/**
 * Exact port of glyph.py's feature(ink, dense=False)
 */
export function extractGlyphFeature(
  ink: Uint8Array,
  w: number,
  h: number
): GlyphFeatureResult {
  const grid = GLYPH_GRID;
  const n = 4 * grid; // 24
  const a = Math.max(4, Math.min(TILE_SIZE, Math.round(n * Math.min(1, w / (0.6 * h)) ** 0.65)));
  const b = Math.max(4, Math.min(TILE_SIZE, Math.round(n * Math.min(1, (1.13 * h) / w) ** 0.65)));
  const ox = Math.floor((TILE_SIZE - a) / 2);
  const oy = Math.floor((TILE_SIZE - b) / 2);

  const srcF = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) srcF[i] = ink[i] ? 1 : 0;

  const resized = resizeArea(srcF, w, h, a, b);
  const tile = new Float32Array(TILE_SIZE * TILE_SIZE);
  for (let y = 0; y < b; y++) {
    for (let x = 0; x < a; x++) {
      tile[(oy + y) * TILE_SIZE + (ox + x)] = resized[y * a + x];
    }
  }

  const blur = gaussianBlur5(tile, TILE_SIZE, TILE_SIZE);
  const dirs = Array.from({ length: 8 }, () => new Float32Array(TILE_SIZE * TILE_SIZE));
  const invSqrt2 = 0.707107;

  // 3x3 Sobel gradients + 8 half-wave rectified orientations
  for (let y = 0; y < TILE_SIZE; y++) {
    const ym = Math.max(0, y - 1);
    const yp = Math.min(TILE_SIZE - 1, y + 1);
    for (let x = 0; x < TILE_SIZE; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(TILE_SIZE - 1, x + 1);

      const tl = blur[ym * TILE_SIZE + xm];
      const tc = blur[ym * TILE_SIZE + x];
      const tr = blur[ym * TILE_SIZE + xp];
      const ml = blur[y * TILE_SIZE + xm];
      const mr = blur[y * TILE_SIZE + xp];
      const bl = blur[yp * TILE_SIZE + xm];
      const bc = blur[yp * TILE_SIZE + x];
      const br = blur[yp * TILE_SIZE + xp];

      const dx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
      const dy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
      const p = (dx + dy) * invSqrt2;
      const q = (dx - dy) * invSqrt2;
      const idx = y * TILE_SIZE + x;

      if (dx > 0) dirs[0][idx] = dx;
      if (dx < 0) dirs[1][idx] = -dx;
      if (dy > 0) dirs[2][idx] = dy;
      if (dy < 0) dirs[3][idx] = -dy;
      if (p > 0) dirs[4][idx] = p;
      if (p < 0) dirs[5][idx] = -p;
      if (q > 0) dirs[6][idx] = q;
      if (q < 0) dirs[7][idx] = -q;
    }
  }

  const edgeMaps = dirs.map((d) => resizeArea(d, TILE_SIZE, TILE_SIZE, grid, grid));
  const densityMap = resizeArea(tile, TILE_SIZE, TILE_SIZE, DENSITY_GRID, DENSITY_GRID);

  const vector = new Float32Array(FEAT_DIM);
  // Edges interleaved [y, x, dir] or consistent dir-major (self-consistent with train)
  let ptr = 0;
  for (let d = 0; d < 8; d++) {
    const map = edgeMaps[d];
    for (let i = 0; i < grid * grid; i++) {
      vector[ptr++] = Math.sqrt(Math.max(0, map[i]));
    }
  }
  unitVecInPlace(vector, 0, EDGE_DIM);
  for (let i = 0; i < EDGE_DIM; i++) vector[i] *= 0.88;

  for (let i = 0; i < DENSITY_DIM; i++) {
    vector[EDGE_DIM + i] = densityMap[i];
  }
  unitVecInPlace(vector, EDGE_DIM, DENSITY_DIM);
  for (let i = 0; i < DENSITY_DIM; i++) vector[EDGE_DIM + i] *= 0.47497;

  return { vector, tile, edgeMaps, densityMap };
}

/** Cholesky-based solver for (G + lambda*I) W = R (G is symmetric positive definite) */
function solveRidgeSPD(
  gram: Float64Array,
  rhs: Float64Array,
  dim: number,
  numClasses: number,
  lambda: number
): Float32Array {
  // Cholesky factorization G = L * L^T
  const L = new Float64Array(dim * dim);
  for (let i = 0; i < dim; i++) {
    const rowOff = i * dim;
    for (let j = 0; j <= i; j++) {
      let sum = gram[rowOff + j] + (i === j ? lambda : 0);
      const jOff = j * dim;
      for (let k = 0; k < j; k++) {
        sum -= L[rowOff + k] * L[jOff + k];
      }
      if (i === j) {
        L[rowOff + j] = Math.sqrt(Math.max(1e-12, sum));
      } else {
        L[rowOff + j] = sum / L[jOff + j];
      }
    }
  }

  // Forward/backward solve for each class column
  const W = new Float32Array(dim * numClasses);
  const y = new Float64Array(dim);
  const x = new Float64Array(dim);

  for (let c = 0; c < numClasses; c++) {
    // Forward L y = rhs[:, c]
    for (let i = 0; i < dim; i++) {
      let sum = rhs[i * numClasses + c];
      const rowOff = i * dim;
      for (let k = 0; k < i; k++) sum -= L[rowOff + k] * y[k];
      y[i] = sum / L[rowOff + i];
    }
    // Backward L^T x = y
    for (let i = dim - 1; i >= 0; i--) {
      let sum = y[i];
      for (let k = i + 1; k < dim; k++) sum -= L[k * dim + i] * x[k];
      x[i] = sum / L[i * dim + i];
    }
    for (let i = 0; i < dim; i++) {
      W[i * numClasses + c] = x[i];
    }
  }
  return W;
}

function getCharType(ch: string): number {
  if (ch >= '0' && ch <= '9') return 1;
  if (ch >= 'A' && ch <= 'Z') return 2;
  if (ch >= 'a' && ch <= 'z') return 3;
  return 0;
}

/**
 * Pure client-side implementation of train.py:
 * Renders synthetic font glyphs onto an offscreen canvas, extracts glyph.py
 * features, and solves Ridge Regression (X^T X + 1.4 I)^-1 X^T Y.
 */
const FONT_SPECS: { label: string; css: string }[] = [
  { label: 'Sans', css: '400 32px "DM Sans", Arial, sans-serif' },
  { label: 'Sans Bold', css: '600 32px "DM Sans", Arial, sans-serif' },
  { label: 'Mono', css: '400 32px "IBM Plex Mono", "Courier New", monospace' },
  { label: 'Serif', css: '400 32px Georgia, "Times New Roman", serif' },
  { label: 'System', css: '400 32px Arial, Helvetica, sans-serif' },
];

function cropBinary(mask: Uint8Array, cw: number, ch: number): {
  ink: Uint8Array;
  x: number;
  y: number;
  w: number;
  h: number;
} | null {
  let minX = cw, maxX = -1, minY = ch, maxY = -1;
  for (let y = 0; y < ch; y++) {
    const r = y * cw;
    for (let x = 0; x < cw; x++) {
      if (mask[r + x]) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return null;
  const w = maxX - minX + 1;
  const h = maxY - minY + 1;
  const ink = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      ink[y * w + x] = mask[(minY + y) * cw + (minX + x)];
    }
  }
  return { ink, x: minX, y: minY, w, h };
}

export function buildLatinModel(): LatinModel {
  const t0 = performance.now();
  const alphabet = OCR_ALPHABET;
  const numClasses = alphabet.length;
  const numFonts = FONT_SPECS.length;

  const cw = 64;
  const ch = 64;
  const baseLine = 46;
  const canvas = document.createElement('canvas');
  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;

  const basis = new Float32Array(numFonts * numClasses * FEAT_DIM);
  const geomAccum: number[][][] = Array.from({ length: numClasses }, () => [[], [], []]);
  const gram = new Float64Array(FEAT_DIM * FEAT_DIM);
  const rhs = new Float64Array(FEAT_DIM * numClasses);

  const types = new Uint8Array(numClasses);
  for (let c = 0; c < numClasses; c++) types[c] = getCharType(alphabet[c]);

  const rawMask = new Uint8Array(cw * ch);

  for (let fi = 0; fi < numFonts; fi++) {
    ctx.font = FONT_SPECS[fi].css;
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'left';

    // Measure cap height from 'H'
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = '#000';
    ctx.fillText('H', 16, baseLine);
    const hImg = ctx.getImageData(0, 0, cw, ch).data;
    for (let i = 0; i < cw * ch; i++) rawMask[i] = hImg[i * 4 + 3] >= 100 ? 1 : 0;
    const hCrop = cropBinary(rawMask, cw, ch);
    const capH = hCrop ? hCrop.h : 24;

    for (let ci = 0; ci < numClasses; ci++) {
      const char = alphabet[ci];
      ctx.clearRect(0, 0, cw, ch);
      ctx.fillStyle = '#000';
      ctx.fillText(char, 16, baseLine);
      const img = ctx.getImageData(0, 0, cw, ch).data;

      // Clean prototype mask
      let maxA = 0;
      for (let i = 0; i < cw * ch; i++) {
        if (img[i * 4 + 3] > maxA) maxA = img[i * 4 + 3];
      }
      const thresh = Math.min(108, 0.55 * maxA);
      for (let i = 0; i < cw * ch; i++) rawMask[i] = img[i * 4 + 3] >= thresh ? 1 : 0;
      const crop = cropBinary(rawMask, cw, ch);
      if (!crop) continue;

      const feat = extractGlyphFeature(crop.ink, crop.w, crop.h).vector;
      const proto = new Float32Array(feat);
      unitVecInPlace(proto);
      basis.set(proto, (fi * numClasses + ci) * FEAT_DIM);

      // Record normalized geometry relative to cap height & baseline
      const gw = crop.w / capH;
      const gh = crop.h / capH;
      const gb = (crop.y + crop.h - baseLine) / capH;
      geomAccum[ci][0].push(gw);
      geomAccum[ci][1].push(gh);
      geomAccum[ci][2].push(gb);

      // Accumulate ridge stats on clean prototype + thresholded bold/thin variants
      const addSample = (vec: Float32Array, weight: number) => {
        for (let r = 0; r < FEAT_DIM; r++) {
          const vr = vec[r] * weight;
          rhs[r * numClasses + ci] += vr;
          const gOff = r * FEAT_DIM;
          for (let col = r; col < FEAT_DIM; col++) {
            gram[gOff + col] += vr * vec[col];
          }
        }
      };
      addSample(feat, 1.0);

      // Synthetic threshold augmentation mimicking train.py stroke width variation
      const thinTh = Math.min(190, 0.78 * maxA);
      for (let i = 0; i < cw * ch; i++) rawMask[i] = img[i * 4 + 3] >= thinTh ? 1 : 0;
      const thinCrop = cropBinary(rawMask, cw, ch);
      if (thinCrop) {
        addSample(extractGlyphFeature(thinCrop.ink, thinCrop.w, thinCrop.h).vector, 0.5);
      }

      const thickTh = Math.max(42, 0.30 * maxA);
      for (let i = 0; i < cw * ch; i++) rawMask[i] = img[i * 4 + 3] >= thickTh ? 1 : 0;
      const thickCrop = cropBinary(rawMask, cw, ch);
      if (thickCrop) {
        addSample(extractGlyphFeature(thickCrop.ink, thickCrop.w, thickCrop.h).vector, 0.5);
      }
    }
  }

  // Mirror upper triangle of Gram matrix
  for (let r = 0; r < FEAT_DIM; r++) {
    for (let c = 0; c < r; c++) {
      gram[r * FEAT_DIM + c] = gram[c * FEAT_DIM + r];
    }
  }

  const linear = solveRidgeSPD(gram, rhs, FEAT_DIM, numClasses, 1.4);

  const geom = new Float32Array(numClasses * 3);
  const median = (arr: number[]) => {
    if (!arr.length) return 0;
    const s = [...arr].sort((a, b) => a - b);
    return s[s.length >> 1];
  };
  for (let c = 0; c < numClasses; c++) {
    geom[c * 3] = median(geomAccum[c][0]);
    geom[c * 3 + 1] = median(geomAccum[c][1]);
    geom[c * 3 + 2] = median(geomAccum[c][2]);
  }

  return {
    alphabet,
    numClasses,
    numFonts,
    basis,
    linear,
    geom,
    types,
    fontNames: FONT_SPECS.map((f) => f.label),
    trainMs: performance.now() - t0,
  };
}

function computeOtsuThreshold(gray: Uint8Array): number {
  const hist = new Int32Array(256);
  for (let i = 0; i < gray.length; i++) hist[gray[i]]++;
  const total = gray.length;
  let sum = 0;
  for (let t = 0; t < 256; t++) sum += t * hist[t];

  let sumB = 0;
  let wB = 0;
  let maxVar = -1;
  let bestT = 128;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const variance = wB * wF * (mB - mF) * (mB - mF);
    if (variance > maxVar) {
      maxVar = variance;
      bestT = t;
    }
  }
  return bestT;
}

interface CCBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  w: number;
  h: number;
  area: number;
}

/** Fast 4/8-connected component extractor (BFS on binary mask) */
function connectedComponents(mask: Uint8Array, W: number, H: number): CCBox[] {
  const visited = new Uint8Array(W * H);
  const queue = new Int32Array(W * H);
  const boxes: CCBox[] = [];

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const start = y * W + x;
      if (!mask[start] || visited[start]) continue;
      let head = 0;
      let tail = 0;
      queue[tail++] = start;
      visited[start] = 1;
      let minX = x, maxX = x, minY = y, maxY = y;
      while (head < tail) {
        const cur = queue[head++];
        const cx = cur % W;
        const cy = (cur / W) | 0;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= H) continue;
          const rOff = ny * W;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx;
            if (nx < 0 || nx >= W) continue;
            const ni = rOff + nx;
            if (mask[ni] && !visited[ni]) {
              visited[ni] = 1;
              queue[tail++] = ni;
            }
          }
        }
      }
      boxes.push({
        x0: minX,
        y0: minY,
        x1: maxX + 1,
        y1: maxY + 1,
        w: maxX - minX + 1,
        h: maxY - minY + 1,
        area: tail,
      });
    }
  }
  return boxes;
}

function runs1D(bits: Uint8Array): [number, number][] {
  const out: [number, number][] = [];
  let inRun = false;
  let start = 0;
  for (let i = 0; i < bits.length; i++) {
    if (bits[i] && !inRun) {
      start = i;
      inRun = true;
    } else if (!bits[i] && inRun) {
      out.push([start, i]);
      inRun = false;
    }
  }
  if (inRun) out.push([start, bits.length]);
  return out;
}

/**
 * Group connected components into horizontal text lines (matching detect.py `_groups`)
 */
function groupLines(boxes: CCBox[], imgW: number, imgH: number): [number, number, number, number][] {
  const good = boxes.filter(
    (b) =>
      b.h >= 4 &&
      b.h <= imgH * 0.65 &&
      b.w <= imgW * 0.92 &&
      b.area >= 3 &&
      !(b.area > b.w * b.h * 0.96 && b.w > b.h * 3)
  );
  good.sort((a, b) => a.x0 - b.x0);

  interface Group {
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    midY: number;
    medH: number;
    count: number;
  }
  const groups: Group[] = [];

  for (const b of good) {
    const cy = b.y0 + 0.5 * b.h;
    let best: Group | null = null;
    let bestCost = 2.0;

    for (const g of groups) {
      const m = Math.max(b.h, g.medH);
      // Allow tiny dots (i, j, period) near existing baseline
      const isTinyDot = b.h < 0.45 * g.medH && b.w < 0.5 * g.medH && b.x0 >= g.x0 - m && b.x0 <= g.x1 + m;
      const inVert = b.y1 >= g.y0 - 0.35 * m && b.y0 <= g.y1 + 0.35 * m;
      if (!isTinyDot && (b.h < 0.35 * g.medH || b.h > 2.4 * g.medH || Math.abs(g.midY - cy) > 0.52 * m)) {
        continue;
      }
      if (!inVert) continue;
      const gapX = b.x0 - g.x1;
      if (gapX > 1.85 * m) continue;
      const cost = (Math.abs(g.midY - cy) + 0.22 * Math.max(0, gapX) + 0.14 * Math.abs(g.medH - b.h)) / m;
      if (cost < bestCost) {
        bestCost = cost;
        best = g;
      }
    }

    if (!best) {
      groups.push({ x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1, midY: cy, medH: b.h, count: 1 });
    } else {
      best.x0 = Math.min(best.x0, b.x0);
      best.y0 = Math.min(best.y0, b.y0);
      best.x1 = Math.max(best.x1, b.x1);
      best.y1 = Math.max(best.y1, b.y1);
      if (b.h >= 0.45 * best.medH) {
        best.midY = 0.72 * best.midY + 0.28 * cy;
        best.medH = Math.max(0.95 * best.medH, Math.min(best.medH * 1.15, b.h));
      }
      best.count++;
    }
  }

  // Sort top-to-bottom, left-to-right
  const filtered = groups
    .filter((g) => g.y1 - g.y0 >= 6 && g.x1 - g.x0 >= 6)
    .sort((a, b) => a.y0 - b.y0 || a.x0 - b.x0);

  // Merge horizontally overlapping fragments that share the same row
  const merged: Group[] = [];
  for (const g of filtered) {
    const prev = merged.find(
      (m) =>
        Math.abs(m.midY - g.midY) < 0.48 * Math.max(m.medH, g.medH) &&
        Math.max(0, Math.min(m.x1, g.x1) - Math.max(m.x0, g.x0)) > -1.3 * Math.max(m.medH, g.medH)
    );
    if (prev) {
      prev.x0 = Math.min(prev.x0, g.x0);
      prev.y0 = Math.min(prev.y0, g.y0);
      prev.x1 = Math.max(prev.x1, g.x1);
      prev.y1 = Math.max(prev.y1, g.y1);
      prev.midY = 0.5 * (prev.y0 + prev.y1);
      prev.medH = Math.max(prev.medH, g.medH);
      prev.count += g.count;
    } else {
      merged.push({ ...g });
    }
  }

  merged.sort((a, b) => {
    const dy = a.y0 - b.y0;
    if (Math.abs(dy) < 0.5 * Math.min(a.y1 - a.y0, b.y1 - b.y0)) return a.x0 - b.x0;
    return dy;
  });

  return merged.map((g) => [g.x0, g.y0, g.x1, g.y1]);
}

function cropSubMask(
  mask: Uint8Array,
  fullW: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number
): { ink: Uint8Array; x: number; y: number; w: number; h: number } | null {
  let minX = x1, maxX = -1, minY = y1, maxY = -1;
  for (let y = y0; y < y1; y++) {
    const r = y * fullW;
    for (let x = x0; x < x1; x++) {
      if (mask[r + x]) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return null;
  const w = maxX - minX + 1;
  const h = maxY - minY + 1;
  const ink = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const sr = (minY + y) * fullW;
    const dr = y * w;
    for (let x = 0; x < w; x++) ink[dr + x] = mask[sr + minX + x];
  }
  return { ink, x: minX - x0, y: minY - y0, w, h };
}

/**
 * Full read.py segmentation graph + DP path decoding for one cropped line mask
 */
function decodeLine(
  mask: Uint8Array,
  w: number,
  h: number,
  model: LatinModel,
  lineId: number,
  box: [number, number, number, number],
  polarity: 'dark-on-light' | 'light-on-dark'
): OcrLine {
  const proj = new Int32Array(w);
  const occupied = new Uint8Array(w);
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let y = 0; y < h; y++) s += mask[y * w + x];
    proj[x] = s;
    occupied[x] = s > 0 ? 1 : 0;
  }

  const bridges = new Int32Array(Math.max(1, w - 1));
  const valley = new Float32Array(Math.max(1, w - 1));
  for (let x = 0; x < w - 1; x++) {
    let b = 0;
    for (let y = 0; y < h; y++) {
      b += mask[y * w + x] & mask[y * w + x + 1];
    }
    bridges[x] = b;
    valley[x] = b + 0.18 * (proj[x] + proj[x + 1]);
  }

  // Build candidate atomic pieces (splitting touching glyphs via valley minima)
  const parts: [number, number][] = [];
  const candidateCuts: number[] = [];
  const baseRuns = runs1D(occupied);
  for (const [a, b] of baseRuns) {
    const pts = [a, b];
    const spanW = b - a;
    if (spanW > 0.77 * h && spanW >= 5) {
      const thresh = (spanW < 1.02 * h ? 0.23 : 0.34) * h;
      const cand: { x: number; v: number }[] = [];
      for (let x = a; x < b - 1; x++) {
        const v = valley[x];
        const left = x > a ? valley[x - 1] : 1e6;
        const right = x < b - 2 ? valley[x + 1] : 1e6;
        if (v <= thresh && v <= left && v < right) {
          cand.push({ x: x + 1, v });
        }
      }
      cand.sort((p, q) => p.v - q.v);
      const minGap = Math.max(2, Math.round(0.17 * h));
      for (const c of cand) {
        if (pts.every((z) => Math.abs(c.x - z) >= minGap)) {
          pts.push(c.x);
          candidateCuts.push(c.x);
        }
      }
    }
    pts.sort((p, q) => p - q);
    for (let i = 0; i < pts.length - 1; i++) {
      const l = pts[i];
      const r = pts[i + 1];
      if (r - l > 1.34 * h && h >= 5) {
        const count = Math.max(2, Math.round((r - l) / (0.69 * h)));
        const step = (r - l) / count;
        let left = l;
        for (let k = 1; k < count; k++) {
          const mid = l + k * step;
          const xLo = Math.max(left + 1, Math.floor(mid - 0.29 * step));
          const xHi = Math.min(r - 1, Math.floor(mid + 0.29 * step));
          let cut = Math.round(mid);
          let bestV = Infinity;
          for (let xs = xLo; xs <= xHi; xs++) {
            const v = valley[Math.max(0, xs - 1)];
            if (v < bestV) {
              bestV = v;
              cut = xs;
            }
          }
          parts.push([left, cut]);
          candidateCuts.push(cut);
          left = cut;
        }
        parts.push([left, r]);
      } else {
        parts.push([l, r]);
      }
    }
  }

  // Build segmentation graph edges (merge up to 4 adjacent atomic pieces when gap is small)
  interface Edge {
    i: number;
    j: number;
    l: number;
    r: number;
    y0: number;
    y1: number;
    gap: number;
    penalty: number;
    bestScore: number;
    bestClass: number;
    bestSim: number;
    scores: Float32Array;
    sims: Float32Array;
    geomPenalties: Float32Array;
    linears: Float32Array;
    feature: GlyphFeatureResult;
  }

  const C = model.numClasses;
  const edges: Edge[] = [];
  const capEst = Math.max(8, h * 0.78);

  for (let i = 0; i < parts.length; i++) {
    const l = parts[i][0];
    let maxGap = 0;
    for (let j = i; j < Math.min(i + 4, parts.length); j++) {
      const r = parts[j][1];
      if (j > i) {
        const g = parts[j][0] - parts[j - 1][1];
        maxGap = Math.max(maxGap, g);
        if (r - l > 1.38 * h || maxGap > 0.22 * h) break;
      }
      const sub = cropSubMask(mask, w, l, 0, r, h);
      if (!sub || sub.w * sub.h < 2) continue;

      const feature = extractGlyphFeature(sub.ink, sub.w, sub.h);
      const unitF = new Float32Array(feature.vector);
      unitVecInPlace(unitF);

      const scores = new Float32Array(C);
      const sims = new Float32Array(C);
      const linears = new Float32Array(C);
      const geomPenalties = new Float32Array(C);

      const aspect = sub.w / Math.max(1, sub.h);
      const relH = sub.h / capEst;
      const bottomRel = (sub.y + sub.h) / h;

      let bestScore = -Infinity;
      let bestClass = 0;
      let bestSim = 0;

      for (let c = 0; c < C; c++) {
        // Max prototype cosine similarity across fonts
        let maxSim = -1;
        for (let fi = 0; fi < model.numFonts; fi++) {
          const bOff = (fi * C + c) * FEAT_DIM;
          let dot = 0;
          for (let d = 0; d < FEAT_DIM; d++) dot += unitF[d] * model.basis[bOff + d];
          if (dot > maxSim) maxSim = dot;
        }
        // Ridge linear score
        let lin = 0;
        for (let d = 0; d < FEAT_DIM; d++) lin += feature.vector[d] * model.linear[d * C + c];

        const gw = Math.max(0.08, model.geom[c * 3]);
        const gh = Math.max(0.15, model.geom[c * 3 + 1]);
        const gAspect = gw / gh;
        const ratioErr = Math.abs(Math.log(Math.max(0.05, aspect) / gAspect));
        const gPen =
          Math.min(0.12, 0.068 * Math.max(0, ratioErr - 0.16)) +
          (model.types[c] === 0 ? 0.04 : 0) +
          (relH < gh * 0.55 ? 0.08 : 0) +
          (model.types[c] === 0 && bottomRel < 0.55 && model.alphabet[c] === '.' ? 0.18 : 0);

        const linBonus = 0.095 * Math.max(-0.1, Math.min(0.75, lin));
        const s = maxSim + linBonus - gPen;
        scores[c] = s;
        sims[c] = maxSim;
        linears[c] = lin;
        geomPenalties[c] = gPen;

        if (s > bestScore) {
          bestScore = s;
          bestClass = c;
          bestSim = maxSim;
        }
      }

      let penalty = 0.25 * Math.max(0, maxGap / h - 0.08);
      if (i > 0 && parts[i - 1][1] === l) {
        penalty += 0.025 + (0.28 * bridges[Math.max(0, l - 1)]) / h;
      }

      edges.push({
        i,
        j: j + 1,
        l: l + sub.x,
        r: l + sub.x + sub.w,
        y0: sub.y,
        y1: sub.y + sub.h,
        gap: j > i ? parts[i + 1][0] - parts[i][1] : 0,
        penalty,
        bestScore,
        bestClass,
        bestSim,
        scores,
        sims,
        geomPenalties,
        linears,
        feature,
      });
    }
  }

  // Dynamic programming maximum-score path
  const N = parts.length;
  const dp = new Float64Array(N + 1).fill(-Infinity);
  const prevEdge = new Int32Array(N + 1).fill(-1);
  dp[0] = 0;

  for (let ei = 0; ei < edges.length; ei++) {
    const e = edges[ei];
    if (dp[e.i] === -Infinity) continue;
    const v = dp[e.i] + e.bestScore - 0.90 - e.penalty;
    if (v > dp[e.j]) {
      dp[e.j] = v;
      prevEdge[e.j] = ei;
    }
  }

  const seq: Edge[] = [];
  let cur = N;
  while (cur > 0 && prevEdge[cur] >= 0) {
    const e = edges[prevEdge[cur]];
    seq.push(e);
    cur = e.i;
  }
  seq.reverse();

  // Adaptive word-gap spacing threshold (matching split_words in detect.py)
  const interGaps: number[] = [];
  for (let k = 1; k < seq.length; k++) {
    interGaps.push(Math.max(0, seq[k].l - seq[k - 1].r));
  }
  const sortedGaps = [...interGaps].sort((a, b) => a - b);
  const baseGap = sortedGaps.length >= 3 ? sortedGaps[Math.floor(sortedGaps.length * 0.3)] : 0.08 * h;
  const spaceThreshold = Math.max(4, 0.28 * h, Math.min(0.45 * h, 1.85 * baseGap + 0.05 * h));

  const chars: DecodedChar[] = [];
  let text = '';
  let simSum = 0;

  for (let k = 0; k < seq.length; k++) {
    const e = seq[k];
    const gap = k > 0 ? e.l - seq[k - 1].r : 0;
    const isSpaceBefore = k > 0 && gap >= spaceThreshold;
    if (isSpaceBefore) text += ' ';

    const ch = model.alphabet[e.bestClass];
    text += ch;
    simSum += e.bestSim;

    const top5 = Array.from({ length: C }, (_, c) => c)
      .sort((a, b) => e.scores[b] - e.scores[a])
      .slice(0, 5)
      .map((c) => ({
        char: model.alphabet[c],
        score: e.scores[c],
        sim: e.sims[c],
        linear: e.linears[c],
        geomPenalty: e.geomPenalties[c],
      }));

    chars.push({
      char: ch,
      x0: e.l,
      x1: e.r,
      y0: e.y0,
      y1: e.y1,
      score: e.bestScore,
      sim: e.bestSim,
      isSpaceBefore,
      top5,
      feature: e.feature,
    });
  }

  const meanSim = seq.length ? simSum / seq.length : 0;
  const similarity = Math.max(0, Math.min(1, (meanSim - 0.52) / 0.42));

  return {
    id: lineId,
    box,
    text,
    similarity,
    polarity,
    maskWidth: w,
    maskHeight: h,
    mask,
    projection: proj,
    valley,
    candidateCuts,
    chars,
  };
}

export function runOcr(
  imageData: ImageData,
  model: LatinModel
): OcrResult {
  const t0 = performance.now();
  const { width: W, height: H, data } = imageData;
  const gray = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const off = i * 4;
    gray[i] = Math.round(0.299 * data[off] + 0.587 * data[off + 1] + 0.114 * data[off + 2]);
  }

  const threshold = computeOtsuThreshold(gray);
  const darkCount = (() => {
    let c = 0;
    for (let i = 0; i < gray.length; i++) if (gray[i] <= threshold) c++;
    return c;
  })();

  // Foreground is whichever polarity occupies less area (typical text < 50% of page)
  const isLightOnDark = darkCount > gray.length * 0.52;
  const polarity: 'dark-on-light' | 'light-on-dark' = isLightOnDark
    ? 'light-on-dark'
    : 'dark-on-light';

  const mask = new Uint8Array(W * H);
  for (let i = 0; i < gray.length; i++) {
    mask[i] = isLightOnDark ? (gray[i] > threshold ? 1 : 0) : gray[i] <= threshold ? 1 : 0;
  }

  const ccs = connectedComponents(mask, W, H);
  const lineBoxes = groupLines(ccs, W, H);

  const lines: OcrLine[] = [];
  for (let li = 0; li < lineBoxes.length; li++) {
    const [x0, y0, x1, y1] = lineBoxes[li];
    const lw = x1 - x0;
    const lh = y1 - y0;
    const cropped = new Uint8Array(lw * lh);
    for (let y = 0; y < lh; y++) {
      const sr = (y0 + y) * W + x0;
      const dr = y * lw;
      for (let x = 0; x < lw; x++) cropped[dr + x] = mask[sr + x];
    }
    const decoded = decodeLine(cropped, lw, lh, model, li, [x0, y0, x1, y1], polarity);
    if (decoded.text.trim().length > 0) {
      lines.push(decoded);
    }
  }

  return {
    width: W,
    height: H,
    threshold,
    polarity,
    lines,
    trainMs: model.trainMs,
    inferMs: performance.now() - t0,
    numPrototypes: model.numFonts * model.numClasses,
    alphabetSize: model.numClasses,
  };
}
