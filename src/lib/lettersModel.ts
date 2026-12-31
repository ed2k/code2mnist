/**
 * Exact JavaScript port of the 650-byte CP850 Python EMNIST Letters classifier:
 *   https://650bytes.pages.dev/
 *
 * Original accuracy: 89.87% (18,692 / 20,800) on EMNIST Letters test set.
 * Maps 41 packed templates (from 328 Unicode code points ** [12..19] with
 * signed 64-bit integer overflow) to 26 letters (A–Z) via:
 *   (templateIndex * 16 + 3) % 73 % 26
 */

export const LETTER_IMG_SIZE = 28;
export const NUM_TEMPLATES = 41;
export const NUM_LETTER_FEATURES = 64; // 4 row bins × 4 col bins × 4 undirected edge orientations
export const NUM_LETTERS = 26;

export const LETTERS_WEIGHT_STR =
  "s\u00b1>\u00bb)\u00c5Rz\u2510\u00a2\u00f8\u00edxA\u2563\u00fcIW\u00b0=\u00f0[]\u00fdma\u00f0:\u00a1}\u00daU#\u2592\u00d5\u00f5\u00eb\u251coVY?_\u00bf\u00fdR\u2557QRZ\u00be&\u00dfe\u0131X?vR?T@x1/^c}_w\u00e2$\u2551M_!u\u0192\u00fc4\u2560Xa\u00f8\u00e8\u25886B\u00f6&\u2514IF|<1Q:J%\u251c\u0131FP\u2510CPz\u251c6< *0 \u00feH\u00f1Z\u00d3QLR^*\u00f9\u00b2&\u00bf\u00f0)rT4{\u00bfTIG^TIPUw_<e\u00c5^m7\u2550\u00f5g\u00a9\u00fd\u00a3BA\u2514\u00b2ft\u00f8\u00f86\u00b9QxJFvprs\u00bbB\u253c?\u2550m=ZFv\u00ae\u00fcSwjY~n\u2557y\u00f3abTc\u00c6U1;;o7\u00dc^/PQS\u2534\u2510\u00c9\u00cbg\u00f0*\u00f4]Hg_\u00c7e;\u00c4\u00fd\u00fa=g\u2551\u00b4^a2\u00bfn&=\u00b2*,Q;\u00bd\u2569\u00e6\u00b10\u00fd\u00f8p\u00c6\u00b7v4\u2514Ir\u00df\u00cf6l?)Q*@\u00cf\u00a5t\u00a9;\u00cb|]Wqb\u00c0\u00fc0%|czp\u2554\u2554)_e\u00f5B7\u00fe^\u2550^\u00e9CzA',\u2592;\u00a9\u00dfi\u2017pY=ogw6CI\u00fcz\u00f6[";

export const ORIGINAL_LETTERS_PYTHON = `#coding:850
from numpy import*
i=c_[-14:14]
m=lambda u:sum(u*X)/sum(X)
k=m(i*i.T)/m(i*i)
t=c_['0,3',:4]
b=lambda u:exp(-1.5*(u/5-m(u)/6+1.5-t)**2)
y,x=gradient(X)
z=y+x*(k-1j)
p=(argmax(([*map(ord,"${LETTERS_WEIGHT_STR}")]**c_[12:20]).T.reshape(41,64)@(einsum('cij,aij,bij',(-z*z*1j**t).real.clip(0)**.6,b(i),b(i.T-k*i))**.7).flat)*16+3)%73%26`;

export interface TemplateMeta {
  index: number; // 0..40
  labelIdx: number; // 0..25
  letter: string; // 'A'..'Z'
  slotCount: number; // 1 or 2 templates share this letter
}

export const TEMPLATE_LABELS: number[] = Array.from(
  { length: NUM_TEMPLATES },
  (_, i) => ((16 * i + 3) % 73) % NUM_LETTERS
);

const LABEL_COUNTS = new Int32Array(NUM_LETTERS);
for (const l of TEMPLATE_LABELS) LABEL_COUNTS[l]++;

export const TEMPLATE_META: TemplateMeta[] = TEMPLATE_LABELS.map((l, i) => ({
  index: i,
  labelIdx: l,
  letter: String.fromCharCode(65 + l),
  slotCount: LABEL_COUNTS[l],
}));

// Unpack 41 × 64 signed 64-bit overflow weights:
//   values[expIdx][charIdx] = int64(ord(char) ** (12 + expIdx))
//   .T.reshape(41, 64) => charIdx = t * 8 + Math.floor(f / 8), expIdx = f % 8
export const LETTER_WEIGHTS_BIGINT: bigint[][] = Array.from(
  { length: NUM_TEMPLATES },
  (_, t) => {
    const row: bigint[] = new Array(NUM_LETTER_FEATURES);
    for (let f = 0; f < NUM_LETTER_FEATURES; f++) {
      const charIdx = t * 8 + (f >> 3);
      const exp = BigInt(12 + (f & 7));
      const code = BigInt(LETTERS_WEIGHT_STR.charCodeAt(charIdx));
      row[f] = BigInt.asIntN(64, code ** exp);
    }
    return row;
  }
);

export const LETTER_WEIGHTS: Float64Array[] = LETTER_WEIGHTS_BIGINT.map((row) =>
  Float64Array.from(row, (v) => Number(v))
);

export const LETTER_WEIGHT_ABS_MAX = LETTER_WEIGHTS.reduce((mx, row) => {
  for (let i = 0; i < row.length; i++) {
    const a = Math.abs(row[i]);
    if (a > mx) mx = a;
  }
  return mx;
}, 1);

export interface LettersPipelineResult {
  input255: Uint8Array; // 28 × 28
  grid: Float64Array; // 28 × 28
  mass: number;
  meanX: number; // m(i.T) relative to center 14
  meanY: number; // m(i) relative to center 14
  slant: number; // k = m(i*i.T)/m(i*i)
  gx: Float64Array; // 28 × 28
  gy: Float64Array; // 28 × 28 (deskewed: dy + k*dx)
  orientMaps: [Float64Array, Float64Array, Float64Array, Float64Array]; // 4 undirected maps (|, /, -, \)
  rowBins: [Float64Array, Float64Array, Float64Array, Float64Array]; // 4 × (28×28) Gaussian weights b(i)
  colBins: [Float64Array, Float64Array, Float64Array, Float64Array]; // 4 × (28×28) Gaussian weights b(i.T - k*i)
  features: Float64Array; // 64 features [row*16 + col*4 + dir] after ^0.7
  templateScores: Float64Array; // 41 template dot products
  contributions: Float64Array[]; // 41 × 64
  letterBestScore: Float64Array; // 26 best score per letter
  letterBestTemplate: Int32Array; // 26 winning template index per letter
  winningTemplate: number; // 0..40
  predictionIdx: number; // 0..25
  prediction: string; // 'A'..'Z'
  runnerUpLetter: string;
  runnerUpScore: number;
  margin: number;
  isBlank: boolean;
  runtimeMs: number;
}

export function computeLettersPipeline(input01: Float64Array): LettersPipelineResult {
  const t0 = performance.now();
  const N = LETTER_IMG_SIZE;
  const N2 = N * N;
  const center = 14; // matches i = c_[-14:14]

  const input255 = new Uint8Array(N2);
  const grid = new Float64Array(N2);
  let m = 0;
  let sx = 0;
  let sy = 0;
  let xy = 0;
  let yy = 0;

  for (let l = 0; l < N2; l++) {
    const v = Math.max(0, Math.min(255, Math.round(input01[l] * 255)));
    input255[l] = v;
    grid[l] = v;
    const row = (l / N) | 0;
    const col = l % N;
    const ii = row - center;
    const jj = col - center;
    m += v;
    sx += v * jj;
    sy += v * ii;
    xy += v * ii * jj;
    yy += v * ii * ii;
  }

  const isBlank = m < 10;
  const safeM = m || 1;
  const k = yy > 1e-12 ? xy / yy : 0;
  const meanX = sx / safeM;
  const meanY = sy / safeM;
  const meanDeskewX = (sx - k * sy) / safeM;

  const gx = new Float64Array(N2);
  const gy = new Float64Array(N2);
  const orientMaps: [Float64Array, Float64Array, Float64Array, Float64Array] = [
    new Float64Array(N2),
    new Float64Array(N2),
    new Float64Array(N2),
    new Float64Array(N2),
  ];
  const rowBins: [Float64Array, Float64Array, Float64Array, Float64Array] = [
    new Float64Array(N2),
    new Float64Array(N2),
    new Float64Array(N2),
    new Float64Array(N2),
  ];
  const colBins: [Float64Array, Float64Array, Float64Array, Float64Array] = [
    new Float64Array(N2),
    new Float64Array(N2),
    new Float64Array(N2),
    new Float64Array(N2),
  ];

  const features = new Float64Array(NUM_LETTER_FEATURES);
  const rowW = new Float64Array(4);
  const colW = new Float64Array(4);

  for (let row = 0; row < N; row++) {
    const ii = row - center;
    const uRow = ii / 5 - meanY / 6;
    for (let a = 0; a < 4; a++) {
      const d = uRow + 1.5 - a;
      rowW[a] = Math.exp(-1.5 * d * d);
    }

    for (let col = 0; col < N; col++) {
      const l = row * N + col;
      const jj = col - center;
      const uCol = (jj - k * ii) / 5 - meanDeskewX / 6;
      for (let b = 0; b < 4; b++) {
        const d = uCol + 1.5 - b;
        const w = Math.exp(-1.5 * d * d);
        colW[b] = w;
        rowBins[b][l] = rowW[b];
        colBins[b][l] = w;
      }

      // Exact np.gradient(X) edge_order=1
      const xVal =
        (grid[l + (col < 27 ? 1 : 0)] - grid[l - (col > 0 ? 1 : 0)]) /
        (col === 0 || col === 27 ? 1 : 2);
      const yVal =
        (grid[l + (row < 27 ? 28 : 0)] - grid[l - (row > 0 ? 28 : 0)]) /
          (row === 0 || row === 27 ? 1 : 2) +
        k * xVal;

      gx[l] = xVal;
      gy[l] = yVal;

      if (xVal === 0 && yVal === 0) continue;

      // (-z*z * 1j**t).real for z = yVal - 1j*xVal
      const aa = xVal * xVal - yVal * yVal;
      const bb = 2 * xVal * yVal;
      const d0 = aa > 0 ? Math.pow(aa, 0.6) : 0; // | vertical
      const d1 = -bb > 0 ? Math.pow(-bb, 0.6) : 0; // / diagonal
      const d2 = -aa > 0 ? Math.pow(-aa, 0.6) : 0; // — horizontal
      const d3 = bb > 0 ? Math.pow(bb, 0.6) : 0; // \ diagonal

      orientMaps[0][l] = d0;
      orientMaps[1][l] = d1;
      orientMaps[2][l] = d2;
      orientMaps[3][l] = d3;

      for (let a = 0; a < 4; a++) {
        const ra = rowW[a];
        for (let b = 0; b < 4; b++) {
          const w = ra * colW[b];
          const base = a * 16 + b * 4;
          features[base] += d0 * w;
          features[base + 1] += d1 * w;
          features[base + 2] += d2 * w;
          features[base + 3] += d3 * w;
        }
      }
    }
  }

  for (let f = 0; f < NUM_LETTER_FEATURES; f++) {
    features[f] = Math.pow(features[f], 0.7);
  }

  // Score all 41 templates
  const templateScores = new Float64Array(NUM_TEMPLATES);
  const contributions: Float64Array[] = new Array(NUM_TEMPLATES);
  const letterBestScore = new Float64Array(NUM_LETTERS).fill(-Infinity);
  const letterBestTemplate = new Int32Array(NUM_LETTERS);

  let winningTemplate = 0;
  let bestScore = -Infinity;

  for (let t = 0; t < NUM_TEMPLATES; t++) {
    const wRow = LETTER_WEIGHTS[t];
    const cRow = new Float64Array(NUM_LETTER_FEATURES);
    let sum = 0;
    for (let f = 0; f < NUM_LETTER_FEATURES; f++) {
      const term = wRow[f] * features[f];
      cRow[f] = term;
      sum += term;
    }
    contributions[t] = cRow;
    templateScores[t] = sum;

    if (sum > bestScore) {
      bestScore = sum;
      winningTemplate = t;
    }
    const label = TEMPLATE_LABELS[t];
    if (sum > letterBestScore[label]) {
      letterBestScore[label] = sum;
      letterBestTemplate[label] = t;
    }
  }

  const predictionIdx = TEMPLATE_LABELS[winningTemplate];
  const rankedLetters = Array.from({ length: NUM_LETTERS }, (_, i) => i).sort(
    (a, b) => letterBestScore[b] - letterBestScore[a]
  );
  const runnerUpIdx = rankedLetters[1];

  return {
    input255,
    grid,
    mass: m,
    meanX,
    meanY,
    slant: k,
    gx,
    gy,
    orientMaps,
    rowBins,
    colBins,
    features,
    templateScores,
    contributions,
    letterBestScore,
    letterBestTemplate,
    winningTemplate,
    predictionIdx,
    prediction: String.fromCharCode(65 + predictionIdx),
    runnerUpLetter: String.fromCharCode(65 + runnerUpIdx),
    runnerUpScore: letterBestScore[runnerUpIdx],
    margin: letterBestScore[predictionIdx] - letterBestScore[runnerUpIdx],
    isBlank,
    runtimeMs: performance.now() - t0,
  };
}

export const STANDALONE_LETTERS_JS = `// Exact JavaScript port of the 650-byte EMNIST Letters classifier (89.87% accuracy)
// Source: https://650bytes.pages.dev/

const WEIGHT_CHARS = ${JSON.stringify(LETTERS_WEIGHT_STR)};

// 1. Expand 328 Unicode code points ** [12..19] via signed int64 overflow
//    into 41 templates of 64 weights each: (328, 8) -> (41, 64)
const TEMPLATES = Array.from({ length: 41 }, (_, t) => {
  const row = new Float64Array(64);
  for (let f = 0; f < 64; f++) {
    const charIdx = t * 8 + (f >> 3);
    const exp = BigInt(12 + (f & 7));
    const ord = BigInt(WEIGHT_CHARS.charCodeAt(charIdx));
    row[f] = Number(BigInt.asIntN(64, ord ** exp));
  }
  return row;
});

/**
 * Classify an upright 28×28 grayscale image X (light stroke on dark, 0..255).
 * Returns { letter: 'A'..'Z', templateIndex: 0..40 }.
 */
export function classifyLetter(X) {
  let m = 0, sx = 0, sy = 0, xy = 0, yy = 0;
  for (let l = 0; l < 784; l++) {
    const a = X[l], i = (l / 28 | 0) - 14, j = (l % 28) - 14;
    m += a; sx += a * j; sy += a * i; xy += a * i * j; yy += a * i * i;
  }
  if (!m) return null;

  // Regression slant k = m(i*i.T) / m(i*i)
  const k = xy / yy;
  const f = new Float64Array(64);
  const gauss = (u) => [0, 1, 2, 3].map((t) => Math.exp(-1.5 * (u + 1.5 - t) ** 2));

  for (let row = 0; row < 28; row++) {
    const i = row - 14;
    const rows = gauss(i / 5 - sy / (6 * m));

    for (let col = 0; col < 28; col++) {
      const l = 28 * row + col;
      // np.gradient(X) with edge_order=1
      const x = (X[l + (col < 27 ? 1 : 0)] - X[l - (col > 0 ? 1 : 0)]) / (col === 0 || col === 27 ? 1 : 2);
      const y = (X[l + (row < 27 ? 28 : 0)] - X[l - (row > 0 ? 28 : 0)]) / (row === 0 || row === 27 ? 1 : 2) + k * x;
      if (!x && !y) continue;

      // (-z*z * 1j**t).real.clip(0)**0.6 for z = y - 1j*x
      const a = x * x - y * y, b = 2 * x * y;
      const dirs = [a, -b, -a, b].map((v) => Math.max(0, v) ** 0.6);
      const cols = gauss((col - 14 - k * i) / 5 - (sx - k * sy) / (6 * m));

      for (let u = 0; u < 4; u++) {
        for (let v = 0; v < 4; v++) {
          const w = rows[u] * cols[v];
          for (let d = 0; d < 4; d++) f[u * 16 + v * 4 + d] += dirs[d] * w;
        }
      }
    }
  }

  for (let j = 0; j < 64; j++) f[j] **= 0.7;

  // Score 41 templates and map argmax index via (idx * 16 + 3) % 73 % 26
  let best = -Infinity, winner = 0;
  for (let i = 0; i < 41; i++) {
    let s = 0;
    for (let q = 0; q < 64; q++) s += TEMPLATES[i][q] * f[q];
    if (s > best) { best = s; winner = i; }
  }
  const label = ((winner * 16 + 3) % 73) % 26;
  return { letter: String.fromCharCode(65 + label), templateIndex: winner };
}`;
