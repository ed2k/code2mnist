/**
 * Bit-for-bit JavaScript translation of:
 *
 *   from numpy import*
 *   d=gradient
 *   p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@
 *   fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
 *
 * Expects X as a 28×28 row-major Float64Array (length 784).
 * Scale-invariant: X * d(d(X)) is homogeneous of degree 3, so [0, 1] and [0, 255]
 * yield the exact same argmin digit prediction.
 */

export const IMG_SIZE = 28;
export const NUM_CLASSES = 10;
export const NUM_FEATURES = 57;
export const IRFFT_LEN = 2 * (IMG_SIZE - 1); // 54 (NumPy default for even s[-1] = 2*(m-1))

export const ORIGINAL_PYTHON = `from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@
fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])`;

export const WEIGHT_BYTES_STR =
  '+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P';

export const WEIGHT_BYTES: number[] = Array.from(WEIGHT_BYTES_STR, (ch) =>
  ch.charCodeAt(0)
);

// Exact signed 64-bit integer overflow matching NumPy int64 ** int64
export const WEIGHT_MATRIX_BIGINT: bigint[][] = Array.from(
  { length: NUM_CLASSES },
  (_, d) => {
    const exp = BigInt(11 + d);
    return WEIGHT_BYTES.map((byte) => BigInt.asIntN(64, BigInt(byte) ** exp));
  }
);

// Full arbitrary-precision digit counts of byte ** (11 + d) for inspector display
export const WEIGHT_EXACT_DIGITS: number[][] = Array.from(
  { length: NUM_CLASSES },
  (_, d) => {
    const exp = 11 + d;
    return WEIGHT_BYTES.map((byte) => Math.floor(exp * Math.log10(byte)) + 1);
  }
);

// Promoted to IEEE-754 float64 just like NumPy's `int64 @ float64`
export const WEIGHT_MATRIX: number[][] = WEIGHT_MATRIX_BIGINT.map((row) =>
  row.map((val) => Number(val))
);

export const WEIGHT_ABS_MAX = WEIGHT_MATRIX.reduce(
  (mx, row) => Math.max(mx, ...row.map(Math.abs)),
  1
);

// Precompute exact trig tables for fast <0.2ms interactive recomputation
function makeTrigTable(n: number) {
  const cos = new Float64Array(n * n);
  const sin = new Float64Array(n * n);
  for (let t = 0; t < n; t++) {
    for (let k = 0; k < n; k++) {
      const ang = (2 * Math.PI * k * t) / n;
      cos[t * n + k] = Math.cos(ang);
      sin[t * n + k] = Math.sin(ang);
    }
  }
  return { cos, sin };
}

const TRIG_28 = makeTrigTable(IMG_SIZE);
const TRIG_3 = makeTrigTable(3);

// Only the first 4 output indices (i3 = 0, 1, 2, 3) are needed for .flat[:57]
const IRFFT_COS = new Float64Array(IRFFT_LEN * IMG_SIZE);
const IRFFT_SIN = new Float64Array(IRFFT_LEN * IMG_SIZE);
for (let t = 0; t < IRFFT_LEN; t++) {
  for (let k = 0; k < IMG_SIZE; k++) {
    const ang = (2 * Math.PI * k * t) / IRFFT_LEN;
    IRFFT_COS[t * IMG_SIZE + k] = Math.cos(ang);
    IRFFT_SIN[t * IMG_SIZE + k] = Math.sin(ang);
  }
}

export interface FeatureCoord {
  index: number;
  i0: number; // Hessian axis (0 = d/d(axis0), 1 = d/d(row), 2 = d/d(col))
  i1: number; // First gradient component (0 = d/d(row), 1 = d/d(col))
  i2: number; // Row index after ifft (0, 1, 2)
  i3: number; // Col index after irfft (0, 1, 2, 3)
  value: number;
}

export interface PipelineResult {
  input: Float64Array; // (28, 28)
  grad1: [Float64Array, Float64Array]; // [dX/dr, dX/dc], each (28, 28)
  grad2: [
    [Float64Array, Float64Array],
    [Float64Array, Float64Array],
    [Float64Array, Float64Array]
  ]; // (3, 2, 28, 28)
  weighted: [
    [Float64Array, Float64Array],
    [Float64Array, Float64Array],
    [Float64Array, Float64Array]
  ]; // X * grad2, (3, 2, 28, 28)
  features: Float64Array; // length 57
  featureCoords: FeatureCoord[];
  scores: Float64Array; // length 10 (W @ features)
  contributions: number[][]; // (10, 57): W[d][m] * features[m]
  prediction: number; // argmin(scores)
  runnerUp: number;
  margin: number; // scores[runnerUp] - scores[prediction] (>= 0)
  isBlank: boolean;
  runtimeMs: number;
}

function grad1dRow(
  src: Float64Array,
  dst: Float64Array,
  row: number,
  n: number
): void {
  const base = row * n;
  dst[base] = src[base + 1] - src[base];
  for (let c = 1; c < n - 1; c++) {
    dst[base + c] = (src[base + c + 1] - src[base + c - 1]) * 0.5;
  }
  dst[base + n - 1] = src[base + n - 1] - src[base + n - 2];
}

function grad1dCol(
  src: Float64Array,
  dst: Float64Array,
  col: number,
  n: number
): void {
  dst[col] = src[n + col] - src[col];
  for (let r = 1; r < n - 1; r++) {
    dst[r * n + col] = (src[(r + 1) * n + col] - src[(r - 1) * n + col]) * 0.5;
  }
  dst[(n - 1) * n + col] =
    src[(n - 1) * n + col] - src[(n - 2) * n + col];
}

function ifft28InPlace(
  reCol: Float64Array,
  imCol: Float64Array,
  outRe: Float64Array,
  outIm: Float64Array
): void {
  const n = IMG_SIZE;
  const invN = 1 / n;
  for (let t = 0; t < n; t++) {
    const rowOff = t * n;
    let sr = 0;
    let si = 0;
    for (let k = 0; k < n; k++) {
      const ca = TRIG_28.cos[rowOff + k];
      const sa = TRIG_28.sin[rowOff + k];
      sr += reCol[k] * ca - imCol[k] * sa;
      si += reCol[k] * sa + imCol[k] * ca;
    }
    outRe[t] = sr * invN;
    outIm[t] = si * invN;
  }
}

function irfft28At(
  reRow: Float64Array,
  imRow: Float64Array,
  rowOffset: number,
  t: number
): number {
  const m = IMG_SIZE;
  const tOff = t * m;
  let sum =
    reRow[rowOffset] + (t % 2 === 0 ? reRow[rowOffset + m - 1] : -reRow[rowOffset + m - 1]);
  for (let k = 1; k < m - 1; k++) {
    sum +=
      2 *
      (reRow[rowOffset + k] * IRFFT_COS[tOff + k] -
        imRow[rowOffset + k] * IRFFT_SIN[tOff + k]);
  }
  return sum / IRFFT_LEN;
}

export function computePipeline(X: Float64Array): PipelineResult {
  const t0 = performance.now();
  const N = IMG_SIZE;
  const N2 = N * N;

  let energy = 0;
  for (let i = 0; i < N2; i++) energy += X[i] * X[i];
  const isBlank = energy < 1e-6;

  // Step 1: d(X) = np.gradient(X) -> [dX/dr, dX/dc], shape (2, 28, 28)
  const g0 = new Float64Array(N2);
  const g1 = new Float64Array(N2);
  for (let c = 0; c < N; c++) grad1dCol(X, g0, c, N);
  for (let r = 0; r < N; r++) grad1dRow(X, g1, r, N);
  const grad1: [Float64Array, Float64Array] = [g0, g1];

  // Step 2: d(d(X)) = np.gradient([g0, g1]) -> shape (3, 2, 28, 28)
  const h00 = new Float64Array(N2);
  const h01 = new Float64Array(N2);
  for (let i = 0; i < N2; i++) {
    const diff = g1[i] - g0[i];
    h00[i] = diff;
    h01[i] = diff;
  }

  const h10 = new Float64Array(N2);
  const h11 = new Float64Array(N2);
  const h20 = new Float64Array(N2);
  const h21 = new Float64Array(N2);
  for (let c = 0; c < N; c++) {
    grad1dCol(g0, h10, c, N);
    grad1dCol(g1, h11, c, N);
  }
  for (let r = 0; r < N; r++) {
    grad1dRow(g0, h20, r, N);
    grad1dRow(g1, h21, r, N);
  }

  const grad2: [
    [Float64Array, Float64Array],
    [Float64Array, Float64Array],
    [Float64Array, Float64Array]
  ] = [
    [h00, h01],
    [h10, h11],
    [h20, h21],
  ];

  // Step 3: X * d(d(X)) via NumPy trailing-axis broadcasting
  const weighted: [
    [Float64Array, Float64Array],
    [Float64Array, Float64Array],
    [Float64Array, Float64Array]
  ] = [
    [new Float64Array(N2), new Float64Array(N2)],
    [new Float64Array(N2), new Float64Array(N2)],
    [new Float64Array(N2), new Float64Array(N2)],
  ];
  for (let i0 = 0; i0 < 3; i0++) {
    for (let i1 = 0; i1 < 2; i1++) {
      const src = grad2[i0][i1];
      const dst = weighted[i0][i1];
      for (let i = 0; i < N2; i++) dst[i] = X[i] * src[i];
    }
  }

  // Step 4: fft.irfftn(Y) — ifft along axes (0, 1, 2), then irfft along axis 3
  // Only rows r = 0..2 are required after ifft along axis 2, because of .T[:, :3]
  const re: Float64Array[][] = Array.from({ length: 3 }, (_, i0) =>
    Array.from({ length: 2 }, (_, i1) => new Float64Array(weighted[i0][i1]))
  );
  const im: Float64Array[][] = Array.from({ length: 3 }, () =>
    Array.from({ length: 2 }, () => new Float64Array(N2))
  );

  // ifft along axis 2 (rows, len 28)
  const colRe = new Float64Array(N);
  const colIm = new Float64Array(N);
  const outRe = new Float64Array(N);
  const outIm = new Float64Array(N);
  for (let i0 = 0; i0 < 3; i0++) {
    for (let i1 = 0; i1 < 2; i1++) {
      const reA = re[i0][i1];
      const imA = im[i0][i1];
      for (let c = 0; c < N; c++) {
        for (let r = 0; r < N; r++) {
          colRe[r] = reA[r * N + c];
          colIm[r] = imA[r * N + c];
        }
        ifft28InPlace(colRe, colIm, outRe, outIm);
        // We only need rows 0..2 for .T[:, :3]
        for (let r = 0; r < 3; r++) {
          reA[r * N + c] = outRe[r];
          imA[r * N + c] = outIm[r];
        }
      }
    }
  }

  const needed = 3 * N; // first 3 rows only
  // ifft along axis 1 (len 2)
  for (let i0 = 0; i0 < 3; i0++) {
    const r0 = re[i0][0];
    const i0a = im[i0][0];
    const r1 = re[i0][1];
    const i1a = im[i0][1];
    for (let idx = 0; idx < needed; idx++) {
      const ar = r0[idx];
      const ai = i0a[idx];
      const br = r1[idx];
      const bi = i1a[idx];
      r0[idx] = (ar + br) * 0.5;
      i0a[idx] = (ai + bi) * 0.5;
      r1[idx] = (ar - br) * 0.5;
      i1a[idx] = (ai - bi) * 0.5;
    }
  }

  // ifft along axis 0 (len 3)
  for (let i1 = 0; i1 < 2; i1++) {
    const aR = re[0][i1], aI = im[0][i1];
    const bR = re[1][i1], bI = im[1][i1];
    const cR = re[2][i1], cI = im[2][i1];
    for (let idx = 0; idx < needed; idx++) {
      const x0r = aR[idx], x0i = aI[idx];
      const x1r = bR[idx], x1i = bI[idx];
      const x2r = cR[idx], x2i = cI[idx];
      for (let t = 0; t < 3; t++) {
        const off = t * 3;
        const sr =
          x0r * TRIG_3.cos[off] -
          x0i * TRIG_3.sin[off] +
          (x1r * TRIG_3.cos[off + 1] - x1i * TRIG_3.sin[off + 1]) +
          (x2r * TRIG_3.cos[off + 2] - x2i * TRIG_3.sin[off + 2]);
        const si =
          x0r * TRIG_3.sin[off] +
          x0i * TRIG_3.cos[off] +
          (x1r * TRIG_3.sin[off + 1] + x1i * TRIG_3.cos[off + 1]) +
          (x2r * TRIG_3.sin[off + 2] + x2i * TRIG_3.cos[off + 2]);
        re[t][i1][idx] = sr / 3;
        im[t][i1][idx] = si / 3;
      }
    }
  }

  // Step 5: irfft along axis 3 & extract .T[:, :3].flat[:57]
  // Z.T[i3, i2, i1, i0] === Z[i0, i1, i2, i3]
  const features = new Float64Array(NUM_FEATURES);
  const featureCoords: FeatureCoord[] = new Array(NUM_FEATURES);
  for (let m = 0; m < NUM_FEATURES; m++) {
    const i0 = m % 3;
    const i1 = Math.floor(m / 3) % 2;
    const i2 = Math.floor(m / 6) % 3;
    const i3 = Math.floor(m / 18);
    const value = irfft28At(re[i0][i1], im[i0][i1], i2 * N, i3);
    features[m] = value;
    featureCoords[m] = { index: m, i0, i1, i2, i3, value };
  }

  // Step 6: W @ features and argmin
  const scores = new Float64Array(NUM_CLASSES);
  const contributions: number[][] = new Array(NUM_CLASSES);
  for (let d = 0; d < NUM_CLASSES; d++) {
    const row = WEIGHT_MATRIX[d];
    const contribRow = new Array<number>(NUM_FEATURES);
    let sum = 0;
    for (let m = 0; m < NUM_FEATURES; m++) {
      const term = row[m] * features[m];
      contribRow[m] = term;
      sum += term;
    }
    contributions[d] = contribRow;
    scores[d] = sum;
  }

  const ranked = Array.from({ length: NUM_CLASSES }, (_, i) => i).sort(
    (a, b) => scores[a] - scores[b]
  );
  const prediction = ranked[0];
  const runnerUp = ranked[1];
  const margin = scores[runnerUp] - scores[prediction];
  const runtimeMs = performance.now() - t0;

  return {
    input: X,
    grad1,
    grad2,
    weighted,
    features,
    featureCoords,
    scores,
    contributions,
    prediction,
    runnerUp,
    margin,
    isBlank,
    runtimeMs,
  };
}

/**
 * Full standalone zero-dependency JavaScript translation for users to copy/export.
 */
export const STANDALONE_JS_READABLE = `// Exact JavaScript translation of the 154-byte NumPy MNIST digit classifier
// Original Python:
//   from numpy import*
//   d=gradient
//   p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@
//   fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])

const WEIGHT_BYTES = "+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P";

// 1. Reconstruct 10x57 weight matrix using NumPy's signed int64 overflow:
//    [*b"..."] ** c_[11:21]
const W = Array.from({ length: 10 }, (_, d) => {
  const exp = BigInt(11 + d);
  return [...WEIGHT_BYTES].map((ch) =>
    Number(BigInt.asIntN(64, BigInt(ch.charCodeAt(0)) ** exp))
  );
});

// 2. Helper matching np.gradient along a 1D slice (edge_order=1)
function gradient1D(get, set, n) {
  set(0, get(1) - get(0));
  for (let i = 1; i < n - 1; i++) {
    set(i, (get(i + 1) - get(i - 1)) * 0.5);
  }
  set(n - 1, get(n - 1) - get(n - 2));
}

// 3. Inverse complex DFT along 1D array
function ifft1D(re, im) {
  const n = re.length;
  const oRe = new Float64Array(n);
  const oIm = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    let sr = 0, si = 0;
    for (let k = 0; k < n; k++) {
      const ang = (2 * Math.PI * k * t) / n;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      sr += re[k] * ca - im[k] * sa;
      si += re[k] * sa + im[k] * ca;
    }
    oRe[t] = sr / n;
    oIm[t] = si / n;
  }
  return [oRe, oIm];
}

// 4. Inverse real DFT (Hermitian-symmetric, default length n = 2*(m-1) = 54)
function irfft1DAt(re, im, t) {
  const m = re.length;
  const n = 2 * (m - 1);
  let sum = re[0] + (t % 2 === 0 ? re[m - 1] : -re[m - 1]);
  for (let k = 1; k < m - 1; k++) {
    const ang = (2 * Math.PI * k * t) / n;
    sum += 2 * (re[k] * Math.cos(ang) - im[k] * Math.sin(ang));
  }
  return sum / n;
}

// 5. Predict digit (0..9) from a 28x28 row-major array X (length 784)
export function classifyDigit(X) {
  const N = 28;
  const N2 = N * N;

  // d(X): returns [dX/dr, dX/dc], shape (2, 28, 28)
  const g0 = new Float64Array(N2);
  const g1 = new Float64Array(N2);
  for (let c = 0; c < N; c++) gradient1D(r => X[r * N + c], (r, v) => g0[r * N + c] = v, N);
  for (let r = 0; r < N; r++) gradient1D(c => X[r * N + c], (c, v) => g1[r * N + c] = v, N);
  const G = [g0, g1];

  // d(d(X)): NumPy stacks [g0, g1] as (2, 28, 28) and takes gradient on all 3 axes
  const H = Array.from({ length: 3 }, () => [new Float64Array(N2), new Float64Array(N2)]);
  for (let i = 0; i < N2; i++) {
    H[0][0][i] = H[0][1][i] = G[1][i] - G[0][i]; // axis 0 (length 2)
  }
  for (let k = 0; k < 2; k++) {
    for (let c = 0; c < N; c++) gradient1D(r => G[k][r * N + c], (r, v) => H[1][k][r * N + c] = v, N);
    for (let r = 0; r < N; r++) gradient1D(c => G[k][r * N + c], (c, v) => H[2][k][r * N + c] = v, N);
  }

  // X * d(d(X)) via broadcasting, shape (3, 2, 28, 28)
  const re = H.map(pair => pair.map(slice => Float64Array.from(slice, (v, i) => X[i] * v)));
  const im = Array.from({ length: 3 }, () => [new Float64Array(N2), new Float64Array(N2)]);

  // fft.irfftn: ifft along axes 2 (len 28), 1 (len 2), 0 (len 3)
  for (let i0 = 0; i0 < 3; i0++) for (let i1 = 0; i1 < 2; i1++) for (let c = 0; c < N; c++) {
    const rCol = Float64Array.from({ length: N }, (_, r) => re[i0][i1][r * N + c]);
    const iCol = Float64Array.from({ length: N }, (_, r) => im[i0][i1][r * N + c]);
    const [oR, oI] = ifft1D(rCol, iCol);
    for (let r = 0; r < 3; r++) { re[i0][i1][r * N + c] = oR[r]; im[i0][i1][r * N + c] = oI[r]; }
  }
  for (let i0 = 0; i0 < 3; i0++) for (let i = 0; i < 3 * N; i++) {
    const aR = re[i0][0][i], aI = im[i0][0][i], bR = re[i0][1][i], bI = im[i0][1][i];
    re[i0][0][i] = (aR + bR) * 0.5; im[i0][0][i] = (aI + bI) * 0.5;
    re[i0][1][i] = (aR - bR) * 0.5; im[i0][1][i] = (aI - bI) * 0.5;
  }
  for (let i1 = 0; i1 < 2; i1++) for (let i = 0; i < 3 * N; i++) {
    const [oR, oI] = ifft1D(
      [re[0][i1][i], re[1][i1][i], re[2][i1][i]],
      [im[0][i1][i], im[1][i1][i], im[2][i1][i]]
    );
    for (let i0 = 0; i0 < 3; i0++) { re[i0][i1][i] = oR[i0]; im[i0][i1][i] = oI[i0]; }
  }

  // .T[:, :3].flat[:57] -> index mapping: (i3, i2, i1, i0)
  const features = new Float64Array(57);
  for (let m = 0; m < 57; m++) {
    const i0 = m % 3;
    const i1 = Math.floor(m / 3) % 2;
    const i2 = Math.floor(m / 6) % 3;
    const i3 = Math.floor(m / 18);
    const off = i2 * N;
    features[m] = irfft1DAt(re[i0][i1].subarray(off, off + N), im[i0][i1].subarray(off, off + N), i3);
  }

  // argmin(W @ features)
  const scores = W.map(row => row.reduce((sum, w, m) => sum + w * features[m], 0));
  return scores.indexOf(Math.min(...scores));
}`;

export const STANDALONE_JS_COMPACT = `const p = (X, N = 28, R = 784, { cos: C, sin: S, PI: P } = Math) => {
  const g = (f, s) => { s(0, f(1) - f(0)); for (let i = 1; i < N - 1; i++) s(i, (f(i + 1) - f(i - 1)) / 2); s(N - 1, f(N - 1) - f(N - 2)); };
  const idft = (a, b, n = a.length) => a.map((_, t) => a.reduce(([r, i], x, k, _, c = C(2 * P * k * t / n), s = S(2 * P * k * t / n)) => [r + (x * c - b[k] * s) / n, i + (x * s + b[k] * c) / n], [0, 0]));
  const G = [new Float64Array(R), new Float64Array(R)];
  for (let i = 0; i < N; i++) { g(r => X[r * N + i], (r, v) => G[0][r * N + i] = v); g(c => X[i * N + c], (c, v) => G[1][i * N + c] = v); }
  const H = [G.map(() => Float64Array.from(G[0], (v, i) => G[1][i] - v)), [new Float64Array(R), new Float64Array(R)], [new Float64Array(R), new Float64Array(R)]];
  for (let k = 0; k < 2; k++) for (let i = 0; i < N; i++) { g(r => G[k][r * N + i], (r, v) => H[1][k][r * N + i] = v); g(c => G[k][i * N + c], (c, v) => H[2][k][i * N + c] = v); }
  const re = H.map(p => p.map(a => Float64Array.from(a, (v, i) => X[i] * v))), im = H.map(() => [new Float64Array(R), new Float64Array(R)]);
  for (let a = 0; a < 3; a++) for (let b = 0; b < 2; b++) for (let c = 0; c < N; c++) idft([...Array(N)].map((_, r) => re[a][b][r * N + c]), [...Array(N)].map((_, r) => im[a][b][r * N + c])).slice(0, 3).forEach(([r, i], k) => (re[a][b][k * N + c] = r, im[a][b][k * N + c] = i));
  for (let a = 0; a < 3; a++) for (let i = 0; i < 84; i++) { const [p, q, r, s] = [re[a][0][i], im[a][0][i], re[a][1][i], im[a][1][i]]; re[a][0][i] = (p + r) / 2; im[a][0][i] = (q + s) / 2; re[a][1][i] = (p - r) / 2; im[a][1][i] = (q - s) / 2; }
  for (let b = 0; b < 2; b++) for (let i = 0; i < 84; i++) idft([0, 1, 2].map(a => re[a][b][i]), [0, 1, 2].map(a => im[a][b][i])).forEach(([r, j], a) => (re[a][b][i] = r, im[a][b][i] = j));
  const f = [...Array(57)].map((_, m) => { const [i0, i1, i2, i3] = [m % 3, (m / 3 | 0) % 2, (m / 6 | 0) % 3, m / 18 | 0], o = i2 * N, a = re[i0][i1], b = im[i0][i1]; let s = a[o] + (i3 % 2 ? -a[o + 27] : a[o + 27]); for (let k = 1; k < 27; k++) s += 2 * (a[o + k] * C(2 * P * k * i3 / 54) - b[o + k] * S(2 * P * k * i3 / 54)); return s / 54; });
  const B = [..."+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"].map(c => BigInt(c.charCodeAt(0)));
  const s = [...Array(10)].map((_, d) => B.reduce((acc, b, m) => acc + Number(BigInt.asIntN(64, b ** BigInt(11 + d))) * f[m], 0));
  return s.indexOf(Math.min(...s));
};`;
