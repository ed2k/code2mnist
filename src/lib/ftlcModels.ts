/**
 * Exact JavaScript ports of the two sub-1 KB C23 MNIST classifiers from:
 *   https://github.com/catethos/ftlc-mnist
 *
 * 1. Upright (outputs/TinyMNIST/stroke/classifier.c)
 *    - 992 bytes of C23 source (384 printable weight characters)
 *    - 9,912 / 10,000 MNIST test accuracy (99.12%)
 *
 * 2. Quarter-Turn (outputs/TinyMNIST/jointspin/classifier.c)
 *    - 975 bytes of C23 source (278 printable weight characters)
 *    - 9,641 / 10,000 MNIST test accuracy (96.41%)
 *    - Prediction unchanged across 90°, 180°, and 270° rotations
 */

export type FtlcModelId = 'jointspin' | 'stroke';

export const IMG_SIZE = 28;
export const SPIN_SIZE = 32;
export const NUM_CLASSES = 10;
export const NUM_BINS = 128; // 4 vertical bands × 4 horizontal cols × 8 directions

export const STROKE_WEIGHT_STR =
  "W|>gG.OMhD/pQg+`(mNMWSbpaTRDHMNqZn!5/c%CUUUt?PCOA^m6Y0A^#F0?KU'F<Xel*Qho;-B7$zW|2KNiTOPVK3T?<SkfNx8Cgh6VgT9eKv<[8JP45]5oW23Q55KfEnpIu:lV~NK.}s)QSE`[V@nICUVjczENPmOujk3PAC*UD0YX]^,6JCdV_ SK?YD_UBaG<OP0pdZydr(D.|rNk`1NHWoxy8XAIJbY_G-J8iiH ~$IZ~(I2d7Y)kJ)ie'htyO?^L*JY>cu]9U,b~'>uToWeGJ&FYuPDK$Ap&v;RYpaF7R<}JNlDYY7NbX@Q.D/dV/|u$LaT^Bv2SnkGSC<|kL@zKv[;`6d$aBdMhYeT`eMyWBd#C'NQW1ih}XY9h53";

export const SPIN_WEIGHT_STR =
  "J57m%?`1]4::y2CERFK#=t=sF{9w&UTMiOJ5_<o<;EC@,}9Z2`FZ,YgI/EZ1&<>5iE  ?J7D(A'G5WBB(O*4S8qP8/,AB6I<T,.17)M74f5HD;743;y<|4*gPX4EDG947)<Y3Dx44A@;2@9K6VXw;&C=/z@'9nOIr;+<H+@I1HkWHV>R<6+d>iJLeW`/cJvDjO+>L~DZKX07Ae2c,Yt3(O!2K:,:A/6r-D1l6`1z;z7ga?c:.6;+67K0Rs:?9>UN:JPgX>cCz(S0gP12F5|>D#";

export const ORIGINAL_STROKE_C = `#include<math.h>
#define F(i,n) for(int i=n;i--;)
int f(unsigned char*p){
  char*s="${STROKE_WEIGHT_STR}";
  float S[10]={},m=1,X=0,Y=0,Q=0,R=1,a,x,y,t,b[128]={};
  int d=0;
  F(i,784){int x=i%28,y=i/28,t=p[i];m+=t;X+=x*t;Y+=y*t;Q+=x*y*t;R+=y*y*t;}
  a=.75*(m*Q-X*Y)/(m*R-Y*Y);
  R=0;
  F(i,755)if(i>28){
    R+=p[i];
    x=p[i+1]-p[i-1];
    y=p[i+28]-p[i-28]+a*x;
    F(k,128){
      t=k*.7854+.1;
      b[k]+=fmax(0,x*cos(t)+y*sin(t)-.6*hypot(x,y))
           *fmax(0,6-fabs(i%28-a*(i/28-Y/m)-X/m+6-k/8%4*4))
           *fmax(0,7-fabs(.5*(i/28-Y/m)+14-10*R/m-k/32*6));
    }
  }
  F(i,128){
    unsigned r=0;
    F(j,3)r=r*256+*s++;
    F(j,10)S[j]+=(int)(r*=1664525)*pow(b[i],.4)*(s[-3]-31);
  }
  F(j,10)if(S[j]>S[d])d=j;
  return 9-d;
}`;

export const ORIGINAL_JOINTSPIN_C = `#include<math.h>
#define F(i,n)for(int i=n;i--;)
int f(int*p){
  int q[5152]={};
  F(i,784)q[98+i+i/28*4]=p[i];
  p=q+32;
  double M=-1e20;int d;
  F(l,4){
    char*s="${SPIN_WEIGHT_STR}";
    double S[10]={},m=1e-9,X=0,Y=0,Q=0,R=1,a,x,y,t,b[128]={};
    F(i,1024){int x=i%32,y=i/32;t=p[1055+x*32-y]=p[i];m+=t;X+=x*t;Y+=y*t;Q+=x*y*t;R+=y*y*t;}
    a=.75*(m*Q-X*Y)/(m*R-Y*Y);
    R=0;
    F(i,992){
      R+=p[i];
      x=p[i+1]-p[i-1];
      y=p[i+32]-p[i-32]+a*x;
      F(k,128){
        t=k*.7854+.1;
        b[k]+=fmax(0,x*cos(t)+y*sin(t)-.6*hypot(x,y))
             *fmax(0,6-fabs(i%32-a*(i/32-Y/m)-X/m+6-k/8%4*4))
             *fmax(0,7-fabs(.51*(i/32-Y/m)+14-10*R/m-k/32*6));
      }
    }
    F(i,128){
      unsigned r=0;
      F(j,2+!(i%6))r=r*97+*s++;
      F(j,10)S[j]+=(int)(r*=1664525)*pow(b[i],.4)*(s[-2]-31);
    }
    F(j,10)if(S[j]>M)M=S[d=j];
    p+=1024;
  }
  return 9-d;
}`;

export interface BinMeta {
  k: number; // bin index 0..127
  band: number; // vertical band 0..3 (k >> 5)
  col: number; // horizontal col 0..3 ((k >> 3) & 3)
  dir: number; // orientation 0..7 (k & 7)
  angleRad: number; // k * 0.7854 + 0.1
  chunk: string; // ASCII slice encoding this bin's PRNG seed + scale
  seed: number; // initial unsigned 32-bit LCG seed
  scale: number; // learned per-bin scale (byte - 31)
}

export interface DecodedWeights {
  meta: BinMeta[]; // length 128
  /** weights[digit 0..9][bin 0..127] — signed 32-bit LCG output */
  weights: Int32Array[];
  /** max absolute value across all 1,280 weights */
  absMax: number;
}

function decodeWeightBank(model: FtlcModelId): DecodedWeights {
  const str = model === 'stroke' ? STROKE_WEIGHT_STR : SPIN_WEIGHT_STR;
  const weights: Int32Array[] = Array.from(
    { length: NUM_CLASSES },
    () => new Int32Array(NUM_BINS)
  );
  const meta: BinMeta[] = new Array(NUM_BINS);
  let absMax = 1;
  let ptr = 0;

  // C loops F(i, 128) => i runs 127 down to 0
  for (let i = NUM_BINS - 1; i >= 0; i--) {
    const nBytes = model === 'stroke' ? 3 : 2 + (i % 6 === 0 ? 1 : 0);
    const base = model === 'stroke' ? 256 : 97;
    const chunk = str.slice(ptr, ptr + nBytes);
    let r = 0;
    for (let j = 0; j < nBytes; j++) {
      r = (r * base + str.charCodeAt(ptr++)) >>> 0;
    }
    const seed = r;
    const scaleByteIdx = model === 'stroke' ? ptr - 3 : ptr - 2;
    const scale = str.charCodeAt(scaleByteIdx) - 31;

    meta[i] = {
      k: i,
      band: i >> 5,
      col: (i >> 3) & 3,
      dir: i & 7,
      angleRad: i * 0.7854 + 0.1,
      chunk,
      seed,
      scale,
    };

    // C loops F(j, 10) => j runs 9 down to 0, digit = 9 - j (so 0..9)
    let state = seed;
    for (let j = NUM_CLASSES - 1; j >= 0; j--) {
      state = Math.imul(state, 1664525) >>> 0;
      const w = state | 0; // signed 32-bit int
      const digit = 9 - j;
      weights[digit][i] = w;
      const absW = Math.abs(w);
      if (absW > absMax) absMax = absW;
    }
  }

  return { meta, weights, absMax };
}

export const WEIGHT_BANKS: Record<FtlcModelId, DecodedWeights> = {
  stroke: decodeWeightBank('stroke'),
  jointspin: decodeWeightBank('jointspin'),
};

// Precompute cos/sin for all 128 bin angles (k * 0.7854 + 0.1)
const BIN_COS = new Float64Array(NUM_BINS);
const BIN_SIN = new Float64Array(NUM_BINS);
for (let k = 0; k < NUM_BINS; k++) {
  const t = k * 0.7854 + 0.1;
  BIN_COS[k] = Math.cos(t);
  BIN_SIN[k] = Math.sin(t);
}

export interface PassResult {
  size: number; // 28 for stroke, 32 for jointspin
  rotationDeg: number; // 0, 90, 180, 270
  grid: Float64Array; // size × size, values 0..255
  mass: number;
  cx: number;
  cy: number;
  slant: number; // deskew slope `a`
  gx: Float64Array; // size × size
  gy: Float64Array; // size × size (slant-corrected: dy + a * gx)
  gradMag: Float64Array; // size × size
  massMap: Float64Array; // size × size, 10 * R / m (cumulative bottom-to-top)
  bins: Float64Array; // 128 raw stroke responses b[k]
  binFeatures: Float64Array; // 128 compressed: pow(b[k], 0.4) * scale
  scores: Float64Array; // 10 scores indexed by digit 0..9
  contributions: Float64Array[]; // 10 × 128
  bestDigit: number;
  bestScore: number;
}

export interface FtlcPipelineResult {
  model: FtlcModelId;
  input255: Uint8Array; // 28 × 28 integers (0..255)
  passes: PassResult[]; // 1 pass for stroke, 4 passes for jointspin
  activePassIndex: number; // winning rotation index (0 for stroke)
  bestRotationDeg: number; // 0, 90, 180, or 270
  scores: Float64Array; // winning pass's 10 digit scores (or per-digit max)
  prediction: number; // argmax digit 0..9
  runnerUp: number;
  margin: number;
  isBlank: boolean;
  runtimeMs: number;
}

function runStrokePass(
  grid: Float64Array,
  size: number,
  rotationDeg: number,
  model: FtlcModelId,
  ySlope: number,
  initialMass: number,
  startIdx: number,
  endIdxExclusive: number
): PassResult {
  const N2 = size * size;
  let m = initialMass;
  let X = 0;
  let Y = 0;
  let Q = 0;
  let R = 1;

  for (let i = N2 - 1; i >= 0; i--) {
    const x = i % size;
    const y = (i / size) | 0;
    const t = grid[i];
    m += t;
    X += x * t;
    Y += y * t;
    Q += x * y * t;
    R += y * y * t;
  }

  const denom = m * R - Y * Y;
  const slant = Math.abs(denom) > 1e-12 ? (0.75 * (m * Q - X * Y)) / denom : 0;
  const cx = X / m;
  const cy = Y / m;

  const gx = new Float64Array(N2);
  const gy = new Float64Array(N2);
  const gradMag = new Float64Array(N2);
  const massMap = new Float64Array(N2);
  const bins = new Float64Array(NUM_BINS);

  let cumR = 0;
  // Matches C loop F(i, ...): iterates downward from top row-end to bottom
  for (let i = startIdx; i > endIdxExclusive; i--) {
    cumR += grid[i];
    const relMass = (10 * cumR) / m;
    massMap[i] = relMass;

    const px = i - 1 >= 0 ? grid[i - 1] : 0;
    const nx = i + 1 < N2 ? grid[i + 1] : 0;
    const py = i - size >= 0 ? grid[i - size] : 0;
    const ny = i + size < N2 ? grid[i + size] : 0;

    const xVal = nx - px;
    const yVal = ny - py + slant * xVal;
    const mag = Math.hypot(xVal, yVal);

    gx[i] = xVal;
    gy[i] = yVal;
    gradMag[i] = mag;

    if (mag === 0) continue;

    const col = i % size;
    const row = (i / size) | 0;
    const dx = col - slant * (row - cy) - cx + 6;
    const dy = ySlope * (row - cy) + 14 - relMass;
    const cone = 0.6 * mag;

    for (let k = NUM_BINS - 1; k >= 0; k--) {
      const ori = xVal * BIN_COS[k] + yVal * BIN_SIN[k] - cone;
      if (ori <= 0) continue;
      const wx = 6 - Math.abs(dx - ((k >> 3) & 3) * 4);
      if (wx <= 0) continue;
      const wy = 7 - Math.abs(dy - (k >> 5) * 6);
      if (wy <= 0) continue;
      bins[k] += ori * wx * wy;
    }
  }

  const bank = WEIGHT_BANKS[model];
  const binFeatures = new Float64Array(NUM_BINS);
  for (let k = 0; k < NUM_BINS; k++) {
    binFeatures[k] = Math.pow(bins[k], 0.4) * bank.meta[k].scale;
  }

  const scores = new Float64Array(NUM_CLASSES);
  const contributions: Float64Array[] = Array.from(
    { length: NUM_CLASSES },
    () => new Float64Array(NUM_BINS)
  );

  for (let d = 0; d < NUM_CLASSES; d++) {
    const wRow = bank.weights[d];
    const cRow = contributions[d];
    let sum = 0;
    for (let k = 0; k < NUM_BINS; k++) {
      const term = wRow[k] * binFeatures[k];
      cRow[k] = term;
      sum += term;
    }
    scores[d] = sum;
  }

  let bestDigit = 0;
  for (let d = 1; d < NUM_CLASSES; d++) {
    if (scores[d] > scores[bestDigit]) bestDigit = d;
  }

  return {
    size,
    rotationDeg,
    grid,
    mass: m,
    cx,
    cy,
    slant,
    gx,
    gy,
    gradMag,
    massMap,
    bins,
    binFeatures,
    scores,
    contributions,
    bestDigit,
    bestScore: scores[bestDigit],
  };
}

export function computeFtlcPipeline(
  input01: Float64Array,
  model: FtlcModelId
): FtlcPipelineResult {
  const t0 = performance.now();
  const input255 = new Uint8Array(IMG_SIZE * IMG_SIZE);
  let sum = 0;
  for (let i = 0; i < IMG_SIZE * IMG_SIZE; i++) {
    const v = Math.max(0, Math.min(255, Math.round(input01[i] * 255)));
    input255[i] = v;
    sum += v;
  }
  const isBlank = sum < 10;

  if (model === 'stroke') {
    const grid = Float64Array.from(input255);
    const pass = runStrokePass(grid, IMG_SIZE, 0, 'stroke', 0.5, 1, 754, 28);
    const ranked = Array.from({ length: NUM_CLASSES }, (_, i) => i).sort(
      (a, b) => pass.scores[b] - pass.scores[a]
    );
    const prediction = ranked[0];
    const runnerUp = ranked[1];
    return {
      model,
      input255,
      passes: [pass],
      activePassIndex: 0,
      bestRotationDeg: 0,
      scores: pass.scores,
      prediction,
      runnerUp,
      margin: pass.scores[prediction] - pass.scores[runnerUp],
      isBlank,
      runtimeMs: performance.now() - t0,
    };
  }

  // jointspin: embed 28x28 centered inside 32x32 tile (offset r=2, c=2)
  const tile0 = new Float64Array(SPIN_SIZE * SPIN_SIZE);
  for (let r = 0; r < IMG_SIZE; r++) {
    for (let c = 0; c < IMG_SIZE; c++) {
      tile0[(r + 2) * SPIN_SIZE + (c + 2)] = input255[r * IMG_SIZE + c];
    }
  }

  const passes: PassResult[] = [];
  let current = tile0;
  let activePassIndex = 0;
  let bestGlobalScore = -Infinity;

  for (let rotIdx = 0; rotIdx < 4; rotIdx++) {
    const pass = runStrokePass(
      current,
      SPIN_SIZE,
      rotIdx * 90,
      'jointspin',
      0.51,
      1e-9,
      991,
      -1
    );
    passes.push(pass);
    if (pass.bestScore > bestGlobalScore) {
      bestGlobalScore = pass.bestScore;
      activePassIndex = rotIdx;
    }
    // Rotate 90° CW: p[1055 + x*32 - y] = p[i] => (x, y) -> (31 - y, x)
    if (rotIdx < 3) {
      const next = new Float64Array(SPIN_SIZE * SPIN_SIZE);
      for (let i = 0; i < SPIN_SIZE * SPIN_SIZE; i++) {
        const x = i % SPIN_SIZE;
        const y = (i / SPIN_SIZE) | 0;
        next[x * SPIN_SIZE + (31 - y)] = current[i];
      }
      current = next;
    }
  }

  const winningPass = passes[activePassIndex];
  const ranked = Array.from({ length: NUM_CLASSES }, (_, i) => i).sort(
    (a, b) => winningPass.scores[b] - winningPass.scores[a]
  );
  const prediction = ranked[0];
  const runnerUp = ranked[1];

  return {
    model,
    input255,
    passes,
    activePassIndex,
    bestRotationDeg: winningPass.rotationDeg,
    scores: winningPass.scores,
    prediction,
    runnerUp,
    margin: winningPass.scores[prediction] - winningPass.scores[runnerUp],
    isBlank,
    runtimeMs: performance.now() - t0,
  };
}

export const STANDALONE_STROKE_JS = `// Exact JavaScript port of ftlc-mnist Upright classifier (992 bytes C23, 99.12% MNIST)
// Source: https://github.com/catethos/ftlc-mnist/blob/main/outputs/TinyMNIST/stroke/classifier.c

const WEIGHTS = ${JSON.stringify(STROKE_WEIGHT_STR)};

/**
 * Classify a 28×28 grayscale image (Uint8Array / number[] with values 0..255).
 * Returns predicted digit 0..9.
 */
export function classifyUpright(p) {
  const S = new Float64Array(10);
  const b = new Float64Array(128);
  let m = 1, X = 0, Y = 0, Q = 0, R = 1;

  for (let i = 783; i >= 0; i--) {
    const x = i % 28, y = (i / 28) | 0, t = p[i];
    m += t; X += x * t; Y += y * t; Q += x * y * t; R += y * y * t;
  }

  // Deskew slant estimate
  const a = 0.75 * (m * Q - X * Y) / (m * R - Y * Y);
  R = 0;

  // 128-bin soft oriented stroke histogram (4 vertical × 4 horizontal × 8 angles)
  for (let i = 754; i > 28; i--) {
    R += p[i];
    const gx = p[i + 1] - p[i - 1];
    const gy = p[i + 28] - p[i - 28] + a * gx;
    const cone = 0.6 * Math.hypot(gx, gy);
    const col = i % 28, row = (i / 28) | 0;
    const dx = col - a * (row - Y / m) - X / m + 6;
    const dy = 0.5 * (row - Y / m) + 14 - (10 * R) / m;

    for (let k = 127; k >= 0; k--) {
      const t = k * 0.7854 + 0.1;
      const ori = gx * Math.cos(t) + gy * Math.sin(t) - cone;
      if (ori <= 0) continue;
      const wx = 6 - Math.abs(dx - ((k >> 3) & 3) * 4);
      if (wx <= 0) continue;
      const wy = 7 - Math.abs(dy - (k >> 5) * 6);
      if (wy <= 0) continue;
      b[k] += ori * wx * wy;
    }
  }

  // Unpack 384 ASCII bytes into 1,280 signed weights via 32-bit LCG
  let ptr = 0;
  for (let i = 127; i >= 0; i--) {
    let r = 0;
    for (let j = 0; j < 3; j++) r = (r * 256 + WEIGHTS.charCodeAt(ptr++)) >>> 0;
    const feat = Math.pow(b[i], 0.4) * (WEIGHTS.charCodeAt(ptr - 3) - 31);
    for (let j = 9; j >= 0; j--) {
      r = Math.imul(r, 1664525) >>> 0;
      S[j] += (r | 0) * feat;
    }
  }

  let d = 0;
  for (let j = 9; j >= 0; j--) if (S[j] > S[d]) d = j;
  return 9 - d;
}`;

export const STANDALONE_JOINTSPIN_JS = `// Exact JavaScript port of ftlc-mnist Quarter-Turn classifier (975 bytes C23, 96.41% MNIST)
// Rotation-invariant across 0°, 90°, 180°, and 270°.
// Source: https://github.com/catethos/ftlc-mnist/blob/main/outputs/TinyMNIST/jointspin/classifier.c

const WEIGHTS = ${JSON.stringify(SPIN_WEIGHT_STR)};

/**
 * Classify a 28×28 grayscale image (Uint8Array / number[] with values 0..255).
 * Returns predicted digit 0..9.
 */
export function classifyQuarterTurn(pIn) {
  const q = new Int32Array(5152);
  for (let i = 783; i >= 0; i--) q[98 + i + ((i / 28) | 0) * 4] = pIn[i];

  let off = 32;
  let M = -1e20, bestD = 0;

  for (let l = 3; l >= 0; l--) {
    const S = new Float64Array(10);
    const b = new Float64Array(128);
    let m = 1e-9, X = 0, Y = 0, Q = 0, R = 1;

    // Accumulate moments while simultaneously writing the 90° CW rotated tile
    for (let i = 1023; i >= 0; i--) {
      const x = i % 32, y = (i / 32) | 0;
      const t = (q[off + 1055 + x * 32 - y] = q[off + i]);
      m += t; X += x * t; Y += y * t; Q += x * y * t; R += y * y * t;
    }

    const a = 0.75 * (m * Q - X * Y) / (m * R - Y * Y);
    R = 0;

    for (let i = 991; i >= 0; i--) {
      R += q[off + i];
      const gx = q[off + i + 1] - q[off + i - 1];
      const gy = q[off + i + 32] - q[off + i - 32] + a * gx;
      const cone = 0.6 * Math.hypot(gx, gy);
      const col = i % 32, row = (i / 32) | 0;
      const dx = col - a * (row - Y / m) - X / m + 6;
      const dy = 0.51 * (row - Y / m) + 14 - (10 * R) / m;

      for (let k = 127; k >= 0; k--) {
        const t = k * 0.7854 + 0.1;
        const ori = gx * Math.cos(t) + gy * Math.sin(t) - cone;
        if (ori <= 0) continue;
        const wx = 6 - Math.abs(dx - ((k >> 3) & 3) * 4);
        if (wx <= 0) continue;
        const wy = 7 - Math.abs(dy - (k >> 5) * 6);
        if (wy <= 0) continue;
        b[k] += ori * wx * wy;
      }
    }

    // Unpack 278 ASCII bytes (base-97, 2 or 3 bytes per bin) into LCG weights
    let ptr = 0;
    for (let i = 127; i >= 0; i--) {
      const nBytes = 2 + (i % 6 === 0 ? 1 : 0);
      let r = 0;
      for (let j = 0; j < nBytes; j++) r = (r * 97 + WEIGHTS.charCodeAt(ptr++)) >>> 0;
      const feat = Math.pow(b[i], 0.4) * (WEIGHTS.charCodeAt(ptr - 2) - 31);
      for (let j = 9; j >= 0; j--) {
        r = Math.imul(r, 1664525) >>> 0;
        S[j] += (r | 0) * feat;
      }
    }

    for (let j = 9; j >= 0; j--) {
      if (S[j] > M) { M = S[j]; bestD = j; }
    }
    off += 1024;
  }

  return 9 - bestD;
}`;
