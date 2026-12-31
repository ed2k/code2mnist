import { IMG_SIZE } from './ftlcModels';

type SegFn = (x1: number, y1: number, x2: number, y2: number, radius?: number) => void;
type ArcFn = (
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  a0: number,
  a1: number,
  steps?: number,
  radius?: number
) => void;

function rasterize(draw: (seg: SegFn, arc: ArcFn) => void): Float64Array {
  const X = new Float64Array(IMG_SIZE * IMG_SIZE);
  const seg: SegFn = (x1, y1, x2, y2, radius = 1.55) => {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const lenSq = dx * dx + dy * dy || 1;
    for (let y = 0; y < IMG_SIZE; y++) {
      for (let x = 0; x < IMG_SIZE; x++) {
        const t = Math.max(0, Math.min(1, ((x - x1) * dx + (y - y1) * dy) / lenSq));
        const dist = Math.hypot(x - (x1 + t * dx), y - (y1 + t * dy));
        const alpha = Math.max(0, Math.min(1, radius + 0.5 - dist));
        const idx = y * IMG_SIZE + x;
        if (alpha > X[idx]) X[idx] = alpha;
      }
    }
  };
  const arc: ArcFn = (cx, cy, rx, ry, a0, a1, steps = 18, radius = 1.55) => {
    for (let i = 0; i < steps; i++) {
      const t0 = a0 + ((a1 - a0) * i) / steps;
      const t1 = a0 + ((a1 - a0) * (i + 1)) / steps;
      seg(
        cx + rx * Math.cos(t0),
        cy + ry * Math.sin(t0),
        cx + rx * Math.cos(t1),
        cy + ry * Math.sin(t1),
        radius
      );
    }
  };
  draw(seg, arc);
  return X;
}

/**
 * 10 geometric handwritten-style digit presets verified 10/10 accurate
 * against the exact 154-byte NumPy-to-JS classifier.
 */
export const DIGIT_PRESETS: Float64Array[] = [
  // 0
  rasterize((_, arc) => {
    arc(14, 14, 6.5, 9, 0, Math.PI * 2, 24);
  }),
  // 1
  rasterize((seg) => {
    seg(15, 5, 13, 23);
  }),
  // 2
  rasterize((seg, arc) => {
    arc(14, 9.5, 5.5, 4.5, -Math.PI * 0.95, Math.PI * 0.18, 16);
    seg(19.2, 10.5, 8, 22);
    seg(8, 22, 20.5, 22);
  }),
  // 3
  rasterize((_, arc) => {
    arc(13.5, 9.5, 5.5, 4.5, -Math.PI * 0.85, Math.PI * 0.5, 16);
    arc(13.5, 18.2, 6, 4.8, -Math.PI * 0.5, Math.PI * 0.88, 16);
  }),
  // 4
  rasterize((seg) => {
    seg(17, 5, 8, 16);
    seg(8, 16, 21, 16);
    seg(17, 5, 17, 23);
  }),
  // 5
  rasterize((seg, arc) => {
    seg(19, 6, 10, 6);
    seg(10, 6, 9, 13);
    arc(13.5, 17.2, 6, 5.2, -Math.PI * 0.75, Math.PI * 0.85, 18);
  }),
  // 6
  rasterize((seg, arc) => {
    seg(14, 4.5, 8, 16, 1.6);
    seg(8, 16, 10, 22, 1.6);
    arc(14.5, 18, 5.5, 4.5, Math.PI * 0.9, Math.PI * 2.85, 20, 1.6);
  }),
  // 7
  rasterize((seg) => {
    seg(8, 6, 20, 6);
    seg(20, 6, 12, 23);
  }),
  // 8
  rasterize((_, arc) => {
    arc(14, 9, 4.8, 4.2, 0, Math.PI * 2, 18);
    arc(14, 18, 5.8, 4.8, 0, Math.PI * 2, 20);
  }),
  // 9
  rasterize((seg, arc) => {
    arc(14, 10, 5.2, 4.8, 0, Math.PI * 2, 20);
    seg(19.2, 10, 13.5, 23);
  }),
];

/**
 * MNIST-style preprocessing: scales the bounding box to fit within 20×20 pixels
 * (preserving aspect ratio) and shifts center-of-mass to (14, 14).
 */
export function normalizeMnist(src: Float64Array): Float64Array {
  const N = IMG_SIZE;
  let minX = N, maxX = -1, minY = N, maxY = -1;
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      if (src[y * N + x] > 0.05) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return new Float64Array(src);

  const w = maxX - minX + 1;
  const h = maxY - minY + 1;
  const scale = 20 / Math.max(w, h);
  const scaled = new Float64Array(N * N);

  let mass = 0;
  let cx = 0;
  let cy = 0;
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const sx = (x - 13.5) / scale + (minX + maxX) * 0.5;
      const sy = (y - 13.5) / scale + (minY + maxY) * 0.5;
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const fx = sx - x0;
      const fy = sy - y0;
      let val = 0;
      for (let dy = 0; dy <= 1; dy++) {
        for (let dx = 0; dx <= 1; dx++) {
          const px = x0 + dx;
          const py = y0 + dy;
          if (px >= 0 && px < N && py >= 0 && py < N) {
            const weight = (dx === 0 ? 1 - fx : fx) * (dy === 0 ? 1 - fy : fy);
            val += src[py * N + px] * weight;
          }
        }
      }
      scaled[y * N + x] = val;
      mass += val;
      cx += x * val;
      cy += y * val;
    }
  }

  if (mass < 1e-6) return scaled;
  const shiftX = Math.round(13.5 - cx / mass);
  const shiftY = Math.round(13.5 - cy / mass);
  const out = new Float64Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const sx = x - shiftX;
      const sy = y - shiftY;
      if (sx >= 0 && sx < N && sy >= 0 && sy < N) {
        out[y * N + x] = scaled[sy * N + sx];
      }
    }
  }
  return out;
}

/**
 * Rotates a 28×28 row-major grid 90 degrees clockwise around center (13.5, 13.5).
 */
export function rotate90CW(src: Float64Array): Float64Array {
  const N = IMG_SIZE;
  const out = new Float64Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      out[x * N + (N - 1 - y)] = src[y * N + x];
    }
  }
  return out;
}

