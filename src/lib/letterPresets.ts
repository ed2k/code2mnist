import { LETTER_IMG_SIZE } from './lettersModel';

type SegFn = (x1: number, y1: number, x2: number, y2: number, r?: number) => void;
type ArcFn = (
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  a0: number,
  a1: number,
  steps?: number,
  r?: number
) => void;

function mkLetter(draw: (seg: SegFn, arc: ArcFn) => void): Float64Array {
  const X = new Float64Array(LETTER_IMG_SIZE * LETTER_IMG_SIZE);
  const seg: SegFn = (x1, y1, x2, y2, r = 1.55) => {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const lenSq = dx * dx + dy * dy || 1;
    for (let y = 0; y < LETTER_IMG_SIZE; y++) {
      for (let x = 0; x < LETTER_IMG_SIZE; x++) {
        const t = Math.max(0, Math.min(1, ((x - x1) * dx + (y - y1) * dy) / lenSq));
        const d = Math.hypot(x - (x1 + t * dx), y - (y1 + t * dy));
        const a = Math.max(0, Math.min(1, r + 0.5 - d));
        const idx = y * LETTER_IMG_SIZE + x;
        if (a > X[idx]) X[idx] = a;
      }
    }
  };
  const arc: ArcFn = (cx, cy, rx, ry, a0, a1, steps = 18, r = 1.55) => {
    for (let i = 0; i < steps; i++) {
      const t0 = a0 + ((a1 - a0) * i) / steps;
      const t1 = a0 + ((a1 - a0) * (i + 1)) / steps;
      seg(
        cx + rx * Math.cos(t0),
        cy + ry * Math.sin(t0),
        cx + rx * Math.cos(t1),
        cy + ry * Math.sin(t1),
        r
      );
    }
  };
  draw(seg, arc);
  return X;
}

/** 26 verified uppercase letter presets (26/26 exact matches on 650-byte model). */
export const LETTER_PRESETS: { letter: string; grid: Float64Array }[] = [
  { letter: 'A', grid: mkLetter((s) => { s(14, 5, 6, 22); s(14, 5, 22, 22); s(9, 16, 19, 16); }) },
  { letter: 'B', grid: mkLetter((s, a) => { s(8, 5, 8, 22); a(12.5, 9.5, 5.5, 4.2, -Math.PI / 2, Math.PI / 2); s(8, 5.3, 12.5, 5.3); s(8, 13.5, 13, 13.5); a(13, 17.8, 6.2, 4.4, -Math.PI / 2, Math.PI / 2); s(8, 22.2, 13, 22.2); }) },
  { letter: 'C', grid: mkLetter((_, a) => { a(15, 14, 7.5, 8.5, Math.PI * 0.28, Math.PI * 1.72, 22); }) },
  { letter: 'D', grid: mkLetter((s, a) => { s(8, 5, 8, 22); a(10, 13.5, 9.5, 8.5, -Math.PI / 2, Math.PI / 2, 20); }) },
  { letter: 'E', grid: mkLetter((s) => { s(8, 5.5, 8, 22); s(8, 5.5, 20, 5.5); s(8, 13.5, 17, 13.5); s(8, 22, 20, 22); }) },
  { letter: 'F', grid: mkLetter((s) => { s(8, 5.5, 8, 22); s(8, 5.5, 20, 5.5); s(8, 13.5, 17, 13.5); }) },
  { letter: 'G', grid: mkLetter((s, a) => { a(14.5, 14, 7.5, 8.5, Math.PI * 0.2, Math.PI * 1.75, 22); s(14.5, 14, 22, 14); s(22, 14, 22, 20); }) },
  { letter: 'H', grid: mkLetter((s) => { s(8, 5, 8, 22); s(20, 5, 20, 22); s(8, 13.5, 20, 13.5); }) },
  { letter: 'I', grid: mkLetter((s) => { s(9, 5.5, 19, 5.5); s(14, 5.5, 14, 22); s(9, 22, 19, 22); }) },
  { letter: 'J', grid: mkLetter((s, a) => { s(18, 5.5, 18, 17.5); a(13, 17.5, 5, 4.8, 0, Math.PI); }) },
  { letter: 'K', grid: mkLetter((s) => { s(8, 5, 8, 22); s(20, 5.5, 8, 14); s(10, 12.5, 20, 22); }) },
  { letter: 'L', grid: mkLetter((s) => { s(9, 5, 9, 22); s(9, 22, 20, 22); }) },
  { letter: 'M', grid: mkLetter((s) => { s(5.5, 22, 7, 5.5); s(7, 5.5, 14, 15); s(14, 15, 21, 5.5); s(21, 5.5, 22.5, 22); }) },
  { letter: 'N', grid: mkLetter((s) => { s(7, 22, 7, 5.5); s(7, 5.5, 21, 22); s(21, 22, 21, 5.5); }) },
  { letter: 'O', grid: mkLetter((_, a) => { a(14, 14, 7, 8.5, 0, Math.PI * 2, 24); }) },
  { letter: 'P', grid: mkLetter((s, a) => { s(8, 5, 8, 22); a(12.5, 9.8, 6.5, 4.6, -Math.PI / 2, Math.PI / 2); s(8, 5.2, 12.5, 5.2); s(8, 14.4, 12.5, 14.4); }) },
  { letter: 'Q', grid: mkLetter((s, a) => { a(13.5, 13, 6.8, 7.8, 0, Math.PI * 2, 24); s(15, 15.5, 21.5, 22.5); }) },
  { letter: 'R', grid: mkLetter((s, a) => { s(8, 5, 8, 22); a(12.5, 9.5, 6.2, 4.3, -Math.PI / 2, Math.PI / 2); s(8, 5.2, 12.5, 5.2); s(8, 13.8, 12.5, 13.8); s(12.5, 13.8, 20, 22); }) },
  { letter: 'S', grid: mkLetter((_, a) => { a(14, 9.5, 5.5, 4.2, Math.PI * 0.5, Math.PI * 1.85, 16); a(14, 18.2, 5.8, 4.2, -Math.PI * 0.5, Math.PI * 0.85, 16); }) },
  { letter: 'T', grid: mkLetter((s) => { s(6, 6, 22, 6); s(14, 6, 14, 22); }) },
  { letter: 'U', grid: mkLetter((s, a) => { s(7.5, 5.5, 7.5, 16); s(20.5, 5.5, 20.5, 16); a(14, 16, 6.5, 6.2, 0, Math.PI, 18); }) },
  { letter: 'V', grid: mkLetter((s) => { s(6.5, 5.5, 14, 22); s(14, 22, 21.5, 5.5); }) },
  { letter: 'W', grid: mkLetter((s) => { s(4.5, 6, 8.5, 22); s(8.5, 22, 14, 12); s(14, 12, 19.5, 22); s(19.5, 22, 23.5, 6); }) },
  { letter: 'X', grid: mkLetter((s) => { s(7, 6, 21, 22); s(21, 6, 7, 22); }) },
  { letter: 'Y', grid: mkLetter((s) => { s(7, 5.5, 14, 13.5); s(21, 5.5, 14, 13.5); s(14, 13.5, 14, 22); }) },
  { letter: 'Z', grid: mkLetter((s) => { s(7, 6, 21, 6); s(21, 6, 7, 22); s(7, 22, 21, 22); }) },
];
