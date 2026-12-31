export interface OcrSampleSpec {
  id: 'document' | 'invoice' | 'sign' | 'custom';
  label: string;
  bg: string;
  fg: string;
  font: string;
  lines: string[];
  lineHeight: number;
  padX: number;
  padY: number;
  width: number;
  noise?: number;
}

export const OCR_SAMPLES: OcrSampleSpec[] = [
  {
    id: 'document',
    label: 'Document',
    bg: '#FFFFFF',
    fg: '#0F172A',
    font: '400 32px "DM Sans", Arial, sans-serif',
    lines: [
      'Classical OCR Demo',
      'No neural nets used',
      'Ridge + DP path 2026',
    ],
    lineHeight: 54,
    padX: 32,
    padY: 36,
    width: 560,
  },
  {
    id: 'invoice',
    label: 'Order Slip',
    bg: '#F8FAFC',
    fg: '#111827',
    font: '400 29px "IBM Plex Mono", "Courier New", monospace',
    lines: [
      'ORDER #2026-4812',
      'Item: Lens Kit',
      'Qty: 2   $148.50',
      'Status: PAID',
    ],
    lineHeight: 48,
    padX: 30,
    padY: 34,
    width: 520,
  },
  {
    id: 'sign',
    label: 'Dark Sign',
    bg: '#0F172A',
    fg: '#F8FAFC',
    font: '600 34px "DM Sans", Arial, sans-serif',
    lines: [
      'EXIT 14B',
      'CAMBRIDGE LAB',
      'OPEN 09:00-18:00',
    ],
    lineHeight: 56,
    padX: 34,
    padY: 36,
    width: 520,
  },
];

export function renderSampleToImageData(
  spec: {
    bg: string;
    fg: string;
    font: string;
    lines: string[];
    lineHeight: number;
    padX: number;
    padY: number;
    width: number;
    noise?: number;
    skewDeg?: number;
  }
): ImageData {
  const cleanLines = spec.lines.filter((l) => l.trim().length > 0);
  const lines = cleanLines.length ? cleanLines : ['Hello OCR'];
  const height = spec.padY * 2 + lines.length * spec.lineHeight;
  const canvas = document.createElement('canvas');
  canvas.width = spec.width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;

  ctx.fillStyle = spec.bg;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.save();
  if (spec.skewDeg) {
    ctx.translate(canvas.width / 2, canvas.height / 2);
    ctx.rotate((spec.skewDeg * Math.PI) / 180);
    ctx.translate(-canvas.width / 2, -canvas.height / 2);
  }
  ctx.fillStyle = spec.fg;
  ctx.font = spec.font;
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';

  lines.forEach((line, idx) => {
    ctx.fillText(line, spec.padX, spec.padY + idx * spec.lineHeight);
  });
  ctx.restore();

  const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
  if (spec.noise && spec.noise > 0) {
    // Deterministic subtle grain so screenshots stay clean
    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296 - 0.5;
    };
    const amp = spec.noise * 2;
    for (let i = 0; i < img.data.length; i += 4) {
      const n = rand() * amp;
      img.data[i] = Math.max(0, Math.min(255, img.data[i] + n));
      img.data[i + 1] = Math.max(0, Math.min(255, img.data[i + 1] + n));
      img.data[i + 2] = Math.max(0, Math.min(255, img.data[i + 2] + n));
    }
  }
  return img;
}
